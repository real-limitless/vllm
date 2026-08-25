# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compact expert-slot cache (WARP ecache). GPU tables are [S, …] not [E, …]."""

from __future__ import annotations

import enum
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import torch

from vllm.model_executor.hot_cache.policies.lfru import LFRUPolicy


class SlotState(enum.IntEnum):
    EMPTY = 0
    READY = 1
    INFLIGHT = 2
    FAILED = 3


@dataclass
class ExpertSlot:
    expert_id: int = -1
    layer_idx: int = -1
    hits: int = 0
    last_tick: int = 0
    pin_gen: int = 0
    fresh: bool = False
    state: SlotState = SlotState.EMPTY
    held: bool = False


def compute_expert_slots(
    *,
    expert_slots: int,
    hot_budget_bytes: int,
    bytes_per_expert: int,
    top_k: int,
    num_experts: int,
    num_moe_layers: int,
) -> int:
    """Return S, or 0 when auto cannot meet the WARP minimum."""
    if bytes_per_expert <= 0 or num_experts <= 0:
        return 0
    cap = num_experts * max(num_moe_layers, 1)
    if expert_slots > 0:
        return max(1, min(expert_slots, cap))
    if hot_budget_bytes <= 0:
        return 0
    s = hot_budget_bytes // bytes_per_expert
    min_s = max(top_k * 2, 1)
    if s < min_s:
        return 0
    return min(s, cap)


def split_expert_waves(
    unique_experts: Sequence[int], slot_count: int
) -> list[list[int]]:
    """Chunk unique expert ids into groups of size S."""
    if slot_count <= 0:
        raise ValueError("slot_count must be > 0")
    ids = list(unique_experts)
    if not ids:
        return [[]]
    return [ids[i : i + slot_count] for i in range(0, len(ids), slot_count)]


def remap_topk_ids(
    topk_ids: torch.Tensor, expert_to_slot: torch.Tensor
) -> torch.Tensor:
    """Replace expert ids with slot ids. ``expert_to_slot`` is int32[E]."""
    return expert_to_slot[topk_ids.long()]


@dataclass
class ExpertCacheMetrics:
    hc_expert_hits: int = 0
    hc_expert_misses: int = 0
    hc_spec_issued: int = 0
    hc_spec_bytes: int = 0
    hc_expert_waves: int = 0
    hc_h2d_expert_ms: float = 0.0
    hc_unique_experts_prefill: int = 0
    hc_h2d_bytes: int = 0
    hc_hits_cold_pagecache: int = 0

    @property
    def hc_expert_hit_rate(self) -> float:
        total = self.hc_expert_hits + self.hc_expert_misses
        return self.hc_expert_hits / total if total else 0.0


@dataclass
class LayerExpertHost:
    layer_idx: int
    w13_host: torch.Tensor | None
    w2_host: torch.Tensor | None
    w13_name: str
    w2_name: str
    extra_hosts: dict[str, torch.Tensor | None] = field(default_factory=dict)

    @property
    def is_warm(self) -> bool:
        return self.w13_host is not None and self.w2_host is not None


class ExpertCache:
    """Global compact [S] tables shared by every MoE layer."""

    def __init__(
        self,
        *,
        slot_count: int,
        num_experts: int,
        w13_hot: torch.Tensor,
        w2_hot: torch.Tensor,
        layers: dict[int, LayerExpertHost],
        copy_stream: torch.cuda.Stream | None = None,
        wave_on_overflow: bool = True,
        io_depth: int = 2,
        extra_hot: dict[str, torch.Tensor] | None = None,
    ):
        if slot_count <= 0:
            raise ValueError("slot_count must be > 0")
        if w13_hot.shape[0] != slot_count or w2_hot.shape[0] != slot_count:
            raise ValueError("compact tables must have dim0 == slot_count")
        self.S = slot_count
        self.E = num_experts
        self.w13_hot = w13_hot
        self.w2_hot = w2_hot
        self.w13_static = w13_hot
        self.w2_static = w2_hot
        self.extra_hot = extra_hot or {}
        for name, table in self.extra_hot.items():
            if table.shape[0] != slot_count:
                raise ValueError(
                    f"extra compact table {name} dim0="
                    f"{table.shape[0]} != S={slot_count}"
                )
        self.layers = layers
        self.copy_stream = copy_stream
        self.wave_on_overflow = wave_on_overflow
        self.io_depth = max(io_depth, 1)
        self.slots: list[ExpertSlot] = [ExpertSlot() for _ in range(slot_count)]
        self._key_to_slot: dict[tuple[int, int], int] = {}
        self._lock = threading.Lock()
        self._policy = LFRUPolicy(sample=16)
        self.metrics = ExpertCacheMetrics()
        self.pin_gen = 0
        self._held: set[int] = set()
        extra_b = sum(int(t[0].nbytes) for t in self.extra_hot.values())
        self.bytes_per_expert = int(w13_hot[0].nbytes + w2_hot[0].nbytes) + extra_b
        self.usage_hits: dict[tuple[int, int], int] = {}
        self.cold = None
        self.cold_spill_bytes = 0
        self._pending_overflow: tuple[torch.Tensor, torch.Tensor] | None = None

    def invalidate(self) -> None:
        with self._lock:
            self._key_to_slot.clear()
            self._held.clear()
            for slot in self.slots:
                slot.expert_id = -1
                slot.layer_idx = -1
                slot.state = SlotState.EMPTY
                slot.held = False
                slot.pin_gen = 0

    def _reject_if_capturing(self) -> None:
        """Compact expert H2D is data-dependent and must not sit inside a CUDA graph.

        Callers configure ``moe_forward`` as a piecewise splitting op and drop
        FULL cudagraphs so this path runs eagerly every step.
        """
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "hot-cache compact experts: MoE prepare ran under CUDA graph "
                "capture. Expert H2D is router-dependent and cannot be replayed. "
                "moe_forward must be a splitting op and FULL cudagraphs disabled."
            )

    def unique_experts(self, topk_ids: torch.Tensor) -> list[int]:
        self._reject_if_capturing()
        ids = torch.unique(topk_ids)
        out: list[int] = []
        for e in ids.tolist():
            ei = int(e)
            if 0 <= ei < self.E:
                out.append(ei)
        return out

    def prepare_moe_experts(
        self, layer_idx: int, topk_ids: torch.Tensor
    ) -> torch.Tensor:
        """Load the batch union and return slot ids. Raises if U > S."""
        unique = self.unique_experts(topk_ids)
        self.metrics.hc_unique_experts_prefill = len(unique)
        if len(unique) > self.S:
            if not self.wave_on_overflow:
                raise ValueError(
                    f"unique experts U={len(unique)} exceeds compact slots S={self.S}"
                )
            raise OverflowError(len(unique))
        mapping = self._ensure_group(layer_idx, unique)
        self._hold_slots(list(mapping.values()))
        return self._remap(topk_ids, mapping)

    def iter_waves(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        unique = self.unique_experts(topk_ids)
        self.metrics.hc_unique_experts_prefill = len(unique)
        # Always gather the batch union into a dense [U] table for the kernel.
        # Triton multi-wave accumulate was not bit-identical on GPU.
        # MoE runs outside FULL cudagraphs (splitting op); oneshot rebind is OK.
        if len(unique) > self.S and not self.wave_on_overflow:
            raise ValueError(
                f"unique experts U={len(unique)} exceeds compact slots S={self.S}"
            )
        if len(unique) > self.S:
            self.metrics.hc_expert_waves += 1
        tmp_w13, tmp_w2, mapping = self.build_overflow_tables(layer_idx, unique)
        self._pending_overflow = (tmp_w13, tmp_w2)
        table = torch.full(
            (self.E,), -1, dtype=topk_ids.dtype, device=topk_ids.device
        )
        for e, s in mapping.items():
            table[e] = s
        yield table[topk_ids.long()], topk_weights

    def release(self) -> None:
        with self._lock:
            for s in self._held:
                self.slots[s].held = False
            self._held.clear()

    def build_overflow_tables(
        self, layer_idx: int, unique: Sequence[int]
    ) -> tuple[torch.Tensor, torch.Tensor, dict[int, int]]:
        """Gather U experts into temp GPU tables. Returns (w13, w2, e→slot)."""
        if layer_idx not in self.layers and self.cold is None:
            raise KeyError(f"no host experts for layer {layer_idx}")
        u = len(unique)
        dev = self.w13_hot.device
        dt = self.w13_hot.dtype
        tmp_w13 = torch.empty((u, *self.w13_hot.shape[1:]), dtype=dt, device=dev)
        tmp_w2 = torch.empty((u, *self.w2_hot.shape[1:]), dtype=dt, device=dev)
        mapping: dict[int, int] = {}
        for i, e in enumerate(unique):
            ei = int(e)
            src_w13, src_w2 = self._fetch_expert(layer_idx, ei)
            tmp_w13[i].copy_(src_w13)
            tmp_w2[i].copy_(src_w2)
            mapping[ei] = i
            self.metrics.hc_expert_misses += 1
            self.metrics.hc_h2d_bytes += self.bytes_per_expert
            key = (layer_idx, ei)
            self.usage_hits[key] = self.usage_hits.get(key, 0) + 1
        return tmp_w13, tmp_w2, mapping

    def spill_hosts(self, cold) -> int:
        """Dump warm expert hosts to ``cold`` and free RAM. Returns bytes freed."""
        freed = 0
        for layer_idx, host in self.layers.items():
            if not host.is_warm:
                continue
            assert host.w13_host is not None and host.w2_host is not None
            cold.dump_layer(layer_idx, host.w13_host, host.w2_host)
            freed += int(host.w13_host.nbytes + host.w2_host.nbytes)
            host.w13_host = None
            host.w2_host = None
        self.cold = cold
        self.cold_spill_bytes = freed
        return freed

    def note_speculative(self, n_issued: int, nbytes: int) -> None:
        self.metrics.hc_spec_issued += n_issued
        self.metrics.hc_spec_bytes += nbytes

    def prefetch_speculative(self, layer_idx: int, experts: Sequence[int]) -> None:
        """H2D next-layer experts. Not counted in demand hit rate."""
        issued = 0
        for e in experts:
            key = (layer_idx, int(e))
            with self._lock:
                slot_idx = self._key_to_slot.get(key)
                if (
                    slot_idx is not None
                    and self.slots[slot_idx].state == SlotState.READY
                ):
                    continue
            self.ensure_resident(layer_idx, int(e), demand=False)
            issued += 1
            if issued >= self.io_depth:
                break
        if issued:
            self.note_speculative(issued, issued * self.bytes_per_expert)

    def warm_from_usage(self, records: Sequence[tuple[int, int, int]]) -> int:
        """Load hottest (layer, expert, hits) until S is full. Returns loaded."""
        ranked = sorted(records, key=lambda r: -r[2])
        loaded = 0
        for layer_idx, expert_id, hits in ranked:
            if loaded >= self.S:
                break
            if not (0 <= expert_id < self.E):
                continue
            if layer_idx not in self.layers and self.cold is None:
                continue
            self.usage_hits[(layer_idx, expert_id)] = hits
            self.ensure_resident(layer_idx, expert_id, demand=False)
            loaded += 1
        return loaded

    def usage_records(self, model_id: str = "") -> list[dict[str, int | str | float]]:
        tick = time.time()
        out: list[dict[str, int | str | float]] = []
        for (layer_idx, expert_id), hits in self.usage_hits.items():
            out.append(
                {
                    "model_id": model_id,
                    "layer": layer_idx,
                    "expert": expert_id,
                    "hits": hits,
                    "last_seen": tick,
                }
            )
        return out

    def _remap(self, topk_ids: torch.Tensor, mapping: dict[int, int]) -> torch.Tensor:
        # Unmapped experts stay 0; callers must zero their topk_weights (waves).
        table = torch.zeros(self.E, dtype=topk_ids.dtype, device=topk_ids.device)
        for e, s in mapping.items():
            table[e] = int(s)
        return remap_topk_ids(topk_ids, table)

    def _hold_slots(self, slots: Sequence[int]) -> None:
        with self._lock:
            self._held = set(slots)
            for s in self._held:
                self.slots[s].held = True

    def _ensure_group(self, layer_idx: int, experts: Sequence[int]) -> dict[int, int]:
        mapping: dict[int, int] = {}
        for e in experts:
            mapping[int(e)] = self.ensure_resident(layer_idx, int(e))
        return mapping

    def ensure_resident(
        self, layer_idx: int, expert_id: int, *, demand: bool = True
    ) -> int:
        key = (layer_idx, expert_id)
        with self._lock:
            slot_idx = self._key_to_slot.get(key)
            if slot_idx is not None:
                slot = self.slots[slot_idx]
                if slot.state == SlotState.READY:
                    slot.hits += 1
                    self._policy.touch(key)
                    if demand:
                        self.metrics.hc_expert_hits += 1
                        self.usage_hits[key] = self.usage_hits.get(key, 0) + 1
                    return slot_idx
            slot_idx = self._claim_slot(key)
            self.slots[slot_idx].state = SlotState.INFLIGHT
            if demand:
                self.metrics.hc_expert_misses += 1
                self.usage_hits[key] = self.usage_hits.get(key, 0) + 1
        t0 = time.perf_counter()
        self._copy_expert(layer_idx, expert_id, slot_idx)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            slot = self.slots[slot_idx]
            slot.state = SlotState.READY
            slot.fresh = True
            self._policy.touch(key)
            self.metrics.hc_h2d_expert_ms += elapsed_ms
            self.metrics.hc_h2d_bytes += self.bytes_per_expert
        return slot_idx

    def _claim_slot(self, key: tuple[int, int]) -> int:
        for s, slot in enumerate(self.slots):
            if slot.state == SlotState.EMPTY:
                self._install_key(s, key)
                return s
        occupied = [
            (self.slots[s].layer_idx, self.slots[s].expert_id)
            for s in range(self.S)
            if self.slots[s].state != SlotState.EMPTY
        ]
        protected: set[tuple[int, int]] = set()
        for s, slot in enumerate(self.slots):
            if slot.held or slot.state == SlotState.INFLIGHT:
                protected.add((slot.layer_idx, slot.expert_id))
        victim_key = self._policy.choose_victim(occupied, protected)
        if victim_key is None:
            raise RuntimeError("expert cache: no victim (all slots held/inflight)")
        slot_idx = self._key_to_slot[victim_key]
        old = self.slots[slot_idx]
        self._key_to_slot.pop((old.layer_idx, old.expert_id), None)
        self._install_key(slot_idx, key)
        return slot_idx

    def _install_key(self, slot_idx: int, key: tuple[int, int]) -> None:
        layer_idx, expert_id = key
        slot = self.slots[slot_idx]
        slot.layer_idx = layer_idx
        slot.expert_id = expert_id
        slot.hits = 0
        slot.held = False
        self._key_to_slot[key] = slot_idx

    def _fetch_expert(
        self, layer_idx: int, expert_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return CPU tensors for one expert from warm host or cold spill."""
        host = self.layers.get(layer_idx)
        if host is not None and host.is_warm:
            assert host.w13_host is not None and host.w2_host is not None
            return host.w13_host[expert_id], host.w2_host[expert_id]
        if self.cold is not None:
            src_w13, src_w2 = self.cold.load_expert(layer_idx, expert_id)
            self.metrics.hc_hits_cold_pagecache += 1
            return src_w13, src_w2
        raise KeyError(f"no host/cold experts for layer {layer_idx} expert {expert_id}")

    def _copy_expert(self, layer_idx: int, expert_id: int, slot_idx: int) -> None:
        dst_w13 = self.w13_hot[slot_idx]
        dst_w2 = self.w2_hot[slot_idx]
        src_w13, src_w2 = self._fetch_expert(layer_idx, expert_id)
        extras = self._fetch_extras(layer_idx, expert_id)
        stream = self.copy_stream

        def _copy(nb: bool) -> None:
            dst_w13.copy_(src_w13, non_blocking=nb)
            dst_w2.copy_(src_w2, non_blocking=nb)
            for name, src in extras.items():
                self.extra_hot[name][slot_idx].copy_(src, non_blocking=nb)

        if stream is not None and dst_w13.is_cuda:
            fork = torch.cuda.Event()
            torch.cuda.current_stream().record_event(fork)
            stream.wait_event(fork)
            with torch.cuda.stream(stream):
                _copy(True)
            torch.cuda.current_stream().wait_stream(stream)
        else:
            _copy(False)

    def _fetch_extras(
        self, layer_idx: int, expert_id: int
    ) -> dict[str, torch.Tensor]:
        if not self.extra_hot:
            return {}
        host = self.layers.get(layer_idx)
        out: dict[str, torch.Tensor] = {}
        for name in self.extra_hot:
            bank = host.extra_hosts.get(name) if host is not None else None
            if bank is None:
                raise KeyError(
                    f"no extra host {name} for layer {layer_idx} expert {expert_id}"
                )
            out[name] = bank[expert_id]
        return out


def bytes_per_expert(w13: torch.Tensor, w2: torch.Tensor) -> int:
    return int(w13[0].nbytes + w2[0].nbytes)


def primary_moe_param_names(param_names: Sequence[str]) -> tuple[str, str] | None:
    """Return (w13, w2) names: unquant ``*weight`` or AWQ/GPTQ ``*qweight``."""
    w13 = next((n for n in param_names if n.endswith("w13_weight")), None)
    w2 = next((n for n in param_names if n.endswith("w2_weight")), None)
    if w13 and w2:
        return w13, w2
    w13 = next((n for n in param_names if n.endswith("w13_qweight")), None)
    w2 = next((n for n in param_names if n.endswith("w2_qweight")), None)
    if w13 and w2:
        return w13, w2
    return None


def can_compact_moe(param_names: Sequence[str]) -> bool:
    """AWQ/Marlin compact is not bit-identical; keep the full bank for quant."""
    return is_unquant_expert_params(param_names)


def is_unquant_expert_params(param_names: Sequence[str]) -> bool:
    has_w13 = any(n.endswith("w13_weight") for n in param_names)
    has_w2 = any(n.endswith("w2_weight") for n in param_names)
    has_scale = any("scale" in n or n.endswith("_zp") for n in param_names)
    return has_w13 and has_w2 and not has_scale


def stream_cold_moe_supported(param_names: Sequence[str]) -> bool:
    """Return True if ColdStore can dump every expert tensor.

    Stream-cold only writes ``w13`` / ``w2`` from ``*w13_weight`` /
    ``*w2_weight``. Packed AWQ/GPTQ names (``*qweight``, scales, ``g_idx``)
    would be skipped and must stay on the warm bank.
    """
    if not param_names:
        return False
    for name in param_names:
        if not (name.endswith("w13_weight") or name.endswith("w2_weight")):
            return False
    return is_unquant_expert_params(param_names)
