# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HotCacheOffloader: budgeted window + pinned warm store + LFRU metrics."""

import hashlib
import time
from collections.abc import Generator
from contextlib import nullcontext
from dataclasses import replace

import torch
import torch.nn as nn

from vllm.config.offload import HotCacheConfig
from vllm.logger import init_logger
from vllm.model_executor.hot_cache.budget import (
    DEFAULT_HOT_BUDGET_GB,
    PCIE_H2D_BPS,
    GiB,
    host_total_bytes,
    plan_memory,
)
from vllm.model_executor.hot_cache.hooks import install_layer_hooks
from vllm.model_executor.hot_cache.metrics import HotCacheMetrics
from vllm.model_executor.hot_cache.policies.factory import create_policy
from vllm.model_executor.hot_cache.pool import HotCachePool
from vllm.model_executor.hot_cache.prefetch import PrefetchEngine
from vllm.model_executor.hot_cache.registry import (
    ModelRegistry,
    ModelResident,
    architecture_key_from_hf_config,
    architecture_key_from_module,
)
from vllm.model_executor.hot_cache.store import WarmStore
from vllm.model_executor.hot_cache.units import (
    CacheUnit,
    CacheUnitId,
    UnitKind,
    classify_module,
    get_param,
    param_nbytes,
)
from vllm.model_executor.offloader.base import BaseOffloader, should_pin_memory

logger = init_logger(__name__)


class HotCacheOffloader(BaseOffloader):
    """Layerwise hot cache with optional same-arch multi-model residency."""

    def __init__(self, cfg: HotCacheConfig):
        self.cfg = cfg
        self.units: list[CacheUnit] = []
        self.trunk_units: list[CacheUnit] = []
        self.layer_modules: list[nn.Module] = []
        self.store: WarmStore | None = None
        self.pool: HotCachePool | None = None
        self.engine: PrefetchEngine | None = None
        self.policy = create_policy(cfg.policy)
        self.metrics = HotCacheMetrics()
        self.last_filled: dict[int, CacheUnitId] = {}
        self.window_slots = 0
        self.stream_slots = 0
        self._stream_index: dict[int, int] = {}
        self._wait_groups: dict[int, list[int]] = {}
        self.registry = ModelRegistry(max_models=max(cfg.max_models, 1))
        if cfg.pin_memory is None:
            self._pin = should_pin_memory()
        else:
            self._pin = cfg.pin_memory
        self._initialized = False

    @property
    def default_model_id(self) -> str:
        return self.cfg.default_model_id or ""

    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
    ) -> list[nn.Module]:
        modules: list[nn.Module] = []
        for module in modules_generator:
            modules.append(module)
            layer_idx = len(self.layer_modules)
            classified = classify_module(
                module,
                layer_idx,
                granularity=self.cfg.granularity,
                pin_trunk=self.cfg.pin_trunk,
                offload_params=self.cfg.offload_params,
            )
            cacheable_indices: list[int] = []
            for unit in classified:
                if self.cfg.default_model_id:
                    unit.id = replace(unit.id, model_id=self.cfg.default_model_id)
                if unit.id.kind == UnitKind.TRUNK:
                    self.trunk_units.append(unit)
                else:
                    self._park_unit_on_cpu(unit)
                    cacheable_indices.append(len(self.units))
                    self.units.append(unit)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            self.layer_modules.append(module)
            if cacheable_indices:
                wait_idx = cacheable_indices[0]
                last_idx = cacheable_indices[-1]
                self._wait_groups[wait_idx] = cacheable_indices

                def _next(last: int = last_idx) -> int:
                    return self._next_prefetch_idx(last)

                install_layer_hooks(module, wait_idx, _next)
        return modules

    def post_init(self) -> None:
        if self._initialized:
            return
        if not self.units:
            logger.info("[HotCache] hot cache enabled but empty")
            self._initialized = True
            return

        self._check_unsupported()
        self._prune_deleted_params()
        if not self.units:
            logger.info("[HotCache] hot cache enabled but empty")
            self._initialized = True
            return

        gpu_total = 0
        if torch.cuda.is_available():
            _free, gpu_total = torch.cuda.mem_get_info()
        if not self.cfg.hot_budget_gb:
            logger.info(
                "[HotCache] hot_budget_gb=0 (auto); using Phase 0 default %.1f GiB",
                DEFAULT_HOT_BUDGET_GB,
            )

        plan = plan_memory(
            self.cfg,
            self.units,
            self.trunk_units,
            gpu_total,
            host_total_bytes(),
        )
        self.window_slots = plan.window_slots
        self.stream_slots = plan.stream_slots
        self._apply_retention(plan.dedicated_unit_ids, plan.stream_unit_ids)
        self.store = WarmStore(plan.warm_budget_bytes, self._pin)
        for unit in self.units:
            self.store.put(unit)
            for name in unit.param_names:
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                param.data = unit.cpu_storage[name]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        device = self._infer_device()
        self.pool = HotCachePool(device)
        for idx in plan.dedicated_unit_ids:
            self.pool.allocate_dedicated(self.units[idx])
        stream_units = [self.units[i] for i in plan.stream_unit_ids]
        self.pool.allocate_stream(stream_units, self.stream_slots)
        for j, idx in enumerate(plan.stream_unit_ids):
            slot = j % self.stream_slots if self.stream_slots else 0
            self.pool.assign_stream(self.units[idx], slot)
        for unit in self.units:
            for name, buf in unit.gpu_buffers.items():
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                param.data = buf

        self.engine = PrefetchEngine()
        self.metrics.hc_dedicated = len(plan.dedicated_unit_ids)
        for idx in plan.dedicated_unit_ids:
            unit = self.units[idx]
            self.engine.start_h2d(unit, pin_memory=self._pin)
            self.metrics.hc_h2d_bytes += unit.nbytes
        if plan.dedicated_unit_ids:
            self.engine.sync_prev_onload()
            for idx in plan.dedicated_unit_ids:
                self.units[idx].resident = True
                self.units[idx].inflight = False
        initial = min(self.stream_slots, len(plan.stream_unit_ids))
        for j in range(initial):
            idx = plan.stream_unit_ids[j]
            unit = self.units[idx]
            slot = j % self.stream_slots
            self.engine.start_h2d(unit, pin_memory=self._pin)
            self.last_filled[slot] = unit.id
            self.metrics.hc_misses += 1
            self.metrics.hc_h2d_bytes += unit.nbytes
            self.metrics.hc_stream_h2d_bytes += unit.nbytes

        saved = sum(u.nbytes for u in self.units) - self.pool.total_bytes
        h2d = plan.h2d_bytes_per_token
        ceil = PCIE_H2D_BPS / h2d if h2d else float("inf")
        logger.info(
            "[HotCache] plan floor=%.3fGiB hot=%.3fGiB warm=%.3fGiB "
            "dedicated=%d/%d stream=%d S=%d pool=%.3fGiB "
            "h2d_per_tok=%.3fGiB ceil_tok_s=%.2f saved=%.3fGiB pin=%s",
            plan.floor_bytes / GiB,
            plan.hot_budget_bytes / GiB,
            plan.warm_budget_bytes / GiB,
            len(plan.dedicated_unit_ids),
            plan.num_units,
            len(plan.stream_unit_ids),
            plan.stream_slots,
            self.pool.total_bytes / GiB,
            h2d / GiB,
            ceil,
            saved / GiB,
            self._pin,
        )
        self.registry.warm_budget_bytes = plan.warm_budget_bytes
        self.registry.max_models = max(self.cfg.max_models, 1)
        if self.cfg.multi_model:
            self._register_default_model()
        self._initialized = True

    def sync_prev_onload(self) -> None:
        if self.engine is not None:
            self.engine.sync_prev_onload()

    def join_after_forward(self) -> None:
        if self.engine is not None:
            self.engine.join_after_forward(self.units)

    def prepare_for_reload(self) -> None:
        if not self._initialized or not self.units:
            return
        for unit in self.units:
            for name, host in unit.cpu_storage.items():
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                param.data = host

    def sync_after_reload(self) -> None:
        if not self._initialized or self.store is None or self.engine is None:
            return
        for unit in self.units:
            self.store.sync_from_param(unit)
        for unit in self.units:
            for name, buf in unit.gpu_buffers.items():
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                param.data = buf
        self.last_filled.clear()
        for unit in self.units:
            if unit.dedicated:
                self.engine.start_h2d(unit, pin_memory=self._pin)
        dedicated = [u for u in self.units if u.dedicated]
        if dedicated:
            self.engine.sync_prev_onload()
            for unit in dedicated:
                unit.resident = True
                unit.inflight = False
        stream_ids = [i for i, u in enumerate(self.units) if not u.dedicated]
        initial = min(self.stream_slots, len(stream_ids))
        for j in range(initial):
            idx = stream_ids[j]
            unit = self.units[idx]
            slot = j % self.stream_slots
            self.engine.start_h2d(unit, pin_memory=self._pin)
            self.last_filled[slot] = unit.id

    def _apply_retention(self, dedicated_ids: list[int], stream_ids: list[int]) -> None:
        dedicated_set = set(dedicated_ids)
        for i, unit in enumerate(self.units):
            unit.dedicated = i in dedicated_set
        self._stream_index = {idx: j for j, idx in enumerate(stream_ids)}

    def _next_prefetch_idx(self, last_idx: int) -> int:
        n = len(self.units)
        if n == 0:
            return last_idx
        start = (last_idx + self.cfg.prefetch_step) % n
        if not self._initialized:
            return start
        for k in range(n):
            idx = (start + k) % n
            if not self.units[idx].dedicated:
                return idx
        return start

    def _wait_for_layer(self, layer_idx: int) -> None:
        if not self._initialized or self.engine is None:
            return
        for idx in self._wait_groups.get(layer_idx, [layer_idx]):
            if idx >= len(self.units):
                continue
            unit = self.units[idx]
            if not unit.dedicated:
                self.engine.wait(unit)
            self.policy.touch(unit.id.key)

    def _start_prefetch(self, layer_idx: int) -> None:
        if not self._initialized or self.engine is None or not self.units:
            return
        unit = self.units[layer_idx % len(self.units)]
        if unit.dedicated:
            self.metrics.hc_hits += 1
            return
        if self.stream_slots <= 0:
            return
        unit_idx = layer_idx % len(self.units)
        slot = self._stream_index.get(unit_idx, unit_idx) % self.stream_slots
        if self.last_filled.get(slot) == unit.id:
            self.metrics.hc_hits += 1
            return
        if slot in self.last_filled:
            self.metrics.hc_evictions += 1
        self.engine.start_h2d(unit, pin_memory=self._pin)
        self.last_filled[slot] = unit.id
        self.metrics.hc_misses += 1
        self.metrics.hc_h2d_bytes += unit.nbytes
        self.metrics.hc_stream_h2d_bytes += unit.nbytes

    def _park_unit_on_cpu(self, unit: CacheUnit) -> None:
        for name in unit.param_names:
            try:
                param = get_param(unit.module, name)
            except AttributeError:
                continue
            src = param.data
            if src.device.type == "cpu" and (not self._pin or src.is_pinned()):
                continue
            host = torch.empty_strided(
                size=src.size(),
                stride=src.stride(),
                dtype=src.dtype,
                layout=src.layout,
                device="cpu",
                pin_memory=self._pin,
            )
            host.copy_(src)
            param.data = host

    def _prune_deleted_params(self) -> None:
        kept: list[CacheUnit] = []
        for unit in self.units:
            alive: list[str] = []
            for name in unit.param_names:
                try:
                    get_param(unit.module, name)
                except AttributeError:
                    continue
                alive.append(name)
            unit.param_names = alive
            unit.nbytes = 0
            for name in alive:
                unit.nbytes += param_nbytes(get_param(unit.module, name).data)
            if unit.param_names:
                kept.append(unit)
        self.units = kept

    def _infer_device(self) -> torch.device:
        for unit in self.units:
            for name in unit.param_names:
                try:
                    p = get_param(unit.module, name)
                except AttributeError:
                    continue
                if p.device.type == "cuda":
                    return p.device
        for unit in self.trunk_units:
            for name in unit.param_names:
                try:
                    p = get_param(unit.module, name)
                except AttributeError:
                    continue
                if p.device.type == "cuda":
                    return p.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def _check_unsupported(self) -> None:
        try:
            from vllm.config import get_current_vllm_config_or_none
        except ImportError:
            return
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None:
            return
        if getattr(vllm_config.parallel_config, "enable_eplb", False):
            raise ValueError("Hot-cache is incompatible with --enable-eplb (Phase 1).")
        if self.cfg.enforce_sleep_incompatible and getattr(
            vllm_config.model_config, "enable_sleep_mode", False
        ):
            raise ValueError(
                "Hot-cache is incompatible with --enable-sleep-mode (Phase 4)."
            )

    def promote(self, model_id: str) -> None:
        """Make model_id the GPU owner. Idempotent if already active."""
        if not self._initialized or not self.cfg.multi_model:
            return
        if not model_id:
            model_id = self.default_model_id
        if self.registry.active_id() == model_id:
            return
        resident = self.registry.get(model_id)
        t0 = time.perf_counter()
        self.sync_prev_onload()
        nbytes = self._h2d_resident(resident)
        if self.engine is not None:
            torch.cuda.current_stream().wait_stream(self.engine.copy_stream)
        self.registry.set_active(model_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.hc_promotes += 1
        self.metrics.hc_promote_ms = elapsed_ms
        self.metrics.hc_promote_bytes = nbytes
        self.metrics.hc_active_model = model_id
        self.metrics.hc_h2d_bytes += nbytes
        self.metrics.hc_warm_models = len(self.registry.ids())
        self.metrics.hc_warm_bytes = self.registry.warm_bytes()
        if elapsed_ms > self.cfg.promote_timeout_s * 1000.0:
            logger.warning(
                "[HotCache] promote %s took %.1f ms (timeout %.1f s)",
                model_id,
                elapsed_ms,
                self.cfg.promote_timeout_s,
            )

    def demote(self, model_id: str) -> None:
        """Mark inactive. No D2H; inference weights are read-only."""
        if not self.cfg.multi_model:
            return
        self.registry.demote(model_id)
        if self.registry.active_id() is None:
            self.metrics.hc_active_model = ""

    def register_host_copies(
        self,
        model_id: str,
        unit_host: list[dict[str, torch.Tensor]],
        trunk_host: list[dict[str, torch.Tensor]],
        architecture_key: str | None = None,
    ) -> None:
        warm = _host_nbytes(unit_host) + _host_nbytes(trunk_host)
        if self.store is not None:
            self.store.add_bytes(warm)
        key = architecture_key or self._units_arch_key()
        resident = ModelResident(
            model_id=model_id,
            architecture_key=key,
            last_request_ts=time.time(),
            warm_bytes=warm,
            unit_host=unit_host,
            trunk_host=trunk_host,
        )
        try:
            evicted = self.registry.register(resident)
        except Exception:
            if self.store is not None:
                self.store.release_bytes(warm)
            raise
        for old in evicted:
            self._free_resident(old)
        self.metrics.hc_warm_models = len(self.registry.ids())
        self.metrics.hc_warm_bytes = self.registry.warm_bytes()
        if self.metrics.hc_active_model == "" and self.registry.active_id():
            self.metrics.hc_active_model = self.registry.active_id() or ""

    def init_extra_models(
        self,
        model: nn.Module,
        model_config: object,
        load_config: object,
    ) -> None:
        if not self.cfg.multi_model or not self._initialized:
            return
        hf_cfg = getattr(model_config, "hf_config", None)
        hf_key = (
            architecture_key_from_hf_config(hf_cfg) if hf_cfg is not None else None
        )
        if hf_key is not None:
            self.registry.check_hf_key(hf_key)
        if self.registry.architecture_key is None:
            self.registry.architecture_key = architecture_key_from_module(model)
        for model_id, path in self.cfg.extra_models.items():
            self.load_additional_weights(
                model_id, path, model, model_config, load_config
            )

    def load_additional_weights(
        self,
        model_id: str,
        model_path: str,
        model: nn.Module,
        model_config: object,
        load_config: object,
    ) -> None:
        """Load a same-arch checkpoint onto host copies. Does not replace GPU."""
        hf_key = _hf_fingerprint(model_path, model_config)
        if hf_key is not None:
            self.registry.check_hf_key(hf_key)
        unit_host = []
        for unit in self.units:
            unit_host.append(
                {
                    name: WarmStore.clone_host(src, self._pin)
                    for name, src in unit.cpu_storage.items()
                }
            )
        trunk_host: list[dict[str, torch.Tensor]] = []
        trunk_gpu: list[dict[str, torch.Tensor]] = []
        for unit in self.trunk_units:
            host_map: dict[str, torch.Tensor] = {}
            gpu_map: dict[str, torch.Tensor] = {}
            for name in unit.param_names:
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                gpu_map[name] = param.data
                host_map[name] = WarmStore.clone_host(param.data, self._pin)
            trunk_host.append(host_map)
            trunk_gpu.append(gpu_map)
        for unit, host_map in zip(self.units, unit_host):
            for name, host in host_map.items():
                get_param(unit.module, name).data = host
        for unit, host_map in zip(self.trunk_units, trunk_host):
            for name, host in host_map.items():
                get_param(unit.module, name).data = host
        orig_model = getattr(model_config, "model", None)
        orig_rev = getattr(model_config, "revision", None)
        try:
            if hasattr(model_config, "model"):
                model_config.model = model_path  # type: ignore[attr-defined]
            if hasattr(model_config, "revision"):
                model_config.revision = None  # type: ignore[attr-defined]
            from vllm.model_executor.model_loader import get_model_loader

            loader = get_model_loader(load_config)  # type: ignore[arg-type]
            if not hasattr(loader, "get_all_weights"):
                raise NotImplementedError(
                    "hot-cache extra models need a loader with get_all_weights"
                )
            weights_iterator = loader.get_all_weights(model_config, model)
            model.load_weights(weights_iterator)
        except Exception as exc:
            raise ValueError(
                f"Failed to load extra hot-cache model {model_id!r} "
                f"from {model_path!r}. {exc}"
            ) from exc
        finally:
            if orig_model is not None and hasattr(model_config, "model"):
                model_config.model = orig_model  # type: ignore[attr-defined]
            if hasattr(model_config, "revision"):
                model_config.revision = orig_rev  # type: ignore[attr-defined]
            for unit in self.units:
                for name, buf in unit.gpu_buffers.items():
                    get_param(unit.module, name).data = buf
            for unit, gpu_map in zip(self.trunk_units, trunk_gpu):
                for name, buf in gpu_map.items():
                    get_param(unit.module, name).data = buf
        self.register_host_copies(
            model_id,
            unit_host,
            trunk_host,
            architecture_key=self.registry.architecture_key,
        )

    def _register_default_model(self) -> None:
        mid = self.default_model_id
        unit_host = [dict(unit.cpu_storage) for unit in self.units]
        trunk_host: list[dict[str, torch.Tensor]] = []
        extra_trunk = 0
        for unit in self.trunk_units:
            host_map: dict[str, torch.Tensor] = {}
            for name in unit.param_names:
                try:
                    src = get_param(unit.module, name).data
                except AttributeError:
                    continue
                if src.device.type == "cpu" and (not self._pin or src.is_pinned()):
                    host_map[name] = src
                else:
                    host_map[name] = WarmStore.clone_host(src, self._pin)
                    extra_trunk += param_nbytes(host_map[name])
            trunk_host.append(host_map)
        if self.store is not None and extra_trunk:
            self.store.add_bytes(extra_trunk)
        warm = sum(u.nbytes for u in self.units) + extra_trunk
        resident = ModelResident(
            model_id=mid,
            architecture_key=self._units_arch_key(),
            last_request_ts=time.time(),
            warm_bytes=warm,
            hot=True,
            unit_host=unit_host,
            trunk_host=trunk_host,
        )
        self.registry.register(resident)
        self.metrics.hc_active_model = mid
        self.metrics.hc_warm_models = 1
        self.metrics.hc_warm_bytes = warm

    def _h2d_resident(self, resident: ModelResident) -> int:
        nbytes = 0
        stream_ctx = (
            torch.cuda.stream(self.engine.copy_stream)
            if self.engine is not None
            else nullcontext()
        )
        with stream_ctx:
            for unit, host_map in zip(self.units, resident.unit_host):
                for name, gpu in unit.gpu_buffers.items():
                    host = host_map[name]
                    unit.cpu_storage[name] = host
                    gpu.copy_(host, non_blocking=True)
                    nbytes += param_nbytes(host)
            for unit, host_map in zip(self.trunk_units, resident.trunk_host):
                for name, host in host_map.items():
                    param = get_param(unit.module, name)
                    param.data.copy_(host, non_blocking=True)
                    nbytes += param_nbytes(host)
        return nbytes

    def _units_arch_key(self) -> str:
        h = hashlib.sha256()
        for unit in (*self.units, *self.trunk_units):
            for name in unit.param_names:
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                h.update(
                    f"{unit.id.name}.{name}|{tuple(param.shape)}|{param.dtype}".encode()
                )
        return h.hexdigest()

    def _free_resident(self, resident: ModelResident) -> None:
        nbytes = resident.warm_bytes
        resident.unit_host.clear()
        resident.trunk_host.clear()
        if self.store is not None:
            self.store.release_bytes(nbytes)


def get_hot_cache() -> HotCacheOffloader | None:
    from vllm.model_executor.offloader.base import get_offloader

    off = get_offloader()
    return off if isinstance(off, HotCacheOffloader) else None


def _host_nbytes(maps: list[dict[str, torch.Tensor]]) -> int:
    return sum(t.numel() * t.element_size() for d in maps for t in d.values())


def _hf_fingerprint(model_path: str, model_config: object) -> str | None:
    try:
        from transformers import AutoConfig

        trust = bool(getattr(model_config, "trust_remote_code", False))
        hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=trust)
    except Exception:
        return None
    return architecture_key_from_hf_config(hf_cfg)
