# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HotCacheOffloader: budgeted window + pinned warm store + LFRU metrics."""

from collections.abc import Generator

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
    """Single-model layerwise hot cache. Address-stable after post_init."""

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
        if cfg.pin_memory is None:
            self._pin = should_pin_memory()
        else:
            self._pin = cfg.pin_memory
        self._initialized = False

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
