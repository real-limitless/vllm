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
                    n = len(self.units)
                    if n == 0:
                        return last
                    return (last + self.cfg.prefetch_step) % n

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
        self.pool = HotCachePool(self.units, self.window_slots, device)
        for idx, unit in enumerate(self.units):
            slot = idx % self.window_slots
            self.pool.assign(unit, slot)
            for name, buf in unit.gpu_buffers.items():
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                param.data = buf

        self.engine = PrefetchEngine()
        initial = min(self.window_slots, len(self.units))
        for i in range(initial):
            self.engine.start_h2d(self.units[i], pin_memory=self._pin)
            self.last_filled[i % self.window_slots] = self.units[i].id
            self.metrics.hc_misses += 1
            self.metrics.hc_h2d_bytes += self.units[i].nbytes

        saved = sum(u.nbytes for u in self.units) - self.pool.total_bytes
        logger.info(
            "[HotCache] plan floor=%.3fGiB hot=%.3fGiB warm=%.3fGiB W=%d "
            "trunk=%.3fGiB units=%d pool=%.3fGiB saved=%.3fGiB pin=%s",
            plan.floor_bytes / GiB,
            plan.hot_budget_bytes / GiB,
            plan.warm_budget_bytes / GiB,
            plan.window_slots,
            plan.trunk_bytes / GiB,
            plan.num_units,
            self.pool.total_bytes / GiB,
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
        initial = min(self.window_slots, len(self.units))
        for i in range(initial):
            self.engine.start_h2d(self.units[i], pin_memory=self._pin)
            self.last_filled[i % self.window_slots] = self.units[i].id

    def _wait_for_layer(self, layer_idx: int) -> None:
        if not self._initialized or self.engine is None:
            return
        for idx in self._wait_groups.get(layer_idx, [layer_idx]):
            if idx >= len(self.units):
                continue
            unit = self.units[idx]
            self.engine.wait(unit)
            self.policy.touch(unit.id.key)

    def _start_prefetch(self, layer_idx: int) -> None:
        if not self._initialized or self.engine is None or not self.units:
            return
        unit = self.units[layer_idx % len(self.units)]
        slot = (layer_idx % len(self.units)) % self.window_slots
        if self.last_filled.get(slot) == unit.id:
            self.metrics.hc_hits += 1
            return
        if slot in self.last_filled:
            self.metrics.hc_evictions += 1
        self.engine.start_h2d(unit, pin_memory=self._pin)
        self.last_filled[slot] = unit.id
        self.metrics.hc_misses += 1
        self.metrics.hc_h2d_bytes += unit.nbytes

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
