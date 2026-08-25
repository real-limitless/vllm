# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HotCacheOffloader: budgeted window + pinned warm store + LFRU metrics."""

import gc
import hashlib
import math
import time
from collections.abc import Generator
from contextlib import nullcontext, suppress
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
from vllm.model_executor.hot_cache.cold import ColdStore
from vllm.model_executor.hot_cache.expert_cache import (
    ExpertCache,
    LayerExpertHost,
    can_compact_moe,
    compute_expert_slots,
    primary_moe_param_names,
    stream_cold_moe_supported,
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
from vllm.model_executor.hot_cache.usage import load_usage, save_usage
from vllm.model_executor.offloader.base import BaseOffloader, should_pin_memory

logger = init_logger(__name__)


def _e_axis_extra_names(unit: CacheUnit, num_experts: int) -> list[str]:
    """Every expert tensor with dim0==E, including params added after classify.

    process_weights registers Marlin ``g_idx`` / sort indices after wrap, so
    they are missing from ``unit.param_names``. Scales and qzeros must travel
    with qweight or remapped slot ids dequant the wrong expert.
    """
    from vllm.model_executor.hot_cache.units import is_moe_expert_param

    prim = primary_moe_param_names(unit.param_names)
    skip = set(prim) if prim else set()
    out: list[str] = []
    seen: set[str] = set()
    candidates = list(unit.param_names)
    for name, _p in unit.module.named_parameters():
        if name not in seen and is_moe_expert_param(name):
            candidates.append(name)
        seen.add(name)
    for name in candidates:
        if name in skip or name in out:
            continue
        tensor = unit.cpu_storage.get(name)
        if tensor is None:
            try:
                tensor = get_param(unit.module, name).data
            except AttributeError:
                continue
        if tensor.dim() > 0 and int(tensor.shape[0]) == num_experts:
            out.append(name)
            if name not in unit.param_names:
                unit.param_names.append(name)
            if name not in unit.cpu_storage:
                if tensor.device.type == "cpu":
                    unit.cpu_storage[name] = tensor
                else:
                    unit.cpu_storage[name] = tensor.detach().to("cpu")
    return out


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
        self.expert_cache: ExpertCache | None = None
        self._compact_cudagraphs_configured = False
        # expert_slots>0 or auto may enable compact MoE; configure graphs early.
        if cfg.expert_slots > 0 or cfg.auto:
            self._configure_compact_cudagraphs()
        self._moe_gates: dict[int, nn.Module] = {}
        self._overflow_keep: tuple[torch.Tensor, torch.Tensor] | None = None
        # Per-layer static MoE outputs so piecewise CUDA graphs see stable addrs.
        self._moe_out_bufs: dict[int, torch.Tensor] = {}
        self._moe_out_max_tokens = 0
        # Early ColdStore for stream-to-NVMe during weight load (before post_init).
        self._stream_cold: ColdStore | None = None
        self._stream_cold_bytes = 0
        self._logged_skip_stream_cold = False
        self._stream_param_to_unit: dict[int, tuple[CacheUnit, str, str]] = {}
        # Patch process_weights once so stream-cold layers are hydrated 1-at-a-time.
        self._install_process_weights_patch()

    @property
    def default_model_id(self) -> str:
        return self.cfg.default_model_id or ""

    def _should_stream_cold_moe(self, unit: CacheUnit) -> bool:
        if not (
            self.cfg.cold_dir
            and (self.cfg.expert_slots > 0 or self.cfg.auto)
            and unit.id.kind == UnitKind.MOE_EXPERTS
        ):
            return False
        if not stream_cold_moe_supported(unit.param_names):
            if not self._logged_skip_stream_cold:
                logger.info(
                    "[HotCache] skip stream-cold: expert tensors are not "
                    "unquant w13/w2 (quant stays on warm bank)"
                )
                self._logged_skip_stream_cold = True
            return False
        return True

    def _ensure_stream_cold(self) -> ColdStore:
        if self._stream_cold is None:
            if not self.cfg.cold_dir:
                raise RuntimeError("stream cold requires cold_dir")
            self._stream_cold = ColdStore(
                self.cfg.cold_dir,
                self.default_model_id or "default",
                pin=False,
            )
        return self._stream_cold

    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
    ) -> list[nn.Module]:
        # Ensure process_weights patch is live (import order can beat __init__).
        self._install_process_weights_patch()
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
                    if self._should_stream_cold_moe(unit):
                        self._install_stream_cold_loaders(unit)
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
            if self.cfg.auto:
                logger.info(
                    "[HotCache] auto planner on; sizing hot/warm from device "
                    "and host (overrides: budget flags)"
                )
            else:
                logger.info(
                    "[HotCache] hot_budget_gb=0 (no-auto); using Phase 0 "
                    "default %.1f GiB",
                    DEFAULT_HOT_BUDGET_GB,
                )

        moe_units = [u for u in self.units if u.id.kind == UnitKind.MOE_EXPERTS]
        compact_s = self._decide_compact_slots(moe_units)
        if compact_s is not None:
            gpu_units = [u for u in self.units if u.id.kind != UnitKind.MOE_EXPERTS]
            # Stream-cold MoE experts are on NVMe — not counted as warm RAM.
            extra_warm = sum(
                u.nbytes for u in moe_units if not (u.stream_cold or u.cold_spilled)
            )
            reserved = compact_s * _moe_row_nbytes(moe_units[0])
        else:
            gpu_units = self.units
            extra_warm = 0
            reserved = 0

        plan = plan_memory(
            self.cfg,
            gpu_units,
            self.trunk_units,
            gpu_total,
            host_total_bytes(),
            extra_warm_bytes=extra_warm,
            reserved_hot_bytes=reserved,
        )
        self.window_slots = plan.window_slots
        self.stream_slots = plan.stream_slots
        self._apply_retention_for(
            gpu_units, plan.dedicated_unit_ids, plan.stream_unit_ids
        )
        self.store = WarmStore(plan.warm_budget_bytes, self._pin)
        for unit in self.units:
            if unit.stream_cold or unit.cold_spilled:
                # Experts already on NVMe (or will be installed from cold).
                continue
            self.store.put(unit)
            for name in unit.param_names:
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                if name not in unit.cpu_storage:
                    continue
                param.data = unit.cpu_storage[name]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        device = self._infer_device()
        self.pool = HotCachePool(device)
        for idx in plan.dedicated_unit_ids:
            self.pool.allocate_dedicated(gpu_units[idx])
        stream_units = [gpu_units[i] for i in plan.stream_unit_ids]
        self.pool.allocate_stream(stream_units, self.stream_slots)
        for j, idx in enumerate(plan.stream_unit_ids):
            slot = j % self.stream_slots if self.stream_slots else 0
            self.pool.assign_stream(gpu_units[idx], slot)
        for unit in gpu_units:
            for name, buf in unit.gpu_buffers.items():
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                param.data = buf

        self.engine = PrefetchEngine()
        if compact_s is not None:
            self._install_expert_cache(moe_units, compact_s, device)
        self.metrics.hc_dedicated = len(plan.dedicated_unit_ids)
        for idx in plan.dedicated_unit_ids:
            unit = gpu_units[idx]
            self.engine.start_h2d(unit, pin_memory=self._pin)
            self.metrics.hc_h2d_bytes += unit.nbytes
        if plan.dedicated_unit_ids:
            self.engine.sync_prev_onload()
            for idx in plan.dedicated_unit_ids:
                gpu_units[idx].resident = True
                gpu_units[idx].inflight = False
        initial = min(self.stream_slots, len(plan.stream_unit_ids))
        for j in range(initial):
            idx = plan.stream_unit_ids[j]
            unit = gpu_units[idx]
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
            "h2d_per_tok=%.3fGiB ceil_tok_s=%.2f saved=%.3fGiB pin=%s "
            "compact_S=%s",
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
            compact_s if compact_s is not None else "-",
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
        self._flush_usage()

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
        if self.expert_cache is not None:
            self.expert_cache.invalidate()
        for unit in self.units:
            if unit.dedicated and not self._is_compact_moe(unit):
                self.engine.start_h2d(unit, pin_memory=self._pin)
        dedicated = [
            u for u in self.units if u.dedicated and not self._is_compact_moe(u)
        ]
        if dedicated:
            self.engine.sync_prev_onload()
            for unit in dedicated:
                unit.resident = True
                unit.inflight = False
        stream_ids = [
            i
            for i, u in enumerate(self.units)
            if not u.dedicated and not self._is_compact_moe(u)
        ]
        initial = min(self.stream_slots, len(stream_ids))
        for j in range(initial):
            idx = stream_ids[j]
            unit = self.units[idx]
            slot = j % self.stream_slots
            self.engine.start_h2d(unit, pin_memory=self._pin)
            self.last_filled[slot] = unit.id

    def _apply_retention(self, dedicated_ids: list[int], stream_ids: list[int]) -> None:
        self._apply_retention_for(self.units, dedicated_ids, stream_ids)

    def _apply_retention_for(
        self,
        gpu_units: list[CacheUnit],
        dedicated_ids: list[int],
        stream_ids: list[int],
    ) -> None:
        dedicated_set = {id(gpu_units[i]) for i in dedicated_ids}
        for unit in self.units:
            unit.dedicated = id(unit) in dedicated_set
        self_idx = {id(u): i for i, u in enumerate(self.units)}
        self._stream_index = {
            self_idx[id(gpu_units[idx])]: j for j, idx in enumerate(stream_ids)
        }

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
            if self._is_compact_moe(unit):
                continue
            if not unit.dedicated:
                self.engine.wait(unit)
            self.policy.touch(unit.id.key)

    def _start_prefetch(self, layer_idx: int) -> None:
        if not self._initialized or self.engine is None or not self.units:
            return
        unit = self.units[layer_idx % len(self.units)]
        if self._is_compact_moe(unit):
            return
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
        stream_moe = self._should_stream_cold_moe(unit)
        if stream_moe:
            unit.stream_cold = True
        for name in unit.param_names:
            try:
                param = get_param(unit.module, name)
            except AttributeError:
                continue
            src = param.data
            is_expert_w = name.endswith("w13_weight") or name.endswith("w2_weight")
            if stream_moe and is_expert_w:
                # Do not allocate full [E,…] banks in RAM. Keep a 0-size CPU
                # placeholder; stream-cold weight_loader materializes one layer
                # bank, dumps to NVMe, then returns to 0-size.
                unit.cold_shapes[name] = (tuple(src.shape), src.dtype)
                # nn.Parameter rejects device=meta set_data; use empty CPU stub.
                param.data = torch.empty(0, dtype=src.dtype, device="cpu")
                continue
            if src.device.type == "cpu" and (not self._pin or src.is_pinned()):
                continue
            if src.device.type == "meta":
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

    def _install_stream_cold_loaders(self, unit: CacheUnit) -> None:
        """Wrap MoE weight_loaders: dump each expert row to NVMe as it completes."""
        from vllm.model_executor.model_loader.weight_utils import (
            default_weight_loader,
        )

        # tag -> expert_id -> shards seen (w13 needs w1+w3; w2 is one-shot)
        unit._stream_shards = {"w13": {}, "w2": {}}  # type: ignore[attr-defined]
        unit._stream_done = {"w13": set(), "w2": set()}  # type: ignore[attr-defined]
        for name in list(unit.param_names):
            if not (name.endswith("w13_weight") or name.endswith("w2_weight")):
                continue
            try:
                param = get_param(unit.module, name)
            except AttributeError:
                continue
            tag = "w13" if name.endswith("w13_weight") else "w2"
            orig = getattr(param, "weight_loader", None)
            if orig is None:
                orig = default_weight_loader

            def _make_loader(
                u: CacheUnit = unit,
                n: str = name,
                tg: str = tag,
                o=orig,
            ):
                def _loader(*args, **kwargs):
                    # RoutedExperts calls weight_loader(param=..., loaded_weight=...).
                    if args:
                        p = args[0]
                        loaded_weight = args[1]
                        rest_a = args[2:]
                    else:
                        p = kwargs.pop("param")
                        loaded_weight = kwargs.pop("loaded_weight")
                        rest_a = ()
                    return self._stream_cold_moe_load(
                        u, n, tg, p, loaded_weight, o, *rest_a, **kwargs
                    )

                _loader.supports_moe_loading = getattr(  # type: ignore[attr-defined]
                    o, "supports_moe_loading", True
                )
                return _loader

            param.weight_loader = _make_loader()  # type: ignore[method-assign]
            self._stream_param_to_unit[id(param)] = (unit, name, tag)

    def _install_process_weights_patch(self) -> None:
        """Hydrate→process→re-spill one MoE layer at a time (keeps host peak low)."""
        if getattr(HotCacheOffloader, "_pw_patched", False):
            return
        try:
            import vllm.model_executor.model_loader.base_loader as base_loader_mod
            import vllm.model_executor.model_loader.utils as loader_utils
        except ImportError as exc:
            logger.warning("[HotCache] process_weights patch skipped: %s", exc)
            return
        orig = loader_utils.process_weights_after_loading
        # Prefer the function object currently bound in base_loader (the one
        # load_model actually calls after `from utils import ...`).
        orig_bl = getattr(base_loader_mod, "process_weights_after_loading", orig)

        def _wrapped(model, model_config, target_device):
            off = get_hot_cache()
            if off is None or off._stream_cold is None:
                return orig_bl(model, model_config, target_device)
            logger.info(
                "[HotCache] process_weights stream-cold path (%d units)",
                sum(1 for u in off.units if u.stream_cold or u.cold_spilled),
            )
            return off._process_weights_stream_cold(
                model, model_config, target_device, orig_bl
            )

        loader_utils.process_weights_after_loading = _wrapped  # type: ignore[assignment]
        base_loader_mod.process_weights_after_loading = _wrapped  # type: ignore[assignment]
        # Also patch the class method body if load_model closed over a name.
        if hasattr(base_loader_mod, "BaseModelLoader"):
            bl_cls = base_loader_mod.BaseModelLoader
            if hasattr(bl_cls, "load_model"):
                _orig_lm = bl_cls.load_model

                def _lm(self, *args, **kwargs):
                    # Re-assert binding every load (defensive).
                    base_loader_mod.process_weights_after_loading = _wrapped
                    loader_utils.process_weights_after_loading = _wrapped
                    return _orig_lm(self, *args, **kwargs)

                bl_cls.load_model = _lm  # type: ignore[method-assign]
        HotCacheOffloader._pw_patched = True  # type: ignore[attr-defined]
        logger.info("[HotCache] installed process_weights stream-cold patch")

    def _process_weights_stream_cold(self, model, model_config, target_device, orig_fn):
        """Run stock process_weights, hydrating stream-cold MoE one module at a time.

        Walks modules in the same order as stock process_weights and for each
        stream-cold MoE module: hydrate → process that module only → re-spill.
        """
        from vllm.model_executor.layers.quantization.base_config import (
            QuantizeMethodBase,
        )
        from vllm.model_executor.model_loader.utils import device_loading_context

        def _units_for(module: nn.Module) -> list[CacheUnit]:
            """Find stream-cold units by Parameter identity on this module."""
            found: list[CacheUnit] = []
            seen: set[int] = set()
            for _, p in module.named_parameters(recurse=False):
                info = self._stream_param_to_unit.get(id(p))
                if info is None:
                    continue
                unit = info[0]
                if id(unit) not in seen:
                    found.append(unit)
                    seen.add(id(unit))
            return found

        processed_stream: set[int] = set()
        for _, module in model.named_modules():
            quant_method = getattr(module, "quant_method", None)
            if not isinstance(quant_method, QuantizeMethodBase):
                continue
            units = _units_for(module)
            if units:
                processed_stream.add(id(module))
                self._hydrate_stream_cold_units(units)
                try:
                    with device_loading_context(module, target_device):
                        quant_method.process_weights_after_loading(module)
                    if hasattr(module, "update_param_tp_status"):
                        module.update_param_tp_status()
                finally:
                    # Drop kernel that pinned full-E host banks we're about to free.
                    if hasattr(quant_method, "moe_kernel"):
                        quant_method.moe_kernel = None
                    self._respill_stream_cold_units(units)
                continue
            with device_loading_context(module, target_device):
                quant_method.process_weights_after_loading(module)
            if hasattr(module, "update_param_tp_status"):
                module.update_param_tp_status()

        # Residual hooks (attention/HPC/model-level) via orig; no-op quant we did.
        noop_restores: list[tuple[object, object]] = []
        for _, module in model.named_modules():
            qm = getattr(module, "quant_method", None)
            if qm is None or not isinstance(qm, QuantizeMethodBase):
                continue
            if id(module) in processed_stream:
                o = qm.process_weights_after_loading
                qm.process_weights_after_loading = lambda layer: None  # type: ignore[method-assign]
                noop_restores.append((qm, o))
        try:
            return orig_fn(model, model_config, target_device)
        finally:
            for qm, o in noop_restores:
                qm.process_weights_after_loading = o  # type: ignore[method-assign]

    def _hydrate_stream_cold_units(self, units: list[CacheUnit]) -> None:
        cold = self._ensure_stream_cold()
        for unit in units:
            for name in unit.param_names:
                if not (name.endswith("w13_weight") or name.endswith("w2_weight")):
                    continue
                shape_dtype = unit.cold_shapes.get(name)
                if shape_dtype is None:
                    logger.warning(
                        "[HotCache] hydrate skip %s L%s: no cold_shapes",
                        name,
                        unit.id.layer_idx,
                    )
                    continue
                shape, dtype = shape_dtype
                tag = "w13" if name.endswith("w13_weight") else "w2"
                e_count = int(shape[0])
                bank = torch.empty(shape, dtype=dtype, device="cpu")
                n_ok = 0
                for e in range(e_count):
                    path = cold.half_path(unit.id.layer_idx, e, tag)
                    if path.is_file():
                        row = torch.load(path, map_location="cpu", weights_only=True)
                        bank[e].copy_(row)
                        n_ok += 1
                    elif cold.has_expert(unit.id.layer_idx, e):
                        w13, w2 = cold.load_expert(unit.id.layer_idx, e)
                        bank[e].copy_(w13 if tag == "w13" else w2)
                        n_ok += 1
                if n_ok == 0:
                    raise RuntimeError(
                        f"stream-cold hydrate found 0 experts for L{unit.id.layer_idx} {tag} "
                        f"in {cold.root}"
                    )
                param = get_param(unit.module, name)
                param.data = bank
                logger.info(
                    "[HotCache] hydrate L%s %s %s experts=%d/%d",
                    unit.id.layer_idx,
                    tag,
                    tuple(bank.shape),
                    n_ok,
                    e_count,
                )

    def _respill_stream_cold_units(self, units: list[CacheUnit]) -> None:
        cold = self._ensure_stream_cold()
        for unit in units:
            for name in unit.param_names:
                if not (name.endswith("w13_weight") or name.endswith("w2_weight")):
                    continue
                try:
                    param = get_param(unit.module, name)
                except AttributeError:
                    continue
                tag = "w13" if name.endswith("w13_weight") else "w2"
                bank = param.data
                if bank.numel() == 0:
                    continue
                shape_dtype = unit.cold_shapes.get(name)
                expect_dtype = shape_dtype[1] if shape_dtype else bank.dtype
                # Overwrite half files with processed weights.
                nbytes = cold.dump_fused_half(unit.id.layer_idx, tag, bank)
                self._stream_cold_bytes += nbytes
                param.data = torch.empty(0, dtype=expect_dtype, device="cpu")
                del bank
            unit.cold_spilled = True
            unit.stream_cold = True
        gc.collect()

    def _stream_cold_moe_load(
        self,
        unit: CacheUnit,
        name: str,
        tag: str,
        param: torch.Tensor,
        loaded_weight: torch.Tensor,
        orig_loader,
        *args,
        **kwargs,
    ):
        """Expert-wise load into a transient host bank; dump rows to NVMe ASAP."""
        shape_dtype = unit.cold_shapes.get(name)
        if shape_dtype is None:
            shape_dtype = (tuple(param.shape), param.dtype)
            if param.device.type == "meta" and loaded_weight.dim() >= 1:
                # Infer E from loader context later; keep park-time shape.
                pass
            unit.cold_shapes[name] = shape_dtype
        expect_shape, expect_dtype = shape_dtype
        e_count = int(expect_shape[0]) if expect_shape else 0

        lw = loaded_weight.detach()
        # Full-bank in one call (no moe kwargs).
        if (
            not args
            and "expert_id" not in kwargs
            and "shard_id" not in kwargs
            and lw.numel() == int(math.prod(expect_shape))
        ):
            if tuple(lw.shape) != tuple(expect_shape):
                lw = lw.reshape(expect_shape)
            return self._stream_cold_dump_half(unit, name, tag, param, lw)

        # Materialize transient host bank for expert-wise writes (one layer).
        if param.device.type == "meta" or param.numel() == 0:
            param.data = torch.empty(expect_shape, dtype=expect_dtype, device="cpu")

        try:
            result = orig_loader(param, loaded_weight, *args, **kwargs)
        except TypeError:
            result = orig_loader(param=param, loaded_weight=loaded_weight, **kwargs)

        expert_id = kwargs.get("expert_id")
        shard_id = kwargs.get("shard_id")
        if expert_id is None and len(args) >= 3 and isinstance(args[2], int):
            expert_id = args[2]
        if shard_id is None and len(args) >= 2 and isinstance(args[1], str):
            shard_id = args[1]
        if not isinstance(expert_id, int) or expert_id < 0 or e_count <= 0:
            return result

        shards_map: dict = unit._stream_shards[tag]  # type: ignore[attr-defined]
        done: set = unit._stream_done[tag]  # type: ignore[attr-defined]
        sh = shards_map.setdefault(int(expert_id), set())
        if isinstance(shard_id, str):
            sh.add(shard_id)
        else:
            sh.add("_")

        complete = False
        if tag == "w2":
            complete = True
        elif "w1" in sh and "w3" in sh:
            complete = True
        elif sh - {"w1", "w2", "w3"}:
            # Nonstandard shard labels — treat as complete after any write.
            complete = True
        elif len(sh) >= 2:
            complete = True

        if complete and int(expert_id) not in done:
            cold = self._ensure_stream_cold()
            row = param.data[int(expert_id)].detach().contiguous().clone()
            path = cold.half_path(unit.id.layer_idx, int(expert_id), tag)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(row, path)
            self._stream_cold_bytes += int(row.nbytes)
            cold.bytes_dumped += int(row.nbytes)
            done.add(int(expert_id))
            del row

        if e_count > 0 and len(done) >= e_count:
            # Free the whole transient bank for this half.
            param.data = torch.empty(0, dtype=expect_dtype, device="cpu")
            gc.collect()
            cold = self._stream_cold
            if cold is not None and cold.has_expert(unit.id.layer_idx, 0):
                unit.cold_spilled = True
                unit.stream_cold = True
            logger.info(
                "[HotCache] stream-cold layer=%s %s complete E=%d -> NVMe",
                unit.id.layer_idx,
                tag,
                e_count,
            )
        return result

    def _stream_cold_dump_half(
        self,
        unit: CacheUnit,
        name: str,
        tag: str,
        param: torch.Tensor,
        bank: torch.Tensor,
    ) -> None:
        cold = self._ensure_stream_cold()
        shape_dtype = unit.cold_shapes.get(name)
        expect_dtype = shape_dtype[1] if shape_dtype is not None else bank.dtype
        nbytes = cold.dump_fused_half(unit.id.layer_idx, tag, bank)
        self._stream_cold_bytes += nbytes
        param.data = torch.empty(0, dtype=expect_dtype, device="cpu")
        del bank
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if cold.has_expert(unit.id.layer_idx, 0):
            unit.cold_spilled = True
            unit.stream_cold = True
        logger.info(
            "[HotCache] stream-cold layer=%s %s -> NVMe (%.3f GiB)",
            unit.id.layer_idx,
            tag,
            nbytes / GiB,
        )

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
            raise ValueError(
                "Hot-cache is incompatible with --enable-eplb "
                "(EPLB + compact expert cache)."
            )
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
        if self.expert_cache is not None:
            self.expert_cache.invalidate()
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
        hf_key = architecture_key_from_hf_config(hf_cfg) if hf_cfg is not None else None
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
                for name, host in host_map.items():
                    unit.cpu_storage[name] = host
                if self._is_compact_moe(unit):
                    continue
                for name, gpu in unit.gpu_buffers.items():
                    host = host_map[name]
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
                src = unit.cpu_storage.get(name, param)
                h.update(
                    f"{unit.id.name}.{name}|{tuple(src.shape)}|{src.dtype}".encode()
                )
        return h.hexdigest()

    def _free_resident(self, resident: ModelResident) -> None:
        nbytes = resident.warm_bytes
        resident.unit_host.clear()
        resident.trunk_host.clear()
        if self.store is not None:
            self.store.release_bytes(nbytes)

    def prepare_moe_experts(
        self, layer_idx: int, topk_ids: torch.Tensor
    ) -> torch.Tensor | None:
        if self.expert_cache is None:
            return None
        try:
            out = self.expert_cache.prepare_moe_experts(layer_idx, topk_ids)
        except OverflowError:
            return None
        self._sync_expert_metrics()
        return out

    def iter_moe_expert_waves(
        self,
        layer_idx: int,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        if self.expert_cache is None:
            return None
        waves = list(self.expert_cache.iter_waves(layer_idx, topk_ids, topk_weights))
        pending = self.expert_cache._pending_overflow
        if pending is not None:
            tmp_w13, tmp_w2 = pending
            # Keep refs until finish_moe_experts syncs the compute stream.
            self._overflow_keep = pending
            self._bind_moe_expert_weights(tmp_w13, tmp_w2)
            self.expert_cache._pending_overflow = None
        self._sync_expert_metrics()
        return waves

    def _sync_expert_metrics(self) -> None:
        if self.expert_cache is None:
            return
        self.metrics.merge_expert(self.expert_cache.metrics)
        cold = self.expert_cache.cold
        if cold is not None:
            self.metrics.hc_cold_loads = int(cold.loads)
            self.metrics.hc_cold_load_ms = float(cold.load_ms)
            self.metrics.hc_cold_spill_bytes = int(self.expert_cache.cold_spill_bytes)

    def finish_moe_experts(self, layer_idx: int) -> None:
        if self.expert_cache is not None:
            self.expert_cache.release()
            if getattr(self, "_overflow_keep", None) is not None:
                # Kernel may still be reading temp tables; sync before drop.
                if torch.cuda.is_available():
                    torch.cuda.current_stream().synchronize()
                self._overflow_keep = None
            # Restore static compact tables after overflow gather.
            self._bind_moe_expert_weights(
                self.expert_cache.w13_static, self.expert_cache.w2_static
            )
            self._sync_expert_metrics()

    def stabilize_moe_output(
        self, layer_idx: int, fused_out: torch.Tensor
    ) -> torch.Tensor:
        """Copy MoE output into a static buffer (stable data_ptr for cudagraphs).

        Piecewise CUDA graphs that consume MoE output capture the tensor address
        at capture time. Returning a fresh allocation each call leaves those
        graphs reading stale memory on replay.
        """
        if self.expert_cache is None:
            return fused_out
        if fused_out.dim() != 2:
            return fused_out
        n_tok, hidden = int(fused_out.shape[0]), int(fused_out.shape[1])
        max_tok = max(self._moe_out_max_tokens, n_tok)
        buf = self._moe_out_bufs.get(layer_idx)
        if (
            buf is None
            or buf.shape[0] < max_tok
            or buf.shape[1] != hidden
            or buf.dtype != fused_out.dtype
            or buf.device != fused_out.device
        ):
            buf = torch.empty(
                (max_tok, hidden),
                dtype=fused_out.dtype,
                device=fused_out.device,
            )
            self._moe_out_bufs[layer_idx] = buf
            self._moe_out_max_tokens = max_tok
        view = buf[:n_tok]
        view.copy_(fused_out)
        return view

    def _infer_moe_out_max_tokens(self) -> int:
        try:
            from vllm.config import get_current_vllm_config_or_none

            vcfg = get_current_vllm_config_or_none()
            if vcfg is None:
                return 8192
            sched = vcfg.scheduler_config
            n = int(getattr(sched, "max_num_batched_tokens", 0) or 0)
            if n <= 0:
                n = int(getattr(sched, "max_model_len", 0) or 0)
            return max(n, 8192)
        except Exception:
            return 8192

    def _bind_moe_expert_weights(self, w13: torch.Tensor, w2: torch.Tensor) -> None:
        if self.expert_cache is not None:
            self.expert_cache.w13_hot = w13
            self.expert_cache.w2_hot = w2
        for unit in self.units:
            if unit.id.kind != UnitKind.MOE_EXPERTS:
                continue
            for name in unit.param_names:
                if name.endswith("w13_weight"):
                    unit.gpu_buffers[name] = w13
                    with suppress(AttributeError):
                        get_param(unit.module, name).data = w13
                elif name.endswith("w2_weight"):
                    unit.gpu_buffers[name] = w2
                    with suppress(AttributeError):
                        get_param(unit.module, name).data = w2

    def speculate_moe_experts(
        self, layer_idx: int, hidden_states: torch.Tensor
    ) -> None:
        cache = self.expert_cache
        n = self.cfg.lookahead_n
        if cache is None or n <= 0:
            return
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return
        if cache.metrics.hc_unique_experts_prefill > cache.S / 2:
            return
        nxt = layer_idx + 1
        gate = self._moe_gates.get(nxt)
        if gate is None or nxt not in cache.layers:
            return
        hs = hidden_states
        if hs.dim() == 3:
            hs = hs.reshape(-1, hs.shape[-1])
        try:
            with torch.no_grad():
                logits = gate(hs)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                k = min(n, int(logits.shape[-1]))
                _, ids = torch.topk(logits, k, dim=-1)
            cache.prefetch_speculative(nxt, cache.unique_experts(ids))
            self._sync_expert_metrics()
        except Exception:
            return

    def _is_compact_moe(self, unit: CacheUnit) -> bool:
        return self.expert_cache is not None and unit.id.kind == UnitKind.MOE_EXPERTS

    def _moe_bank_meta(
        self, unit: CacheUnit
    ) -> tuple[tuple[int, ...], torch.dtype, tuple[int, ...], torch.dtype]:
        """Return (w13_shape, w13_dtype, w2_shape, w2_dtype) for a MoE unit."""
        names = primary_moe_param_names(unit.param_names)
        if names is None:
            raise StopIteration("no MoE w13/w2 or qweight pair")
        w13_n, w2_n = names
        if w13_n in unit.cold_shapes and w2_n in unit.cold_shapes:
            s13, d13 = unit.cold_shapes[w13_n]
            s2, d2 = unit.cold_shapes[w2_n]
            return s13, d13, s2, d2
        if w13_n in unit.cpu_storage and w2_n in unit.cpu_storage:
            w13 = unit.cpu_storage[w13_n]
            w2 = unit.cpu_storage[w2_n]
            return tuple(w13.shape), w13.dtype, tuple(w2.shape), w2.dtype
        w13 = get_param(unit.module, w13_n).data
        w2 = get_param(unit.module, w2_n).data
        if w13.device.type == "meta" or w2.device.type == "meta":
            raise RuntimeError(
                "MoE expert shapes unknown (meta param without cold_shapes)"
            )
        return tuple(w13.shape), w13.dtype, tuple(w2.shape), w2.dtype

    def _decide_compact_slots(self, moe_units: list[CacheUnit]) -> int | None:
        if not moe_units:
            return None
        first = moe_units[0]
        if not can_compact_moe(first.param_names):
            if self.cfg.expert_slots > 0 and self.cfg.fallback == "error":
                raise ValueError(
                    "compact expert cache needs w13/w2 weight or qweight pair"
                )
            return None
        try:
            s13, d13, s2, d2 = self._moe_bank_meta(first)
        except (StopIteration, AttributeError, RuntimeError):
            return None
        e = int(s13[0])
        # bytes per expert row (exclude dim0)
        bpe = int(math.prod(s13[1:]) * d13.itemsize + math.prod(s2[1:]) * d2.itemsize)
        top_k = _infer_top_k(first.module)
        if self.cfg.hot_budget_gb:
            hot = int(self.cfg.hot_budget_gb * GiB)
        elif self.cfg.auto and torch.cuda.is_available():
            _free, gpu_total = torch.cuda.mem_get_info()
            hot = int(gpu_total * self.cfg.headroom_ratio)
        else:
            hot = int(DEFAULT_HOT_BUDGET_GB * GiB)
        if self.cfg.expert_slots > 0:
            s = compute_expert_slots(
                expert_slots=self.cfg.expert_slots,
                hot_budget_bytes=hot,
                bytes_per_expert=bpe,
                top_k=top_k,
                num_experts=e,
                num_moe_layers=len(moe_units),
            )
        elif self.cfg.auto:
            if getattr(torch.version, "hip", None):
                s = e
                logger.info("[HotCache] auto compact S=E=%d (ROCm)", e)
            else:
                s = compute_expert_slots(
                    expert_slots=0,
                    hot_budget_bytes=hot,
                    bytes_per_expert=bpe,
                    top_k=top_k,
                    num_experts=e,
                    num_moe_layers=len(moe_units),
                )
        else:
            return None
        if s <= 0:
            if self.cfg.fallback == "error":
                raise ValueError("compact expert cache S=0")
            logger.info("[HotCache] compact experts fallback to bank (S=0)")
            return None
        return s

    def _install_expert_cache(
        self, moe_units: list[CacheUnit], slot_count: int, device: torch.device
    ) -> None:
        first = moe_units[0]
        names = primary_moe_param_names(first.param_names)
        if names is None:
            raise RuntimeError("compact install: no w13/w2 pair")
        w13_n, w2_n = names
        s13, d13, s2, d2 = self._moe_bank_meta(first)
        num_experts = int(s13[0])
        w13_hot = torch.empty(
            (slot_count, *s13[1:]),
            dtype=d13,
            device=device,
        )
        w2_hot = torch.empty(
            (slot_count, *s2[1:]),
            dtype=d2,
            device=device,
        )
        extra_names: list[str] = []
        seen_extra: set[str] = set()
        for unit in moe_units:
            for n in _e_axis_extra_names(unit, num_experts):
                if n not in seen_extra:
                    seen_extra.add(n)
                    extra_names.append(n)
        logger.info("[HotCache] compact extra E-axis tensors: %s", extra_names)
        extra_hot: dict[str, torch.Tensor] = {}
        for n in extra_names:
            src = first.cpu_storage.get(n)
            if src is None:
                src = get_param(first.module, n).data
            extra_hot[n] = torch.empty(
                (slot_count, *src.shape[1:]),
                dtype=src.dtype,
                device=device,
            )
        layers: dict[int, LayerExpertHost] = {}
        stream_cold_active = self._stream_cold is not None and any(
            u.cold_spilled or u.stream_cold for u in moe_units
        )
        for unit in moe_units:
            prim = primary_moe_param_names(unit.param_names)
            if prim is None:
                continue
            u_w13, u_w2 = prim
            w13_h = unit.cpu_storage.get(u_w13)
            w2_h = unit.cpu_storage.get(u_w2)
            extras: dict[str, torch.Tensor | None] = {}
            for n in extra_names:
                extras[n] = unit.cpu_storage.get(n)
            # Stream-cold: no host banks — LayerExpertHost stays cold-only.
            if unit.stream_cold or unit.cold_spilled:
                w13_h, w2_h = None, None
                extras = dict.fromkeys(extra_names)
            layers[unit.id.layer_idx] = LayerExpertHost(
                layer_idx=unit.id.layer_idx,
                w13_host=w13_h,
                w2_host=w2_h,
                w13_name=u_w13,
                w2_name=u_w2,
                extra_hosts=extras,
            )
            unit.gpu_buffers[u_w13] = w13_hot
            unit.gpu_buffers[u_w2] = w2_hot
            get_param(unit.module, u_w13).data = w13_hot
            get_param(unit.module, u_w2).data = w2_hot
            for n, table in extra_hot.items():
                unit.gpu_buffers[n] = table
                try:
                    get_param(unit.module, n).data = table
                except AttributeError:
                    continue
        stream = self.engine.copy_stream if self.engine is not None else None
        self.expert_cache = ExpertCache(
            slot_count=slot_count,
            num_experts=num_experts,
            w13_hot=w13_hot,
            w2_hot=w2_hot,
            layers=layers,
            copy_stream=stream,
            wave_on_overflow=self.cfg.wave_on_overflow,
            io_depth=self.cfg.io_depth,
            extra_hot=extra_hot,
        )
        self.metrics.hc_compact_slots = slot_count
        self._moe_out_bufs.clear()
        self._moe_out_max_tokens = self._infer_moe_out_max_tokens()
        if self.pool is not None:
            extra_n = sum(param_nbytes(t) for t in extra_hot.values())
            self.pool.total_bytes += (
                param_nbytes(w13_hot) + param_nbytes(w2_hot) + extra_n
            )
        self._index_moe_gates()
        if self.cfg.cold_dir:
            if stream_cold_active:
                cold = self._stream_cold
                assert cold is not None
                self.expert_cache.cold = cold
                # Spill any residual warm hosts (partial stream / non-expert).
                residual = self.expert_cache.spill_hosts(cold)
                freed = int(self._stream_cold_bytes) + int(residual)
                self.expert_cache.cold_spill_bytes = freed
                self.metrics.hc_cold_spill_bytes = freed
                logger.info(
                    "[HotCache] stream-cold NVMe dir=%s dumped=%.3fGiB "
                    "residual_spill=%.3fGiB (host peak avoided for experts)",
                    self.cfg.cold_dir,
                    self._stream_cold_bytes / GiB,
                    residual / GiB,
                )
            else:
                cold = ColdStore(
                    self.cfg.cold_dir,
                    self.default_model_id or "default",
                    self._pin,
                )
                freed = self.expert_cache.spill_hosts(cold)
                for unit in moe_units:
                    for name in list(unit.param_names):
                        if not (
                            name.endswith("w13_weight") or name.endswith("w2_weight")
                        ):
                            continue
                        host_t = unit.cpu_storage.pop(name, None)
                        if host_t is not None:
                            unit.nbytes = max(0, unit.nbytes - param_nbytes(host_t))
                            del host_t
                if self.store is not None and freed:
                    self.store.release_bytes(freed)
                self.metrics.hc_cold_spill_bytes = freed
                logger.info(
                    "[HotCache] cold spill dir=%s freed_warm=%.3fGiB experts_dumped",
                    self.cfg.cold_dir,
                    freed / GiB,
                )
        if self.cfg.usage_path:
            loaded = self.expert_cache.warm_from_usage(load_usage(self.cfg.usage_path))
            logger.info(
                "[HotCache] usage warm loaded=%d from %s",
                loaded,
                self.cfg.usage_path,
            )
        logger.info(
            "[HotCache] compact experts S=%d E=%d layers=%d table=%.3fGiB",
            slot_count,
            num_experts,
            len(layers),
            (param_nbytes(w13_hot) + param_nbytes(w2_hot)) / GiB,
        )
        # Drop kernels built against freed full-E banks, then build ONE kernel
        # against the shared compact [S] GPU tables and attach it to every leaf.
        self._bind_compact_moe_kernels(moe_units)
        self._configure_compact_cudagraphs()

    def _bind_compact_moe_kernels(self, moe_units: list[CacheUnit]) -> None:
        leaves: list[nn.Module] = []
        seen: set[int] = set()
        for unit in moe_units:
            for name in unit.param_names:
                if not (name.endswith("w13_weight") or name.endswith("w13_qweight")):
                    continue
                try:
                    pref = get_param(unit.module, name)
                except AttributeError:
                    continue
                for mod in unit.module.modules():
                    qm = getattr(mod, "quant_method", None)
                    if qm is None:
                        continue
                    if any(p is pref for _, p in mod.named_parameters(recurse=False)):
                        if id(mod) not in seen:
                            seen.add(id(mod))
                            leaves.append(mod)
                        break
        if not leaves:
            logger.warning("[HotCache] no MoE leaves for compact kernel bind")
            return
        for mod in leaves:
            qm = mod.quant_method
            if hasattr(qm, "moe_kernel"):
                qm.moe_kernel = None
        first = leaves[0]
        qm0 = first.quant_method
        packed = any(n.endswith("qweight") for u in moe_units for n in u.param_names)
        if packed and hasattr(qm0, "_setup_kernel"):
            # Already Marlin-packed. Re-process_weights treats [S] rows as
            # unpacked and breaks w1.size(1)*16 == K.
            qm0._setup_kernel(first)
        else:
            qm0.process_weights_after_loading(first)
        kernel = getattr(qm0, "moe_kernel", None)
        qcfg = getattr(qm0, "moe_quant_config", None)
        if kernel is None:
            logger.warning("[HotCache] compact kernel bind produced no kernel")
            return
        for mod in leaves[1:]:
            qm = mod.quant_method
            qm.moe_kernel = kernel
            if qcfg is not None:
                qm.moe_quant_config = qcfg
        logger.info(
            "[HotCache] bound compact MoE kernel (S-tables) to %d leaves",
            len(leaves),
        )

    def _configure_compact_cudagraphs(self) -> None:
        """Keep compact MoE prepare eager: split on moe_forward, drop FULL CG.

        Expert H2D is router-dependent. FULL cudagraphs capture Python once and
        replay stale weights. Piecewise mode leaves splitting ops outside the
        captured pieces so H2D + remap run every step.

        Call early (offloader create when ``expert_slots>0``) so FULL
        CUDAGraphWrapper is not installed, and again at install if needed.
        """
        try:
            from vllm.config import CUDAGraphMode, get_current_vllm_config_or_none

            vcfg = get_current_vllm_config_or_none()
            if vcfg is None:
                return
            cc = vcfg.compilation_config
            moe_ops = ("vllm::moe_forward", "vllm::moe_forward_shared")
            # Do not replace None: set_splitting_ops_for_v1 owns the default
            # attention list. Only append once that list exists.
            if cc.splitting_ops is not None:
                for op in moe_ops:
                    if op not in cc.splitting_ops:
                        cc.splitting_ops.append(op)
            mode = cc.cudagraph_mode
            if (
                mode is not None
                and mode != CUDAGraphMode.NONE
                and mode.has_full_cudagraphs()
            ):
                old = mode
                cc.cudagraph_mode = CUDAGraphMode.PIECEWISE
                logger.info(
                    "[HotCache] compact experts: cudagraph_mode %s -> "
                    "PIECEWISE; moe_forward split so expert H2D runs every step",
                    old,
                )
            elif (
                not self._compact_cudagraphs_configured
                and mode is not None
                and mode != CUDAGraphMode.NONE
            ):
                logger.info(
                    "[HotCache] compact experts: moe_forward is a splitting op "
                    "(cudagraph_mode=%s)",
                    mode,
                )
            if cc.splitting_ops is not None and all(
                op in cc.splitting_ops for op in moe_ops
            ):
                self._compact_cudagraphs_configured = True
        except Exception:
            logger.exception(
                "[HotCache] compact experts: failed to configure cudagraph split"
            )

    def _index_moe_gates(self) -> None:
        self._moe_gates = {}
        for i, mod in enumerate(self.layer_modules):
            gate = _find_router_gate(mod)
            if gate is not None:
                self._moe_gates[i] = gate

    def _flush_usage(self) -> None:
        if not self.cfg.usage_path or self.expert_cache is None:
            return
        save_usage(
            self.cfg.usage_path,
            self.expert_cache.usage_records(self.default_model_id),
        )


def get_hot_cache() -> HotCacheOffloader | None:
    from vllm.model_executor.offloader.base import get_offloader

    off = get_offloader()
    return off if isinstance(off, HotCacheOffloader) else None


def _moe_row_nbytes(unit: CacheUnit) -> int:
    names = primary_moe_param_names(unit.param_names)
    if names is None:
        raise RuntimeError("cannot size MoE row without w13/w2 pair")
    w13_n, w2_n = names
    if w13_n in unit.cold_shapes and w2_n in unit.cold_shapes:
        s13, d13 = unit.cold_shapes[w13_n]
        s2, d2 = unit.cold_shapes[w2_n]
        return int(math.prod(s13[1:]) * d13.itemsize + math.prod(s2[1:]) * d2.itemsize)
    w13 = unit.cpu_storage.get(w13_n)
    w2 = unit.cpu_storage.get(w2_n)
    if w13 is None or w2 is None:
        w13 = get_param(unit.module, w13_n).data
        w2 = get_param(unit.module, w2_n).data
    if w13.device.type == "meta" or w2.device.type == "meta":
        raise RuntimeError("cannot size MoE row from meta without cold_shapes")
    return int(w13[0].nbytes + w2[0].nbytes)


def _find_router_gate(module: nn.Module) -> nn.Module | None:
    for attr in ("mlp", "block_sparse_moe", "moe"):
        sub = getattr(module, attr, None)
        if sub is None:
            continue
        gate = getattr(sub, "gate", None)
        if gate is not None:
            return gate
        router = getattr(sub, "router", None)
        if router is not None:
            inner = getattr(router, "gate", None)
            return inner if inner is not None else router
    return None


def _infer_top_k(module: nn.Module) -> int:
    for m in module.modules():
        cfg = getattr(m, "moe_config", None)
        if cfg is not None:
            return int(getattr(cfg, "experts_per_token", 0) or 0)
        top_k = getattr(m, "top_k", None)
        if isinstance(top_k, int) and top_k > 0:
            return top_k
    return 0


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
