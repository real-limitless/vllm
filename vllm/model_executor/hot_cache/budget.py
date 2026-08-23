# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Floor / headroom / refuse-below-floor planner. Phase 0 defaults: 8 / 128."""

import os
from dataclasses import dataclass, field

from vllm.config.offload import HotCacheConfig, HotCacheRetain
from vllm.model_executor.hot_cache.units import CacheUnit

GiB = 1024**3
DEFAULT_HOT_BUDGET_GB = 8.0
DEFAULT_WARM_BUDGET_GB = 128.0
WARM_BUDGET_HARD_CAP_GB = 192.0
PCIE_H2D_BPS = 5.75e9


class MemoryPlanError(ValueError):
    """Raised when the working set cannot fit the configured budgets."""


@dataclass
class MemoryPlan:
    trunk_bytes: int
    unit_bytes_max: int
    num_units: int
    kv_reserved_bytes: int
    activation_reserve: int
    floor_bytes: int
    hot_budget_bytes: int
    warm_budget_bytes: int
    window_slots: int
    refused: str | None
    dedicated_unit_ids: list[int] = field(default_factory=list)
    stream_unit_ids: list[int] = field(default_factory=list)
    stream_slots: int = 0
    h2d_bytes_per_token: int = 0


def host_total_bytes() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        return 0


def host_available_bytes() -> int:
    """Return MemAvailable (or MemFree+Cached), else MemTotal."""
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024
        if "MemAvailable" in info:
            return info["MemAvailable"]
        return info.get("MemFree", 0) + info.get("Cached", 0)
    except (OSError, ValueError):
        return host_total_bytes()


def _auto_hot_bytes(
    cfg: HotCacheConfig,
    *,
    usable_gpu: int,
    floor: int,
    kv_reserved_bytes: int,
    unit_bytes_max: int,
) -> int:
    if cfg.hot_budget_gb:
        return int(cfg.hot_budget_gb * GiB)
    if cfg.auto and usable_gpu > 0:
        leftover = max(usable_gpu - floor - kv_reserved_bytes, 0)
        min_hot = (cfg.prefetch_step + 1) * unit_bytes_max
        return max(leftover, min_hot)
    return int(DEFAULT_HOT_BUDGET_GB * GiB)


def _auto_warm_bytes(cfg: HotCacheConfig, host_total_bytes_: int) -> int:
    if cfg.warm_budget_gb:
        return int(cfg.warm_budget_gb * GiB)
    if cfg.auto:
        host = host_total_bytes_ or host_available_bytes()
        warm = (
            int(host * cfg.headroom_ratio)
            if host
            else int(DEFAULT_WARM_BUDGET_GB * GiB)
        )
        if cfg.pin_memory is not False:
            warm = min(warm, int(WARM_BUDGET_HARD_CAP_GB * GiB))
        return warm
    warm = int(DEFAULT_WARM_BUDGET_GB * GiB)
    warm = min(warm, int(WARM_BUDGET_HARD_CAP_GB * GiB))
    if host_total_bytes_ > 0:
        warm = min(warm, int(host_total_bytes_ * cfg.headroom_ratio))
    return warm


def plan_memory(
    cfg: HotCacheConfig,
    units: list[CacheUnit],
    trunk_units: list[CacheUnit],
    gpu_total_bytes: int,
    host_total_bytes_: int,
    kv_reserved_bytes: int = 0,
    extra_warm_bytes: int = 0,
    reserved_hot_bytes: int = 0,
) -> MemoryPlan:
    """Plan window width W and refuse if the floor does not fit."""
    unit_bytes_max = max((u.nbytes for u in units), default=0)
    num_units = len(units)
    trunk_bytes = sum(u.nbytes for u in trunk_units)
    activation_reserve = 0
    floor = trunk_bytes + activation_reserve + (cfg.prefetch_step + 1) * unit_bytes_max
    usable_gpu = int(gpu_total_bytes * cfg.headroom_ratio) if gpu_total_bytes else 0

    if gpu_total_bytes > 0 and floor > usable_gpu:
        raise MemoryPlanError(
            f"hot-cache floor {floor / GiB:.1f} GiB exceeds usable GPU "
            f"{usable_gpu / GiB:.1f} GiB (headroom={cfg.headroom_ratio}). "
            "Lower max_model_len, lower gpu_memory_utilization KV guess, "
            "or raise --hot-cache-budget-gb after reducing KV."
        )

    hot = _auto_hot_bytes(
        cfg,
        usable_gpu=usable_gpu,
        floor=floor,
        kv_reserved_bytes=kv_reserved_bytes,
        unit_bytes_max=unit_bytes_max,
    )
    if usable_gpu > 0:
        leftover = max(usable_gpu - floor - kv_reserved_bytes, 0)
        if leftover:
            hot = min(hot, leftover)
    if reserved_hot_bytes:
        hot = max(hot - reserved_hot_bytes, 0)

    warm_need = sum(u.nbytes for u in units) + extra_warm_bytes
    warm = _auto_warm_bytes(cfg, host_total_bytes_)

    if warm_need > warm:
        if not cfg.cold_dir:
            hint = " Set --hot-cache-cold-dir to spill MoE experts to NVMe."
        else:
            hint = (
                " Cold dir is set but remaining (dense) weights still exceed warm RAM."
            )
        raise MemoryPlanError(
            f"model warm copy {warm_need / GiB:.1f} GiB exceeds warm budget "
            f"{warm / GiB:.1f} GiB.{hint}"
        )

    if unit_bytes_max == 0 or num_units == 0:
        window = max(cfg.prefetch_step + 1, 1)
    else:
        window = min(num_units, max(cfg.prefetch_step + 1, hot // unit_bytes_max))
    window = max(window, 1)

    dedicated_ids, stream_ids, stream_slots, h2d = plan_retention(
        units, hot, cfg.prefetch_step, cfg.retain, window
    )

    return MemoryPlan(
        trunk_bytes=trunk_bytes,
        unit_bytes_max=unit_bytes_max,
        num_units=num_units,
        kv_reserved_bytes=kv_reserved_bytes,
        activation_reserve=activation_reserve,
        floor_bytes=floor,
        hot_budget_bytes=hot,
        warm_budget_bytes=warm,
        window_slots=window,
        refused=None,
        dedicated_unit_ids=dedicated_ids,
        stream_unit_ids=stream_ids,
        stream_slots=stream_slots,
        h2d_bytes_per_token=h2d,
    )


def plan_retention(
    units: list[CacheUnit],
    hot_budget_bytes: int,
    prefetch_step: int,
    retain: HotCacheRetain,
    window_slots: int,
) -> tuple[list[int], list[int], int, int]:
    """Pick dedicated vs stream units.

    Returns dedicated indices, stream indices, stream slot count S,
    and H2D bytes per decode token after warmup.
    """
    n = len(units)
    if n == 0:
        return [], [], 0, 0

    if retain == "none":
        h2d = 0 if window_slots >= n else sum(u.nbytes for u in units)
        return [], list(range(n)), window_slots, h2d

    total = sum(u.nbytes for u in units)
    if total <= hot_budget_bytes:
        return list(range(n)), [], 0, 0

    stream_need = prefetch_step + 1
    if retain == "largest":
        order = sorted(range(n), key=lambda i: (-units[i].nbytes, i))
    else:
        order = list(range(n))

    dedicated: set[int] = set()
    dedicated_bytes = 0
    for idx in order:
        remaining = [i for i in range(n) if i not in dedicated and i != idx]
        if not remaining:
            if dedicated_bytes + units[idx].nbytes <= hot_budget_bytes:
                dedicated.add(idx)
            break
        reserved = stream_need * max(units[i].nbytes for i in remaining)
        if dedicated_bytes + units[idx].nbytes + reserved <= hot_budget_bytes:
            dedicated.add(idx)
            dedicated_bytes += units[idx].nbytes

    stream_ids = [i for i in range(n) if i not in dedicated]
    if not stream_ids:
        return sorted(dedicated), [], 0, 0
    h2d = sum(units[i].nbytes for i in stream_ids)
    return sorted(dedicated), stream_ids, stream_need, h2d
