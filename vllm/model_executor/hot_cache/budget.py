# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Floor / headroom / refuse-below-floor planner. Phase 0 defaults: 8 / 128."""

import os
from dataclasses import dataclass

from vllm.config.offload import HotCacheConfig
from vllm.model_executor.hot_cache.units import CacheUnit

GiB = 1024**3
DEFAULT_HOT_BUDGET_GB = 8.0
DEFAULT_WARM_BUDGET_GB = 128.0
WARM_BUDGET_HARD_CAP_GB = 192.0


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


def host_total_bytes() -> int:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError):
        return 0


def plan_memory(
    cfg: HotCacheConfig,
    units: list[CacheUnit],
    trunk_units: list[CacheUnit],
    gpu_total_bytes: int,
    host_total_bytes_: int,
    kv_reserved_bytes: int = 0,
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

    if cfg.hot_budget_gb:
        hot = int(cfg.hot_budget_gb * GiB)
    else:
        hot = int(DEFAULT_HOT_BUDGET_GB * GiB)
    if usable_gpu > 0:
        leftover = max(usable_gpu - floor - kv_reserved_bytes, 0)
        if leftover:
            hot = min(hot, leftover)

    warm_need = sum(u.nbytes for u in units)
    if cfg.warm_budget_gb:
        warm = int(cfg.warm_budget_gb * GiB)
    else:
        warm = int(DEFAULT_WARM_BUDGET_GB * GiB)
    warm = min(warm, int(WARM_BUDGET_HARD_CAP_GB * GiB))
    if host_total_bytes_ > 0:
        usable_host = int(host_total_bytes_ * cfg.headroom_ratio)
        warm = min(warm, usable_host)

    if warm_need > warm:
        raise MemoryPlanError(
            f"model warm copy {warm_need / GiB:.1f} GiB exceeds warm budget "
            f"{warm / GiB:.1f} GiB."
        )

    if unit_bytes_max == 0 or num_units == 0:
        window = max(cfg.prefetch_step + 1, 1)
    else:
        window = min(num_units, max(cfg.prefetch_step + 1, hot // unit_bytes_max))
    window = max(window, 1)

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
    )
