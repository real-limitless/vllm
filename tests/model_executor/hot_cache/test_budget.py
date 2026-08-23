# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch.nn as nn

from vllm.config.offload import HotCacheConfig
from vllm.model_executor.hot_cache.budget import (
    GiB,
    MemoryPlanError,
    plan_memory,
    plan_retention,
)
from vllm.model_executor.hot_cache.units import CacheUnit, CacheUnitId, UnitKind


def _unit(nbytes: int) -> CacheUnit:
    return CacheUnit(
        id=CacheUnitId(0, UnitKind.DENSE_LAYER, "x"),
        module=nn.Linear(2, 2),
        param_names=["weight"],
        nbytes=nbytes,
    )


def test_budget_refuses_floor():
    units = [_unit(4 * 1024**3) for _ in range(4)]
    with pytest.raises(MemoryPlanError, match="floor"):
        plan_memory(
            HotCacheConfig(enabled=True, prefetch_step=1, headroom_ratio=0.75),
            units,
            trunk_units=[],
            gpu_total_bytes=8 * 1024**3,
            host_total_bytes_=512 * 1024**3,
        )


def test_warm_budget_refuses():
    units = [_unit(200 * 1024**3)]
    with pytest.raises(MemoryPlanError, match="warm"):
        plan_memory(
            HotCacheConfig(enabled=True, warm_budget_gb=32, hot_budget_gb=8),
            units,
            trunk_units=[],
            gpu_total_bytes=0,
            host_total_bytes_=512 * 1024**3,
        )


def test_window_covers_all_when_budget_fits():
    units = [_unit(64 * 1024**2) for _ in range(4)]
    plan = plan_memory(
        HotCacheConfig(enabled=True, hot_budget_gb=8, prefetch_step=1),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * 1024**3,
        host_total_bytes_=512 * 1024**3,
    )
    assert plan.window_slots == 4
    assert plan.stream_slots == 0
    assert plan.dedicated_unit_ids == list(range(4))
    assert plan.h2d_bytes_per_token == 0


def test_knapsack_largest_first_8gib():
    unit = int(0.36 * GiB)
    units = [_unit(unit) for _ in range(36)]
    plan = plan_memory(
        HotCacheConfig(
            enabled=True, hot_budget_gb=8, prefetch_step=1, retain="largest"
        ),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * GiB,
        host_total_bytes_=512 * GiB,
    )
    s = plan.stream_slots
    leftover = plan.hot_budget_bytes - sum(
        units[i].nbytes for i in plan.dedicated_unit_ids
    )
    assert len(plan.dedicated_unit_ids) == 20
    assert len(plan.stream_unit_ids) == 16
    assert s == 2
    assert leftover >= s * unit
    assert plan.h2d_bytes_per_token == 16 * unit
    assert plan.h2d_bytes_per_token < 36 * unit


def test_w_lt_n_dedicated_reduces_h2d():
    unit = 256 * 1024**2
    units = [_unit(unit) for _ in range(8)]
    plan = plan_memory(
        HotCacheConfig(
            enabled=True, hot_budget_gb=1, prefetch_step=1, retain="largest"
        ),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * GiB,
        host_total_bytes_=512 * GiB,
    )
    assert plan.window_slots < 8
    assert len(plan.dedicated_unit_ids) > 0
    assert plan.h2d_bytes_per_token < 8 * unit


def test_retain_none_is_phase1_ring():
    unit = 256 * 1024**2
    units = [_unit(unit) for _ in range(8)]
    dedicated, stream, slots, h2d = plan_retention(
        units, 2 * GiB, prefetch_step=1, retain="none", window_slots=4
    )
    assert dedicated == []
    assert stream == list(range(8))
    assert slots == 4
    assert h2d == 8 * unit


def test_retain_first_picks_low_indices():
    units = [_unit(100) for _ in range(4)]
    dedicated, stream, slots, _h2d = plan_retention(
        units, 350, prefetch_step=1, retain="first", window_slots=2
    )
    assert dedicated == [0]
    assert stream == [1, 2, 3]
    assert slots == 2


def test_auto_hot_from_gpu_leftover():
    units = [_unit(64 * 1024**2) for _ in range(4)]
    plan = plan_memory(
        HotCacheConfig(enabled=True),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * GiB,
        host_total_bytes_=64 * GiB,
    )
    assert plan.hot_budget_bytes > int(8 * GiB)
    assert plan.hot_budget_bytes <= int(16 * GiB * 0.75)


def test_no_auto_hot_is_phase0():
    units = [_unit(64 * 1024**2) for _ in range(4)]
    plan = plan_memory(
        HotCacheConfig(enabled=True, auto=False),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * GiB,
        host_total_bytes_=64 * GiB,
    )
    assert plan.hot_budget_bytes == int(8 * GiB)


def test_auto_warm_from_host():
    units = [_unit(GiB)]
    plan = plan_memory(
        HotCacheConfig(enabled=True, pin_memory=False),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * GiB,
        host_total_bytes_=64 * GiB,
    )
    assert plan.warm_budget_bytes == int(64 * GiB * 0.75)


def test_no_auto_warm_is_phase0():
    units = [_unit(GiB)]
    plan = plan_memory(
        HotCacheConfig(enabled=True, auto=False, pin_memory=False),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * GiB,
        host_total_bytes_=512 * GiB,
    )
    assert plan.warm_budget_bytes == int(128 * GiB)


def test_explicit_budgets_override_auto():
    units = [_unit(GiB)]
    plan = plan_memory(
        HotCacheConfig(
            enabled=True,
            hot_budget_gb=4,
            warm_budget_gb=16,
            pin_memory=False,
        ),
        units,
        trunk_units=[],
        gpu_total_bytes=16 * GiB,
        host_total_bytes_=64 * GiB,
    )
    assert plan.hot_budget_bytes == 4 * GiB
    assert plan.warm_budget_bytes == 16 * GiB


def test_auto_overflow_refuses_with_cold_hint():
    units = [_unit(200 * GiB)]
    with pytest.raises(MemoryPlanError, match="hot-cache-cold-dir"):
        plan_memory(
            HotCacheConfig(enabled=True, pin_memory=False),
            units,
            trunk_units=[],
            gpu_total_bytes=0,
            host_total_bytes_=32 * GiB,
        )


def test_auto_overflow_with_cold_dir_refuses_dense():
    units = [_unit(200 * GiB)]
    with pytest.raises(MemoryPlanError, match="dense"):
        plan_memory(
            HotCacheConfig(enabled=True, pin_memory=False, cold_dir="/tmp/c"),
            units,
            trunk_units=[],
            gpu_total_bytes=0,
            host_total_bytes_=32 * GiB,
        )
