# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch.nn as nn

from vllm.config.offload import HotCacheConfig
from vllm.model_executor.hot_cache.budget import MemoryPlanError, plan_memory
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
