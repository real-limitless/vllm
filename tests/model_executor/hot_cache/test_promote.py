# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn

from vllm.config.offload import HotCacheConfig
from vllm.model_executor.hot_cache.manager import HotCacheOffloader
from vllm.model_executor.hot_cache.store import WarmStore
from vllm.model_executor.hot_cache.units import get_param


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(8, 16, bias=False)
        self.mlp.down_proj = nn.Linear(16, 8, bias=False)

    def forward(self, x):
        return self.mlp.down_proj(self.mlp.gate_up_proj(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_promote_swaps_contents_keeps_storage():
    device = torch.device("cuda", torch.cuda.current_device())
    blocks = [_Block().to(device) for _ in range(2)]
    off = HotCacheOffloader(
        HotCacheConfig(
            enabled=True,
            hot_budget_gb=1,
            prefetch_step=1,
            pin_memory=False,
            multi_model=True,
        )
    )
    wrapped = off.wrap_modules(iter(blocks))
    off.post_init()
    assert off.registry.active_id() == ""
    param = get_param(wrapped[0], "mlp.gate_up_proj.weight")
    sid = id(param.data.untyped_storage())
    unit_host_b = []
    for unit in off.units:
        cloned = {}
        for name, src in unit.cpu_storage.items():
            host = WarmStore.clone_host(src, pin=False)
            host.add_(1.0)
            cloned[name] = host
        unit_host_b.append(cloned)
    trunk_b = []
    for src_map in off.registry.get("").trunk_host:
        cloned = {}
        for name, src in src_map.items():
            host = WarmStore.clone_host(src, pin=False)
            host.add_(1.0)
            cloned[name] = host
        trunk_b.append(cloned)
    off.register_host_copies("b", unit_host_b, trunk_b)
    off.promote("b")
    assert off.registry.active_id() == "b"
    assert id(param.data.untyped_storage()) == sid
    gpu = next(iter(off.units[0].gpu_buffers.values()))
    host_b = next(iter(unit_host_b[0].values()))
    assert torch.allclose(gpu.cpu(), host_b)
    off.promote("")
    assert off.registry.active_id() == ""
    assert id(param.data.untyped_storage()) == sid
    off.promote("b")
    off.promote("b")
    assert off.metrics.hc_promotes == 3
