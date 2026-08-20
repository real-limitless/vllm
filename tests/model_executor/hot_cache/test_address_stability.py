# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn

from vllm.config.offload import HotCacheConfig
from vllm.model_executor.hot_cache.manager import HotCacheOffloader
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
def test_param_storage_stable_across_forwards():
    device = torch.device("cuda", torch.cuda.current_device())
    blocks = [_Block().to(device) for _ in range(4)]
    off = HotCacheOffloader(
        HotCacheConfig(enabled=True, hot_budget_gb=1, prefetch_step=1, pin_memory=False)
    )
    wrapped = off.wrap_modules(iter(blocks))
    off.post_init()
    assert off.pool is not None
    param = get_param(wrapped[0], "mlp.gate_up_proj.weight")
    assert param.data.device.type == "cuda"
    sid = id(param.data.untyped_storage())
    x = torch.randn(2, 8, device=device, dtype=param.dtype)
    wrapped[0](x)
    wrapped[1](x)
    wrapped[0](x)
    assert id(param.data.untyped_storage()) == sid
    all_dedicated = bool(off.units) and all(u.dedicated for u in off.units)
    assert off.pool.total_bytes < sum(u.nbytes for u in off.units) or (
        all_dedicated or off.window_slots == len(off.units)
    )


class _WideBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = nn.Linear(256, 256, bias=False)
        self.mlp.down_proj = nn.Linear(256, 256, bias=False)

    def forward(self, x):
        return self.mlp.down_proj(self.mlp.gate_up_proj(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dedicated_h2d_does_not_grow():
    device = torch.device("cuda", torch.cuda.current_device())
    blocks = [_Block().to(device) for _ in range(4)]
    off = HotCacheOffloader(
        HotCacheConfig(enabled=True, hot_budget_gb=1, prefetch_step=1, pin_memory=False)
    )
    wrapped = off.wrap_modules(iter(blocks))
    off.post_init()
    assert off.units and all(u.dedicated for u in off.units)
    storages = [
        id(buf.untyped_storage()) for u in off.units for buf in u.gpu_buffers.values()
    ]
    assert len(storages) == len(set(storages))
    h2d = off.metrics.hc_h2d_bytes
    x = torch.randn(2, 8, device=device, dtype=torch.float32)
    for _ in range(2):
        for block in wrapped:
            block(x)
    assert off.metrics.hc_h2d_bytes == h2d
    assert off.metrics.hc_stream_h2d_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mixed_retention_unique_dedicated_and_less_stream_h2d():
    device = torch.device("cuda", torch.cuda.current_device())
    blocks = [_WideBlock().to(device) for _ in range(8)]
    off = HotCacheOffloader(
        HotCacheConfig(
            enabled=True,
            hot_budget_gb=0.002,
            prefetch_step=1,
            pin_memory=False,
            retain="largest",
        )
    )
    wrapped = off.wrap_modules(iter(blocks))
    off.post_init()
    dedicated = [u for u in off.units if u.dedicated]
    stream = [u for u in off.units if not u.dedicated]
    assert dedicated
    assert stream
    storages = [
        id(buf.untyped_storage()) for u in dedicated for buf in u.gpu_buffers.values()
    ]
    assert len(storages) == len(set(storages))
    stream_h2d = off.metrics.hc_stream_h2d_bytes
    x = torch.randn(2, 256, device=device, dtype=torch.float32)
    for block in wrapped:
        block(x)
    full = sum(u.nbytes for u in off.units)
    assert off.metrics.hc_stream_h2d_bytes - stream_h2d < full
    for block in wrapped:
        block(x)
    assert off.metrics.hc_stream_h2d_bytes < full * 3
