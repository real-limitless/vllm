# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.hot_cache.registry import (
    TIER_B_MSG,
    ArchitectureMismatch,
    ModelRegistry,
    ModelResident,
)


def _resident(model_id: str, *, warm: int = 10, ts: float = 1.0, hot: bool = False):
    return ModelResident(
        model_id=model_id,
        architecture_key="arch-a",
        last_request_ts=ts,
        warm_bytes=warm,
        hot=hot,
    )


def test_register_and_promote_idempotent():
    reg = ModelRegistry(max_models=4, warm_budget_bytes=1000)
    a = _resident("a", ts=1.0)
    b = _resident("b", ts=2.0)
    reg.register(a)
    reg.register(b)
    assert reg.active_id() == "a"
    first = reg.set_active("b")
    second = reg.set_active("b")
    assert first is second
    assert reg.active_id() == "b"
    assert not a.hot
    assert b.hot


def test_refuse_arch_mismatch():
    reg = ModelRegistry(max_models=4, warm_budget_bytes=1000)
    reg.register(_resident("a"))
    with pytest.raises(ArchitectureMismatch, match="Tier A"):
        reg.register(
            ModelResident(
                model_id="b",
                architecture_key="arch-b",
                warm_bytes=10,
            )
        )
    with pytest.raises(ArchitectureMismatch, match="second engine"):
        raise ArchitectureMismatch(TIER_B_MSG)


def test_warm_eviction_oldest_inactive():
    reg = ModelRegistry(max_models=2, warm_budget_bytes=1000)
    a = _resident("a", warm=10, ts=1.0)
    b = _resident("b", warm=10, ts=2.0)
    c = _resident("c", warm=10, ts=3.0)
    reg.register(a)
    reg.register(b)
    reg.set_active("b")
    evicted = reg.register(c)
    assert [m.model_id for m in evicted] == ["a"]
    assert reg.ids() == ["b", "c"]
    assert "a" not in reg.ids()


def test_never_evict_active():
    reg = ModelRegistry(max_models=1, warm_budget_bytes=10)
    a = _resident("a", warm=10, ts=1.0)
    reg.register(a)
    assert a.hot
    with pytest.raises(MemoryError, match="max_models"):
        reg.register(_resident("b", warm=10, ts=2.0))
    assert reg.ids() == ["a"]


def test_hf_key_mismatch():
    reg = ModelRegistry()
    reg.check_hf_key("k1")
    with pytest.raises(ArchitectureMismatch):
        reg.check_hf_key("k2")


def test_clone_host_roundtrip():
    from vllm.model_executor.hot_cache.store import WarmStore

    src = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    host = WarmStore.clone_host(src, pin=False)
    assert host.device.type == "cpu"
    assert torch.equal(host, src)
    host[0, 0] = 99
    assert src[0, 0] == 0
