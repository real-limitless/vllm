# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn as nn

from vllm.model_executor.hot_cache.units import (
    UnitKind,
    classify_module,
    is_moe_expert_param,
    segment_match,
)


def test_segment_match():
    assert segment_match("mlp.experts.w2_weight", "experts")
    assert not segment_match("mlp.shared_experts.w13_weight", "experts")
    assert not segment_match("mlp.experts.w2_weight_scale", "w2_weight")
    assert segment_match("mlp.gate_up_proj.weight", "gate_up_proj")


def test_shared_experts_not_expert_param():
    assert not is_moe_expert_param("mlp.shared_experts.w13_weight")
    assert is_moe_expert_param("mlp.experts.w13_weight")


class _Linear(nn.Module):
    def __init__(self, n: int = 4):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n, n))


class _FakeDense(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Linear()
        self.mlp = nn.Module()
        self.mlp.gate_up_proj = _Linear()
        self.mlp.down_proj = _Linear()


class _FakeMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _Linear()
        self.input_layernorm = _Linear(4)
        self.mlp = nn.Module()
        self.mlp.gate = _Linear()
        self.mlp.experts = nn.Module()
        self.mlp.experts.w13_weight = nn.Parameter(torch.zeros(8, 8, 4))
        self.mlp.experts.w2_weight = nn.Parameter(torch.zeros(8, 4, 4))
        self.mlp.shared_experts = nn.Module()
        self.mlp.shared_experts.w13_weight = nn.Parameter(torch.zeros(4, 4))


def test_classify_dense_layer():
    units = classify_module(_FakeDense(), 0, granularity="layer")
    kinds = [u.id.kind for u in units]
    assert kinds == [UnitKind.DENSE_LAYER]
    assert units[0].param_names


def test_classify_moe():
    units = classify_module(_FakeMoE(), 3, granularity="layer", pin_trunk=True)
    kinds = {u.id.kind for u in units}
    assert kinds == {UnitKind.TRUNK, UnitKind.MOE_EXPERTS}
    experts = next(u for u in units if u.id.kind == UnitKind.MOE_EXPERTS)
    trunk = next(u for u in units if u.id.kind == UnitKind.TRUNK)
    assert "mlp.experts.w13_weight" in experts.param_names
    assert "mlp.experts.w2_weight" in experts.param_names
    assert "mlp.shared_experts.w13_weight" in trunk.param_names
    assert "self_attn.weight" in trunk.param_names
