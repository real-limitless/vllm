# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

from vllm.model_executor.hot_cache.expert_cache import (
    ExpertCache,
    LayerExpertHost,
    can_compact_moe,
    compute_expert_slots,
    is_unquant_expert_params,
    primary_moe_param_names,
    remap_topk_ids,
    split_expert_waves,
    stream_cold_moe_supported,
)
from vllm.model_executor.offloader.base import NoopOffloader


def _cache(s: int = 4, e: int = 16, layer: int = 0) -> ExpertCache:
    h, inter = 4, 4
    w13_host = torch.randn(e, 2 * inter, h)
    w2_host = torch.randn(e, h, inter)
    return ExpertCache(
        slot_count=s,
        num_experts=e,
        w13_hot=torch.zeros(s, 2 * inter, h),
        w2_hot=torch.zeros(s, h, inter),
        layers={
            layer: LayerExpertHost(layer, w13_host, w2_host, "w13_weight", "w2_weight")
        },
    )


def test_can_compact_moe_weight_or_qweight():
    unquant = ["mlp.experts.w13_weight", "mlp.experts.w2_weight"]
    awq = [
        "mlp.experts.w13_qweight",
        "mlp.experts.w2_qweight",
        "mlp.experts.w13_scales",
        "mlp.experts.w2_scales",
    ]
    assert can_compact_moe(unquant)
    assert not can_compact_moe(awq)
    assert primary_moe_param_names(awq) == (
        "mlp.experts.w13_qweight",
        "mlp.experts.w2_qweight",
    )
    assert not can_compact_moe(["w13_scales"])


def test_e_axis_extra_names_finds_post_classify_params():
    import torch.nn as nn

    from vllm.model_executor.hot_cache.manager import _e_axis_extra_names
    from vllm.model_executor.hot_cache.units import CacheUnit, CacheUnitId, UnitKind

    class _Leaf(nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_qweight = nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            self.w2_qweight = nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            self.w13_scales = nn.Parameter(torch.zeros(4, 3), requires_grad=False)
            self.w13_g_idx = nn.Parameter(
                torch.zeros(4, 0, dtype=torch.int32), requires_grad=False
            )

    class _Blk(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = _Leaf()

    blk = _Blk()
    unit = CacheUnit(
        id=CacheUnitId(0, UnitKind.MOE_EXPERTS, "e"),
        module=blk,
        param_names=["experts.w13_qweight", "experts.w2_qweight"],
        nbytes=8,
    )
    extras = _e_axis_extra_names(unit, 4)
    assert "experts.w13_scales" in extras
    assert "experts.w13_g_idx" in extras
    assert "experts.w13_qweight" not in extras


def test_stream_cold_moe_supported_unquant_only():
    unquant = ["mlp.experts.w13_weight", "mlp.experts.w2_weight"]
    assert is_unquant_expert_params(unquant)
    assert stream_cold_moe_supported(unquant)
    awq = [
        "mlp.experts.w13_qweight",
        "mlp.experts.w2_qweight",
        "mlp.experts.w13_scales",
        "mlp.experts.w2_scales",
    ]
    assert not is_unquant_expert_params(awq)
    assert not stream_cold_moe_supported(awq)
    mxfp4 = [
        "mlp.experts.w13_weight",
        "mlp.experts.w2_weight",
        "mlp.experts.w13_weight_scale",
        "mlp.experts.w2_weight_scale",
    ]
    assert not stream_cold_moe_supported(mxfp4)
    assert not stream_cold_moe_supported([])
    assert not stream_cold_moe_supported(["w13_weight"])


def test_compute_expert_slots_explicit_and_auto():
    assert (
        compute_expert_slots(
            expert_slots=4,
            hot_budget_bytes=10**12,
            bytes_per_expert=100,
            top_k=8,
            num_experts=16,
            num_moe_layers=2,
        )
        == 4
    )
    auto = compute_expert_slots(
        expert_slots=0,
        hot_budget_bytes=1600,
        bytes_per_expert=100,
        top_k=2,
        num_experts=8,
        num_moe_layers=2,
    )
    assert auto == 16
    assert (
        compute_expert_slots(
            expert_slots=0,
            hot_budget_bytes=100,
            bytes_per_expert=100,
            top_k=2,
            num_experts=8,
            num_moe_layers=1,
        )
        == 0
    )


def test_remap_topk_ids_bijection():
    e = 16
    table = torch.full((e,), -1, dtype=torch.int32)
    table[0] = 2
    table[5] = 0
    table[7] = 1
    table[9] = 3
    topk = torch.tensor([[0, 5], [7, 9]], dtype=torch.int32)
    got = remap_topk_ids(topk, table)
    assert torch.equal(got, torch.tensor([[2, 0], [1, 3]], dtype=torch.int32))


def test_lfru_victim_never_held_or_inflight():
    cache = _cache(s=4, e=8)
    for e in range(4):
        cache.ensure_resident(0, e)
    held = [cache._key_to_slot[(0, e)] for e in range(3)]
    cache._hold_slots(held)
    slot = cache.ensure_resident(0, 7)
    assert slot not in held
    key = (cache.slots[slot].layer_idx, cache.slots[slot].expert_id)
    assert key == (0, 7)


def test_prefill_union_four_h2d_not_per_token():
    cache = _cache(s=4, e=16)
    topk = torch.tensor([[0, 1]] * 32, dtype=torch.int32)
    topk[16:, :] = torch.tensor([[2, 3]], dtype=torch.int32)
    cache.prepare_moe_experts(0, topk)
    assert cache.metrics.hc_expert_misses == 4
    assert cache.metrics.hc_expert_hits == 0
    cache.release()
    cache.prepare_moe_experts(0, topk)
    assert cache.metrics.hc_expert_hits == 4
    assert cache.metrics.hc_expert_misses == 4


def test_lookahead_excluded_from_hit_rate():
    cache = _cache()
    cache.ensure_resident(0, 1)
    cache.ensure_resident(0, 1)
    demand_rate = cache.metrics.hc_expert_hit_rate
    cache.note_speculative(3, 1024)
    assert cache.metrics.hc_spec_issued == 3
    assert cache.metrics.hc_spec_bytes == 1024
    assert cache.metrics.hc_expert_hit_rate == demand_rate
    assert cache.metrics.hc_expert_hits == 1
    assert cache.metrics.hc_expert_misses == 1


def _cpu_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    t, _h = x.shape
    out = torch.zeros_like(x)
    for i in range(t):
        acc = torch.zeros(_h, dtype=x.dtype)
        for k in range(topk_ids.shape[1]):
            e = int(topk_ids[i, k])
            w = topk_weights[i, k]
            fused = F.linear(x[i], w13[e])
            mid = fused.shape[0] // 2
            hidden = F.silu(fused[:mid]) * fused[mid:]
            acc = acc + w * F.linear(hidden, w2[e])
        out[i] = acc
    return out


def test_oneshot_gather_always():
    cache = _cache(s=2, e=6)
    topk = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    weights = torch.ones(2, 2)
    waves = list(cache.iter_waves(0, topk, weights))
    assert len(waves) == 1
    assert cache._pending_overflow is not None
    tmp_w13, _tmp_w2 = cache._pending_overflow
    assert tmp_w13.shape[0] == 4  # unique experts
    slot_ids, wave_w = waves[0]
    assert int(slot_ids.max()) < 4
    assert torch.equal(wave_w, weights)


def test_compact_rejects_cuda_graph_capture(monkeypatch):
    cache = _cache(s=2, e=4)
    topk = torch.tensor([[0, 1]], dtype=torch.int32)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    try:
        cache.unique_experts(topk)
        raised = False
    except RuntimeError as e:
        raised = True
        assert "CUDA graph" in str(e) or "splitting op" in str(e)
    assert raised


def test_stabilize_moe_output_reuses_storage():
    from vllm.config.offload import HotCacheConfig
    from vllm.model_executor.hot_cache.manager import HotCacheOffloader

    off = HotCacheOffloader(HotCacheConfig(expert_slots=4))
    off.expert_cache = object()
    off._moe_out_max_tokens = 32
    a = torch.randn(4, 8)
    b = off.stabilize_moe_output(0, a)
    c = off.stabilize_moe_output(0, torch.randn(4, 8))
    assert b.data_ptr() == c.data_ptr() == off._moe_out_bufs[0].data_ptr()
    assert b.shape == (4, 8)


def test_overflow_counts_wave_when_u_gt_s():
    cache = _cache(s=2, e=6)
    topk = torch.tensor([[0, 1], [2, 3], [4, 5]], dtype=torch.int32)
    list(cache.iter_waves(0, topk, torch.ones(3, 2)))
    assert cache.metrics.hc_expert_waves == 1
    assert cache._pending_overflow[0].shape[0] == 6


def test_wave_split_matches_oneshot_cpu_moe():
    e, s, t, k = 10, 4, 6, 2
    assert len(split_expert_waves(list(range(e)), s)) == 3
    h, inter = 4, 4
    torch.manual_seed(0)
    x = torch.randn(t, h)
    w13 = torch.randn(e, 2 * inter, h)
    w2 = torch.randn(e, h, inter)
    topk_ids = torch.tensor(
        [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [0, 9]], dtype=torch.int32
    )
    topk_w = torch.softmax(torch.randn(t, k), dim=-1)
    ref = _cpu_moe(x, w13, w2, topk_ids, topk_w)
    waves = split_expert_waves(sorted({int(v) for v in topk_ids.view(-1)}), s)
    acc = torch.zeros_like(x)
    member_e = torch.zeros(e, dtype=torch.bool)
    for group in waves:
        member_e.zero_()
        member_e[torch.tensor(group)] = True
        mask = member_e[topk_ids.long()]
        acc = acc + _cpu_moe(x, w13, w2, topk_ids, topk_w * mask.to(topk_w.dtype))
    torch.testing.assert_close(acc, ref, rtol=1e-4, atol=1e-4)


def test_noop_prepare_moe_experts_is_none():
    off = NoopOffloader()
    ids = torch.zeros(2, 2, dtype=torch.int32)
    assert off.prepare_moe_experts(0, ids) is None
    assert off.iter_moe_expert_waves(0, ids, torch.ones(2, 2)) is None


def test_speculative_prefetch_excluded_from_demand():
    cache = _cache(s=4, e=8, layer=0)
    host = cache.layers[0]
    cache.layers[1] = LayerExpertHost(1, host.w13_host, host.w2_host, "w13", "w2")
    cache.ensure_resident(0, 0)
    misses = cache.metrics.hc_expert_misses
    rate = cache.metrics.hc_expert_hit_rate
    cache.prefetch_speculative(1, [1, 2, 3])
    assert cache.metrics.hc_spec_issued == 2
    assert cache.metrics.hc_spec_bytes == 2 * cache.bytes_per_expert
    assert cache.metrics.hc_expert_misses == misses
    assert cache.metrics.hc_expert_hit_rate == rate


def test_usage_hotlist_roundtrip(tmp_path):
    from vllm.model_executor.hot_cache.usage import load_usage, save_usage

    cache = _cache(s=4, e=8)
    cache.ensure_resident(0, 3)
    cache.ensure_resident(0, 3)
    path = tmp_path / "hot_cache_usage.pt"
    save_usage(path, cache.usage_records("toy"))
    loaded = load_usage(path)
    assert loaded[0] == (0, 3, 2)
    warmed = _cache(s=4, e=8)
    n = warmed.warm_from_usage(loaded)
    assert n == 1
    assert warmed.metrics.hc_expert_misses == 0
    assert (0, 3) in warmed._key_to_slot


def test_cold_tier_loads_when_host_missing(tmp_path):
    from vllm.model_executor.hot_cache.cold import ColdStore

    cache = _cache(s=2, e=4)
    host = cache.layers[0]
    cold = ColdStore(str(tmp_path), "toy", pin=False)
    cold.dump_layer(0, host.w13_host, host.w2_host)
    cache.cold = cold
    ref = host.w13_host[1].clone()
    cache.layers.clear()
    slot = cache.ensure_resident(0, 1)
    assert cache.metrics.hc_hits_cold_pagecache == 1
    assert cold.loads == 1
    torch.testing.assert_close(cache.w13_hot[slot], ref)


def test_cold_spill_frees_host_and_reloads(tmp_path):
    from vllm.model_executor.hot_cache.cold import ColdStore

    cache = _cache(s=2, e=4)
    host = cache.layers[0]
    ref_w13 = host.w13_host[2].clone()
    ref_w2 = host.w2_host[2].clone()
    one = int(host.w13_host[0].nbytes + host.w2_host[0].nbytes)
    warm_bytes = int(host.w13_host.nbytes + host.w2_host.nbytes)
    cold = ColdStore(str(tmp_path / "spill"), "toy", pin=False)
    freed = cache.spill_hosts(cold)
    assert freed == warm_bytes
    assert cache.cold_spill_bytes == warm_bytes
    assert cold.bytes_dumped == warm_bytes
    # bytes_dumped tracks tensor payload (not full fused bank × E)
    assert cold.bytes_dumped == one * 4
    assert not host.is_warm
    assert host.w13_host is None and host.w2_host is None
    assert cold.has_expert(0, 2)
    slot = cache.ensure_resident(0, 2)
    assert cache.metrics.hc_hits_cold_pagecache == 1
    torch.testing.assert_close(cache.w13_hot[slot], ref_w13)
    torch.testing.assert_close(cache.w2_hot[slot], ref_w2)


def test_cold_spill_pin_staging_and_missing_raises(tmp_path):
    from vllm.model_executor.hot_cache.cold import ColdStore

    cache = _cache(s=2, e=4)
    cold = ColdStore(str(tmp_path / "pin"), "toy", pin=True)
    cache.spill_hosts(cold)
    w13, w2 = cold.load_expert(0, 0)
    assert w13.is_pinned() and w2.is_pinned()
    # Reuse staging buffers on second load
    w13b, _ = cold.load_expert(0, 1)
    assert w13b.data_ptr() == w13.data_ptr()
    try:
        cold.load_expert(0, 99)
        raise AssertionError("expected FileNotFoundError")
    except FileNotFoundError:
        pass


def test_cold_overflow_tables_from_spill(tmp_path):
    from vllm.model_executor.hot_cache.cold import ColdStore

    cache = _cache(s=2, e=8)
    cold = ColdStore(str(tmp_path / "ovf"), "toy", pin=False)
    cache.spill_hosts(cold)
    unique = [0, 1, 2, 3]
    tmp_w13, tmp_w2, mapping = cache.build_overflow_tables(0, unique)
    assert tmp_w13.shape[0] == 4
    assert mapping[3] == 3
    assert cache.metrics.hc_hits_cold_pagecache == 4


def test_stream_cold_fused_half_roundtrip(tmp_path):
    """NVMe half-bank dump (stream-to-cold load path) reloads bit-exact rows."""
    from vllm.model_executor.hot_cache.cold import ColdStore

    e, inter, h = 4, 3, 5
    w13 = torch.randn(e, 2 * inter, h)
    w2 = torch.randn(e, h, inter)
    cold = ColdStore(str(tmp_path / "stream"), "toy", pin=False)
    n13 = cold.dump_fused_half(0, "w13", w13)
    n2 = cold.dump_fused_half(0, "w2", w2)
    assert n13 == int(w13.nbytes)
    assert n2 == int(w2.nbytes)
    assert cold.has_expert(0, 2)
    got_w13, got_w2 = cold.load_expert(0, 2)
    torch.testing.assert_close(got_w13, w13[2])
    torch.testing.assert_close(got_w2, w2[2])
    cache = ExpertCache(
        slot_count=2,
        num_experts=e,
        w13_hot=torch.zeros(2, 2 * inter, h),
        w2_hot=torch.zeros(2, h, inter),
        layers={
            0: LayerExpertHost(0, None, None, "w13_weight", "w2_weight"),
        },
    )
    cache.cold = cold
    slot = cache.ensure_resident(0, 2)
    torch.testing.assert_close(cache.w13_hot[slot], w13[2])
    torch.testing.assert_close(cache.w2_hot[slot], w2[2])
