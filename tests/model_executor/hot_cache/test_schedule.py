# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

from vllm.model_executor.hot_cache.schedule import (
    StickyDwell,
    canonical_model_id,
    partition_by_model_id,
    request_model_id,
)


def _req(model_id: str, req_id: str = "r"):
    extra = {"hot_cache_model_id": model_id} if model_id else None
    return SimpleNamespace(
        request_id=req_id,
        sampling_params=SimpleNamespace(extra_args=extra),
    )


def test_request_model_id_default_empty():
    assert request_model_id(_req("")) == ""
    assert request_model_id(_req("llama-b")) == "llama-b"


def test_canonical_unknown_maps_to_default():
    known = {"", "llama-b"}
    assert canonical_model_id(_req("llama-b"), known, "") == "llama-b"
    assert canonical_model_id(_req("Qwen/foo"), known, "") == ""
    assert canonical_model_id(_req(""), known, "") == ""


def test_mixed_queue_partitions_single_model():
    reqs = [_req("a", "1"), _req("b", "2"), _req("a", "3")]
    groups = partition_by_model_id(reqs)
    assert [r.request_id for r in groups["a"]] == ["1", "3"]
    assert [r.request_id for r in groups["b"]] == ["2"]


def test_sticky_stays_until_queue_empty():
    dwell = StickyDwell(min_dwell_ms=50.0)
    dwell.note_scheduled("a", now_s=1.0, tokens=8)
    assert dwell.pick(["a", "b"], now_s=1.01) == "a"
    assert dwell.pick(["b"], now_s=1.01) == "b"


def test_sticky_min_dwell_blocks_switch():
    dwell = StickyDwell(min_dwell_ms=50.0)
    dwell.note_scheduled("a", now_s=1.0, tokens=1)
    assert dwell.can_switch(1.01, {"a", "b"}) is False
    assert dwell.can_switch(1.10, {"a", "b"}) is True
