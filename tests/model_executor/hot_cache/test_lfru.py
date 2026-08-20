# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random

from vllm.model_executor.hot_cache.policies.lfru import LFRUPolicy
from vllm.model_executor.hot_cache.policies.lru import LRUPolicy


def _hit_count(policy, stream: list[int], capacity: int) -> int:
    occupied: list[int] = []
    hits = 0
    for key in stream:
        if key in occupied:
            hits += 1
            policy.touch(key)
            continue
        if len(occupied) >= capacity:
            victim = policy.choose_victim(occupied, protected=set())
            if victim is None:
                continue
            occupied.remove(victim)
        occupied.append(key)
        policy.touch(key)
    return hits


def test_lfru_prefers_frequent():
    rng = random.Random(0)
    weights = [1 / (i + 1) ** 1.2 for i in range(32)]
    total = sum(weights)
    stream = [
        rng.choices(range(32), weights=[w / total for w in weights], k=1)[0]
        for _ in range(4000)
    ]
    lfru = _hit_count(LFRUPolicy(sample=32), stream, capacity=6)
    lru = _hit_count(LRUPolicy(sample=32), stream, capacity=6)
    assert lfru > lru


def test_lfru_skips_pinned():
    policy = LFRUPolicy(sample=16)
    occupied = ["a", "b", "c"]
    for k in occupied:
        policy.touch(k)
    policy.pin("a", gen=1)
    policy.pin("b", gen=1)
    victim = policy.choose_victim(occupied, protected=set())
    assert victim == "c"
    assert policy.choose_victim(occupied, protected={"c"}) is None
