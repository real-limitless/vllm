# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config.offload import HotCachePolicy
from vllm.model_executor.hot_cache.policies.base import EvictionPolicy
from vllm.model_executor.hot_cache.policies.lfru import LFRUPolicy
from vllm.model_executor.hot_cache.policies.lru import LRUPolicy


def create_policy(name: HotCachePolicy, sample: int = 16) -> EvictionPolicy:
    if name == "lru":
        return LRUPolicy(sample=sample)
    if name == "lfru":
        return LFRUPolicy(sample=sample)
    raise ValueError(f"Unknown hot-cache policy: {name}")
