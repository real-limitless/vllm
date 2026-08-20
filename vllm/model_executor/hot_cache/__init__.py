# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-safe layerwise hot-cache weight adapter."""

from vllm.model_executor.hot_cache.manager import HotCacheOffloader, get_hot_cache
from vllm.model_executor.hot_cache.registry import ModelRegistry, ModelResident

__all__ = [
    "HotCacheOffloader",
    "ModelRegistry",
    "ModelResident",
    "get_hot_cache",
]
