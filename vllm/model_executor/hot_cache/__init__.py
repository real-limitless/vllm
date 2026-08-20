# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-safe layerwise hot-cache weight adapter."""

from vllm.model_executor.hot_cache.manager import HotCacheOffloader

__all__ = ["HotCacheOffloader"]
