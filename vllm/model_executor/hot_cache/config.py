# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Re-export; canonical config lives in vllm.config.offload."""

from vllm.config.offload import (
    HotCacheConfig,
    HotCacheGranularity,
    HotCachePolicy,
    HotCacheRetain,
)

__all__ = [
    "HotCacheConfig",
    "HotCacheGranularity",
    "HotCachePolicy",
    "HotCacheRetain",
]
