# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random
from collections.abc import Sequence
from typing import Any

from vllm.model_executor.hot_cache.policies.base import EvictionPolicy


class LFRUPolicy(EvictionPolicy):
    """Least-frequently-used with recency tie-break (WARP ecache semantics)."""

    def choose_victim(self, occupied: Sequence[Any], protected: set[Any]) -> Any | None:
        occupied_list = list(occupied)
        candidates = [
            k
            for k in occupied_list
            if k not in protected and not self.tracker.is_pinned(k)
        ]
        if not candidates:
            return None
        if len(candidates) > self.sample:
            candidates = random.sample(candidates, self.sample)
        return min(
            candidates,
            key=lambda k: (
                self.tracker.hits.get(k, 0),
                self.tracker.last_tick.get(k, 0),
            ),
        )
