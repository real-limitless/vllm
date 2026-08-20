# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from vllm.model_executor.hot_cache.tracker import ResidencyTracker


class EvictionPolicy(ABC):
    """Select a victim among occupied cache keys."""

    def __init__(self, sample: int = 16):
        self.sample = sample
        self.tracker = ResidencyTracker()

    def touch(self, key: Any, hits_inc: int = 1) -> None:
        self.tracker.touch(key, hits_inc)

    def pin(self, key: Any, gen: int) -> None:
        self.tracker.pin(key, gen)

    def unpin_gen(self, gen: int) -> None:
        self.tracker.unpin_gen(gen)

    @abstractmethod
    def choose_victim(self, occupied: Sequence[Any], protected: set[Any]) -> Any | None:
        """Return a key to evict, or None if nothing can be evicted."""
