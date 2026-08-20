# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Residency heat / recency / pin generation."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ResidencyTracker:
    """Per-unit heat, last-use tick, and pin generation."""

    hits: dict[Any, int] = field(default_factory=dict)
    last_tick: dict[Any, int] = field(default_factory=dict)
    pins: dict[Any, int] = field(default_factory=dict)
    tick: int = 0

    def touch(self, key: Any, hits_inc: int = 1) -> None:
        self.tick += 1
        self.hits[key] = self.hits.get(key, 0) + hits_inc
        self.last_tick[key] = self.tick

    def pin(self, key: Any, gen: int) -> None:
        self.pins[key] = gen

    def unpin_gen(self, gen: int) -> None:
        self.pins = {k: g for k, g in self.pins.items() if g != gen}

    def is_pinned(self, key: Any) -> bool:
        return key in self.pins
