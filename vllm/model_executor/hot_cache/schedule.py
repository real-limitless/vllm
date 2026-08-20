# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-model batching helpers for Phase 2 sticky scheduling."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any


def request_model_id(request: Any) -> str:
    """Model id carried on sampling extra_args; empty means the default model."""
    params = getattr(request, "sampling_params", None)
    extra = getattr(params, "extra_args", None) if params is not None else None
    if extra:
        mid = extra.get("hot_cache_model_id")
        if mid:
            return str(mid)
    return ""


def canonical_model_id(request: Any, known_ids: set[str], default_id: str = "") -> str:
    mid = request_model_id(request)
    if mid in known_ids:
        return mid
    return default_id


def partition_by_model_id(requests: Sequence[Any]) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = {}
    for req in requests:
        groups.setdefault(request_model_id(req), []).append(req)
    return groups


def filter_matching_model(requests: Iterable[Any], model_id: str) -> list[Any]:
    return [r for r in requests if request_model_id(r) == model_id]


@dataclass
class StickyDwell:
    """Stay on one model until its queue is empty or dwell limits hit."""

    min_dwell_ms: float = 50.0
    max_dwell_tokens: int | None = None
    active_id: str | None = None
    dwell_start_s: float = 0.0
    dwell_tokens: int = 0

    def note_scheduled(self, model_id: str, now_s: float, tokens: int) -> None:
        if self.active_id != model_id:
            self.active_id = model_id
            self.dwell_start_s = now_s
            self.dwell_tokens = 0
        self.dwell_tokens += tokens

    def can_switch(self, now_s: float, waiting_ids: set[str]) -> bool:
        if self.active_id is None or self.active_id not in waiting_ids:
            return True
        elapsed_ms = (now_s - self.dwell_start_s) * 1000.0
        if elapsed_ms < self.min_dwell_ms:
            return False
        return not (
            self.max_dwell_tokens is not None
            and self.dwell_tokens < self.max_dwell_tokens
        )

    def pick(
        self,
        waiting_ids: Sequence[str],
        now_s: float,
    ) -> str | None:
        if not waiting_ids:
            return self.active_id
        unique = list(dict.fromkeys(waiting_ids))
        waiting_set = set(unique)
        if not self.can_switch(now_s, waiting_set):
            return self.active_id
        if self.active_id in waiting_set:
            return self.active_id
        return unique[0]
