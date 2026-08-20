# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Same-arch multi-model registry (Phase 2 Tier A)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from vllm.logger import init_logger

logger = init_logger(__name__)

TIER_B_MSG = (
    "Hot-cache multi-model is Tier A only: every extra checkpoint must share "
    "the same nn.Module tree (shapes and dtypes). Different architectures "
    "need a second engine. See plans/PHASE-2-multi-model-residency.md."
)


class ArchitectureMismatch(ValueError):
    """Raised when a checkpoint does not match the built module tree."""


@dataclass
class ModelResident:
    model_id: str
    architecture_key: str
    last_request_ts: float = 0.0
    request_count: int = 0
    warm_bytes: int = 0
    hot: bool = False
    unit_host: list[dict[str, torch.Tensor]] = field(default_factory=list)
    trunk_host: list[dict[str, torch.Tensor]] = field(default_factory=list)


def architecture_key_from_module(model: nn.Module) -> str:
    """Hash of parameter names, shapes, and dtypes."""
    h = hashlib.sha256()
    for name, param in model.named_parameters():
        h.update(f"{name}|{tuple(param.shape)}|{param.dtype}".encode())
    return h.hexdigest()


def architecture_key_from_hf_config(hf_config: object) -> str:
    """Fingerprint used to refuse Tier B before loading weights."""
    payload = {
        "model_type": getattr(hf_config, "model_type", None),
        "architectures": tuple(getattr(hf_config, "architectures", None) or ()),
        "hidden_size": getattr(hf_config, "hidden_size", None),
        "num_hidden_layers": getattr(hf_config, "num_hidden_layers", None),
        "num_attention_heads": getattr(hf_config, "num_attention_heads", None),
        "num_key_value_heads": getattr(hf_config, "num_key_value_heads", None),
        "vocab_size": getattr(hf_config, "vocab_size", None),
        "intermediate_size": getattr(hf_config, "intermediate_size", None),
        "torch_dtype": str(getattr(hf_config, "torch_dtype", "")),
    }
    return json.dumps(payload, sort_keys=True)


class ModelRegistry:
    """In-process map of same-arch warm residents."""

    def __init__(self, *, max_models: int = 4, warm_budget_bytes: int = 0):
        self.max_models = max_models
        self.warm_budget_bytes = warm_budget_bytes
        self._models: dict[str, ModelResident] = {}
        self._active_id: str | None = None
        self.architecture_key: str | None = None
        self.hf_architecture_key: str | None = None

    def ids(self) -> list[str]:
        return list(self._models)

    def get(self, model_id: str) -> ModelResident:
        try:
            return self._models[model_id]
        except KeyError as exc:
            raise KeyError(f"unknown hot-cache model_id {model_id!r}") from exc

    def active(self) -> ModelResident | None:
        if self._active_id is None:
            return None
        return self._models.get(self._active_id)

    def active_id(self) -> str | None:
        return self._active_id

    def warm_bytes(self) -> int:
        return sum(m.warm_bytes for m in self._models.values())

    def set_architecture(self, module_key: str, hf_key: str | None = None) -> None:
        if self.architecture_key is None:
            self.architecture_key = module_key
        elif self.architecture_key != module_key:
            raise ArchitectureMismatch(TIER_B_MSG)
        if hf_key is not None:
            if self.hf_architecture_key is None:
                self.hf_architecture_key = hf_key
            elif self.hf_architecture_key != hf_key:
                raise ArchitectureMismatch(TIER_B_MSG)

    def check_hf_key(self, hf_key: str) -> None:
        if self.hf_architecture_key is None:
            self.hf_architecture_key = hf_key
            return
        if self.hf_architecture_key != hf_key:
            raise ArchitectureMismatch(TIER_B_MSG)

    def register(self, resident: ModelResident) -> list[ModelResident]:
        """Register a resident. Returns residents evicted to make room."""
        if resident.model_id in self._models:
            raise ValueError(
                f"hot-cache model_id {resident.model_id!r} already registered"
            )
        if self.architecture_key is None:
            self.architecture_key = resident.architecture_key
        elif resident.architecture_key != self.architecture_key:
            raise ArchitectureMismatch(TIER_B_MSG)
        evicted = self._evict_for(resident.warm_bytes)
        if len(self._models) >= self.max_models:
            raise MemoryError(
                f"hot-cache max_models={self.max_models} already registered "
                f"{list(self._models)}"
            )
        need = self.warm_bytes() + resident.warm_bytes
        if self.warm_budget_bytes and need > self.warm_budget_bytes:
            raise MemoryError(
                f"registering {resident.model_id!r} would use {need} bytes, "
                f"exceeds warm budget {self.warm_budget_bytes} bytes."
            )
        self._models[resident.model_id] = resident
        if self._active_id is None:
            self._active_id = resident.model_id
            resident.hot = True
        return evicted

    def set_active(self, model_id: str) -> ModelResident:
        resident = self.get(model_id)
        prev = self.active()
        if prev is not None and prev.model_id != model_id:
            prev.hot = False
        resident.hot = True
        resident.last_request_ts = time.time()
        resident.request_count += 1
        self._active_id = model_id
        return resident

    def demote(self, model_id: str) -> None:
        resident = self.get(model_id)
        resident.hot = False
        if self._active_id == model_id:
            self._active_id = None

    def drop(self, model_id: str) -> ModelResident:
        if self._active_id == model_id:
            raise RuntimeError(f"cannot evict active model {model_id!r}")
        return self._models.pop(model_id)

    def _evict_for(self, extra_bytes: int) -> list[ModelResident]:
        dropped: list[ModelResident] = []
        while True:
            over_count = len(self._models) >= self.max_models
            over_bytes = bool(
                self.warm_budget_bytes
                and self.warm_bytes() + extra_bytes > self.warm_budget_bytes
            )
            if not over_count and not over_bytes:
                return dropped
            victim = self._oldest_inactive()
            if victim is None:
                return dropped
            logger.info("[HotCache] evicting warm model %s", victim.model_id)
            self._models.pop(victim.model_id)
            dropped.append(victim)
        return dropped

    def _oldest_inactive(self) -> ModelResident | None:
        inactive = [m for m in self._models.values() if not m.hot]
        if not inactive:
            return None
        return min(inactive, key=lambda m: (m.last_request_ts, m.model_id))
