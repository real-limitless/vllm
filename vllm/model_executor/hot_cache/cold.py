# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional NVMe/mmap cold tier for experts that miss RAM."""

from __future__ import annotations

import re
from pathlib import Path

import torch


def _safe_id(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id) or "model"


class ColdStore:
    """One file per expert: ``dir / model_id / L{layer}_E{expert}.pt``."""

    def __init__(self, root: str, model_id: str, pin: bool):
        self.root = Path(root) / _safe_id(model_id)
        self.pin = pin
        self._staging_w13: torch.Tensor | None = None
        self._staging_w2: torch.Tensor | None = None

    def expert_path(self, layer_idx: int, expert_id: int) -> Path:
        return self.root / f"L{layer_idx}_E{expert_id}.pt"

    def dump_expert(
        self, layer_idx: int, expert_id: int, w13: torch.Tensor, w2: torch.Tensor
    ) -> None:
        path = self.expert_path(layer_idx, expert_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "w13": w13.detach().cpu().contiguous(),
                "w2": w2.detach().cpu().contiguous(),
            },
            path,
        )

    def dump_layer(self, layer_idx: int, w13: torch.Tensor, w2: torch.Tensor) -> None:
        for e in range(int(w13.shape[0])):
            self.dump_expert(layer_idx, e, w13[e], w2[e])

    def load_expert(
        self, layer_idx: int, expert_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.expert_path(layer_idx, expert_id)
        blob = torch.load(path, map_location="cpu", weights_only=True)
        w13 = blob["w13"]
        w2 = blob["w2"]
        return self._stage(w13), self._stage(w2)

    def _stage(self, src: torch.Tensor) -> torch.Tensor:
        if not self.pin:
            return src
        buf = torch.empty_strided(
            size=src.size(),
            stride=src.stride(),
            dtype=src.dtype,
            device="cpu",
            pin_memory=True,
        )
        buf.copy_(src)
        return buf
