# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional disk cold tier for MoE experts spilled out of warm RAM."""

from __future__ import annotations

import re
import time
from pathlib import Path

import torch


def _safe_id(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_id) or "model"


class ColdStore:
    """One file per expert: ``dir / model_id / L{layer}_E{expert}.pt``.

    Load path: disk → optional pinned staging → caller H2D.
    Not mmap/O_DIRECT yet; torch.save is enough for spill correctness.
    """

    def __init__(self, root: str, model_id: str, pin: bool):
        self.root = Path(root) / _safe_id(model_id)
        self.pin = pin
        self.bytes_dumped = 0
        self.loads = 0
        self.load_ms = 0.0
        self._stage_w13: torch.Tensor | None = None
        self._stage_w2: torch.Tensor | None = None

    def expert_path(self, layer_idx: int, expert_id: int) -> Path:
        return self.root / f"L{layer_idx}_E{expert_id}.pt"

    def has_expert(self, layer_idx: int, expert_id: int) -> bool:
        return self.expert_path(layer_idx, expert_id).is_file()

    def dump_expert(
        self, layer_idx: int, expert_id: int, w13: torch.Tensor, w2: torch.Tensor
    ) -> None:
        path = self.expert_path(layer_idx, expert_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # clone() before cpu(): views of fused [E,…] banks otherwise copy full storage
        w13_c = w13.detach().contiguous().clone().cpu()
        w2_c = w2.detach().contiguous().clone().cpu()
        torch.save({"w13": w13_c, "w2": w2_c}, path)
        self.bytes_dumped += int(w13_c.nbytes + w2_c.nbytes)

    def dump_layer(self, layer_idx: int, w13: torch.Tensor, w2: torch.Tensor) -> None:
        for e in range(int(w13.shape[0])):
            self.dump_expert(layer_idx, e, w13[e], w2[e])

    def load_expert(
        self, layer_idx: int, expert_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.expert_path(layer_idx, expert_id)
        if not path.is_file():
            raise FileNotFoundError(f"cold expert missing: {path}")
        t0 = time.perf_counter()
        blob = torch.load(path, map_location="cpu", weights_only=True)
        w13 = blob["w13"].contiguous()
        w2 = blob["w2"].contiguous()
        out_w13 = self._stage(w13, which="w13")
        out_w2 = self._stage(w2, which="w2")
        self.loads += 1
        self.load_ms += (time.perf_counter() - t0) * 1000.0
        return out_w13, out_w2

    def _stage(self, src: torch.Tensor, *, which: str) -> torch.Tensor:
        if not self.pin:
            return src
        attr = "_stage_w13" if which == "w13" else "_stage_w2"
        buf = getattr(self, attr)
        if (
            buf is None
            or buf.shape != src.shape
            or buf.stride() != src.stride()
            or buf.dtype != src.dtype
        ):
            buf = torch.empty_strided(
                size=src.size(),
                stride=src.stride(),
                dtype=src.dtype,
                device="cpu",
                pin_memory=True,
            )
            setattr(self, attr, buf)
        buf.copy_(src)
        return buf
