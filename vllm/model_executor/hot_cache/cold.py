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

    def half_path(self, layer_idx: int, expert_id: int, tag: str) -> Path:
        return self.root / f"L{layer_idx}_E{expert_id}_{tag}.pt"

    def dump_fused_half(self, layer_idx: int, tag: str, bank: torch.Tensor) -> int:
        """Stream one fused [E,…] bank to per-expert NVMe files; return bytes.

        Used during weight load so host never holds all MoE layers at once.
        ``tag`` is ``w13`` or ``w2``.
        """
        if tag not in ("w13", "w2"):
            raise ValueError(f"tag must be w13 or w2, got {tag!r}")
        self.root.mkdir(parents=True, exist_ok=True)
        bank_c = bank.detach().contiguous()
        if bank_c.device.type != "cpu":
            bank_c = bank_c.cpu()
        freed = 0
        e_count = int(bank_c.shape[0])
        for e in range(e_count):
            # row clone is one expert only (not the full fused storage)
            row = bank_c[e].contiguous().clone()
            path = self.half_path(layer_idx, e, tag)
            torch.save(row, path)
            freed += int(row.nbytes)
            del row
        self.bytes_dumped += freed
        del bank_c
        return freed

    def has_expert(self, layer_idx: int, expert_id: int) -> bool:
        if self.expert_path(layer_idx, expert_id).is_file():
            return True
        return (
            self.half_path(layer_idx, expert_id, "w13").is_file()
            and self.half_path(layer_idx, expert_id, "w2").is_file()
        )

    def load_expert(
        self, layer_idx: int, expert_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.expert_path(layer_idx, expert_id)
        t0 = time.perf_counter()
        if path.is_file():
            blob = torch.load(path, map_location="cpu", weights_only=True)
            w13 = blob["w13"].contiguous()
            w2 = blob["w2"].contiguous()
        else:
            p13 = self.half_path(layer_idx, expert_id, "w13")
            p2 = self.half_path(layer_idx, expert_id, "w2")
            if not p13.is_file() or not p2.is_file():
                raise FileNotFoundError(f"cold expert missing: {path} or halves")
            w13 = torch.load(p13, map_location="cpu", weights_only=True).contiguous()
            w2 = torch.load(p2, map_location="cpu", weights_only=True).contiguous()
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
