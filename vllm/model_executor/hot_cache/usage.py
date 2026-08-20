# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Usage hotlist persistence (WARP waste_ecache_warm analog)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch


def load_usage(path: str | os.PathLike[str]) -> list[tuple[int, int, int]]:
    """Return (layer, expert, hits) sorted by hits descending."""
    p = Path(path)
    if not p.is_file():
        return []
    blob = torch.load(p, map_location="cpu", weights_only=True)
    rows = blob.get("records", blob) if isinstance(blob, dict) else blob
    out: list[tuple[int, int, int]] = []
    for rec in rows:
        if isinstance(rec, dict):
            out.append((int(rec["layer"]), int(rec["expert"]), int(rec["hits"])))
        else:
            out.append((int(rec[0]), int(rec[1]), int(rec[2])))
    out.sort(key=lambda r: -r[2])
    return out


def save_usage(path: str | os.PathLike[str], records: list[dict[str, Any]]) -> None:
    """Atomic rewrite of the usage file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save({"records": records}, tmp)
    os.replace(tmp, p)
