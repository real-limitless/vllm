# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned (or pageable) host copies of cacheable units."""

import torch

from vllm.model_executor.hot_cache.units import CacheUnit, get_param, param_nbytes


class WarmBudgetExceeded(RuntimeError):
    """Raised when a unit does not fit in the warm host budget."""


class WarmStore:
    """Host-side replica of cacheable parameter tensors."""

    def __init__(self, budget_bytes: int, pin: bool):
        self.budget_bytes = budget_bytes
        self.pin = pin
        self._used = 0

    def put(self, unit: CacheUnit) -> None:
        """Allocate host tensors and copy from current param.data."""
        need = 0
        pending: list[tuple[str, torch.Tensor]] = []
        for name in unit.param_names:
            try:
                src = get_param(unit.module, name).data
            except AttributeError:
                continue
            need += param_nbytes(src)
            pending.append((name, src))
        if self._used + need > self.budget_bytes:
            raise WarmBudgetExceeded(
                f"model warm copy would use {self._used + need} bytes, "
                f"exceeds warm budget {self.budget_bytes} bytes."
            )
        for name, src in pending:
            if src.device.type == "cpu" and (not self.pin or src.is_pinned()):
                unit.cpu_storage[name] = src
                continue
            host = torch.empty_strided(
                size=src.size(),
                stride=src.stride(),
                dtype=src.dtype,
                layout=src.layout,
                device="cpu",
                pin_memory=self.pin,
            )
            host.copy_(src)
            unit.cpu_storage[name] = host
        unit.nbytes = need
        self._used += need

    def get(self, unit: CacheUnit, param_name: str) -> torch.Tensor:
        return unit.cpu_storage[param_name]

    def sync_from_param(self, unit: CacheUnit) -> None:
        """Re-copy param.data into the existing host tensors."""
        for name in list(unit.param_names):
            try:
                src = get_param(unit.module, name).data
            except AttributeError:
                unit.cpu_storage.pop(name, None)
                continue
            host = unit.cpu_storage.get(name)
            if (
                host is None
                or host.shape != src.shape
                or host.stride() != src.stride()
                or host.dtype != src.dtype
            ):
                host = torch.empty_strided(
                    size=src.size(),
                    stride=src.stride(),
                    dtype=src.dtype,
                    layout=src.layout,
                    device="cpu",
                    pin_memory=self.pin,
                )
                unit.cpu_storage[name] = host
            if src.data_ptr() != host.data_ptr():
                host.copy_(src)

    def bytes_used(self) -> int:
        return self._used

    def add_bytes(self, nbytes: int) -> None:
        if self._used + nbytes > self.budget_bytes:
            raise WarmBudgetExceeded(
                f"model warm copy would use {self._used + nbytes} bytes, "
                f"exceeds warm budget {self.budget_bytes} bytes."
            )
        self._used += nbytes

    def release_bytes(self, nbytes: int) -> None:
        self._used = max(0, self._used - nbytes)

    @staticmethod
    def clone_host(src: torch.Tensor, pin: bool) -> torch.Tensor:
        host = torch.empty_strided(
            size=src.size(),
            stride=src.stride(),
            dtype=src.dtype,
            layout=src.layout,
            device="cpu",
            pin_memory=pin,
        )
        host.copy_(src)
        return host
