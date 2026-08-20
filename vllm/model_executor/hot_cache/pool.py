# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dedicated GPU tensors plus a shared stream ring."""

import torch

from vllm.logger import init_logger
from vllm.model_executor.hot_cache.units import CacheUnit, param_nbytes

logger = init_logger(__name__)

ParamKey = tuple[str, tuple[int, ...], tuple[int, ...], torch.dtype]


class HotCachePool:
    """Static buffers: unique tensors for dedicated units, ring for streamers."""

    def __init__(self, device: torch.device):
        self.slot_capacity = 0
        self.total_bytes = 0
        self._device = device
        self._stream_buffers: dict[ParamKey, list[torch.Tensor]] = {}

    def allocate_dedicated(self, unit: CacheUnit) -> dict[str, torch.Tensor]:
        assigned: dict[str, torch.Tensor] = {}
        for name, host in unit.cpu_storage.items():
            buf = torch.empty_strided(
                size=host.size(),
                stride=host.stride(),
                dtype=host.dtype,
                device=self._device,
            )
            assigned[name] = buf
            self.total_bytes += param_nbytes(buf)
        unit.gpu_buffers = assigned
        unit.dedicated = True
        return assigned

    def allocate_stream(self, units: list[CacheUnit], slot_capacity: int) -> None:
        self.slot_capacity = max(slot_capacity, 0)
        if self.slot_capacity == 0 or not units:
            return
        unique: dict[ParamKey, tuple[tuple[int, ...], tuple[int, ...], torch.dtype]]
        unique = {}
        for unit in units:
            for name, tensor in unit.cpu_storage.items():
                shape = tuple(tensor.shape)
                stride = tuple(tensor.stride())
                key = (name, shape, stride, tensor.dtype)
                unique[key] = (shape, stride, tensor.dtype)

        self._stream_buffers = {}
        for key, (shape, stride, dtype) in unique.items():
            slots = []
            for _ in range(self.slot_capacity):
                buf = torch.empty_strided(
                    size=shape,
                    stride=stride,
                    dtype=dtype,
                    device=self._device,
                )
                slots.append(buf)
                self.total_bytes += param_nbytes(buf)
            self._stream_buffers[key] = slots

        logger.debug(
            "[HotCachePool] stream %d signatures, %d slots, dedicated+stream %.4f GB",
            len(unique),
            self.slot_capacity,
            self.total_bytes / 1e9,
        )

    def buffer(self, name: str, tensor: torch.Tensor, slot_idx: int) -> torch.Tensor:
        key = (name, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
        return self._stream_buffers[key][slot_idx % self.slot_capacity]

    def assign_stream(self, unit: CacheUnit, slot_idx: int) -> dict[str, torch.Tensor]:
        assigned: dict[str, torch.Tensor] = {}
        for name, host in unit.cpu_storage.items():
            assigned[name] = self.buffer(name, host, slot_idx)
        unit.gpu_buffers = assigned
        unit.dedicated = False
        return assigned

    def assign(self, unit: CacheUnit, slot_idx: int) -> dict[str, torch.Tensor]:
        return self.assign_stream(unit, slot_idx)
