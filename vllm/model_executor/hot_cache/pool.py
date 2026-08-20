# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Static GPU window slots. Phase 1 executes layers in order; slot = L % W."""

import torch

from vllm.logger import init_logger
from vllm.model_executor.hot_cache.units import CacheUnit, param_nbytes

logger = init_logger(__name__)

ParamKey = tuple[str, tuple[int, ...], tuple[int, ...], torch.dtype]


class HotCachePool:
    """Prefetch-style static buffer pool keyed by (name, shape, stride, dtype)."""

    def __init__(
        self,
        units: list[CacheUnit],
        slot_capacity: int,
        device: torch.device,
    ):
        self.slot_capacity = slot_capacity
        self.total_bytes = 0
        self._device = device
        unique: dict[ParamKey, tuple[tuple[int, ...], tuple[int, ...], torch.dtype]]
        unique = {}
        for unit in units:
            for name, tensor in unit.cpu_storage.items():
                shape = tuple(tensor.shape)
                stride = tuple(tensor.stride())
                key = (name, shape, stride, tensor.dtype)
                unique[key] = (shape, stride, tensor.dtype)

        self._buffers: dict[ParamKey, list[torch.Tensor]] = {}
        for key, (shape, stride, dtype) in unique.items():
            slots = []
            nbytes = 0
            for _ in range(slot_capacity):
                buf = torch.empty_strided(
                    size=shape,
                    stride=stride,
                    dtype=dtype,
                    device=device,
                )
                slots.append(buf)
                nbytes = param_nbytes(buf)
                self.total_bytes += nbytes
            self._buffers[key] = slots

        logger.debug(
            "[HotCachePool] %d unique signatures, %d slots, %.4f GB",
            len(unique),
            slot_capacity,
            self.total_bytes / 1e9,
        )

    def buffer(self, name: str, tensor: torch.Tensor, slot_idx: int) -> torch.Tensor:
        key = (name, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
        return self._buffers[key][slot_idx % self.slot_capacity]

    def assign(self, unit: CacheUnit, slot_idx: int) -> dict[str, torch.Tensor]:
        assigned: dict[str, torch.Tensor] = {}
        for name, host in unit.cpu_storage.items():
            assigned[name] = self.buffer(name, host, slot_idx)
        unit.gpu_buffers = assigned
        return assigned
