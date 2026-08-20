# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy-stream H2D with the PrefetchOffloader event-fork protocol."""

import torch

from vllm.model_executor.hot_cache.units import CacheUnit
from vllm.model_executor.offloader.base import should_pin_memory


class PrefetchEngine:
    """Async H2D onto static GPU buffers."""

    def __init__(self):
        self.copy_stream = torch.cuda.Stream()

    def start_h2d(self, unit: CacheUnit, *, pin_memory: bool) -> None:
        if unit.copy_done is None:
            unit.copy_done = torch.cuda.Event()
        unit.prefetch_in_capture = torch.cuda.is_current_stream_capturing()
        fork = torch.cuda.Event()
        torch.cuda.current_stream().record_event(fork)
        self.copy_stream.wait_event(fork)
        with torch.cuda.stream(self.copy_stream):
            for name, gpu in unit.gpu_buffers.items():
                host = unit.cpu_storage[name]
                if pin_memory and should_pin_memory() and not host.is_pinned():
                    raise AssertionError(
                        f"CPU storage for {name} is not pinned. "
                        "non_blocking=True H2D from pageable memory syncs the "
                        "stream and breaks event-fork capture."
                    )
                gpu.copy_(host, non_blocking=True)
            unit.copy_done.record(self.copy_stream)
        unit.inflight = True
        unit.event_valid_for_eager = not torch.cuda.is_current_stream_capturing()

    def wait(self, unit: CacheUnit) -> None:
        if unit.copy_done is None:
            return
        if torch.cuda.is_current_stream_capturing():
            if not unit.prefetch_in_capture:
                return
            torch.cuda.current_stream().wait_event(unit.copy_done)
            unit.prefetch_in_capture = False
        elif unit.event_valid_for_eager:
            torch.cuda.current_stream().wait_event(unit.copy_done)
        else:
            torch.cuda.current_stream().wait_stream(self.copy_stream)
        unit.inflight = False
        unit.resident = True

    def sync_prev_onload(self) -> None:
        torch.cuda.current_stream().wait_stream(self.copy_stream)

    def join_after_forward(self, units: list[CacheUnit]) -> None:
        for unit in units:
            if unit.prefetch_in_capture and unit.copy_done is not None:
                torch.cuda.current_stream().wait_event(unit.copy_done)
                unit.prefetch_in_capture = False
