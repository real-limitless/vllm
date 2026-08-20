# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Forward wrap using existing wait_prefetch / start_prefetch custom ops."""

from collections.abc import Callable

import torch
import torch.nn as nn

import vllm.model_executor.offloader.prefetch_ops  # noqa: F401


def install_layer_hooks(
    module: nn.Module,
    wait_idx: int,
    next_idx_fn: Callable[[], int],
) -> None:
    """Replace module.forward with wait / compute / start_prefetch."""
    original_forward = module.forward

    def forward(*args, **kwargs):
        module.forward = original_forward
        input_tensor = args[0] if args else kwargs.get("hidden_states")
        torch.ops.vllm.wait_prefetch(input_tensor, wait_idx)
        output = original_forward(*args, **kwargs)
        next_idx = next_idx_fn()
        if isinstance(output, tuple):
            torch.ops.vllm.start_prefetch(output[0], next_idx)
        else:
            torch.ops.vllm.start_prefetch(output, next_idx)
        module.forward = forward
        return output

    module.forward = forward
