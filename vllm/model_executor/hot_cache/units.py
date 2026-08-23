# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache units and module classification."""

import enum
from collections.abc import Iterable
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from vllm.config.offload import HotCacheGranularity

_MOE_EXPERT_LEAVES = frozenset(
    {
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "w13_weight_zp",
        "w2_weight_zp",
    }
)


class UnitKind(enum.Enum):
    TRUNK = "trunk"
    DENSE_LAYER = "dense_layer"
    DENSE_ATTN = "dense_attn"
    DENSE_MLP = "dense_mlp"
    MOE_EXPERTS = "moe_experts"


@dataclass(frozen=True)
class CacheUnitId:
    layer_idx: int
    kind: UnitKind
    name: str
    model_id: str = ""

    @property
    def key(self) -> tuple[str, int, str]:
        return (self.model_id, self.layer_idx, self.kind.value)


@dataclass
class CacheUnit:
    id: CacheUnitId
    module: nn.Module
    param_names: list[str]
    nbytes: int = 0
    cpu_storage: dict[str, torch.Tensor] = field(default_factory=dict)
    gpu_buffers: dict[str, torch.Tensor] = field(default_factory=dict)
    copy_done: torch.cuda.Event | None = None
    inflight: bool = False
    resident: bool = False
    prefetch_in_capture: bool = False
    event_valid_for_eager: bool = False
    dedicated: bool = False
    # Stream-to-cold (NVMe): expert banks never fully resident in RAM.
    stream_cold: bool = False
    cold_spilled: bool = False
    # name -> (shape, dtype)
    cold_shapes: dict[str, tuple[tuple[int, ...], torch.dtype]] = field(
        default_factory=dict
    )


def segment_match(name: str, token: str) -> bool:
    """Exact dotted-segment match used by UVA/prefetch offload_params."""
    return f".{token}." in f".{name}."


def is_shared_expert_param(name: str) -> bool:
    return segment_match(name, "shared_experts") or segment_match(name, "shared_expert")


def is_moe_expert_param(name: str) -> bool:
    if is_shared_expert_param(name):
        return False
    if segment_match(name, "experts"):
        return True
    return name.rsplit(".", 1)[-1] in _MOE_EXPERT_LEAVES


def is_attn_param(name: str) -> bool:
    return segment_match(name, "self_attn") or segment_match(name, "attn")


def matches_offload_params(name: str, offload_params: Iterable[str]) -> bool:
    return any(segment_match(name, token) for token in offload_params)


def get_param(module: nn.Module, name: str) -> nn.Parameter:
    obj: nn.Module | nn.Parameter = module
    for attr in name.split("."):
        obj = getattr(obj, attr)
    return obj  # type: ignore[return-value]


def param_nbytes(param: torch.Tensor) -> int:
    return param.numel() * param.element_size()


def _make_unit(
    layer_idx: int,
    kind: UnitKind,
    name: str,
    module: nn.Module,
    param_names: list[str],
) -> CacheUnit:
    nbytes = 0
    for pname in param_names:
        try:
            nbytes += param_nbytes(get_param(module, pname))
        except AttributeError:
            continue
    return CacheUnit(
        id=CacheUnitId(layer_idx=layer_idx, kind=kind, name=name),
        module=module,
        param_names=list(param_names),
        nbytes=nbytes,
    )


def classify_module(
    module: nn.Module,
    layer_idx: int,
    *,
    granularity: HotCacheGranularity = "layer",
    pin_trunk: bool = True,
    offload_params: set[str] | None = None,
) -> list[CacheUnit]:
    """Classify one layer module into trunk and cacheable units."""
    names = [n for n, _ in module.named_parameters()]
    if not names:
        return []

    whitelist = offload_params or set()

    def is_cacheable(name: str) -> bool:
        if not whitelist:
            return True
        return matches_offload_params(name, whitelist)

    units: list[CacheUnit] = []
    prefix = f"layers.{layer_idx}"
    moe = any(
        (
            segment_match(n, "experts")
            or n.endswith("w13_weight")
            or n.endswith("w2_weight")
        )
        and not is_shared_expert_param(n)
        for n in names
    )

    if moe:
        expert_names = [n for n in names if is_moe_expert_param(n) and is_cacheable(n)]
        other_names = [n for n in names if n not in expert_names]
        if pin_trunk and other_names:
            units.append(
                _make_unit(
                    layer_idx,
                    UnitKind.TRUNK,
                    f"{prefix}.trunk",
                    module,
                    other_names,
                )
            )
        elif not pin_trunk and other_names:
            if granularity == "block":
                attn = [n for n in other_names if is_attn_param(n)]
                rest = [n for n in other_names if n not in attn]
                if attn:
                    units.append(
                        _make_unit(
                            layer_idx,
                            UnitKind.DENSE_ATTN,
                            f"{prefix}.attn",
                            module,
                            attn,
                        )
                    )
                if rest:
                    units.append(
                        _make_unit(
                            layer_idx, UnitKind.DENSE_MLP, f"{prefix}.ffn", module, rest
                        )
                    )
            else:
                units.append(
                    _make_unit(
                        layer_idx,
                        UnitKind.DENSE_LAYER,
                        f"{prefix}.dense",
                        module,
                        other_names,
                    )
                )
        if expert_names:
            units.append(
                _make_unit(
                    layer_idx,
                    UnitKind.MOE_EXPERTS,
                    f"{prefix}.mlp",
                    module,
                    expert_names,
                )
            )
        return units

    cacheable = [n for n in names if is_cacheable(n)]
    trunk_names = [n for n in names if n not in cacheable]
    if granularity == "layer":
        if cacheable:
            units.append(
                _make_unit(layer_idx, UnitKind.DENSE_LAYER, prefix, module, cacheable)
            )
        if trunk_names:
            units.append(
                _make_unit(
                    layer_idx, UnitKind.TRUNK, f"{prefix}.trunk", module, trunk_names
                )
            )
        return units

    attn = [n for n in cacheable if is_attn_param(n)]
    mlp = [n for n in cacheable if n not in attn]
    if pin_trunk:
        trunk_names = trunk_names + attn
        attn = []
    if attn:
        units.append(
            _make_unit(layer_idx, UnitKind.DENSE_ATTN, f"{prefix}.attn", module, attn)
        )
    if mlp:
        units.append(
            _make_unit(layer_idx, UnitKind.DENSE_MLP, f"{prefix}.mlp", module, mlp)
        )
    if trunk_names:
        units.append(
            _make_unit(
                layer_idx,
                UnitKind.TRUNK,
                f"{prefix}.trunk",
                module,
                trunk_names,
            )
        )
    return units
