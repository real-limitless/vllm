# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration for model weight offloading."""

import warnings
from typing import Literal

from pydantic import Field, model_validator

from vllm.config.utils import config

OffloadBackend = Literal["auto", "uva", "prefetch", "hotcache"]
HotCachePolicy = Literal["lfru", "lru"]
HotCacheGranularity = Literal["layer", "block"]
HotCacheRetain = Literal["largest", "first", "none"]
HotCacheMultiModelMode = Literal["whole", "layerwise", "hybrid"]
HotCacheFallback = Literal["bank", "error"]


@config
class UVAOffloadConfig:
    """Configuration for UVA (Unified Virtual Addressing) CPU offloading.

    Uses zero-copy access from CPU-pinned memory. Simple but requires
    fast CPU-GPU interconnect.
    """

    cpu_offload_gb: float = Field(default=0, ge=0)
    """The space in GiB to offload to CPU, per GPU. Default is 0, which means
    no offloading. Intuitively, this argument can be seen as a virtual way to
    increase the GPU memory size. For example, if you have one 24 GB GPU and
    set this to 10, virtually you can think of it as a 34 GB GPU. Then you can
    load a 13B model with BF16 weight, which requires at least 26GB GPU memory.
    Note that this requires fast CPU-GPU interconnect, as part of the model is
    loaded from CPU memory to GPU memory on the fly in each model forward pass.
    This uses UVA (Unified Virtual Addressing) for zero-copy access.
    """

    cpu_offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for CPU offloading.
    Unmatched parameters are not offloaded. If this set is empty, parameters
    are offloaded non-selectively until the memory limit defined by
    `cpu_offload_gb` is reached.
    Examples:
        - For parameter name "mlp.experts.w2_weight":
            - "experts" or "experts.w2_weight" will match.
            - "expert" or "w2" will NOT match (must be exact segments).
    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    """


@config
class PrefetchOffloadConfig:
    """Configuration for prefetch-based CPU offloading.

    Groups layers and uses async H2D prefetch to hide transfer latency.
    """

    offload_group_size: int = Field(default=0, ge=0)
    """Group every N layers together. Offload last `offload_num_in_group`
    layers of each group. Default is 0 (disabled).
    Example: group_size=8, num_in_group=2 offloads layers 6,7,14,15,22,23,...
    Unlike cpu_offload_gb, this uses explicit async prefetching to hide transfer
    latency.
    """

    offload_num_in_group: int = Field(default=1, ge=1)
    """Number of layers to offload per group.
    Must be <= offload_group_size. Default is 1."""

    offload_prefetch_step: int = Field(default=1, ge=0)
    """Number of layers to prefetch ahead.
    Higher values hide more latency but use more GPU memory. Default is 1."""

    offload_params: set[str] = Field(default_factory=set)
    """The set of parameter name segments to target for prefetch offloading.
    Unmatched parameters are not offloaded. If this set is empty, ALL
    parameters of each offloaded layer are offloaded.
    Uses segment matching: "w13_weight" matches "mlp.experts.w13_weight"
    but not "mlp.experts.w13_weight_scale".
    """


@config
class HotCacheConfig:
    """Configuration for the graph-safe layerwise hot-cache offloader."""

    enabled: bool = False
    """Master switch. Also implied by VLLM_ENABLE_HOT_CACHE_ADAPTER=1
    when offload_backend is auto."""

    auto: bool = True
    """Size hot/warm from free GPU and host RAM. Explicit budget flags win.
    False restores Phase 0 defaults (8 GiB hot / 128 GiB warm).
    Cold spill still requires --hot-cache-cold-dir."""

    hot_budget_gb: float = 0
    """Max VRAM for the cacheable weight working set, GiB.
    0 = auto (device leftover) when auto=True, else Phase 0 default 8 GiB.
    Does not include KV, activations, or pinned trunk."""

    warm_budget_gb: float = 0
    """Max host bytes for WarmStore, GiB. 0 = auto (host * headroom)
    when auto=True, else Phase 0 default 128 GiB. Pin path hard-caps 192 GiB."""

    policy: HotCachePolicy = "lfru"

    granularity: HotCacheGranularity = "layer"
    """layer: one transformer block = one unit.
    block: split attn vs mlp (or attn vs expert-bank)."""

    prefetch_step: int = 1
    """How many upcoming units to H2D on the copy stream."""

    pin_trunk: bool = True
    """Keep attn, norms, router, shared experts, lm_head permanently in VRAM."""

    pin_memory: bool | None = None
    """None = should_pin_memory(). False forces pageable host copies."""

    offload_params: set[str] = Field(default_factory=set)
    """Optional segment whitelist, same matcher as UVA/prefetch.
    Empty = all cacheable units."""

    retain: HotCacheRetain = "largest"
    """How to pick dedicated GPU slots when hot budget < model.
    largest: knapsack biggest units first (default).
    first: retain lowest layer indices.
    none: Phase 1 ring (no dedicated slots)."""

    headroom_ratio: float = 0.75
    """Never plan to use more than this fraction of the allowed device/host budget."""

    enforce_sleep_incompatible: bool = True
    """If True, raise when enable_sleep_mode and hotcache are both on."""

    multi_model: bool = False
    """Serve N same-arch checkpoints from one engine (Phase 2 Tier A)."""

    multi_model_mode: HotCacheMultiModelMode = "whole"
    """whole: promote all cacheable units of the active model.
    layerwise: Phase 1 window on the active model.
    hybrid: whole if the model fits hot_budget, else layerwise.
    Different architectures are unsupported (Tier B)."""

    max_models: int = 4
    """Max warm residents including the default --model."""

    promote_timeout_s: float = 60.0
    """Upper bound for a promote H2D (informational)."""

    min_dwell_ms: float = 50.0
    """Sticky scheduler: stay on a model at least this long before switching."""

    max_dwell_tokens: int | None = None
    """Optional token budget before a sticky switch is allowed."""

    extra_models: dict[str, str] = Field(default_factory=dict)
    """model_id -> checkpoint path for extra same-arch residents."""

    default_model_id: str = ""
    """Id for the already-loaded --model. Empty uses served_model_name."""

    expert_slots: int = 0
    """Compact MoE GPU slots S. 0 = auto from hot_budget / bytes_per_expert."""

    lookahead_n: int = 0
    """Speculative next-layer experts. 0 = off."""

    io_depth: int = 2
    """Outstanding demand H2D copies (WARP default 2)."""

    usage_path: str | None = None
    """Optional usage hotlist path. None disables persistence."""

    cold_dir: str | None = None
    """Optional disk cold spill for compact MoE experts. Dumps warm hosts,
    frees RAM, loads on miss (disk → pin stage → H2D). None disables."""

    wave_on_overflow: bool = True
    """If unique experts U > S, run the layer in waves. Else raise."""

    fallback: HotCacheFallback = "bank"
    """When auto S < top_k*2: use Phase 1 full bank, or raise."""


@config
class OffloadConfig:
    """Configuration for model weight offloading to reduce GPU memory usage."""

    offload_backend: OffloadBackend = "auto"
    """The backend for weight offloading. Options:
    - "auto": Selects based on which sub-config has non-default values
      (hotcache if enabled, prefetch if offload_group_size > 0,
      uva if cpu_offload_gb > 0).
    - "uva": UVA (Unified Virtual Addressing) zero-copy offloading.
    - "prefetch": Async prefetch with group-based layer offloading.
    - "hotcache": Layerwise hot cache with pinned warm store.
    """

    uva: UVAOffloadConfig = Field(default_factory=UVAOffloadConfig)
    """Parameters for UVA offloading backend."""

    prefetch: PrefetchOffloadConfig = Field(default_factory=PrefetchOffloadConfig)
    """Parameters for prefetch offloading backend."""

    hotcache: HotCacheConfig = Field(default_factory=HotCacheConfig)
    """Parameters for hot-cache offloading backend."""

    @model_validator(mode="after")
    def validate_offload_config(self) -> "OffloadConfig":
        """Validate offload configuration constraints."""
        if self.offload_backend == "prefetch" or self.prefetch.offload_group_size > 0:
            if self.prefetch.offload_num_in_group > self.prefetch.offload_group_size:
                raise ValueError(
                    f"offload_num_in_group ({self.prefetch.offload_num_in_group})"
                    f" must be <= offload_group_size"
                    f" ({self.prefetch.offload_group_size})"
                )
            if self.prefetch.offload_prefetch_step < 1:
                raise ValueError(
                    f"offload_prefetch_step"
                    f" ({self.prefetch.offload_prefetch_step})"
                    f" must be >= 1 when prefetch offloading is enabled"
                    f" (offload_group_size > 0)"
                )

        uva_active = self.uva.cpu_offload_gb > 0
        prefetch_active = self.prefetch.offload_group_size > 0
        hot_active = hotcache_is_active(self)

        if hot_active:
            if uva_active or prefetch_active:
                raise ValueError(
                    "Hot-cache is incompatible with --cpu-offload-gb / "
                    "prefetch offload."
                )
            if self.hotcache.prefetch_step < 1:
                raise ValueError(
                    f"hotcache.prefetch_step ({self.hotcache.prefetch_step}) "
                    "must be >= 1 when hot-cache is enabled."
                )
            if self.hotcache.expert_slots < 0:
                raise ValueError("hotcache.expert_slots must be >= 0")
            if self.hotcache.lookahead_n < 0:
                raise ValueError("hotcache.lookahead_n must be >= 0")
            if self.hotcache.io_depth < 1:
                raise ValueError("hotcache.io_depth must be >= 1")
            if not 0 < self.hotcache.headroom_ratio <= 1:
                raise ValueError(
                    f"hotcache.headroom_ratio ({self.hotcache.headroom_ratio}) "
                    "must satisfy 0 < headroom_ratio <= 1."
                )
            if self.hotcache.extra_models:
                self.hotcache.multi_model = True
            if self.hotcache.multi_model and self.hotcache.max_models < 1:
                raise ValueError("hotcache.max_models must be >= 1")
            extra_n = len(self.hotcache.extra_models)
            if extra_n >= self.hotcache.max_models:
                raise ValueError(
                    f"hotcache extra models ({extra_n}) plus the default "
                    f"exceed max_models={self.hotcache.max_models}"
                )
        elif self.offload_backend == "uva" and prefetch_active:
            warnings.warn(
                "Prefetch offload fields are set but offload_backend='uva'. "
                "Prefetch settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "prefetch" and uva_active:
            warnings.warn(
                "UVA offload fields are set but offload_backend='prefetch'. "
                "UVA settings will be ignored.",
                stacklevel=2,
            )
        elif self.offload_backend == "auto" and uva_active and prefetch_active:
            warnings.warn(
                "Both UVA and prefetch offload fields are set with "
                "offload_backend='auto'. Prefetch backend will be selected. "
                "Set offload_backend explicitly to suppress this warning.",
                stacklevel=2,
            )
        return self

    def compute_hash(self) -> str:
        """
        Provide a hash that uniquely identifies all the offload configs.

        All fields are included because PrefetchOffloader patches module
        forwards and inserts custom ops (wait_prefetch, start_prefetch)
        into the computation graph. Changing any offload setting can
        alter which layers are hooked and how prefetch indices are
        computed, so the compilation cache must distinguish them.
        """
        from vllm.config.utils import get_hash_factors, hash_factors

        factors = get_hash_factors(self, ignored_factors=set())
        hash_str = hash_factors(factors)
        return hash_str


def hotcache_is_active(offload_config: OffloadConfig) -> bool:
    """Return True when hot-cache is selected or explicitly enabled."""
    return (
        offload_config.offload_backend == "hotcache" or offload_config.hotcache.enabled
    )


def check_hotcache_sleep_incompatible(
    offload_config: OffloadConfig, enable_sleep_mode: bool
) -> None:
    """Raise if sleep mode is combined with hot-cache (refused until Phase 4)."""
    if (
        hotcache_is_active(offload_config)
        and offload_config.hotcache.enforce_sleep_incompatible
        and enable_sleep_mode
    ):
        raise ValueError(
            "Hot-cache is incompatible with --enable-sleep-mode (Phase 4)."
        )


def parse_hot_cache_model_spec(spec: str) -> tuple[str, str]:
    """Parse ``id=path`` from ``--hot-cache-model``."""
    if "=" not in spec:
        raise ValueError(f"--hot-cache-model expected id=path, got {spec!r}")
    model_id, path = spec.split("=", 1)
    model_id = model_id.strip()
    path = path.strip()
    if not model_id or not path:
        raise ValueError(f"--hot-cache-model expected id=path, got {spec!r}")
    return model_id, path
