# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass
class HotCacheMetrics:
    hc_hits: int = 0
    hc_misses: int = 0
    hc_spec_bytes: int = 0
    hc_h2d_bytes: int = 0
    hc_evictions: int = 0
    hc_wait_ms: float = 0.0
    hc_dedicated: int = 0
    hc_stream_h2d_bytes: int = 0
    hc_promotes: int = 0
    hc_promote_ms: float = 0.0
    hc_promote_bytes: int = 0
    hc_active_model: str = ""
    hc_warm_models: int = 0
    hc_warm_bytes: int = 0
    hc_kv_discards_on_switch: int = 0
    hc_expert_hits: int = 0
    hc_expert_misses: int = 0
    hc_spec_issued: int = 0
    hc_expert_waves: int = 0
    hc_h2d_expert_ms: float = 0.0
    hc_unique_experts_prefill: int = 0
    hc_compact_slots: int = 0
    hc_hits_cold_pagecache: int = 0
    hc_cold_spill_bytes: int = 0
    hc_cold_loads: int = 0
    hc_cold_load_ms: float = 0.0

    @property
    def hc_hit_rate(self) -> float:
        total = self.hc_hits + self.hc_misses
        return self.hc_hits / total if total else 0.0

    @property
    def hc_expert_hit_rate(self) -> float:
        total = self.hc_expert_hits + self.hc_expert_misses
        return self.hc_expert_hits / total if total else 0.0

    def merge_expert(self, other: object) -> None:
        self.hc_expert_hits = getattr(other, "hc_expert_hits", 0)
        self.hc_expert_misses = getattr(other, "hc_expert_misses", 0)
        self.hc_spec_issued = getattr(other, "hc_spec_issued", 0)
        self.hc_spec_bytes = getattr(other, "hc_spec_bytes", self.hc_spec_bytes)
        self.hc_expert_waves = getattr(other, "hc_expert_waves", 0)
        self.hc_h2d_expert_ms = getattr(other, "hc_h2d_expert_ms", 0.0)
        self.hc_unique_experts_prefill = getattr(other, "hc_unique_experts_prefill", 0)
        cold_hits = getattr(other, "hc_hits_cold_pagecache", 0)
        self.hc_hits_cold_pagecache = cold_hits
        self.hc_cold_loads = cold_hits
        self.hc_cold_spill_bytes = getattr(
            other, "cold_spill_bytes", self.hc_cold_spill_bytes
        )

    def as_dict(self) -> dict[str, float | int]:
        return {
            "hc_hits": self.hc_hits,
            "hc_misses": self.hc_misses,
            "hc_spec_bytes": self.hc_spec_bytes,
            "hc_h2d_bytes": self.hc_h2d_bytes,
            "hc_evictions": self.hc_evictions,
            "hc_wait_ms": self.hc_wait_ms,
            "hc_hit_rate": self.hc_hit_rate,
            "hc_dedicated": self.hc_dedicated,
            "hc_stream_h2d_bytes": self.hc_stream_h2d_bytes,
            "hc_promotes": self.hc_promotes,
            "hc_promote_ms": self.hc_promote_ms,
            "hc_promote_bytes": self.hc_promote_bytes,
            "hc_active_model": self.hc_active_model,
            "hc_warm_models": self.hc_warm_models,
            "hc_warm_bytes": self.hc_warm_bytes,
            "hc_kv_discards_on_switch": self.hc_kv_discards_on_switch,
            "hc_expert_hits": self.hc_expert_hits,
            "hc_expert_misses": self.hc_expert_misses,
            "hc_expert_hit_rate": self.hc_expert_hit_rate,
            "hc_spec_issued": self.hc_spec_issued,
            "hc_expert_waves": self.hc_expert_waves,
            "hc_h2d_expert_ms": self.hc_h2d_expert_ms,
            "hc_unique_experts_prefill": self.hc_unique_experts_prefill,
            "hc_compact_slots": self.hc_compact_slots,
            "hc_hits_cold_pagecache": self.hc_hits_cold_pagecache,
            "hc_cold_spill_bytes": self.hc_cold_spill_bytes,
            "hc_cold_loads": self.hc_cold_loads,
            "hc_cold_load_ms": self.hc_cold_load_ms,
        }

    def log(self) -> None:
        logger.info(
            "[HotCache] hits=%d misses=%d hit_rate=%.3f h2d_bytes=%d "
            "stream_h2d=%d dedicated=%d evictions=%d promotes=%d "
            "promote_ms=%.1f active=%s warm=%d",
            self.hc_hits,
            self.hc_misses,
            self.hc_hit_rate,
            self.hc_h2d_bytes,
            self.hc_stream_h2d_bytes,
            self.hc_dedicated,
            self.hc_evictions,
            self.hc_promotes,
            self.hc_promote_ms,
            self.hc_active_model,
            self.hc_warm_models,
        )
