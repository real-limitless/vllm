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

    @property
    def hc_hit_rate(self) -> float:
        total = self.hc_hits + self.hc_misses
        return self.hc_hits / total if total else 0.0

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
