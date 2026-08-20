# Hot cache (experimental)

Graph-safe layerwise weight cache. Full processed weights live in a pinned
**warm** host store; a budgeted window of layers (or MoE expert banks) stays
in VRAM and is prefetched on a copy stream.

## Enable

```bash
source ~/.config/vllm-mod-hf.env   # gated models only; host-local
export CUDA_VISIBLE_DEVICES=1      # T4
vllm serve $MODEL --dtype half \
  --enable-hot-cache \
  --hot-cache-budget-gb 8 \
  --hot-cache-warm-budget-gb 128
```

Or `VLLM_ENABLE_HOT_CACHE_ADAPTER=1` with `--offload-backend auto`.

Phase 0 on this box: `hot=8`, `warm=128` (not 0.75×RAM). Decode H2D hide ≈ 1%
at 5.75 GB/s pinned; reuse matters more than a wider window.

## Incompatible

UVA (`--cpu-offload-gb`), prefetch offload, and `--enable-sleep-mode`
(until Phase 4). Combining any of these with hot-cache raises.

## Flags

| Flag | Meaning |
|---|---|
| `--enable-hot-cache` | Master switch |
| `--hot-cache-budget-gb` | VRAM working set (0 = auto → 8 GiB) |
| `--hot-cache-warm-budget-gb` | Pinned host cap (0 = auto → 128 GiB, hard 192) |
| `--hot-cache-policy` | `lfru` (default) or `lru` |
| `--hot-cache-granularity` | `layer` or `block` |
| `--hot-cache-prefetch-step` | Upcoming units to H2D |
| `--hot-cache-pin-trunk` | Keep attn / router / shared experts on GPU |
| `--hot-cache-params` | Segment whitelist (`gate_up_proj`, `experts`, …) |
| `--hot-cache-expert-slots` | Compact MoE GPU slots S (0 = Phase 1 full bank) |
| `--hot-cache-lookahead-n` | Speculative next-layer experts (0 = off) |
| `--hot-cache-io-depth` | Outstanding demand H2D (default 2) |
| `--hot-cache-fallback` | `bank` (default) or `error` if compact cannot run |
