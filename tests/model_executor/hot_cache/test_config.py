# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch.nn as nn

import vllm.envs as envs
from vllm.config.offload import (
    HotCacheConfig,
    OffloadConfig,
    PrefetchOffloadConfig,
    UVAOffloadConfig,
    check_hotcache_sleep_incompatible,
    parse_hot_cache_model_spec,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.hot_cache.manager import HotCacheOffloader
from vllm.model_executor.hot_cache.units import CacheUnit, CacheUnitId, UnitKind
from vllm.model_executor.offloader.base import create_offloader
from vllm.utils.argparse_utils import FlexibleArgumentParser


def test_hot_cache_auto_default_on():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--model", "x", "--enable-hot-cache"])
    ea = EngineArgs.from_cli_args(args)
    assert ea.hot_cache_auto is True


def test_hot_cache_no_auto_cli():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        ["--model", "x", "--enable-hot-cache", "--hot-cache-no-auto"]
    )
    ea = EngineArgs.from_cli_args(args)
    assert ea.hot_cache_auto is False


def test_stream_cold_when_auto_and_cold_dir():
    unit = CacheUnit(
        id=CacheUnitId(0, UnitKind.MOE_EXPERTS, "e"),
        module=nn.Linear(2, 2),
        param_names=["w13_weight", "w2_weight"],
        nbytes=8,
    )
    auto_on = HotCacheOffloader(
        HotCacheConfig(enabled=True, cold_dir="/tmp/c", expert_slots=0)
    )
    assert auto_on._should_stream_cold_moe(unit)
    no_auto = HotCacheOffloader(
        HotCacheConfig(enabled=True, auto=False, cold_dir="/tmp/c", expert_slots=0)
    )
    assert not no_auto._should_stream_cold_moe(unit)


def test_stream_cold_skipped_for_quant_experts():
    unit = CacheUnit(
        id=CacheUnitId(0, UnitKind.MOE_EXPERTS, "e"),
        module=nn.Linear(2, 2),
        param_names=["w13_qweight", "w2_qweight", "w13_scales", "w2_scales"],
        nbytes=8,
    )
    off = HotCacheOffloader(
        HotCacheConfig(enabled=True, cold_dir="/tmp/c", expert_slots=8)
    )
    assert not off._should_stream_cold_moe(unit)


def test_enable_hot_cache_cli_sets_fields():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "x",
            "--enable-hot-cache",
            "--hot-cache-budget-gb",
            "8",
            "--hot-cache-prefetch-step",
            "1",
        ]
    )
    ea = EngineArgs.from_cli_args(args)
    assert ea.enable_hot_cache is True
    assert ea.hot_cache_budget_gb == 8
    assert ea.hot_cache_prefetch_step == 1
    assert ea.hot_cache_retain == "largest"
    assert ea.hot_cache_expert_slots == 0
    assert ea.hot_cache_lookahead_n == 0


def test_hot_cache_expert_slots_cli():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "x",
            "--enable-hot-cache",
            "--hot-cache-expert-slots",
            "8",
            "--hot-cache-lookahead-n",
            "0",
            "--hot-cache-fallback",
            "error",
        ]
    )
    ea = EngineArgs.from_cli_args(args)
    assert ea.hot_cache_expert_slots == 8
    assert ea.hot_cache_fallback == "error"


def test_hot_cache_multi_model_cli():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "x",
            "--enable-hot-cache",
            "--hot-cache-multi-model",
            "--hot-cache-max-models",
            "3",
            "--hot-cache-model",
            "llama-b=/tmp/b",
            "--hot-cache-model",
            "llama-c=/tmp/c",
        ]
    )
    ea = EngineArgs.from_cli_args(args)
    assert ea.hot_cache_multi_model is True
    assert ea.hot_cache_max_models == 3
    assert ea.hot_cache_models == ["llama-b=/tmp/b", "llama-c=/tmp/c"]


def test_parse_hot_cache_model_spec():
    assert parse_hot_cache_model_spec("a=/models/a") == ("a", "/models/a")
    with pytest.raises(ValueError, match="id=path"):
        parse_hot_cache_model_spec("nope")


def test_extra_models_enable_multi_and_cap():
    cfg = OffloadConfig(
        hotcache=HotCacheConfig(
            enabled=True,
            extra_models={"b": "/b"},
            max_models=4,
        )
    )
    assert cfg.hotcache.multi_model is True
    with pytest.raises(ValueError, match="max_models"):
        OffloadConfig(
            hotcache=HotCacheConfig(
                enabled=True,
                extra_models={"a": "p", "b": "q", "c": "r", "d": "s"},
                max_models=4,
            )
        )


def test_hot_cache_retain_cli():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "x",
            "--enable-hot-cache",
            "--hot-cache-retain",
            "none",
        ]
    )
    ea = EngineArgs.from_cli_args(args)
    assert ea.hot_cache_retain == "none"


def test_hotcache_plus_uva_raises():
    with pytest.raises(ValueError, match="incompatible"):
        OffloadConfig(
            offload_backend="hotcache",
            hotcache=HotCacheConfig(enabled=True),
            uva=UVAOffloadConfig(cpu_offload_gb=1),
        )


def test_hotcache_plus_prefetch_raises():
    with pytest.raises(ValueError, match="incompatible"):
        OffloadConfig(
            offload_backend="auto",
            hotcache=HotCacheConfig(enabled=True),
            prefetch=PrefetchOffloadConfig(offload_group_size=8),
        )


def test_env_parses(monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_HOT_CACHE_ADAPTER", "1")
    envs.disable_envs_cache()
    try:
        assert envs.VLLM_ENABLE_HOT_CACHE_ADAPTER is True
    finally:
        monkeypatch.delenv("VLLM_ENABLE_HOT_CACHE_ADAPTER", raising=False)
        envs.disable_envs_cache()


def test_factory_returns_hotcache():
    off = create_offloader(
        OffloadConfig(
            offload_backend="hotcache",
            hotcache=HotCacheConfig(enabled=True),
        )
    )
    assert isinstance(off, HotCacheOffloader)


def test_factory_auto_from_enabled():
    off = create_offloader(
        OffloadConfig(
            offload_backend="auto",
            hotcache=HotCacheConfig(enabled=True),
        )
    )
    assert isinstance(off, HotCacheOffloader)


def test_sleep_plus_hotcache_raises():
    with pytest.raises(ValueError, match="sleep"):
        check_hotcache_sleep_incompatible(
            OffloadConfig(hotcache=HotCacheConfig(enabled=True)),
            enable_sleep_mode=True,
        )
