# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

import vllm.envs as envs
from vllm.config.offload import (
    HotCacheConfig,
    OffloadConfig,
    PrefetchOffloadConfig,
    UVAOffloadConfig,
    check_hotcache_sleep_incompatible,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.model_executor.hot_cache.manager import HotCacheOffloader
from vllm.model_executor.offloader.base import create_offloader
from vllm.utils.argparse_utils import FlexibleArgumentParser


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
