# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hot-cache correctness vs no-offload baseline."""

from ..utils import compare_two_settings

_HC = [
    "--enable-hot-cache",
    "--hot-cache-budget-gb",
    "1",
    "--hot-cache-prefetch-step",
    "1",
]


def test_hot_cache_llama():
    compare_two_settings(
        "meta-llama/Llama-3.2-1B-Instruct",
        _HC,
        [],
    )


def test_hot_cache_llama_eager():
    compare_two_settings(
        "meta-llama/Llama-3.2-1B-Instruct",
        [*_HC, "--enforce-eager"],
        ["--enforce-eager"],
    )


def test_hot_cache_llama_mlp_only():
    compare_two_settings(
        "meta-llama/Llama-3.2-1B-Instruct",
        [
            *_HC,
            "--hot-cache-params",
            "gate_up_proj",
            "down_proj",
        ],
        [],
    )


def test_hot_cache_tiny_mixtral():
    compare_two_settings(
        "TitanML/tiny-mixtral",
        _HC,
        [],
    )


def test_hot_cache_tiny_mixtral_compact_min():
    compare_two_settings(
        "TitanML/tiny-mixtral",
        [*_HC, "--hot-cache-expert-slots", "4", "--enforce-eager"],
        ["--enforce-eager"],
    )


def test_hot_cache_tiny_mixtral_compact_graphs():
    compare_two_settings(
        "TitanML/tiny-mixtral",
        [*_HC, "--hot-cache-expert-slots", "8"],
        [],
    )


def test_hot_cache_tiny_mixtral_compact_cold_spill(tmp_path):
    """Compact MoE with cold spill: experts on disk, not warm RAM; text match."""
    cold = str(tmp_path / "hc_cold")
    compare_two_settings(
        "TitanML/tiny-mixtral",
        [
            *_HC,
            "--hot-cache-expert-slots",
            "4",
            "--hot-cache-cold-dir",
            cold,
            "--enforce-eager",
        ],
        ["--enforce-eager"],
    )


_AWQ = [
    "--quantization",
    "awq",
    "--dtype",
    "half",
    "--enforce-eager",
]


def test_hot_cache_tinyllama_awq():
    compare_two_settings(
        "TheBloke/TinyLlama-1.1B-Chat-v0.3-AWQ",
        [*_HC, *_AWQ],
        _AWQ,
    )


def test_hot_cache_tiny_mixtral_awq_bank():
    compare_two_settings(
        "TitanML/tiny-mixtral-AWQ-4bit",
        [*_HC, *_AWQ],
        _AWQ,
    )
