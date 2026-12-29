"""TileLang on CDNA3 (MI300X): legal default configs and the fp32 GEMM dtype.
The architecture is mocked, so the tests run on any host; the NVIDIA paths and
the autotune candidates stay unchanged."""
import importlib

import pytest
import tilelang.language as T

from tilebench import hardware

OPS = "tilebench.benchmarks.operators"


@pytest.fixture
def load(monkeypatch):
    """Re-import an operator under a mocked architecture, then restore it."""
    loaded = []

    def _load(op, arch):
        monkeypatch.setattr(hardware, "detect_arch", lambda: arch)
        mod = importlib.reload(importlib.import_module(f"{OPS}.{op}.impl_tilelang"))
        loaded.append(mod)
        return mod
    yield _load
    monkeypatch.undo()
    for mod in loaded:
        importlib.reload(mod)


@pytest.mark.parametrize("op", ["matmul_fp32_fp16_fp8", "streamk_matmul", "linear_self_attention"])
@pytest.mark.parametrize("arch, expected", [("blackwell", T.tfloat32), ("hopper", T.tfloat32), ("cdna3", "float32")])
def test_fp32_gemm_dtype(load, op, arch, expected):
    assert load(op, arch)._FP32_GEMM_DTYPE == expected


@pytest.mark.parametrize("arch", ["blackwell", "hopper", None])
def test_flash_attention_keeps_the_original_default(load, arch):
    mod = load("flash_attention", arch)
    assert mod._default_config() is mod._DEFAULT_CONFIG == {"BLOCK_M": 128, "BLOCK_N": 64, "threads": 256}


def test_flash_attention_cdna3_default_is_a_candidate_and_never_overrides_a_replayed_winner(load):
    mod = load("flash_attention", "cdna3")
    assert mod._default_config() == {"BLOCK_M": 128, "BLOCK_N": 32, "threads": 256}
    assert mod._default_config() in mod.flash_attention_configs()
    mod._DEFAULT_CONFIG = {"BLOCK_M": 64, "BLOCK_N": 32, "threads": 128}      # what the replay installs
    assert mod._default_config() == {"BLOCK_M": 64, "BLOCK_N": 32, "threads": 128}


@pytest.mark.parametrize("arch, limited", [("blackwell", False), ("hopper", False), ("cdna3", True)])
def test_interleave_limits_int8_lanes_only_on_cdna3(load, arch, limited):
    assert load("interleave", arch)._LIMIT_INT8_LANES is limited
