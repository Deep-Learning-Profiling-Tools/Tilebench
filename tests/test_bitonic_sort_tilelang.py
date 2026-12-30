"""bitonic_sort TileLang: pad_kernel is not tuned and always launches with the
fixed _PAD_BLOCK / _PAD_THREADS, in the default path, the autotune path and when
a profiler harness replays a winner into _DEFAULT_CONFIG; only
bitonic_step_kernel takes the winner. The Triton counterpart is
test_bitonic_sort_pad_block.py.
"""
import contextlib
import importlib

import pytest
import torch

from tilebench.profiling.replay import apply_winner

OP = "tilebench.benchmarks.operators.bitonic_sort"
PAD = {"BLOCK": 1024, "threads": 128}
# formal MI300X autotune winners of the sweep-max case, fp16 and fp32
WINNERS = [{"BLOCK": 512, "threads": 256}, {"BLOCK": 4096, "threads": 256}]


@pytest.fixture
def impl():
    mod = importlib.reload(importlib.import_module(f"{OP}.impl_tilelang"))
    yield mod
    importlib.reload(mod)                         # later tests see the pristine defaults


def launches(mod, monkeypatch, autotune=False):
    """Run with both kernels replaced by recorders (no GPU needed):
    [(kernel, config it was launched with)], the step kernel once per launch."""
    calls = []

    def step_factory(M, dtype, **cfg):
        def launch(work, k, j):
            calls.append(("step", cfg))
        launch.config = {"BLOCK": 2048, "threads": 64}
        return launch

    monkeypatch.setattr(mod, "pad_kernel", lambda *a, **cfg: calls.append(("pad", cfg)))
    monkeypatch.setattr(mod, "bitonic_step_kernel", step_factory)
    monkeypatch.setattr(mod, "set_autotune_inputs", lambda *a: contextlib.nullcontext())
    data = torch.zeros(3000)                      # M = 4096: 1 pad and 12 * 13 / 2 steps
    mod.run(data, data.numel(), autotune=autotune)
    assert [c[0] for c in calls] == ["pad"] + ["step"] * 78
    return calls[0][1], [c[1] for c in calls[1:]]


def test_pad_config_is_the_builtin_default(impl):
    assert {"BLOCK": impl._PAD_BLOCK, "threads": impl._PAD_THREADS} == PAD == impl._DEFAULT_CONFIG


@pytest.mark.parametrize("winner", WINNERS)
def test_replayed_winner_changes_only_the_step_kernel(impl, monkeypatch, winner):
    apply_winner(impl, dict(winner), torch.float32, strict=True)
    pad, steps = launches(impl, monkeypatch)
    assert pad == PAD
    assert all(s == winner for s in steps)


def test_default_and_autotune_paths_keep_their_launches(impl, monkeypatch):
    pad, steps = launches(impl, monkeypatch)
    assert pad == PAD and all(s == PAD for s in steps)
    pad, steps = launches(impl, monkeypatch, autotune=True)
    assert pad == PAD and all(s == {} for s in steps)      # the tuner picks the step config
    assert impl.get_last_config() == {"BLOCK": 2048, "threads": 64}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("winner", [None, *WINNERS])
def test_bitonic_sort_stays_correct(impl, dtype, winner):
    if winner:
        apply_winner(impl, dict(winner), dtype, strict=True)
    data = torch.randn(100_000, device="cuda", dtype=dtype)
    assert torch.equal(impl.run(data, data.numel()), torch.sort(data).values)
