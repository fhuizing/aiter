# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""moe_dsv41_verify gives the bits of the kernels it replaces.

The DeepSeek-V4.1-Flash TP4 MoE call (MXFP8 x MXFP4, hidden 5120, intermediate 640 with 64
padding, 385 experts, top-7) is run by aiter.fused_moe as served and again with
moe_dsv41_verify enabled, on random weights: at the edges of the row-count ranges the
module treats differently (257-512, 513-1024, 1025-1536, 1537-2048) and just outside
them, for three kinds of routing, and for both formats in which stage 2 stores the route
rows (bf16, and MXFP8 with AITER_FLYDSL_STAGE2_FP8=1).

The reference is the served call and not a torch model: the module replaces the launches
of that call and promises its bits, which is stricter than a tolerance against torch;
op_tests/test_moe_2stage.py checks the served kernels against torch.

    pytest op_tests/flydsl_tests/test_moe_dsv41_verify.py -q
"""

import contextlib
import os
import subprocess
import sys

import pytest
import torch

from aiter.jit.utils.chip_info import get_gfx

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_gfx() != "gfx950",
    reason="the tuned rows that moe_dsv41_verify replaces are gfx950 rows",
)

D, E, TOPK, INTER, PAD = 5120, 385, 7, 640, 64
# the first and last row count of each range the module treats differently
ROWS_TAKEN = (257, 512, 513, 1024, 1025, 1536, 1537, 2048)
ROWS_PASSED_ON = (256, 2049)
# popularity skew of the routed experts: nearly all touched, as on verify steps, few
SKEWS = (0.0, 0.5526, 3.0)
# the route rows of stage 2: bf16, or MXFP8 (AITER_FLYDSL_STAGE2_FP8=1)
ROUTE_ROWS = ("bf16", "fp8")
# the stage-1 FP8 rule of the served build, which the module takes over
EXACT_ENV = {
    "AITER_MOE_S1_FP8_EXACT": "1",
    "AITER_MOE_S1_FP8_EXACT_KEYS": "32/2/1,32/3/4,64/3/1",
}


def _weights():
    import aiter
    from aiter import QuantType, dtypes
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    torch.manual_seed(0)
    w1 = torch.randn((E, 2 * INTER, D), dtype=torch.bfloat16, device="cuda") / 10
    w2 = torch.randn((E, D, INTER), dtype=torch.bfloat16, device="cuda") / 10
    w1[:, INTER - PAD : INTER, :] = 0
    w1[:, 2 * INTER - PAD :, :] = 0
    w2[:, :, INTER - PAD :] = 0
    quantize = aiter.get_torch_quant(QuantType.per_1x32)
    w1q, w1s = quantize(w1, quant_dtype=dtypes.fp4x2)
    w2q, w2s = quantize(w2, quant_dtype=dtypes.fp4x2)
    del w1, w2
    return (
        shuffle_weight_a16w4(w1q.view(E, 2 * INTER, D // 2), 16, True),
        shuffle_weight_a16w4(w2q.view(E, D, INTER // 2), 16, False),
        shuffle_scale_a16w4(w1s, E, True),
        shuffle_scale_a16w4(w2s, E, False),
    )


def _routing(rows, seed, skew):
    """6 routed experts per row with a popularity skew, plus the shared expert."""
    generator = torch.Generator(device="cpu").manual_seed(7919 * seed + rows)
    # on the CPU whatever the default device is: another test file of the session may
    # have set it to cuda
    popularity = torch.randn((E - 1,), generator=generator, device="cpu")
    score = (
        torch.randn((rows, E - 1), generator=generator, device="cpu")
        + skew * popularity
    )
    weights, ids = torch.topk(torch.softmax(score, -1), TOPK - 1, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    ids = torch.cat(
        [ids, torch.full((rows, 1), E - 1, dtype=ids.dtype, device="cpu")], 1
    )
    weights = torch.cat([weights, torch.ones((rows, 1), device="cpu")], 1)
    return weights.float().contiguous().cuda(), ids.to(torch.int32).contiguous().cuda()


def _call(weights, x, topk_weights, topk_ids):
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode

    w1, w2, w1_scale, w2_scale = weights
    return fused_moe(
        x,
        w1,
        w2,
        topk_weights,
        topk_ids,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        intermediate_pad=PAD,
        hidden_pad=0,
        gate_mode=GateMode.INTERLEAVE.value,
        quant_dtype_a=dtypes.fp8,
    )


@contextlib.contextmanager
def _route_rows(rows_format):
    """fused_moe reads AITER_FLYDSL_STAGE2_FP8 on every call."""
    before = os.environ.get("AITER_FLYDSL_STAGE2_FP8")
    os.environ["AITER_FLYDSL_STAGE2_FP8"] = "1" if rows_format == "fp8" else "0"
    try:
        yield
    finally:
        if before is None:
            del os.environ["AITER_FLYDSL_STAGE2_FP8"]
        else:
            os.environ["AITER_FLYDSL_STAGE2_FP8"] = before


def _poison(like):
    """Leave a freed block of NaN where the next output of this size is allocated, so
    that a kernel which writes nothing cannot pass on the bits of the call before it."""
    block = torch.full_like(like, float("nan"))
    del block


def _compare(weights, rows, skew, seed, verify, rows_format="bf16"):
    with _route_rows(rows_format):
        return _compare_calls(weights, rows, skew, seed, verify)


def _compare_calls(weights, rows, skew, seed, verify):
    """(launches made by the module, whether the output bits are those of the served call,
    whether a CUDA graph of the call with the module gives them too, whether the served
    call repeats its own bits).

    Below 257 rows this shape has no tuned row and aiter's default stage 2 adds into the
    output, so two served calls differ by a bf16 step in some elements. Where the served
    call does not repeat its own bits, "same" means no further than the served calls are
    from each other."""
    torch.manual_seed(1000003 * seed + rows)
    x = torch.randn((rows, D), dtype=torch.bfloat16, device="cuda")
    topk_weights, topk_ids = _routing(rows, seed, skew)
    served = _call(weights, x, topk_weights, topk_ids).clone()
    spread = max(
        float(
            (_call(weights, x, topk_weights, topk_ids).float() - served.float())
            .abs()
            .max()
        )
        for _ in range(4)
    )

    def same(out):
        if spread == 0:
            return bool(torch.equal(out, served))
        return float((out.float() - served.float()).abs().max()) <= 2 * spread

    before = verify.stats()["launched"]
    with verify.enabled():
        _poison(served)
        new = _call(weights, x, topk_weights, topk_ids).clone()
        _poison(served)
        again = _call(weights, x, topk_weights, topk_ids).clone()
        launched = verify.stats()["launched"] - before
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = _call(weights, x, topk_weights, topk_ids)
        graph_out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        in_graph = same(graph_out)
    return launched, same(new) and same(again), in_graph, spread == 0


@pytest.fixture(scope="module")
def weights():
    return _weights()


@pytest.mark.parametrize("rows_format", ROUTE_ROWS)
@pytest.mark.parametrize("rows", ROWS_TAKEN)
def test_same_bits(weights, rows, rows_format):
    from aiter.ops.flydsl.kernels import moe_dsv41_verify as verify

    for skew in SKEWS:
        launched, same, in_graph, repeats = _compare(
            weights, rows, skew, 1, verify, rows_format
        )
        assert repeats, (rows, skew)
        assert launched == 2, (rows, skew, launched)
        assert same and in_graph, (rows, skew, same, in_graph)
        assert verify.workspace_clean(), (rows, skew)


@pytest.mark.parametrize("rows_format", ROUTE_ROWS)
@pytest.mark.parametrize("rows", ROWS_PASSED_ON)
def test_other_rows_are_passed_on(weights, rows, rows_format):
    from aiter.ops.flydsl.kernels import moe_dsv41_verify as verify

    launched, same, in_graph, _ = _compare(
        weights, rows, SKEWS[1], 1, verify, rows_format
    )
    assert launched == 0, (rows, launched)
    assert same and in_graph, (rows, same, in_graph)


def test_a_call_that_raises_holds_nothing(weights, monkeypatch):
    """The module holds the stage-1 launch of a call until its reduction. A call that
    raises in between must drop it: its buffers are gone, and the next call would launch
    it into them."""
    from aiter.ops.flydsl.kernels import moe_dsv41_verify as verify
    from aiter.ops.flydsl.kernels import mxmoe_dispatcher

    rows = 768
    torch.manual_seed(rows)
    x = torch.randn((rows, D), dtype=torch.bfloat16, device="cuda")
    topk_weights, topk_ids = _routing(rows, 1, SKEWS[1])
    with _route_rows("fp8"):
        served = _call(weights, x, topk_weights, topk_ids).clone()
        with verify.enabled():

            def stage2_fails(*args, **kwargs):
                raise RuntimeError("stage 2 fails")

            with monkeypatch.context() as patch:
                patch.setattr(mxmoe_dispatcher, "run_compiled", stage2_fails)
                with pytest.raises(RuntimeError, match="stage 2 fails"):
                    _call(weights, x, topk_weights, topk_ids)
            assert not verify.stats()["holding"]
            before = verify.stats()
            out = _call(weights, x, topk_weights, topk_ids)
            after = verify.stats()
    assert after["launched"] == before["launched"] + 1
    assert after["passed_on"] == before["passed_on"]
    assert torch.equal(out, served)


def _other_rule_main():
    """In a process of its own, with the other stage-1 FP8 rule than this process has:
    the module takes the served rule over, so it launches and gives the served bits."""
    from aiter.ops.flydsl.kernels import moe_dsv41_verify as verify

    weights = _weights()
    for rows in (384, 768, 1536):
        launched, same, in_graph, repeats = _compare(
            weights, rows, SKEWS[1], 1, verify, "fp8"
        )
        assert repeats and launched == 2 and same and in_graph, (
            rows,
            repeats,
            launched,
            same,
            in_graph,
        )


def test_the_served_fp8_rule_is_taken_over():
    """A stage-1 build keeps the FP8 rule it was made with for the life of the process,
    so the other rule runs in a process of its own."""
    env = dict(os.environ)
    if env.get("AITER_MOE_S1_FP8_EXACT") == "1":
        for name in EXACT_ENV:
            env.pop(name, None)
    else:
        env.update(EXACT_ENV)
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), "--other-rule"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


if __name__ == "__main__":
    if sys.argv[1:] == ["--other-rule"]:
        _other_rule_main()
    else:
        raise SystemExit(pytest.main([__file__, "-q", *sys.argv[1:]]))
