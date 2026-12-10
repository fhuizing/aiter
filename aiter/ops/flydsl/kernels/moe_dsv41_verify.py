# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors
"""MoE expert kernels of DeepSeek-V4.1-Flash (TP4: MXFP8 activations x MXFP4 weights, hidden
5120, intermediate 640 with 64 padding, 385 experts, top-7) for calls of 257 to 2,048 rows,
the verify steps of DSpark.

The kernels are those of mixed_moe_gemm_2stage_common.py (stage 1), moe_fused_s12.py (stage 1
and stage 2 in one launch, up to 512 rows), mxmoe_dispatcher.py (stage 2) and moe_reduce.py
(reduction), as of aiter main 07e6e264d, with the changes below. Stage 2 stores a route row
as bf16, or as MXFP8 with AITER_FLYDSL_STAGE2_FP8=1 (5,120 FP8 values and 160 e8m0
scales, the route weight applied by the reduction); both are taken.

- stage 2 (both paths): every K tile of the activations has its own LDS slot, so there is
  no barrier between K steps. In the one-launch kernel its tiles are 512 columns wide.
  Two-launch path only: each XCD runs whole sort blocks with all their output tiles; rows
  of padding read past the end of the activations (zeros, no memory request); a 64-row
  tile whose upper half is padding skips that half;
- stage 2 (both paths, bf16 route rows only): an epilogue that loads one route weight and
  one id per lane before the last K step and stores the route values 16 bytes at a time.
  MXFP8 route rows go through the epilogue of mxmoe_gemm_v2.py unchanged;
- stage 1 (both paths): weight loads two K tiles ahead; rows of padding read past the end
  of the activations. Two-launch path only: a third LDS buffer for the activations, the
  first barrier waits for the activations only, and above 1,024 rows a block whose upper
  half is padding skips that half;
- reduction: workgroups of 640 threads; with bf16 route rows, loads and stores with the
  nt bit.
- cache policy, by row-count range (part 5, the _BY_CASE values; _case names the range
  of a call): up to 512 rows, nt loads of the stage-2 weights and weight scales in the
  one-launch kernel and a stage-2 tile order that keeps the blocks of an expert on one
  XCD; from 513 to 1,536 rows, nt stage-2 weight loads on the last block of an expert,
  kernel arguments preloaded, and from 1,025 rows an XCD chunk in stage 1. Above 1,536
  rows none of these is on: they gain nothing there.

Each change is an argument of a builder that defaults to what the file it comes from does;
part 5 chooses them. The output has the bits of the kernels this file replaces on every
case checked (op_tests/flydsl_tests/test_moe_dsv41_verify.py).

Limits: one stream per device (the one-launch kernel has one workspace per device, as
moe_fused_s12). A matching stage-1 launch is held until the reduction launch of its call,
and only inside a fused_moe_2stages call: a call that raises drops what it held.

Use: AITER_MOE_DSV41_VERIFY=1 in the environment, or `with moe_dsv41_verify.enabled():`.
A fused_moe call whose stage-1, stage-2 and reduction launches are the builds that
aiter/configs/model_configs/dsv41_e385_verify_xcd_tuned_fmoe.csv gives this shape is then
launched by moe(plan) of this file, with the stage-1 FP8 rule of the served build
(AITER_MOE_S1_FP8_EXACT set or not). Every other call is launched as before, and so is
the one call during which the environment switch installs the module (the first FlyDSL
MoE call of the process, which imports moe_kernels.py).
"""

import functools
import os

from aiter.ops.flydsl.kernels import moe_fused_s12 as _fused_s12
from aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common import (
    compile_mixed_moe_gemm1_common,
)
from aiter.ops.flydsl.kernels.moe_fused_s12 import G2_KEY, WS_INTS
from aiter.ops.flydsl.kernels.moe_reduce import compile_moe_reduction
from aiter.ops.flydsl.kernels.mxmoe_dispatcher import compile_gemm2_a4w4_port
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled as _dispatch
from aiter.ops.flydsl.moe_common import GateMode

# ---------------------------------------------------------------------------
# Part 5: the launch section. moe(plan) makes the launches of one call.
# ---------------------------------------------------------------------------
# A call of at most this many rows runs stage 1 and stage 2 in one launch.
FUSE_MAX_ROWS = 512
# workgroups per CU that the LDS of the one-launch kernel allows
FUSE_OCC = 3
# One-launch kernel: the stage-2 tiles take the A-resident body of the two-launch stage 2
# with this B_DEPTH, weight loads B_DEPTH - 1 K tiles ahead (0: aiter's body)
FUSE_S2_DEEP = 2
FUSE_S2_DEEP_BY_CASE = {}
# One-launch kernel: columns of a stage-2 tile (9 keeps the served 256). 512 is faster
# with the A-resident body and slower with aiter's.
FUSE_S2_BN = 512
FUSE_S2_BN_BY_CASE = {}
# One-launch kernel: cache bits of the stage-2 weight loads (2: nt)
FUSE_S2_B_CM = 2
FUSE_S2_B_CM_BY_CASE = {}
# One-launch kernel: order of the stage-2 tiles (1: blocks in the order in which stage 1
# finishes them, position p of each XCD's range before p + 1)
FUSE_S2_ORDER = 3
FUSE_S2_ORDER_BY_CASE = {}
# One-launch kernel: stage-2 A rows of padding load nothing (as g2_apad of stage 2)
FUSE_S2_APAD = 1
# One-launch kernel with FUSE_S2_APAD: stage-2 tiles skip their upper 16 rows when these
# are all padding
FUSE_S2_HSKIP = 0
# One-launch kernel: kernel arguments preloaded into SGPRs (the head's come first)
FUSE_KARG_PRELOAD = 8
# One-launch kernel: a stage-2 tile loads its expert ids with the first read of its
# counter, and its body takes them (no expert-id load after the poll's barrier)
FUSE_S2_EPRE = 1
# One-launch kernel with FUSE_S2_B_CM: nt only on the last block of an expert
# (bits as S2_LAST_NT: 1 K tiles past the first, 2 also K tile 0, 4 the weight scales)
FUSE_S2_LNT = 7
# One-launch kernel: the nt bit of FUSE_S2_B_CM only on the blocks of experts with one block
FUSE_S2_NT_SINGLE_ONLY = 0
# One-launch kernel with FUSE_S2_B_CM: cache bits of the stage-2 weight-scale loads
FUSE_S2_BS_CM = 2
# One-launch kernel: cache bits of the stage-1 weight-scale loads (2: nt)
FUSE_S1_BS_NT = 0
FUSE_S1_BS_NT_BY_CASE = {}
# One-launch kernel: stage-1 nt weight loads (served b_nt) only on the last block of an
# expert, by a block-uniform branch between two bodies
FUSE_S1_LNT = 1
FUSE_S1_LNT_BY_CASE = {}
# Two-launch stage 1 (without the half-skip body): nt weight loads only on the last
# block of an expert
S1_LNT_2L = 1
S1_LNT_2L_BY_CASE = {"gt1536": 0}
# Stage-1 build choices. 9 keeps what the served configuration has for the row count:
# waves per SIMD 2 up to 512 rows and 3 above; XCD swizzle 1, 4, 1 and the cache bits
# of the weight loads 2, 0, 0 at 384, 768 and 1,536 rows.
S1_WAVES_PER_EU = 2
S1_WAVES_PER_EU_BY_CASE = {"gt1536": 9}
S1_XCD_SWIZZLE = 1
S1_XCD_SWIZZLE_BY_CASE = {"gt1536": 9}
S1_B_NT = 9
S1_B_NT_BY_CASE = {}
# Stage-2 tile order: 9 keeps the served spatial partitioner, -1 gives each XCD a
# contiguous run of (m, n) tiles.
S2_SPART = -2
S2_SPART_BY_CASE = {}
# Stage-2 tile height (rows) when it is below the sort block: tiles of a sort block that
# hold only padding exit; 9 keeps the served one.
S2_BM = 9
S2_BM_BY_CASE = {}
# 1: stage 2 keeps every K tile of A in its own LDS slot (all A loads before the K loop,
# no barrier between K steps), 0: three slots as served
S2_A_RESIDENT = 1
S2_A_RESIDENT_BY_CASE = {}
# Stage-2 weight tiles in flight per wave with S2_A_RESIDENT (this file's tile body);
# 9 keeps aiter's body (2)
S2_B_DEPTH = 2
S2_B_DEPTH_BY_CASE = {}
# Stage-2 output tiles per workgroup with S2_B_DEPTH (same m block, next n blocks; the
# next tile's first weight loads go out before this tile's route stores); 1 as served
S2_N_TILES = 1
S2_N_TILES_BY_CASE = {}
# 1: stage-2 A rows of padding read past the end of A (zeros, no memory request), their
# ids loaded first and the A loads issued after the first weight loads; 0 as served
S2_A_PAD_OOB = 1
S2_A_PAD_OOB_BY_CASE = {}
# 1: a stage-2 tile of 64 rows whose upper half is padding skips its A reads and MFMAs
# 2: also tiles of 32 rows (their upper 16-row group)
S2_HALF_SKIP = 1
S2_HALF_SKIP_BY_CASE = {}
# Stage-2 LLVM options: 1 greedy-reverse-local-assignment (as aiter serves a8w4), 2 kernarg preload, 3 both
S2_LLVM = 0
S2_LLVM_BY_CASE = {"le1024": 2, "le1536": 2}
# Stage 2: the LLVM option greedy-reverse-local-assignment, which aiter sets for a8w4 (9: as aiter, 0: off)
S2_GREEDY = 9
S2_GREEDY_BY_CASE = {"gt1536": 0}
# Stage 1 (two-launch path): kernel arguments preloaded into SGPRs (count, 0 off)
S1_KARG_PRELOAD = 0
S1_KARG_PRELOAD_BY_CASE = {"le1024": 16, "le1536": 16}
# Stage-2 tile width along the outputs and along K; 9 keeps the served one.
S2_BN = 9
S2_BN_BY_CASE = {}
S2_BK = 9
S2_BK_BY_CASE = {}
# Stage-2 route stores: 9 keeps aiter's stores (4 bytes of MXFP8 values and one byte per
# scale). 0 stores 16 bytes of bf16 per lane and 2 the same with the nt bit: bf16 route
# rows only, aiter's epilogue refuses them on MXFP8 rows.
S2_STORE_CM = 9
S2_STORE_CM_BY_CASE = {}
# Stage-2 weight loads with the nt bit (1) or without (0); 9 keeps the served choice.
S2_B_NT = 9
S2_B_NT_BY_CASE = {}
# Stage-2 epilogue: 0 aiter's. 1 to 5 are _g2_epilog_fast of this file (1 route weights
# and ids loaded before the K loop, 2 loaded together by the first epilogue step, 3 loaded
# just before the drain wait ahead of the last K step, 5 one weight and id per lane): it
# is written for bf16 route rows and asserts on MXFP8 rows.
S2_FAST_EPI = 0
S2_FAST_EPI_BY_CASE = {}
# Stage-2 weight loads nt on the last block of an expert only (A-resident body, 32-row tiles)
S2_LAST_NT = 0
S2_LAST_NT_BY_CASE = {"le1024": 7, "le1536": 7}
# Stage-2 64-row tiles with the half skip: load the expert id and the half-skip row with
# the block count, not after its test (1), or after it (0)
S2_EARLY_EID = 1
S2_EARLY_EID_BY_CASE = {"gt1536": 0}
# Stage-1 tile order above 1,024 rows: runs of this many blocks per XCD dealt round-robin,
# without the wait for the valid block count (0: the served XCD remap)
S1_XCD_CHUNK = 1
S1_XCD_CHUNK_BY_CASE = {"le1536": 4, "gt1536": 0}
# The same at 513 to 1,024 rows (two-launch path, no half skip): 0 keeps the served remap
# that waits for the valid block count
S1_XCD_CHUNK_LOW = 0
S1_XCD_CHUNK_LOW_BY_CASE = {}
# Stage-2 waves per SIMD that the register allocation must allow; 9 sets none.
S2_WAVES_PER_EU = 9
S2_WAVES_PER_EU_BY_CASE = {}
# waves per SIMD the stage-1 compiler must fit its VGPRs to (9 keeps the compiler's choice)
S1_VGPR_WAVES = 9
S1_VGPR_WAVES_BY_CASE = {}
# K tiles that the stage-1 B (weight) loads run ahead of their MFMAs: 1 as served, 2 deeper
S1_B_DEPTH = 2
S1_B_DEPTH_BY_CASE = {}
# 1: the A rows of padding read past the end of X (zeros, no memory request), 0: row 0 as served
S1_A_PAD_OOB = 1
S1_A_PAD_OOB_BY_CASE = {}
# 1: a stage-1 block (tile_m 64) whose upper half is padding skips its MFMAs and A reads
S1_HALF_SKIP = 1
S1_HALF_SKIP_BY_CASE = {}
# 1: the stage-1 MFMAs take the A rows pair by pair (tile_m 64 and up), 0: K-major as served
S1_A_ROW_MAJOR = 0
S1_A_ROW_MAJOR_BY_CASE = {}
# Stage-2 epilogue inside the one-launch kernel: 0 aiter's. 1 to 5 are the epilogues of
# S2_FAST_EPI with 16-byte route stores and 6 is aiter's with 16-byte route stores: bf16
# route rows only.
FUSE_S2_EPI = 0
FUSE_S2_EPI_BY_CASE = {}
# Stage 1 (two-launch path): the prologue barrier waits for the A DMAs only,
# not for the first weight tile.
S1_B0_LATE = 1
S1_B0_LATE_BY_CASE = {}
# Stage 1 (two-launch path): three LDS buffers for A, DMA two halves ahead.
S1_A_RING3 = 1
S1_A_RING3_BY_CASE = {}
# Reduction threads per workgroup (0 keeps the served 1024, of which 384 idle)
RED_BLOCK = 640
RED_BLOCK_BY_CASE = {}
# Reduction kernel arguments preloaded into SGPRs (dwords, 0 off)
RED_KARG = 11
RED_KARG_BY_CASE = {"gt1536": 0}
# Reduction scale bytes as buffer loads with the route in soffset (1) or global loads (0)
RED_SC_BUF = 1
RED_SC_BUF_BY_CASE = {"gt1536": 0}

# With bf16 route rows (the stage-2 build has out_dtype="bf16"), the five choices above
# that are off or at aiter's value because their code handles bf16 rows only.
BF16_ROWS = {
    "FUSE_S2_EPI": 5,
    "S2_STORE_CM": 0,
    "S2_FAST_EPI": 5,
}


def _choice(value, by_case, case):
    return by_case.get(case, value)


@functools.cache
def _stage1(kwargs_items):
    return compile_mixed_moe_gemm1_common(**dict(kwargs_items))


@functools.cache
def _stage2(config_items):
    return compile_gemm2_a4w4_port(**dict(config_items))


@functools.cache
def _reduction(kwargs_items):
    return compile_moe_reduction(**dict(kwargs_items))


_FAST = {}


def _args_fused(plan):
    return (*plan.s1_args[:-1], *plan.s2_args[:-1], plan.workspace, plan.s2_args[-1])


def _args_s1(plan):
    return plan.s1_args


def _args_s2(plan):
    return plan.s2_args


def _args_red(plan):
    return plan.reduce_args


def _moe_full(plan):
    """Run the expert kernels of one call: stage 1, stage 2 and the reduction.

    plan.case          the name of the case
    plan.rows           rows of the call
    plan.s1_kwargs      the build arguments of stage 1 as served for this row count
    plan.s1_args        the launch arguments of stage 1 (the stream is last)
    plan.s2_config      the build arguments of the v2-layout stage 2 as served
    plan.s2_args        the launch arguments of stage 2 (the stream is last)
    plan.reduce_kwargs  the build arguments of the reduction kernel as served
    plan.reduce_args    the launch arguments of the reduction (the stream is last);
                        argument 1 points at the output of the call
    plan.workspace      pointer to WS_INTS int32 zeros for the one-launch kernel, which
                        must be all zero again when the call ends
    """
    rec = []
    kwargs = dict(plan.s1_kwargs)
    for name, value, by_case in (
        ("waves_per_eu", S1_WAVES_PER_EU, S1_WAVES_PER_EU_BY_CASE),
        ("xcd_swizzle", S1_XCD_SWIZZLE, S1_XCD_SWIZZLE_BY_CASE),
        ("b_nt", S1_B_NT, S1_B_NT_BY_CASE),
    ):
        chosen = _choice(value, by_case, plan.case)
        if chosen != 9:
            kwargs[name] = chosen
    vgpr_waves = _choice(S1_VGPR_WAVES, S1_VGPR_WAVES_BY_CASE, plan.case)
    if vgpr_waves != 9 and plan.rows > _choice(FUSE_MAX_ROWS, {}, plan.case):
        kwargs["vgpr_waves"] = vgpr_waves
    if _choice(S1_A_ROW_MAJOR, S1_A_ROW_MAJOR_BY_CASE, plan.case) and plan.rows > 1024:
        kwargs["a_row_major_order"] = 1
    b_depth = _choice(S1_B_DEPTH, S1_B_DEPTH_BY_CASE, plan.case)
    if b_depth != 1:
        kwargs["b_prefetch_depth"] = b_depth
    if _choice(S1_A_PAD_OOB, S1_A_PAD_OOB_BY_CASE, plan.case):
        kwargs["a_pad_oob"] = 1
    if _choice(S1_HALF_SKIP, S1_HALF_SKIP_BY_CASE, plan.case) and plan.rows > 1024:
        kwargs["half_dead_skip"] = 1
        xch = _choice(S1_XCD_CHUNK, S1_XCD_CHUNK_BY_CASE, plan.case)
        if xch:
            kwargs["xcd_chunk"] = xch
    elif plan.rows > _choice(FUSE_MAX_ROWS, {}, plan.case):
        xch = _choice(S1_XCD_CHUNK_LOW, S1_XCD_CHUNK_LOW_BY_CASE, plan.case)
        if xch:
            kwargs["xcd_chunk"] = xch
    if _choice(S1_B0_LATE, S1_B0_LATE_BY_CASE, plan.case) and plan.rows > _choice(
        FUSE_MAX_ROWS, {}, plan.case
    ):
        kwargs["s1_b0_late"] = 1
    if _choice(S1_A_RING3, S1_A_RING3_BY_CASE, plan.case) and plan.rows > _choice(
        FUSE_MAX_ROWS, {}, plan.case
    ):
        kwargs["s1_a_ring3"] = 1
    fuse_bs_nt = _choice(FUSE_S1_BS_NT, FUSE_S1_BS_NT_BY_CASE, plan.case)
    if fuse_bs_nt and plan.rows <= _choice(FUSE_MAX_ROWS, {}, plan.case):
        kwargs["bs_nt"] = fuse_bs_nt
    if (
        _choice(FUSE_S1_LNT, FUSE_S1_LNT_BY_CASE, plan.case)
        and kwargs.get("b_nt")
        and plan.rows <= _choice(FUSE_MAX_ROWS, {}, plan.case)
    ):
        kwargs["b_lnt"] = _choice(FUSE_S1_LNT, FUSE_S1_LNT_BY_CASE, plan.case)
    if _choice(S1_LNT_2L, S1_LNT_2L_BY_CASE, plan.case) and plan.rows > _choice(
        FUSE_MAX_ROWS, {}, plan.case
    ):
        kwargs["b_nt"] = 2
        kwargs["b_lnt"] = 1
    s1_karg = _choice(S1_KARG_PRELOAD, S1_KARG_PRELOAD_BY_CASE, plan.case)
    if s1_karg and plan.rows > _choice(FUSE_MAX_ROWS, {}, plan.case):
        kwargs["karg_preload"] = s1_karg
    exe1 = _stage1(tuple(sorted(kwargs.items())))
    if plan.rows <= _choice(FUSE_MAX_ROWS, {}, plan.case):
        config = dict(plan.s2_config)
        fuse_bn = _choice(FUSE_S2_BN, FUSE_S2_BN_BY_CASE, plan.case)
        if fuse_bn != 9:
            config["BN"] = fuse_bn
        fused = _fused_s12._build_v2(
            id(exe1),
            tuple(config[name] for name in G2_KEY),
            FUSE_OCC,
            a_resident=FUSE_S2_DEEP,
            apad=bool(FUSE_S2_APAD),
            lastnt=FUSE_S2_LNT if FUSE_S2_B_CM else 0,
            xcd_order=FUSE_S2_ORDER == 3 and kwargs.get("xcd_swizzle") == 1,
            karg_preload=FUSE_KARG_PRELOAD,
            early_eid=bool(FUSE_S2_EPRE),
        )
        _dispatch(
            fused,
            *plan.s1_args[:-1],
            *plan.s2_args[:-1],
            plan.workspace,
            plan.s2_args[-1],
        )
        rec.append((fused, _args_fused))
    else:
        _dispatch(exe1, *plan.s1_args)
        rec.append((exe1, _args_s1))
        config = dict(plan.s2_config)
        spart = _choice(S2_SPART, S2_SPART_BY_CASE, plan.case)
        if spart != 9:
            config["g2_spart"] = spart
        if _choice(S2_GREEDY, S2_GREEDY_BY_CASE, plan.case) == 0:
            config["g2_greedy"] = False
        if _choice(S2_LLVM, S2_LLVM_BY_CASE, plan.case) == 2:
            config["g2_karg_preload"] = 16
        if _choice(S2_A_RESIDENT, S2_A_RESIDENT_BY_CASE, plan.case):
            config["g2_a_resident"] = _choice(S2_B_DEPTH, S2_B_DEPTH_BY_CASE, plan.case)
            if _choice(S2_A_PAD_OOB, S2_A_PAD_OOB_BY_CASE, plan.case) and spart == -2:
                config["g2_apad"] = True
                if (
                    _choice(S2_HALF_SKIP, S2_HALF_SKIP_BY_CASE, plan.case)
                    and config["BM"] == 64
                ):
                    config["g2_hskip"] = True
                    if _choice(S2_EARLY_EID, S2_EARLY_EID_BY_CASE, plan.case):
                        config["g2_early_eid"] = True
            if _choice(S2_LAST_NT, S2_LAST_NT_BY_CASE, plan.case):
                config["g2_lastnt"] = _choice(S2_LAST_NT, S2_LAST_NT_BY_CASE, plan.case)
        s2_args = plan.s2_args
        exe2 = _stage2(tuple(sorted(config.items())))
        _dispatch(exe2, *s2_args)
        if s2_args is plan.s2_args:
            rec.append((exe2, _args_s2))
        else:
            rec.append(None)  # rescaled launch arguments: no fast path
    rkw = dict(plan.reduce_kwargs)
    red_block = _choice(RED_BLOCK, RED_BLOCK_BY_CASE, plan.case)
    if red_block:
        rkw["block_threads"] = red_block
    red_karg = _choice(RED_KARG, RED_KARG_BY_CASE, plan.case)
    if red_karg:
        rkw["karg_preload"] = red_karg
    if (
        _choice(RED_SC_BUF, RED_SC_BUF_BY_CASE, plan.case)
        and rkw.get("dtype_str") == "fp8"
    ):
        rkw["sc_buf"] = True
    exer = _reduction(tuple(sorted(rkw.items())))
    _dispatch(exer, *plan.reduce_args)
    rec.append((exer, _args_red))
    if None not in rec:
        _FAST[(plan.case, plan.rows)] = (
            plan.s1_kwargs,
            plan.s2_config,
            plan.reduce_kwargs,
            tuple(rec),
        )


def moe(plan):
    """Run the expert kernels of one call: stage 1, stage 2 and the reduction.

    Fields of plan: case, rows, s1_kwargs, s1_args, s2_config, s2_args,
    reduce_kwargs, reduce_args, workspace (see _moe_full).

    Fast host path: a call whose case, rows and build arguments match an earlier
    call launches the compiled objects of that call directly (same kernels, same
    launch arguments as _moe_full derives them)."""
    ent = _FAST.get((plan.case, plan.rows))
    if (
        ent is not None
        and ent[0] == plan.s1_kwargs
        and ent[1] == plan.s2_config
        and ent[2] == plan.reduce_kwargs
    ):
        for exe, argfn in ent[3]:
            cf = getattr(exe, "_cf", None)
            if cf is None or getattr(exe, "_aiter_aot", None):
                _dispatch(exe, *argfn(plan))
            else:
                cf(*argfn(plan))
        return
    _moe_full(plan)


# ---------------------------------------------------------------------------
# Part 6: use by a served fused_moe call
# ---------------------------------------------------------------------------
import contextlib
import importlib
import threading
import types

import torch

import aiter.ops.flydsl.moe_kernels as _mk
from aiter import logger as _logger
from aiter.ops.flydsl.kernels import mixed_moe_gemm_2stage_common as _common
from aiter.ops.flydsl.kernels import moe_reduce as _moe_reduce
from aiter.ops.flydsl.kernels import mxmoe_dispatcher as _mxd
from aiter.ops.flydsl.kernels.tensor_shim import ptr_arg as _ptr_arg

_D, _E, _TOPK, _INTER, _PAD = 5120, 385, 7, 640, 64
# the build arguments of the served reduction, by the format of the route rows
_REDUCE_KWARGS = {
    "bf16": {
        "topk": _TOPK,
        "model_dim": _D,
        "dtype_str": "bf16",
        "use_mask": False,
        "num_experts": 0,
        "skip_dropped": False,
        "out_dtype_str": "bf16",
        "use_weight": False,
        "scale_blk": None,
        "pitch_align": None,
        "streaming_loads": False,
    },
    "fp8": {
        "topk": _TOPK,
        "model_dim": _D,
        "dtype_str": "fp8",
        "use_mask": False,
        "num_experts": 0,
        "skip_dropped": False,
        "out_dtype_str": "bf16",
        "use_weight": True,
        "scale_blk": 32,
        "pitch_align": 64,
        "streaming_loads": False,
    },
}
_tls = threading.local()
_workspaces = {}
_before = None
_scope_before = None
_announced = set()


def _bucket(rows):
    return 512 if rows <= 512 else 1024 if rows <= 1024 else 2048


def _case(rows):
    """The key of the _BY_CASE values of part 5 for a call: its row-count range. The
    values of a range were measured at 384, 768 and 1,536 rows; above 1,536 rows the
    values that gain up to there gain nothing and are off."""
    if rows <= 512:
        return "le512"
    if rows <= 1024:
        return "le1024"
    return "le1536" if rows <= 1536 else "gt1536"


def _served_stage1_kwargs(rows):
    tile_m, waves, b_nt, xcd = {
        512: (32, 2, 2, 1),
        1024: (32, 3, 0, 4),
        2048: (64, 3, 0, 1),
    }[_bucket(rows)]
    return {
        "model_dim": _D,
        "inter_dim": _INTER,
        "experts": _E,
        "topk": _TOPK,
        "tile_m": tile_m,
        "tile_n": 128,
        "tile_k": 256,
        "doweight_stage1": False,
        "a_dtype": "fp8",
        "b_dtype": "fp4",
        "out_dtype": "fp8",
        "act": "silu",
        "use_cshuffle_epilog": None,
        "enable_bias": False,
        "model_dim_pad": 0,
        "inter_dim_pad": _PAD,
        "persist_m": 1,
        "use_async_copy": True,
        "waves_per_eu": waves,
        "k_batch": 1,
        "b_nt": b_nt,
        "gate_mode": GateMode.INTERLEAVE,
        "a_scale_one": False,
        "xcd_swizzle": xcd,
        "k_wave": 1,
        "shared_expert_id": None,
        "clamp_shared": True,
        "v2_output_layout": True,
        "stage2_skips_inter_pad": True,
        "fp8_exact": True,
    }


def _served_stage2_config(rows, rows_format):
    block_m = 64 if _bucket(rows) == 2048 else 32
    return {
        "BM": block_m,
        "BN": 256,
        "BK": 128,
        "use_nt": False,
        "HIDDEN_MAX": 8192,
        "epilog": "reduce",
        "INTER_MAX": _INTER,
        "a_dtype": "fp8",
        "b_dtype": "fp4",
        "topk": _TOPK,
        "SBM": block_m,
        "persist": False,
        "cu_num": 0,
        "g2_bhoist": True,
        "g2_ascale_pf": True,
        "g2_spart": 402,
        "g2_bf16_lds": True,
        "out_dtype": rows_format,
        "enable_bias": False,
        "g2_prefetch_ids": False,
        "use_valid_token_count": False,
        "g2_scatter_lds_pairs": False,
        "K_VALID": _INTER - _PAD,
    }


def _workspace():
    """The zeroed workspace of the one-launch kernel on the current device, or None when it
    does not exist yet and a CUDA graph is being captured."""
    index = torch.cuda.current_device()
    workspace = _workspaces.get(index)
    if workspace is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        tensor = torch.zeros(
            WS_INTS, dtype=torch.int32, device=torch.device("cuda", index)
        )
        workspace = _workspaces[index] = (tensor, _ptr_arg(tensor))
    return workspace


def _count(key, what=None):
    setattr(_tls, key, getattr(_tls, key, 0) + 1)
    if what is not None and what not in _announced:
        _announced.add(what)
        _logger.info("[moe_dsv41_verify] %s: %s", key, what)


def _flush():
    """Make the held launches as they were asked for."""
    held = getattr(_tls, "held", None)
    _tls.held = None
    for kind, launcher, args, *_ in held or ():
        if kind == "s1":
            _before[0](launcher, args)
        else:
            _before[1](launcher, *args)
    if held:
        _count("passed_on")


# What a launcher is, by id (the builders of aiter keep every launcher alive): the bucket
# whose served stage 1 it is or None, and the route-row format ("bf16" or "fp8") with which
# it is the served stage 2 of a bucket or None.
_stage1_of = {}
_stage2_of = {}
_plans = {}
_reduce_exes = {}
# (rows, route-row format) -> the launches of such a call, or False: ask moe(plan) every time
_launches = {}
_first_call_lock = threading.Lock()


def _stage1_bucket(exe):
    key = id(exe)
    if key not in _stage1_of:
        built = _common._FUSED_S12_BUILT.get(key)
        # a stage-2 launcher of the bf16-output path is in the table too, without "kwargs"
        kwargs = (built or {}).get("kwargs")
        kwargs = dict(kwargs) if kwargs is not None else None
        # the FP8 rule of the served build (AITER_MOE_S1_FP8_EXACT) is taken over
        exact = bool(kwargs.pop("fp8_exact", False)) if kwargs is not None else False
        bucket = next(
            (
                b
                for b in (512, 1024, 2048)
                if kwargs
                == {
                    k: v
                    for k, v in _served_stage1_kwargs(b).items()
                    if k != "fp8_exact"
                }
            ),
            None,
        )
        _stage1_of[key] = (bucket, exact)
    return _stage1_of[key]


def _stage2_format(launch, bucket):
    key = (id(launch), bucket)
    if key not in _stage2_of:
        g2_key = next((k for k, v in _mxd.G2_CACHE.items() if v is launch), None)
        config = dict(zip(G2_KEY, g2_key)) if g2_key is not None else None
        _stage2_of[key] = next(
            (f for f in _REDUCE_KWARGS if config == _served_stage2_config(bucket, f)),
            None,
        )
    return _stage2_of[key]


def _first_call(plan):
    """Launch the call with moe(plan) and return its launches as (launcher, which arguments),
    for the later calls of this row count. moe(plan) picks the launchers by the row count
    and the build arguments only, so they are the same for every such call."""
    global _dispatch
    seen = []
    dispatch = _dispatch

    def record(launcher, *args):
        seen.append((launcher, args))
        dispatch(launcher, *args)

    with _first_call_lock:
        _dispatch = record
        try:
            moe(plan)
        finally:
            _dispatch = dispatch
    shapes = {
        "s1": tuple(plan.s1_args),
        "s2": tuple(plan.s2_args),
        "reduce": tuple(plan.reduce_args),
        "fused": (
            *plan.s1_args[:-1],
            *plan.s2_args[:-1],
            plan.workspace,
            plan.s2_args[-1],
        ),
    }
    launches = []
    for launcher, args in seen:
        which = next(
            (
                name
                for name, shape in shapes.items()
                if len(shape) == len(args) and all(a is b for a, b in zip(args, shape))
            ),
            None,
        )
        if which is None:
            # moe(plan) changed an argument: every call of this row count goes through it
            return False
        launches.append((launcher, which))
    return tuple(launches)


def _mk_hook(exe, args):
    """moe_kernels._run_compiled: hold a matching stage-1 launch; on the reduction launch of
    a call whose stage 1 and stage 2 are held, launch the call with the kernels of this file.
    """
    held = getattr(_tls, "held", None)
    if held is None:
        bucket, exact = _stage1_bucket(exe)
        # only inside a fused_moe_2stages call (_call_scope), which ends every hold
        if bucket is not None and getattr(_tls, "depth", 0) > 0:
            rows = args[11]
            if (
                256 < rows <= 2048
                and _bucket(rows) == bucket
                and _workspace() is not None
            ):
                _tls.held = [("s1", exe, args, exact)]
                return None
        return _before[0](exe, args)
    if len(held) == 2:
        rows_format = held[1][0]
        if rows_format not in _reduce_exes:
            _reduce_exes[rows_format] = _moe_reduce.compile_moe_reduction(
                **_REDUCE_KWARGS[rows_format]
            )
        rows = held[0][2][11]
        if exe is _reduce_exes[rows_format] and args[5] == rows:
            _tls.held = None
            bucket, exact = _bucket(rows), held[0][3]
            if (bucket, rows_format, exact) not in _plans:
                _plans[bucket, rows_format, exact] = (
                    {**_served_stage1_kwargs(rows), "fp8_exact": exact},
                    _served_stage2_config(rows, rows_format),
                )
            s1_kwargs, s2_config = _plans[bucket, rows_format, exact]
            s1_args, s2_args, workspace = held[0][2], held[1][2], _workspace()[1]
            launches = _launches.get((rows, rows_format, exact))
            if launches:
                for launcher, which in launches:
                    if which == "s1":
                        _dispatch(launcher, *s1_args)
                    elif which == "s2":
                        _dispatch(launcher, *s2_args)
                    elif which == "reduce":
                        _dispatch(launcher, *args)
                    else:
                        _dispatch(
                            launcher,
                            *s1_args[:-1],
                            *s2_args[:-1],
                            workspace,
                            s2_args[-1],
                        )
                _count("launched")
                return None
            plan = types.SimpleNamespace(
                case=_case(rows),
                rows=rows,
                s1_kwargs=s1_kwargs,
                s1_args=s1_args,
                s2_config=s2_config,
                s2_args=s2_args,
                reduce_kwargs=_REDUCE_KWARGS[rows_format],
                reduce_args=args,
                workspace=workspace,
            )
            if launches is None:
                _launches[rows, rows_format, exact] = _first_call(plan)
            else:
                moe(plan)
            _count("launched", f"{bucket} {rows_format}")
            return None
    _flush()
    return _mk_hook(exe, args)


def _mxd_hook(launch, *args, **kwargs):
    """mxmoe_dispatcher.run_compiled: hold the stage-2 launch that follows a held stage 1."""
    held = getattr(_tls, "held", None)
    if held is not None:
        if len(held) == 1 and not kwargs:
            rows_format = _stage2_format(launch, _bucket(held[0][2][11]))
            if rows_format is not None:
                held.append((rows_format, launch, args))
                return None
        _flush()
    return _before[1](launch, *args, **kwargs)


def _call_scope(*args, **kwargs):
    """aiter.fused_moe.fused_moe_2stages: launches are held inside one call only. A held
    launch has the addresses of that call's buffers, so it must not outlive the call: when
    the call raises, what it held is dropped, and a call never sees the hold of another.
    """
    depth = getattr(_tls, "depth", 0)
    if depth == 0:
        _tls.held = None
    _tls.depth = depth + 1
    try:
        result = _scope_before(*args, **kwargs)
    except BaseException:
        _tls.held = None
        raise
    finally:
        _tls.depth = depth
    if depth == 0:
        _flush()
    return result


def install():
    """Use the kernels of this file for every matching fused_moe call of the process."""
    global _before, _scope_before
    if _mk._run_compiled is _mk_hook:
        return
    # by its full name: the package aiter may export a function called fused_moe
    fused_moe = importlib.import_module("aiter.fused_moe")
    _before = (_mk._run_compiled, _mxd.run_compiled)
    _mk._run_compiled, _mxd.run_compiled = _mk_hook, _mxd_hook
    _scope_before = fused_moe.fused_moe_2stages
    fused_moe.fused_moe_2stages = _call_scope
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        _workspace()
    if "installed" not in _announced:
        _announced.add("installed")
        _logger.info("[moe_dsv41_verify] installed")


def uninstall():
    global _before, _scope_before
    if _mk._run_compiled is _mk_hook:
        fused_moe = importlib.import_module("aiter.fused_moe")
        _flush()
        _mk._run_compiled, _mxd.run_compiled = _before
        fused_moe.fused_moe_2stages = _scope_before
        _before = _scope_before = None


@contextlib.contextmanager
def enabled():
    """Inside: matching fused_moe calls use the kernels of this file."""
    was_installed = _mk._run_compiled is _mk_hook
    install()
    try:
        yield
    finally:
        if not was_installed:
            uninstall()


def stats():
    """Calls launched by this file and calls passed on after a hold, in this thread, and
    whether a launch is held now (between two calls: never)."""
    counts = {key: getattr(_tls, key, 0) for key in ("launched", "passed_on")}
    return {**counts, "holding": getattr(_tls, "held", None) is not None}


def workspace_clean():
    """Whether the counters of the one-launch kernel are zero on every device, as they
    must be between two calls."""
    return all(int(ws.abs().sum().item()) == 0 for ws, _ in _workspaces.values())


if os.environ.get("AITER_MOE_DSV41_VERIFY", "0") == "1":
    install()
