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

import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels import buffer_ops
from aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common import (
    _FUSED_S12_BUILT,
    _FUSED_S12_HOOKS,
    compile_mixed_moe_gemm1_common,
)
from aiter.ops.flydsl.moe_common import GateMode

# trace-time: the expert id of a one-launch stage-2 tile and of the next block, loaded
# by the fused kernel before its poll (empty outside it)
_FUSED_PRE = {}


# ---------------------------------------------------------------------------
# Part 2: stage 1 and stage 2 of one call in one launch (from moe_fused_s12.py)
# ---------------------------------------------------------------------------
import functools
import hashlib

from flydsl.expr import ptrtoint

from aiter.ops.flydsl.kernels.kernels_common import create_llvm_ptr
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import global_typed_ptr
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled as _dispatch
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw

VERSION = "v2"


# bytes per sort block in the workspace: ready count at +0, consumer count at +4
# (own cache line)
STRIDE = 128


MAX_BLOCKS = 4096


ERR_OFF = MAX_BLOCKS * STRIDE  # byte offset of the error word


WS_INTS = (ERR_OFF + STRIDE) // 4


SPIN_MAX = 1 << 22


G2_KEY = (
    "BM",
    "BN",
    "BK",
    "use_nt",
    "HIDDEN_MAX",
    "epilog",
    "INTER_MAX",
    "a_dtype",
    "b_dtype",
    "topk",
    "SBM",
    "persist",
    "cu_num",
    "g2_bhoist",
    "g2_ascale_pf",
    "g2_spart",
    "g2_bf16_lds",
    "out_dtype",
    "enable_bias",
    "g2_prefetch_ids",
    "use_valid_token_count",
    "g2_scatter_lds_pairs",
    "K_VALID",
)  # mxmoe_dispatcher.get_g2's cache key, in order


def _atomic(op, addr, val):
    return fx.Int32(
        llvm.AtomicRMWOp(
            op,
            create_llvm_ptr(addr),
            _to_raw(fx.Int32(val)),
            llvm.AtomicOrdering.monotonic,
            syncscope="agent",
            alignment=4,
        ).result
    )


def _counter_hooks(ws, tid, producers, consumers, experts=None):
    """Trace-time helpers on the workspace at `ws` (i64).

    producers / consumers are the i32 tile counts per sort block.
    """

    def s1_done(blk, blk_valid, exp_valid):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        ok = fx.Boolean(blk_valid) & fx.Boolean(exp_valid) & (tid == fx.Int32(0))
        addr = ws + fx.Int64(fx.Int32(blk)) * fx.Int64(STRIDE)

        @flyc.jit
        def _sig():
            if ok:
                _atomic(llvm.AtomicBinOp.add, addr, 1)

        _sig()

    def s2_wait(blk, blk_valid, exp_valid):
        ok = fx.Boolean(blk_valid) & fx.Boolean(exp_valid) & (tid == fx.Int32(0))
        addr = ws + fx.Int64(fx.Int32(blk)) * fx.Int64(STRIDE)

        @flyc.jit
        def _wait():
            if ok:
                v = _atomic(llvm.AtomicBinOp.add, addr, 0)
                n = fx.Int32(0)
                while (v < producers) & (n < fx.Int32(SPIN_MAX)):
                    rocdl.s_sleep(1)
                    v = _atomic(llvm.AtomicBinOp.add, addr, 0)
                    n = n + fx.Int32(1)
                if v < producers:
                    _atomic(llvm.AtomicBinOp.add, ws + fx.Int64(ERR_OFF), 1)

        _wait()
        gpu.barrier()

    def s2_wait_pre(blk, e_raw):
        # the first read of the counter goes out without waiting for the expert id
        # (a block of an invalid expert has no producers: it is not waited for)
        is0 = tid == fx.Int32(0)
        addr = ws + fx.Int64(fx.Int32(blk)) * fx.Int64(STRIDE)

        @flyc.jit
        def _wait():
            if is0:
                v = _atomic(llvm.AtomicBinOp.add, addr, 0)
                ok = fx.Uint32(e_raw) < fx.Uint32(experts)
                n = fx.Int32(0)
                while ok & (v < producers) & (n < fx.Int32(SPIN_MAX)):
                    rocdl.s_sleep(1)
                    v = _atomic(llvm.AtomicBinOp.add, addr, 0)
                    n = n + fx.Int32(1)
                if ok & (v < producers):
                    _atomic(llvm.AtomicBinOp.add, ws + fx.Int64(ERR_OFF), 1)

        _wait()
        gpu.barrier()

    def s2_done(blk, blk_valid, exp_valid):
        ok = fx.Boolean(blk_valid) & fx.Boolean(exp_valid) & (tid == fx.Int32(0))
        addr = ws + fx.Int64(fx.Int32(blk)) * fx.Int64(STRIDE)

        @flyc.jit
        def _retire():
            if ok:
                old = _atomic(llvm.AtomicBinOp.add, addr + fx.Int64(4), 1)
                if old == consumers - fx.Int32(1):
                    _atomic(llvm.AtomicBinOp.xchg, addr, 0)
                    _atomic(llvm.AtomicBinOp.xchg, addr + fx.Int64(4), 0)

        _retire()

    if experts is not None:
        return s1_done, s2_wait, s2_done, s2_wait_pre
    return s1_done, s2_wait, s2_done


def _lds_rewind(alloc, hi, final, floor=0):
    """Trace-time: note the LDS high-water mark, then restart the allocator at 0.

    So the next body's LDS aliases this one's (the two branches never run in one
    workgroup). After the last body, set the kernel's LDS size to max(mark, floor).
    """
    hi[0] = max(hi[0], alloc._offset)
    alloc._offset = max(hi[0], floor) if final else 0


def _allocate(alloc, storage):
    # a call, not a method call in the kernel body: the AST rewriter would treat
    # `alloc` as branch state
    return alloc.allocate(storage).peek()


def _s1_candidate(m1):
    """A stage-1 launch whose output goes straight to stage 2.

    FP8 epilogue: no quant kernel in between.
    """
    return (
        m1 is not None
        and "grid" in m1
        and m1["need_fp8"]
        and m1["k_batch"] == 1
        and m1["persist_m"] == 1
        and not m1["heterogeneous_b"]
        and m1["total_threads"] == 256
    )


def _stage1_body(m1, occ):
    """The stage-1 builder rebuilt without its own LDS occupancy pad.

    Also returns the LDS size that allows `occ` workgroups per CU.
    """
    exe1 = compile_mixed_moe_gemm1_common(**{**m1["kwargs"], "waves_per_eu": None})
    return _FUSED_S12_BUILT[id(exe1)], (160 * 1024 // (occ + 1) + 16 if occ > 0 else 0)


class _Composed:
    """What compile_gemm2_a4w4_port hands a composition.

    The stage-2 tile emitter and its LDS struct.
    """

    def __init__(self, module_name, emit_gemm2_tile, shared_storage):
        self.module_name, self.tile, self.storage, self.compile_hints = (
            module_name,
            emit_gemm2_tile,
            shared_storage,
            {},
        )


@functools.cache
def _build_v2(
    id1,
    key2,
    occ,
    s2_store_cm=None,
    s2_fast_epi=None,
    s2_deep=None,
    s2_b_cm=0,
    s2_order=0,
):
    m1, lds_target = _stage1_body(_FUSED_S12_BUILT[id1], occ)
    k = dict(zip(G2_KEY, key2))
    deep_kw = {} if s2_deep is None else {"g2_astages": 1, "g2_bdepth": s2_deep}
    if s2_b_cm and FUSE_S2_LNT and s2_deep is not None:
        # nt only on the last block of an expert (most experts have one block): the
        # blocks before it leave their weights in L2 for the next block
        deep_kw["g2_lastnt"] = FUSE_S2_LNT
    elif s2_b_cm:
        deep_kw["g2_b_cm"] = s2_b_cm
    comp = compile_gemm2_a4w4_port(
        **deep_kw,
        _reduce_store_cache_modifier=s2_store_cm,
        g2_fast_epi=s2_fast_epi,
        BM=k["BM"],
        BN=k["BN"],
        BK=k["BK"],
        use_nt=k["use_nt"],
        HIDDEN_MAX=k["HIDDEN_MAX"],
        epilog=k["epilog"],
        INTER_MAX=k["INTER_MAX"],
        a_dtype=k["a_dtype"],
        b_dtype=k["b_dtype"],
        topk=k["topk"],
        SBM=k["SBM"],
        persist=k["persist"],
        cu_num=k["cu_num"],
        g2_bhoist=k["g2_bhoist"],
        g2_ascale_pf=k["g2_ascale_pf"],
        g2_spart=k["g2_spart"],
        g2_bf16_lds=k["g2_bf16_lds"],
        out_dtype=k["out_dtype"],
        enable_bias=k["enable_bias"],
        g2_prefetch_ids=k["g2_prefetch_ids"],
        use_valid_token_count=k["use_valid_token_count"],
        g2_scatter_lds_pairs=k["g2_scatter_lds_pairs"],
        K_VALID=k["K_VALID"],
        _composition=_Composed,
    )
    # experts with more than one block: weight loads without nt (their re-reads hit L2)
    comp_multi = None
    if s2_b_cm and FUSE_S2_NT_SINGLE_ONLY:
        comp_multi = compile_gemm2_a4w4_port(
            **{**deep_kw, "g2_b_cm": 0},
            _reduce_store_cache_modifier=s2_store_cm,
            g2_fast_epi=s2_fast_epi,
            **{name_: k[name_] for name_ in G2_KEY},
            _composition=_Composed,
        )
    emit1, grid1, tile2, storage2 = m1["emit"], m1["grid"], comp.tile, comp.storage
    tile2_multi = comp_multi.tile if comp_multi is not None else None
    BM, BN, E = k["BM"], k["BN"], m1["kwargs"]["experts"]
    gnum, m01 = (
        (k["g2_spart"] // 100, k["g2_spart"] % 100) if k["g2_spart"] > 0 else (0, 0)
    )
    cache_tag = (
        (
            VERSION,
            occ,
            m1["module_name"],
            repr(sorted(m1["kwargs"].items())),
            comp.module_name,
        )
        + ((comp_multi.module_name,) if comp_multi is not None else ())
        + (("ord", s2_order) if s2_order else ())
        + (("wpe", occ) if FUSE_S2_HSKIP else ())
        + (("kp", FUSE_KARG_PRELOAD, "hfirst") if FUSE_KARG_PRELOAD else ("hfirst",))
        + (("epre",) if FUSE_S2_EPRE else ())
    )
    name = "moe_fused_s12v2_" + hashlib.md5(repr(cache_tag).encode()).hexdigest()[:12]

    def tile_of(r, total_m, num_n, xoff=None):
        if const_expr(s2_order in (1, 2, 3)):
            # Blocks in the order in which stage 1 finishes them: stage 1 (xcd
            # swizzle 1) gives each of the 8 XCDs a contiguous range of blocks and
            # runs them in order, so take position p of every range before p + 1.
            eight = fx.Int32(8)
            if const_expr(s2_order in (2, 3)):
                # all n tiles of a block on one XCD: runs of num_n tiles dealt
                # round-robin to the XCDs (the rest keeps its index)
                xq = r % eight
                inx = _udiv(r, eight)
                cw = num_n
                sup = cw * eight
                nfull = _udiv(total_m * num_n, sup) * sup
                ic = _udiv(inx, cw)
                tl = ic * sup + xq * cw + (inx - ic * cw)
                r = (r < nfull).select(tl, r)
            j = _udiv(r, num_n)
            n_ = r - j * num_n
            qb = _udiv(total_m, eight)
            rb = total_m - qb * eight
            main = qb * eight
            p = _udiv(j, eight)
            x = j - p * eight
            if const_expr(s2_order == 3):
                # the range whose stage-1 tiles ran on this workgroup's XCD
                x = (x + xoff) % eight
            m_main = x * qb + (x < rb).select(x, rb) + p
            x2 = j - main
            m_tail = x2 * qb + x2 + qb
            return (j < main).select(m_main, m_tail), n_
        if gnum > 0:  # the standalone kernel's spatially-local tile order
            return _spart_output_tile_index(r, total_m, num_n, gnum, m01)
        m = _udiv(r, num_n)
        return m, r - m * num_n

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def fused_v2(
        a1_nv: fx.Pointer,
        a1_eid: fx.Pointer,
        q_cum: fx.Int64,
        a_ws: fx.Pointer,
        i1_inter: fx.Int32,
        i1_nblk: fx.Int32,
        j_hidden: fx.Int32,
        q_eids: fx.Int64,
        a1_out: fx.Pointer,
        a1_x: fx.Pointer,
        a1_w: fx.Pointer,
        a1_sx: fx.Pointer,
        a1_sw: fx.Pointer,
        a1_sid: fx.Pointer,
        a1_swt: fx.Pointer,
        a1_bias: fx.Pointer,
        a1_osc: fx.Pointer,
        i1_tokens: fx.Int32,
        i1_k: fx.Int32,
        f1_b: fx.Float32,
        f1_br: fx.Float32,
        f1_lb: fx.Float32,
        f1_lbr: fx.Float32,
        f1_lim: fx.Float32,
        q_aq: fx.Int64,
        q_asc: fx.Int64,
        q_bq: fx.Int64,
        q_bsc: fx.Int64,
        q_stids: fx.Int64,
        q_sw: fx.Int64,
        q_bias: fx.Int64,
        j_m: fx.Int32,
        j_mmb: fx.Int32,
        j_inter: fx.Int32,
        q_out: fx.Int64,
    ):
        _ = cache_tag
        gx1, gy1 = (fx.Index(g) for g in grid1(i1_inter, i1_nblk))
        n1 = gx1 * gy1
        num_n = _udiv(j_hidden, BN)
        tid = fx.Int32(gpu.thread_id("x"))
        s1_done, s2_wait, s2_done, s2_wait_pre = _counter_hooks(
            fx.Int64(ptrtoint(a_ws)), tid, fx.Int32(gx1), num_n, experts=E
        )
        bid = gpu.block_id("x")
        alloc = fx.SharedAllocator(static=False)
        lds_hi = [0]
        if bid < n1:
            _FUSED_S12_HOOKS.clear()
            _FUSED_S12_HOOKS.update(
                bid={"x": bid % gx1, "y": bid // gx1},
                grid={"x": gx1, "y": gy1},
                wt=True,
                s1_done=s1_done,
                alloc=alloc,
            )
            emit1(
                a1_out,
                a1_x,
                a1_w,
                a1_sx,
                a1_sw,
                a1_w,
                a1_sw,
                a1_sid,
                a1_eid,
                a1_swt,
                a1_nv,
                a1_bias,
                a1_osc,
                i1_tokens,
                i1_inter,
                i1_k,
                i1_nblk,
                f1_b,
                f1_br,
                f1_lb,
                f1_lbr,
                f1_lim,
            )
            _FUSED_S12_HOOKS.clear()
            _lds_rewind(alloc, lds_hi, False)
        else:
            lds = _allocate(alloc, storage2)
            r = fx.Int32(bid - n1)
            lane = tid % fx.Int32(64)
            wave = rocdl.readfirstlane(T.i32, _to_raw(tid // fx.Int32(64)))
            total_m = _udiv(fx.Int32(global_typed_ptr(q_cum, T.i32)[0]), BM)
            if r < total_m * num_n:
                m, n = tile_of(r, total_m, num_n, fx.Int32(n1) % fx.Int32(8))
                if const_expr(FUSE_S2_EPRE):
                    # the expert ids load together with the poll's first read, and
                    # the tile takes them instead of loading them after the barrier
                    e_raw_ = fx.Int32(global_typed_ptr(q_eids, T.i32)[m])
                    nxt_raw_ = fx.Int32(
                        global_typed_ptr(q_eids, T.i32)[m + fx.Int32(1)]
                    )
                    s2_wait_pre(m, e_raw_)
                    e_pre_ = rocdl.readfirstlane(T.i32, _to_raw(e_raw_))
                    nxt_pre_ = rocdl.readfirstlane(T.i32, _to_raw(nxt_raw_))
                    e_ok = fx.Uint32(fx.Int32(e_pre_)) < fx.Uint32(E)
                    _FUSED_PRE.update(e=e_pre_, nxt=nxt_pre_)
                else:
                    e_ok = fx.Uint32(
                        fx.Int32(global_typed_ptr(q_eids, T.i32)[m])
                    ) < fx.Uint32(E)
                if const_expr(tile2_multi is not None):
                    e_here = fx.Int32(global_typed_ptr(q_eids, T.i32)[m])
                    m_prev = (m > fx.Int32(0)).select(m - fx.Int32(1), m)
                    m_next = (m + fx.Int32(1) < total_m).select(m + fx.Int32(1), m)
                    e_prev = fx.Int32(global_typed_ptr(q_eids, T.i32)[m_prev])
                    e_next = fx.Int32(global_typed_ptr(q_eids, T.i32)[m_next])
                    multi_i = (
                        ((m_prev != m) & (e_prev == e_here))
                        | ((m_next != m) & (e_next == e_here))
                    ).select(fx.Int32(1), fx.Int32(0))
                    multi = fx.Int32(
                        rocdl.readfirstlane(T.i32, _to_raw(multi_i))
                    ) != fx.Int32(0)
                if const_expr(not FUSE_S2_EPRE):
                    s2_wait(m, e_ok, e_ok)
                if const_expr(tile2_multi is not None):
                    if multi:
                        tile2_multi(
                            q_aq,
                            q_asc,
                            q_bq,
                            q_bsc,
                            q_eids,
                            q_stids,
                            q_sw,
                            q_bias,
                            q_out,
                            m,
                            n,
                            lane,
                            wave,
                            j_m,
                            j_mmb,
                            j_inter,
                            j_hidden,
                            lds,
                        )
                    else:
                        tile2(
                            q_aq,
                            q_asc,
                            q_bq,
                            q_bsc,
                            q_eids,
                            q_stids,
                            q_sw,
                            q_bias,
                            q_out,
                            m,
                            n,
                            lane,
                            wave,
                            j_m,
                            j_mmb,
                            j_inter,
                            j_hidden,
                            lds,
                        )
                else:
                    tile2(
                        q_aq,
                        q_asc,
                        q_bq,
                        q_bsc,
                        q_eids,
                        q_stids,
                        q_sw,
                        q_bias,
                        q_out,
                        m,
                        n,
                        lane,
                        wave,
                        j_m,
                        j_mmb,
                        j_inter,
                        j_hidden,
                        lds,
                    )
                _FUSED_PRE.clear()
                gpu.barrier()
                s2_done(m, e_ok, e_ok)
            _lds_rewind(alloc, lds_hi, True, lds_target)

    @flyc.jit
    def launch(
        a1_out: fx.Pointer,
        a1_x: fx.Pointer,
        a1_w: fx.Pointer,
        a1_sx: fx.Pointer,
        a1_sw: fx.Pointer,
        a1_sid: fx.Pointer,
        a1_eid: fx.Pointer,
        a1_swt: fx.Pointer,
        a1_nv: fx.Pointer,
        a1_bias: fx.Pointer,
        a1_osc: fx.Pointer,
        i1_tokens: fx.Int32,
        i1_inter: fx.Int32,
        i1_k: fx.Int32,
        i1_nblk: fx.Int32,
        f1_b: fx.Float32,
        f1_br: fx.Float32,
        f1_lb: fx.Float32,
        f1_lbr: fx.Float32,
        f1_lim: fx.Float32,
        q_aq: fx.Int64,
        q_asc: fx.Int64,
        q_bq: fx.Int64,
        q_bsc: fx.Int64,
        q_eids: fx.Int64,
        q_cum: fx.Int64,
        q_stids: fx.Int64,
        q_sw: fx.Int64,
        q_bias: fx.Int64,
        j_m: fx.Int32,
        j_mmb: fx.Int32,
        j_gb: fx.Int32,
        j_inter: fx.Int32,
        j_hidden: fx.Int32,
        q_out: fx.Int64,
        q_osc: fx.Int64,
        a_ws: fx.Pointer,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        _ = cache_tag
        gx1, gy1 = (fx.Index(g) for g in grid1(i1_inter, i1_nblk))
        total = gx1 * gy1 + fx.Index(
            j_gb * fx.Int32(fx.Uint32(j_hidden) // fx.Uint32(BN))
        )
        launcher = fused_v2(
            a1_nv,
            a1_eid,
            q_cum,
            a_ws,
            i1_inter,
            i1_nblk,
            j_hidden,
            q_eids,
            a1_out,
            a1_x,
            a1_w,
            a1_sx,
            a1_sw,
            a1_sid,
            a1_swt,
            a1_bias,
            a1_osc,
            i1_tokens,
            i1_k,
            f1_b,
            f1_br,
            f1_lb,
            f1_lbr,
            f1_lim,
            q_aq,
            q_asc,
            q_bq,
            q_bsc,
            q_stids,
            q_sw,
            q_bias,
            j_m,
            j_mmb,
            j_inter,
            q_out,
        )
        if const_expr(comp_multi is not None):
            ctx = CompilationContext.get_current()
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = convert_to_mlir_attr(int(occ))
        launcher.launch(grid=(total, 1, 1), block=(256, 1, 1), stream=stream)
        if const_expr(FUSE_S2_HSKIP):
            ctx = CompilationContext.get_current()
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = convert_to_mlir_attr(int(occ))

    if FUSE_KARG_PRELOAD:
        # the head's arguments come first in the signature: preload them into SGPRs
        launch.compile_hints.setdefault("llvm_options", {})[
            "amdgpu-kernarg-preload-count"
        ] = int(FUSE_KARG_PRELOAD)
    return launch


# ---------------------------------------------------------------------------
# Part 3: the stage-2 kernel builder (from mxmoe_dispatcher.py)
# ---------------------------------------------------------------------------
from flydsl.expr.typing import BFloat16 as _BF16
from flydsl.expr.typing import Float32 as _F32
from flydsl.expr.typing import Int8
from flydsl.expr.typing import Int32 as _I32
from flydsl.expr.typing import Vector as _Vec
from flydsl.expr.typing import as_ir_value as _raw_ir

import aiter.ops.flydsl.kernels.mxmoe_gemm_v2 as _mxv2
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _udiv
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_typed_ptr as _lds_typed_ptr
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import lds_vec_load as _lds_vec_load
from aiter.ops.flydsl.kernels.mxmoe_gemm_v2 import (
    gemm2_body_v2,
    issue_a_load_lds_dt,
    kStages,
    scatter_lds_pairs_bytes,
)

# The stage-2 epilogue of this file (bf16 route rows, weights applied before the bf16
# rounding as aiter does). It is used only while the stage-2 kernel of this file is
# traced (mode set); every other caller gets aiter's epilogue unchanged.
#   mode "eager": the route weights and the sorted ids are loaded before the K loop;
#   mode "lazy":  they are loaded together by the first epilogue thunk.
_G2_EPI = {"mode": None, "packed": None}
_g2_epilog_orig = _mxv2.atomic_bf16_epilog


def _g2_flat_buffer(arg, elem_ty, align):
    ptr = global_typed_ptr(arg, elem_ty, align=align)
    view = fx.Tensor(fx.make_view(ptr, fx.make_layout((1, 1), (1, 1))))
    return fx.rocdl.make_buffer_tensor(view, max_size=True)


def _g2_load_scalar(atom, src, index, elem_ty):
    frag = fx.make_rmem_tensor(1, elem_ty)
    fx.copy(atom, src[None, index], frag)
    return frag.load()[0]


def _g2_epilog_fast(
    lds_acc_base,
    accm,
    arg_out,
    arg_stids,
    arg_sweights,
    arg_bias,
    expert_id,
    m_row,
    n_block_idx,
    wave,
    lane,
    i32_M,
    BM,
    N_OUT,
    *,
    BN=256,
    use_reduce=False,
    topk=1,
    g2_bf16_lds=False,
    route_out_fp8=False,
    route_out_fp4=False,
    g2_defer_weight=0,
    g2_epi_lanes=None,
    enable_bias=False,
    emit_thunks=None,
    lds_ready=False,
    prefetched_ids=None,
    output_n_base=0,
    output_width=None,
    reduce_store_cache_modifier=None,
    write_limit=None,
    **_unused,
):
    assert use_reduce and g2_bf16_lds and not (route_out_fp8 or route_out_fp4)
    assert not g2_defer_weight and not enable_bias and output_width is None
    assert reduce_store_cache_modifier is not None and g2_epi_lanes is None
    EPI_LANES = min(32, BN // 8)  # 8 bf16 (16 bytes) per lane and store
    EPI_ROWS = 256 // EPI_LANES
    assert BM % EPI_ROWS == 0 and BN % (EPI_LANES * 8) == 0, (BM, BN)
    M_REPS = BM // EPI_ROWS
    numAccN = (BN // 4) // 16
    wave_n = BN // 4
    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    tx_i32 = fx.Int32(gpu.thread_id("x"))
    m_lane = tx_i32 // EPI_LANES
    n_lane = tx_i32 % EPI_LANES
    load_i32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), _I32)
    load_f32 = fx.make_copy_atom(fx.rocdl.BufferCopy32b(), _F32)

    if const_expr(not lds_ready):
        assert emit_thunks is not None
        stids = _g2_flat_buffer(arg_stids, T.i32, 4)
        sweights = _g2_flat_buffer(arg_sweights, T.f32, 4)
        lds_bf16 = _lds_typed_ptr(lds_acc_base, T.bf16, align=2)
        state = {}

        def issue_ids():
            _G2_EPI["packed"] = [
                _g2_load_scalar(load_i32, stids, m_row + mr * EPI_ROWS + m_lane, _I32)
                for mr in range_constexpr(M_REPS)
            ]

        def issue_w():
            state["w"] = [
                [
                    _g2_load_scalar(
                        load_f32,
                        sweights,
                        m_row + fx.Int32(i * 16) + lane_div_16 * 4 + v,
                        _F32,
                    )
                    for v in range_constexpr(4)
                ]
                for i in range_constexpr(BM // 16)
            ]

        def issue_loads():
            state["w"] = [
                [
                    _g2_load_scalar(
                        load_f32,
                        sweights,
                        m_row + fx.Int32(i * 16) + lane_div_16 * 4 + v,
                        _F32,
                    )
                    for v in range_constexpr(4)
                ]
                for i in range_constexpr(BM // 16)
            ]
            _G2_EPI["packed"] = [
                _g2_load_scalar(load_i32, stids, m_row + mr * EPI_ROWS + m_lane, _I32)
                for mr in range_constexpr(M_REPS)
            ]

        if const_expr(_G2_EPI["mode"] == "eager"):
            issue_loads()
        elif const_expr(_G2_EPI["mode"] == "late"):
            # issued just before the drain wait ahead of the last K step, so their
            # latency overlaps that of the last weight tile
            _G2_EPI["pre_wait"] = issue_loads
        elif const_expr(_G2_EPI["mode"] == "perm"):
            # one weight and one id per lane (row lane % BM), loaded before the drain
            # wait; each lane takes the values of its rows by ds_bpermute, so they
            # hold 2 VGPRs instead of one per row
            def issue_one():
                row = lane % fx.Int32(BM)
                state["w1"] = _g2_load_scalar(load_f32, sweights, m_row + row, _F32)
                _G2_EPI["id1"] = _g2_load_scalar(load_i32, stids, m_row + row, _I32)

            _G2_EPI["pre_wait"] = issue_one

            def perm_w():
                w1 = fx.Float32(state["w1"]).bitcast(fx.Int32)
                state["w"] = [
                    [
                        fx.Int32(
                            rocdl.ds_bpermute(
                                T.i32,
                                (fx.Int32(i * 16) + lane_div_16 * 4 + v) * fx.Int32(4),
                                w1,
                            )
                        ).bitcast(fx.Float32)
                        for v in range_constexpr(4)
                    ]
                    for i in range_constexpr(BM // 16)
                ]

            state["perm_w"] = perm_w
        elif const_expr(_G2_EPI["mode"] == "latew"):
            # only the route weights before the drain wait; the ids by the first
            # epilogue step, so they are in flight over the rest of the last K step
            _G2_EPI["pre_wait"] = issue_w

        def write_j(J):
            if "perm_w" in state:
                if "w1" not in state:
                    issue_one()
                if "w" not in state:
                    state["perm_w"]()
            if "w" not in state:
                issue_w()
            if _G2_EPI["packed"] is None and "perm_w" not in state:
                issue_ids()
            w = state["w"]
            for i in range_constexpr(BM // 16):
                row_base = fx.Int32(i * 16) + lane_div_16 * 4
                col = wave * wave_n + J * 16 + lane_mod_16
                vec = _Vec(accm[i][J].load())
                for v0 in range_constexpr(0, 4, 2):
                    pk = _Vec.from_elements(
                        [
                            fx.Float32(vec[v0]) * fx.Float32(w[i][v0]),
                            fx.Float32(vec[v0 + 1]) * fx.Float32(w[i][v0 + 1]),
                        ],
                        _F32,
                    ).to(_BF16)
                    for h in range_constexpr(2):
                        lds_bf16[(row_base + v0 + h) * BN + col] = pk[h]

        for J in range_constexpr(numAccN):
            emit_thunks.append(lambda J=J: write_j(J))
        return

    packed = _G2_EPI["packed"]
    if const_expr(_G2_EPI.get("id1") is not None):
        id1 = fx.Int32(_G2_EPI["id1"])
        packed = [
            fx.Int32(
                rocdl.ds_bpermute(
                    T.i32, (fx.Int32(mr * EPI_ROWS) + m_lane) * fx.Int32(4), id1
                )
            )
            for mr in range_constexpr(M_REPS)
        ]
    out_bf16 = _g2_flat_buffer(arg_out, T.bf16, 4)
    store_vec = 8
    group_n = EPI_LANES * store_vec
    col_start = n_lane * store_vec
    st_atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(reduce_store_cache_modifier), _BF16
    )
    token_limit = i32_M if const_expr(write_limit is None) else write_limit

    def store_one_mr(token_id, route_slot, mr):
        row_in_block = fx.Int32(mr * EPI_ROWS) + m_lane
        out_row = fx.Int64(token_id * fx.Int32(topk) + route_slot)
        row_base_addr = out_row * fx.Int64(N_OUT) + fx.Int64(
            n_block_idx * BN + col_start
        )
        for s in range_constexpr(BN // group_n):
            idx0 = row_in_block * BN + col_start + s * group_n
            pk = _Vec(
                _lds_vec_load(
                    lds_acc_base,
                    idx0 * 2,
                    _Vec.make_type(store_vec, _BF16),
                    _BF16,
                    align=16,
                )
            )
            out_frag = fx.make_rmem_tensor(store_vec, _BF16)
            out_frag.store(pk)
            fx.copy(
                st_atom, out_frag, out_bf16[None, row_base_addr + fx.Int64(s * group_n)]
            )

    for mr in range_constexpr(M_REPS):
        token_id = packed[mr] & fx.Int32(0x00FFFFFF)
        route_slot = packed[mr] >> fx.Int32(24)

        @flyc.jit
        def store_if_valid(token_id, route_slot, mr):
            valid = (token_id < token_limit) & (route_slot < fx.Int32(topk))
            if valid:
                store_one_mr(token_id, route_slot, mr)

        store_if_valid(token_id, route_slot, mr)


def _g2_epilog_dispatch(*args, **kw):
    if _G2_EPI["mode"] is None:
        return _g2_epilog_orig(*args, **kw)
    return _g2_epilog_fast(*args, **kw)


_mxv2.atomic_bf16_epilog = _g2_epilog_dispatch


def _g2_set_mode(mode):
    _G2_EPI["mode"] = mode
    _G2_EPI["packed"] = None
    _G2_EPI["pre_wait"] = None
    _G2_EPI["id1"] = None


class _G2RocdlProxy:
    """rocdl for aiter's stage-2 body: runs a pending epilogue load hook before the
    first s_waitcnt after it is set, while this file's stage 2 is traced."""

    def __getattr__(self, attr):
        return getattr(rocdl, attr)

    def s_waitcnt(self, *args, **kwargs):
        hook = _G2_EPI.get("pre_wait")
        if hook is not None and _G2_EPI["mode"] is not None:
            _G2_EPI["pre_wait"] = None
            hook()
        return rocdl.s_waitcnt(*args, **kwargs)


_mxv2.rocdl = _G2RocdlProxy()


def _gemm2_body_deep(
    lds_base_i32,
    arg_ascale,
    arg_bq,
    arg_bscale,
    arg_eids,
    arg_stids,
    arg_sweights,
    arg_bias,
    i32_M,
    i32_max_m_blocks,
    arg_out,
    lane,
    wave,
    i32_inter,
    i32_hidden,
    *,
    mn_idx,
    BM,
    BN,
    BK,
    INTER_MAX,
    K_VALID,
    topk,
    SBM,
    g2_epi_lanes,
    reduce_store_cache_modifier,
    write_limit,
    B_DEPTH,
    b_cm=0,
    last_nt=False,
    c_lds_off=0,
    issue_a=None,
    m_live=None,
    route_out_fp8=False,
    g2_defer_weight=False,
    g2_out_pitch_align=0,
    g2_scale_blk=8,
    e_pre=None,
):
    """gemm2_body_v2 of aiter for one path only (fp8 A resident in LDS for every K tile,
    fp4 B, bf16 or MXFP8 route rows through the epilogue that _g2_epilog_dispatch picks),
    with the B (weight) tiles loaded B_DEPTH - 1 K tiles ahead of their MFMAs instead of one.
    """
    kMChunks = BM // 16
    kHalves = BK // 128
    tilesPerScaleChunk = 256 // BK
    numAccN = (BN // 4) // 16
    nPairs = max(1, numAccN // 2)
    kScaleSubBlocks = max(1, kMChunks // 2)
    # 16-row chunks with live rows (the rest is padding: no A reads, no MFMAs)
    # m_live: None, or (cond, chunks): a runtime condition that the upper rows are live,
    # tested after the prologue's loads are out; else only `chunks` 16-row chunks run
    live_cell = [kMChunks]
    KH_TILE_A = BK
    slot_bytes = BM * KH_TILE_A
    K_rt = fx.Int32(i32_inter)
    kc_rt = _udiv(K_rt + 255, fx.Int32(256))
    kAS_per_chunk_dw = kc_rt * fx.Int32(64)
    kBS_stride_n0_dw = kc_rt * fx.Int32(64)
    N_OUT_rt = fx.Int32(i32_hidden)
    kbs_per_expert_dw = _udiv(N_OUT_rt, fx.Int32(32)) * kBS_stride_n0_dw
    KH4 = _udiv(K_rt, fx.Int32(8))
    K_TILES_MAX = (K_VALID + BK - 1) // BK
    K_SCALE_CHUNKS_MAX = (INTER_MAX + 255) // 256

    def valid_klanes(kt_c, half):
        return max(0, min(4, (K_VALID - kt_c * BK - half * 128) // 32))

    def klane_pad(kt_c, half):
        nv = valid_klanes(kt_c, half)
        if const_expr(nv >= 4):
            return None
        return lane // 16 >= fx.Int32(nv)

    m_block_idx = mn_idx[0]
    n_blocks = tuple(mn_idx[1:])
    eids_ptr = global_typed_ptr(arg_eids, T.i32)
    m_row = m_block_idx * BM
    if const_expr(e_pre is not None):
        e = e_pre
    elif const_expr(_FUSED_PRE.get("e") is not None and SBM == BM):
        e = _FUSED_PRE["e"]
    elif const_expr(SBM == BM):
        e = rocdl.readfirstlane(T.i32, _raw_ir(eids_ptr[m_block_idx]))
    else:
        e = rocdl.readfirstlane(T.i32, _raw_ir(eids_ptr[_udiv(m_row, fx.Int32(SBM))]))

    lane_div_16 = lane // 16
    lane_mod_16 = lane % 16
    s_aq_base = lds_base_i32
    mma_atoms = _mxv2.scale_mma_atoms("fp8", "fp4")
    a_frags = [
        [fx.make_rmem_tensor(8, _I32) for _ in range_constexpr(kHalves)]
        for _ in range_constexpr(kMChunks)
    ]

    def issue_a_ds_read(slot):
        for k in range_constexpr(kHalves):
            for i in range_constexpr(live_cell[0]):
                lds_row = lane_mod_16 + i * 16
                row_off = fx.Int32(slot * slot_bytes) + lds_row * KH_TILE_A
                mask = _mxv2.lds_swizzle_mask_f8(lane_mod_16, KH_TILE_A)
                col0 = lane_div_16 * 16 + k * 128
                col_lo = col0 ^ mask
                col_hi = (col0 + 64) ^ mask
                lo = _Vec(
                    _lds_vec_load(
                        s_aq_base,
                        row_off + col_lo,
                        _Vec.make_type(2, fx.Int64),
                        fx.Int64,
                        align=16,
                    )
                )
                hi = _Vec(
                    _lds_vec_load(
                        s_aq_base,
                        row_off + col_hi,
                        _Vec.make_type(2, fx.Int64),
                        fx.Int64,
                        align=16,
                    )
                )
                a64 = _Vec.from_elements([lo[0], lo[1], hi[0], hi[1]], fx.Int64)
                a_frags[i][k].store(a64.bitcast(fx.Int32))

    sc_copy_atom = fx.make_copy_atom(fx.rocdl.BufferCopy32b(0), 32)
    bsc_copy_atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy32b(int(FUSE_S2_BS_CM) if b_cm else 0), 32
    )
    bsc_copy_atom_nt = fx.make_copy_atom(fx.rocdl.BufferCopy32b(2), 32)
    asc_per_mb = fx.Int32(kScaleSubBlocks) * kAS_per_chunk_dw * fx.Int32(4)
    asc_num = fx.Int64(i32_max_m_blocks) * fx.Int64(asc_per_mb)
    scale_chunk0 = m_row // fx.Int32(32)

    def make_ascale_view(sub):
        base_dw = (scale_chunk0 + fx.Int32(sub)) * kAS_per_chunk_dw
        nrec = asc_num - fx.Int64(base_dw) * 4
        return _mxv2.scale_view(
            arg_ascale,
            base_dw,
            K_SCALE_CHUNKS_MAX,
            k0_stride_dw=64,
            num_records_bytes=nrec,
        )

    ascale_views = [make_ascale_view(sub) for sub in range_constexpr(kScaleSubBlocks)]
    sc_frag_tmpl = ascale_views[0][0, 0, 0, None]

    def scale_chunk_tile(kt):
        return (
            kt
            if const_expr(tilesPerScaleChunk == 1)
            else _udiv(kt, fx.Int32(tilesPerScaleChunk))
        )

    b_catom = fx.make_copy_atom(fx.rocdl.BufferCopy128b(int(b_cm)), 32)
    b_catom_nt = fx.make_copy_atom(fx.rocdl.BufferCopy128b(2), 32)
    lnt_cell = [None]
    if const_expr(last_nt and not b_cm and SBM == BM and len(mn_idx) == 2):
        if const_expr(_FUSED_PRE.get("nxt") is not None):
            nxt_e = _FUSED_PRE["nxt"]
        else:
            nxt_e = rocdl.readfirstlane(
                T.i32, _raw_ir(eids_ptr[m_block_idx + fx.Int32(1)])
            )
        lnt_cell[0] = nxt_e != e

    views = {}

    def set_tile(nb):
        # the weight and weight-scale views of the output tile nb (n block index)
        def make_bq_view(j):
            col = nb * BN + wave * (BN // 4) + j * 16
            return _mxv2.bq_view(arg_bq, e * N_OUT_rt + col, KH4, K_TILES_MAX, kHalves)

        mni_base = nb * (BN // 16 // 2) + wave * (BN // 64 // 2)
        views["nb"] = nb
        views["bq"] = [make_bq_view(j) for j in range_constexpr(numAccN)]
        views["bs"] = [
            _mxv2.scale_view(
                arg_bscale,
                e * kbs_per_expert_dw + (mni_base + mw) * kBS_stride_n0_dw,
                K_SCALE_CHUNKS_MAX,
                k0_stride_dw=_mxv2.kBS_stride_k0_dw,
            )
            for mw in range_constexpr(nPairs)
        ]

    set_tile(n_blocks[0])
    frag_tmpl = views["bq"][0][0, 0, 0, 0, None]

    def issue_b_value_load(dst, j, half, kt_c):
        kt_rt = fx.Int32(kt_c)
        klane = lane_div_16
        src_half = half
        nv = valid_klanes(kt_c, half)
        if const_expr(nv == 0):
            src_half = 0
        elif const_expr(nv < 4):
            klane = (lane_div_16 < fx.Int32(nv)).select(lane_div_16, fx.Int32(nv - 1))
        src = views["bq"][j][klane, lane_mod_16, kt_rt, src_half, None]
        if const_expr(
            lnt_cell[0] is not None and kt_c >= (0 if (int(last_nt) & 2) else 1)
        ):
            # the last block of an expert reads its weights for the last time:
            # those loads go out streaming (nt), per load by a uniform branch
            is_last = lnt_cell[0]

            @flyc.jit
            def _nt_load():
                if is_last:
                    fx.copy(b_catom_nt, src, dst)
                else:
                    fx.copy(b_catom, src, dst)

            _nt_load()
        else:
            fx.copy(b_catom, src, dst)

    def issue_b_load_into(bqf, kt_c):
        for j in range_constexpr(numAccN):
            for half in range_constexpr(kHalves):
                issue_b_value_load(bqf[j][half], j, half, kt_c)

    def make_bq_fragments():
        return [
            [fx.make_fragment_like(frag_tmpl) for _ in range_constexpr(kHalves)]
            for _ in range_constexpr(numAccN)
        ]

    def make_scale_fragments(count):
        return [fx.make_fragment_like(sc_frag_tmpl) for _ in range_constexpr(count)]

    def shift_scale_word(scale, kt_rt):
        if const_expr(tilesPerScaleChunk == 1):
            return scale
        scale_shift = (kt_rt % fx.Int32(tilesPerScaleChunk)) * fx.Int32(16)
        return scale.shrui(scale_shift)

    def unit_scale_pad(word, kt_c):
        for k in range_constexpr(kHalves):
            pad = klane_pad(kt_c, k)
            if const_expr(pad is not None):
                sh = 16 * k
                keep = fx.Int32(~(0xFFFF << sh) & 0xFFFFFFFF)
                word = pad.select((word & keep) | fx.Int32(0x7F7F << sh), word)
        return word

    zero4 = fx.full(4, 0.0, _F32)
    c_frags = [
        [fx.make_rmem_tensor(4, _F32) for _ in range_constexpr(numAccN)]
        for _ in range_constexpr(kMChunks)
    ]
    for i in range_constexpr(kMChunks):
        for J in range_constexpr(numAccN):
            c_frags[i][J].store(zero4)

    def mfma_cluster(bqf, bsf, sa, kt_c, interleave=None):
        kt_rt = fx.Int32(kt_c)
        sa = [
            unit_scale_pad(shift_scale_word(sa[sub], kt_rt), kt_c)
            for sub in range_constexpr(kScaleSubBlocks)
        ]
        sb_words = [
            unit_scale_pad(shift_scale_word(_Vec(bsf[mni].load())[0], kt_rt), kt_c)
            for mni in range_constexpr(nPairs)
        ]
        for J in range_constexpr(numAccN):
            mni, in_b = J // 2, J % 2
            sb = sb_words[mni]
            if const_expr(live_cell[0] == 1):
                # one live 16-row group (BM 32 whose upper half is padding)
                _mxv2.mma_one_j(
                    J,
                    in_b,
                    sa[0],
                    sb,
                    bqf,
                    a_frags,
                    c_frags,
                    mma_atoms,
                    i0=0,
                    single_rg=True,
                    rg_off=0,
                    k_halves=kHalves,
                )
            else:
                for sub in range_constexpr(max(1, live_cell[0] // 2)):
                    _mxv2.mma_one_j(
                        J,
                        in_b,
                        sa[sub],
                        sb,
                        bqf,
                        a_frags,
                        c_frags,
                        mma_atoms,
                        i0=2 * sub,
                        k_halves=kHalves,
                    )
            if const_expr(interleave is not None and J > 0):
                interleave[J - 1]()
        if const_expr(interleave is not None):
            interleave[numAccN - 1]()

    epi_kw = {
        "BN": BN,
        "use_reduce": True,
        "topk": topk,
        "SBM": SBM,
        "g2_bf16_lds": True,
        "route_out_fp8": route_out_fp8,
        "route_out_fp4": False,
        "g2_defer_weight": g2_defer_weight,
        "g2_out_pitch_align": g2_out_pitch_align,
        "g2_scale_blk": g2_scale_blk,
        "g2_epi_lanes": g2_epi_lanes,
        "enable_bias": False,
        "output_n_base": 0,
        "output_width": None,
        "reduce_store_cache_modifier": reduce_store_cache_modifier,
        "write_limit": write_limit,
    }

    c_base = lds_base_i32 + fx.Int32(c_lds_off) if c_lds_off else lds_base_i32

    def _epilog(accm, **kw):
        _g2_epilog_dispatch(
            c_base,
            accm,
            arg_out,
            arg_stids,
            arg_sweights,
            arg_bias,
            e,
            m_row,
            views["nb"],
            wave,
            lane,
            i32_M,
            BM,
            N_OUT_rt,
            **epi_kw,
            **kw,
        )

    KT = K_TILES_MAX
    D = min(B_DEPTH, KT)
    chunk_of = [kt // tilesPerScaleChunk for kt in range(KT)]
    # scale slots by chunk % 2: a chunk's slot is rewritten only once its last tile ran
    # (D - 1 <= tilesPerScaleChunk)
    n_chunks = (
        min(2, chunk_of[-1] + 1) if D - 1 <= tilesPerScaleChunk else chunk_of[-1] + 1
    )
    bq_ring = [make_bq_fragments() for _ in range_constexpr(D)]
    bsf_slots = [make_scale_fragments(nPairs) for _ in range_constexpr(n_chunks)]
    saf_slots = [
        make_scale_fragments(kScaleSubBlocks) for _ in range_constexpr(n_chunks)
    ]

    def issue_scales(kt):
        c = chunk_of[kt] % n_chunks
        for mw in range_constexpr(nPairs):
            bs_src = views["bs"][mw][
                lane_div_16, lane_mod_16, scale_chunk_tile(fx.Int32(kt)), None
            ]
            bs_dst = bsf_slots[c][mw]
            if const_expr(lnt_cell[0] is not None and (int(last_nt) & 4)):
                is_last_s = lnt_cell[0]

                # traced right below, in this iteration
                @flyc.jit
                def _nt_sload():
                    if is_last_s:  # noqa: B023
                        fx.copy(bsc_copy_atom_nt, bs_src, bs_dst)  # noqa: B023
                    else:
                        fx.copy(bsc_copy_atom, bs_src, bs_dst)  # noqa: B023

                _nt_sload()
            else:
                fx.copy(bsc_copy_atom, bs_src, bs_dst)
        for sub in range_constexpr(kScaleSubBlocks):
            fx.copy(
                sc_copy_atom,
                ascale_views[sub][
                    lane_div_16, lane_mod_16, scale_chunk_tile(fx.Int32(kt)), None
                ],
                saf_slots[c][sub],
            )

    def prefetch(kt):
        issue_b_load_into(bq_ring[kt % D], kt)
        if const_expr(kt == 0 or chunk_of[kt] != chunk_of[kt - 1]):
            issue_scales(kt)

    for kt in range_constexpr(D - 1):
        prefetch(kt)
    early = issue_a is not None and D - 1 < KT
    if const_expr(issue_a is not None):
        rocdl.sched_barrier(0)
        issue_a()
        if const_expr(early):
            # the next weight tile goes out before the barrier, behind the A loads
            rocdl.sched_barrier(0)
            prefetch(D - 1)
    rocdl.sched_barrier(0)
    gpu.barrier()

    NT = len(n_blocks)

    def _tile(t):
        if const_expr(t > 0):
            # a fresh epilogue state for this tile (its ids and weights are loaded
            # again by the hook before its drain wait)
            _G2_EPI["packed"] = None
            _G2_EPI["pre_wait"] = None
            _G2_EPI["id1"] = None
        for i in range_constexpr(kMChunks):
            for J in range_constexpr(numAccN):
                c_frags[i][J].store(zero4)
        epi_thunks = []
        _epilog(c_frags, emit_thunks=epi_thunks)

        for kt in range_constexpr(KT):
            if const_expr(kt + D - 1 < KT and not (early and t == 0 and kt == 0)):
                prefetch(kt + D - 1)
            issue_a_ds_read(fx.Int32(kt))
            cur_saf = saf_slots[chunk_of[kt] % n_chunks]
            sa = [
                _Vec(cur_saf[sub].load())[0] for sub in range_constexpr(kScaleSubBlocks)
            ]
            _il = epi_thunks if const_expr(kt == KT - 1) else None
            if const_expr(kt == KT - 1):
                _G2RocdlProxy().s_waitcnt(vmcnt=0, lgkmcnt=0)
                gpu.barrier()
            rocdl.sched_barrier(0)
            rocdl.s_setprio(1)
            mfma_cluster(
                bq_ring[kt % D],
                bsf_slots[chunk_of[kt] % n_chunks],
                sa,
                kt,
                interleave=_il,
            )
            rocdl.s_setprio(0)
            rocdl.sched_barrier(0)

        nb_done = views["nb"]
        if const_expr(t + 1 < NT):
            # the next output tile's first weight tiles go out before this tile's
            # route stores, so they are in flight while the stores drain
            set_tile(n_blocks[t + 1])
            for kt in range_constexpr(D - 1):
                prefetch(kt)
            rocdl.sched_barrier(0)
        nb_next = views["nb"]
        views["nb"] = nb_done
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        _epilog(None, lds_ready=True, prefetched_ids=None)
        views["nb"] = nb_next
        if const_expr(t + 1 < NT):
            rocdl.sched_barrier(0)

    def _all_tiles():
        for t in range_constexpr(NT):
            _tile(t)

    def _half_tiles():
        live_cell[0] = m_live[1]
        _all_tiles()
        live_cell[0] = kMChunks

    if const_expr(m_live is None):
        _all_tiles()
    else:
        upper_live = m_live[0]

        @flyc.jit
        def _live_branch():
            if upper_live:
                _all_tiles()
            else:
                _half_tiles()

        _live_branch()


def _fused_apad_unit(mn_idx, BM, load_pad_ids, pad_rows, issue_all_a_loads, run_unit):
    """A one-launch stage-2 tile whose padding rows load nothing (trace-time helper)."""
    m_row0 = mn_idx[0] * fx.Int32(BM)
    loaded = load_pad_ids(m_row0)
    rocdl.sched_barrier(0)
    run_unit(
        fx.Int32(0),
        mn_idx=mn_idx,
        issue_a=lambda: issue_all_a_loads(m_row0, rows=pad_rows(loaded)),
    )


def _norm_sbm(SBM, BM):
    """Resolve SBM (sort_block_m): None -> SBM==BM."""
    return BM if SBM is None else SBM


def _active_m_blocks_upper_bound(M_logical, topk, NE, BM, SBM):
    """Host-side upper bound for non-persistent GEMM2 M tiles."""
    routes = M_logical * topk
    active_experts = min(routes, NE)
    sort_blocks = (routes + active_experts * (SBM - 1) + SBM - 1) // SBM
    return sort_blocks * (SBM // BM)


def _validate_v2_gemm2_dtypes(a_dtype: str, b_dtype: str) -> None:
    if (a_dtype, b_dtype) not in {
        ("fp4", "fp4"),
        ("fp8", "fp4"),
        ("fp8", "fp8"),
    }:
        raise AssertionError(f"unsupported v2 GEMM2 dtype pair {(a_dtype, b_dtype)!r}")


# ---- gemm2 (down-proj) compile ----
def _spart_output_tile_index(block_1d_id, M0, N0, group_num, m01, nmajor=False):
    """ck_tile GemmSpatiallyLocalTilePartitioner::GetOutputTileIndex: 1D block id -> spatially-local (m_block_idx, n_block_idx). block_1d_id/M0 runtime; N0/group_num/m01 compile-time."""
    gn = fx.Int32(group_num)
    n0 = fx.Int32(N0)
    m01c = fx.Int32(m01)

    # group_size = ceil(M0*N0 / GroupNum); big_group_num = GroupNum - (group_size*GroupNum - M0*N0)
    mn = M0 * n0
    group_size = _udiv(mn + gn - fx.Int32(1), gn)
    big_group_num = gn - (group_size * gn - mn)

    group_id_y = _udiv(block_1d_id, gn)
    group_id_x = block_1d_id - group_id_y * gn

    # remap = group_id_x <= big_group_num ? gx*gs + gy : gx*gs + big - gx + gy
    remap_a = group_id_x * group_size + group_id_y
    remap_b = group_id_x * group_size + big_group_num - group_id_x + group_id_y
    remap = (group_id_x <= big_group_num).select(remap_a, remap_b)

    if nmajor:
        if m01 != 1:
            raise AssertionError("nmajor requires m01==1")
        idx_N0 = _udiv(remap, M0)
        return remap - idx_N0 * M0, idx_N0

    idx_M0 = _udiv(remap, n0)
    idx_N0 = remap - idx_M0 * n0

    # M0_tmp = M0 / M01 ; M0_mod_M01 = M0 - M0_tmp*M01 ; M01_adapt = (idx_M0 < M0 - M0_mod) ? M01 : M0_mod
    M0_tmp = _udiv(M0, m01c)
    M0_mod = M0 - M0_tmp * m01c
    M01_adapt = (idx_M0 < (M0 - M0_mod)).select(m01c, M0_mod)

    idx_M00 = _udiv(idx_M0, m01c)
    idx_M01 = idx_M0 - idx_M00 * m01c
    idx_local = idx_N0 + idx_M01 * n0

    N_out = _udiv(idx_local, M01_adapt)
    loc_mod = idx_local - N_out * M01_adapt

    m_block_idx = loc_mod + idx_M00 * m01c
    n_block_idx = N_out
    return m_block_idx, n_block_idx


def _flat_persistent_tile(pid, bound):
    nxcd = fx.Int32(8)
    xc = fx.Int32(fx.Uint32(pid) % fx.Uint32(nxcd))
    xr = fx.Int32(fx.Uint32(bound) % fx.Uint32(nxcd))
    return xc * _udiv(bound, nxcd) + fx.min(xc, xr) + _udiv(pid, nxcd)


def _pick_epi_lanes(BM, BN, route_out_fp8, g2_scale_blk, nthreads=256):
    if not route_out_fp8:
        return None
    order = (32, 16, 8) if BN >= 512 else (16, 8, 32)
    for lanes in order:
        epi_rows = nthreads // lanes
        route_vec = BN // lanes
        if BM % epi_rows or BN % lanes or route_vec % 4:
            continue
        if g2_scale_blk in (route_vec, 2 * route_vec, 4 * route_vec):
            return lanes
    return None


def compile_gemm2_a4w4_port(
    BM=32,
    BN=256,
    BK=256,
    use_nt=False,
    HIDDEN_MAX=8192,
    epilog="atomic",
    INTER_MAX=8192,
    a_dtype="fp4",
    b_dtype="fp4",
    topk=1,
    SBM=None,
    persist=False,
    cu_num=0,
    g2_bhoist=None,
    g2_ascale_pf=None,
    g2_spart=None,
    g2_bf16_lds=None,
    out_dtype="bf16",
    enable_bias=False,
    g2_prefetch_ids=False,
    _composition=None,
    _reduce_store_cache_modifier=None,
    _input_row_resolver=None,
    _output_n_range=None,
    use_valid_token_count=False,
    g2_scatter_lds_pairs=False,
    K_VALID=None,
    g2_fast_epi=None,
    g2_wpe=None,
    g2_astages=None,
    g2_bdepth=None,
    g2_ntiles=None,
    g2_apad=None,
    g2_hskip=None,
    g2_b_cm=0,
    g2_lastnt=None,
    g2_early_eid=None,
    g2_llvm=0,
    g2_greedy=None,
):
    """Compile gemm2 a4w4 down-proj; epilog 'atomic' (weighted atomic-fadd) or 'reduce' (store into out[token_id*topk+slot]). INTER_MAX must equal the runtime inter_dim (unrolled K-loop); SBM None -> SBM==BM byte-identical.
    K_VALID < INTER_MAX: K columns from K_VALID on are zero padding the kernel neither reads nor needs finite.
    """
    SBM = _norm_sbm(SBM, BM)
    if K_VALID is None or K_VALID >= INTER_MAX:
        K_VALID = INTER_MAX
    if K_VALID % 32 or K_VALID <= 0:
        raise AssertionError(
            f"K_VALID must be a positive multiple of 32, got {K_VALID}"
        )
    if BM not in (16, 32, 64, 128) or epilog not in ("atomic", "reduce", "scatter"):
        raise AssertionError(
            f"mxfp4_moe_gemm2 supports only (BM in {{16,32,64,128}}, "
            f"epilog in {{'atomic','reduce','scatter'}}); "
            f"got (BM={BM}, epilog={epilog})"
        )
    if BN not in (128, 256, 512) or BK not in (128, 256):
        raise AssertionError(
            "mxfp4_moe_gemm2 supports only "
            f"(BN in {{128,256,512}}, BK in {{128,256}}); got (BN={BN}, BK={BK})"
        )
    if SBM % BM != 0:
        raise AssertionError(f"SBM ({SBM}) must be a multiple of BM ({BM})")
    if _composition is None and _input_row_resolver is not None:
        raise ValueError("an input row resolver requires a composition")
    use_reduce = epilog == "reduce"
    use_scatter = epilog == "scatter"
    if use_scatter and BM != 128:
        raise AssertionError(f"epilog='scatter' supports only BM=128 (got BM={BM})")
    if use_scatter and _composition is not None:
        raise ValueError("epilog='scatter' does not support a composition")
    # Composed tiles have no count pointer; their cumsum argument is a placeholder.
    use_valid_token_count = bool(
        use_valid_token_count and epilog == "atomic" and _composition is None
    )
    out_dtype = str(out_dtype).strip().lower()
    if out_dtype not in ("bf16", "fp8", "fp4"):
        raise AssertionError(
            f"out_dtype must be 'bf16', 'fp8' or 'fp4', got {out_dtype!r}"
        )
    route_out_fp8 = out_dtype == "fp8"
    if route_out_fp8 and not use_reduce:
        raise AssertionError("out_dtype='fp8' is supported only with epilog='reduce'")
    scatter_out_fp4 = out_dtype == "fp4" and use_scatter
    # MXFP4 route rows: the fp8 route-out epilogue with packed e2m1 values.
    route_out_fp4 = out_dtype == "fp4" and use_reduce
    if out_dtype == "fp4" and not (use_scatter or use_reduce):
        raise AssertionError("out_dtype='fp4' requires epilog='scatter' or 'reduce'")
    if scatter_out_fp4 and BN not in (128, 256):
        # fp32 C staging is BM*BN*4 bytes of LDS; BN=512 would need 256KB.
        raise AssertionError(
            f"out_dtype='fp4' supports only BN in (128, 256), got {BN}"
        )
    compact_route = _output_n_range is not None
    if compact_route:
        if not route_out_fp8:
            raise ValueError("weighted compact routes require FP8 reduce output")
        g2_defer_weight = False
        g2_out_pitch_align = 0
        g2_scale_blk = 8
    elif route_out_fp8 or route_out_fp4:
        from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
            FP8OUT_PITCH_ALIGN,
            FP8OUT_SCALE_BLK,
        )

        g2_defer_weight = True
        g2_out_pitch_align = FP8OUT_PITCH_ALIGN
        g2_scale_blk = FP8OUT_SCALE_BLK
    else:
        g2_defer_weight = False
        g2_out_pitch_align = 0
        g2_scale_blk = 8
    if g2_bhoist is None:
        g2_bhoist = os.environ.get("MXFP4_G2_BHOIST", "1") == "1"
    g2_bhoist = bool(g2_bhoist)
    if g2_ascale_pf is None:
        g2_ascale_pf = os.environ.get("MXFP4_G2_ASCALE_PF", "1") == "1"
    g2_ascale_pf = bool(g2_ascale_pf)
    if g2_spart is None:
        g2_spart = int(os.environ.get("MXFP4_G2_SPART", "402"))
    g2_spart = int(g2_spart)
    g2_group_num = g2_spart // 100 if g2_spart > 0 else 0
    g2_m01 = g2_spart % 100 if g2_spart > 0 else 0
    if g2_spart > 0 and (g2_group_num < 1 or g2_m01 < 1):
        raise AssertionError(
            f"g2_spart={g2_spart} must encode GroupNum>=1,M01>=1 as GroupNum*100+M01 (e.g. 402)"
        )
    _validate_v2_gemm2_dtypes(a_dtype, b_dtype)
    assert INTER_MAX % BK == 0, f"INTER_MAX must be a multiple of {BK}, got {INTER_MAX}"
    is_f8 = a_dtype == "fp8"
    if g2_bf16_lds is None:
        g2_bf16_lds = os.environ.get("MXFP4_G2_BF16_LDS", "1") == "1"
    g2_bf16_lds = bool(g2_bf16_lds)
    g2_prefetch_ids = bool(g2_prefetch_ids and g2_bf16_lds)
    KH_TILE_A = BK // (1 if is_f8 else 2)  # A LDS K-tile bytes (fp8 256, fp4 128)
    slot_bytes = BM * KH_TILE_A
    if use_scatter:
        aStages = 3
        # fp4 out stages fp32 C in LDS (aliasing the A slots) for the block-32 quant.
        c_lds_bytes = BM * BN * 4 if scatter_out_fp4 else 0
    else:
        c_lds_bytes = BM * BN * (2 if g2_bf16_lds else 4)
        # aStages must exceed kStages: the K-loop ds_reads slot kt%aStages then
        # prefetches kt+kStages into (kt+kStages)%aStages, so equal counts make that
        # DMA rewrite the slot being read (cross-wave: waves DMA their own rows but
        # ds_read all BM rows). Only bump to 3 when the C region already covers it,
        # so lds_bytes and occupancy are unchanged; otherwise keep 2 and let
        # a_slot_alias fence the prefetch instead.
        aStages = 3 if (not g2_bf16_lds or 3 * slot_bytes <= c_lds_bytes) else 2
    if g2_astages is not None and not use_scatter:
        # Every K tile of A gets its own LDS slot: all A loads are issued before
        # the K loop and the K loop needs no barrier between its steps.
        aStages = max(aStages, (min(K_VALID, INTER_MAX) + BK - 1) // BK)
    a_slot_alias = aStages <= kStages
    lds_bytes = max(c_lds_bytes, aStages * slot_bytes)
    # G2_NT output tiles (same m block, next n blocks) per workgroup: the C tile gets
    # its own LDS region after the A slots, which the later tiles read again.
    G2_NT = int(g2_ntiles or 1)
    g2_c_off = 0
    if G2_NT > 1:
        assert g2_bdepth is not None and g2_spart == -2 and SBM == BM
        g2_c_off = aStages * slot_bytes
        lds_bytes = g2_c_off + c_lds_bytes
    # _ldspa: the bf16 scatter epilogue writes C through LDS with 16-byte nt stores.
    g2_scatter_lds_pairs = bool(g2_scatter_lds_pairs)
    if g2_scatter_lds_pairs:
        if not use_scatter or scatter_out_fp4 or enable_bias:
            raise AssertionError(
                "g2_scatter_lds_pairs (_ldspa) needs epilog='scatter', bf16 output and no bias"
            )
        lds_bytes = max(lds_bytes, scatter_lds_pairs_bytes(BM, BN))
    K_TILES_RT_MAX = (K_VALID + BK - 1) // BK
    g2_apre = aStages >= K_TILES_RT_MAX
    a_preload = min(aStages, K_TILES_RT_MAX) if g2_apre else kStages
    # N_OUT = model_dim/hidden is runtime; HIDDEN_MAX is a compile/cache bucket
    # so different runtime hidden sizes can reuse one compiled launcher.
    assert (
        HIDDEN_MAX % BN == 0
    ), f"HIDDEN_MAX must be a multiple of {BN}, got {HIDDEN_MAX}"
    if _output_n_range is None:
        output_n_base = 0
        output_width = None
        output_range_tag = ""
    else:
        output_n_base, output_n_end = _output_n_range
        if (
            output_n_base < 0
            or output_n_end > HIDDEN_MAX
            or output_n_base >= output_n_end
            or output_n_base % BN
            or output_n_end % BN
        ):
            raise ValueError(
                f"invalid output N range {_output_n_range} for "
                f"HIDDEN_MAX={HIDDEN_MAX}, BN={BN}"
            )
        if _composition is None:
            raise ValueError("output N range requires a composition")
        output_width = output_n_end - output_n_base
        output_range_tag = f"_nr{output_n_base}x{output_n_end}"

    # Kernel-name tags empty on the default so its name/IR stays byte-identical (each variant distinct).
    atag = "_a8" if is_f8 else ""
    btag = "_w8" if b_dtype == "fp8" else ""
    if use_scatter:
        etag = "scatter"
    elif use_reduce:
        etag = f"reduce_tk{topk}"
    else:
        etag = "atomic"
    sbm_tag = "" if SBM == BM else f"_sbm{SBM}"
    shared_scale_tag = "_shared_scale" if BM < 32 and SBM != BM else ""
    persist_flat = use_scatter
    persist = bool(persist or persist_flat)
    if persist and cu_num <= 0:
        raise AssertionError(f"persist=True requires cu_num>0, got {cu_num}")
    if persist and is_f8 and not persist_flat:
        # fp8-A gemm2 persist is a known-broken F2 combo (cos=0 at large M); fail fast.
        raise AssertionError(
            "a8w4/fp8-A gemm2 persist is not supported (known-broken F2 path: cos=0 at large M). "
            "Use persist only with a_dtype='fp4', or run a8w4 with persist=False."
        )
    if persist_flat:
        persist_tag = f"_pflat_cu{cu_num}"
    elif persist:
        persist_tag = f"_persist_cu{cu_num}"
    else:
        persist_tag = ""
    bh_tag = "_bhoist" if g2_bhoist else ""
    apf_tag = "_apf" if g2_ascale_pf else ""
    spart_tag = (
        f"_spart{g2_group_num}x{g2_m01}"
        if g2_spart > 0
        else (f"_xcdmap{-g2_spart}" if g2_spart < 0 else "")
    )
    bf16lds_tag = "_bf16lds" if g2_bf16_lds else ""
    noil_tag = "_noil" if g2_bf16_lds and compact_route else ""
    dw_tag = "_dw" if g2_defer_weight else ""
    pitch_tag = (
        f"_pa{g2_out_pitch_align}"
        if ((route_out_fp8 or route_out_fp4) and g2_out_pitch_align)
        else ""
    )
    sblk_tag = (
        f"_sblk{g2_scale_blk}"
        if ((route_out_fp8 or route_out_fp4) and g2_scale_blk != 8)
        else ""
    )
    out_tag = "_fp8out" if route_out_fp8 else ("_f4out" if out_dtype == "fp4" else "")
    compact_tag = "_weighted_compact_s8" if compact_route else ""
    route_guard_tag = "_routeguard" if use_reduce else ""
    valid_tokens_tag = "_valid_tokens" if use_valid_token_count else ""
    tile_tag = "" if (BN, BK) == (256, 256) else f"_bn{BN}_bk{BK}"
    bias_tag = "_bias" if enable_bias else ""
    ldspa_tag = "_ldspa" if g2_scatter_lds_pairs else ""
    kvalid_tag = "" if K_VALID == INTER_MAX else f"_kv{K_VALID}"
    g2_epi_lanes = _pick_epi_lanes(BM, BN, route_out_fp8 or route_out_fp4, g2_scale_blk)
    tag = f"hmax{HIDDEN_MAX}_imax{INTER_MAX}{kvalid_tag}_bm{BM}{tile_tag}{'_nt' if use_nt else ''}_{etag}{atag}{btag}{sbm_tag}{shared_scale_tag}{persist_tag}{bh_tag}{apf_tag}{spart_tag}{bf16lds_tag}{noil_tag}{dw_tag}{pitch_tag}{sblk_tag}{out_tag}{compact_tag}{bias_tag}{output_range_tag}{ldspa_tag}_v2_biasabi7{route_guard_tag}"
    if _reduce_store_cache_modifier is not None and _composition is None:
        tag = f"{tag}_wst{_reduce_store_cache_modifier}"
    if g2_fast_epi is not None:
        tag = f"{tag}_fe{g2_fast_epi}"
    if g2_wpe is not None:
        tag = f"{tag}_wpe{g2_wpe}"
    if g2_llvm:
        tag = f"{tag}_ll{int(g2_llvm)}"
    if g2_greedy is not None and not g2_greedy:
        tag = f"{tag}_ngr"
    if g2_astages is not None:
        tag = f"{tag}_ares"
    if g2_bdepth is not None:
        tag = f"{tag}_bd{g2_bdepth}"
    if g2_b_cm:
        tag = f"{tag}_bcm{g2_b_cm}" + (f"s{FUSE_S2_BS_CM}" if FUSE_S2_BS_CM else "")
    if g2_lastnt:
        tag = f"{tag}_lnt" + ("" if int(g2_lastnt) == 1 else f"{int(g2_lastnt)}")
    if g2_ntiles is not None and int(g2_ntiles) > 1:
        tag = f"{tag}_nt{g2_ntiles}"
    if g2_apad:
        tag = f"{tag}_apad"
    if _composition is not None and FUSE_S2_APAD and g2_bdepth is not None:
        tag = f"{tag}_fapad"
        if FUSE_S2_HSKIP and BM == 32 and SBM == BM:
            tag = f"{tag}_fhsk"
    hskip = (
        bool(g2_hskip) and (BM == 64 or (BM == 32 and int(g2_hskip) == 2)) and SBM == BM
    )
    if hskip:
        tag = f"{tag}_hsk"
        if g2_early_eid:
            tag = f"{tag}_eeid"
    name = f"gemm2_a4w4_port_{tag}{valid_tokens_tag}" + (
        "_idpf" if g2_prefetch_ids else ""
    )

    @fx.struct
    class SharedStorage:
        buf: fx.Array[Int8, lds_bytes, 16]

    def resolve_input_rows(arg_stids, i32_M, m_row, wave, lane):
        lanes_per_row = KH_TILE_A // 16
        rows_per_call = 64 // lanes_per_row
        rows_per_wave = BM // 4
        if rows_per_wave < rows_per_call:
            gather_base_row = (wave % fx.Int32(BM // rows_per_call)) * rows_per_call
            n_row_groups = 1
        else:
            gather_base_row = wave * rows_per_wave
            n_row_groups = rows_per_wave // rows_per_call
        lane_row = lane // lanes_per_row
        rows = []
        for g in range_constexpr(n_row_groups):
            local_row = gather_base_row + g * rows_per_call + lane_row
            packed = global_typed_ptr(arg_stids, T.i32)[m_row + local_row]
            rows.append(_input_row_resolver(packed, i32_M))
        return rows

    @flyc.jit
    def _gemm2_kernel_body(
        arg_aq,
        arg_ascale,
        arg_bq,
        arg_bscale,
        arg_eids,
        arg_cumsum,
        arg_stids,
        arg_sweights,
        arg_bias,
        arg_out,
        arg_out_scale,
        bx_i32,
        lane,
        wave,
        i32_M,
        i32_max_m_blocks,
        i32_inter,
        i32_hidden,
        i32_grid_blocks,
        lds,
        mn_idx=None,
        resolved_input_rows=(),
    ):
        if const_expr(use_scatter):
            i32_inter = fx.Int32(INTER_MAX)
            i32_hidden = fx.Int32(HIDDEN_MAX)
        num_n_blocks = _udiv(i32_hidden, BN)
        k_bytes = _udiv(i32_inter, 1 if is_f8 else 2)
        aq_rows = (
            fx.Int64(i32_M) * fx.Int64(topk)
            if len(resolved_input_rows) > 0
            else fx.Int64(i32_max_m_blocks) * fx.Int64(BM)
        )
        aq_num = aq_rows * fx.Int64(k_bytes)
        lds_base_i32 = fx.Int32(fx.ptrtoint(lds.buf.ptr))

        def load_pad_ids(m_row0):
            # the sorted ids of the A rows this lane DMAs (one per row group)
            lanes_per_row = KH_TILE_A // 16
            rows_per_call = 64 // lanes_per_row
            rows_per_wave = BM // 4
            partial = rows_per_wave < rows_per_call
            ng = 1 if partial else rows_per_wave // rows_per_call
            base = (
                (wave % fx.Int32(BM // rows_per_call)) * rows_per_call
                if partial
                else wave * rows_per_wave
            )
            lane_row = lane // lanes_per_row
            out = []
            for g in range_constexpr(ng):
                srow = m_row0 + base + g * rows_per_call + lane_row
                out.append((srow, global_typed_ptr(arg_stids, T.i32)[srow]))
            return out

        def pad_rows(loaded):
            # a padding row reads past the end of A: zeros, and no memory request
            return [
                ((packed & fx.Int32(0x00FFFFFF)) < i32_M).select(
                    srow, fx.Int32(0x200000)
                )
                for srow, packed in loaded
            ]

        def issue_all_a_loads(m_row0, rows=None):
            for slot in range_constexpr(a_preload):
                issue_a_load_lds_dt(
                    arg_aq,
                    aq_num,
                    lds_base_i32,
                    slot,
                    slot,
                    m_row0,
                    wave,
                    lane,
                    is_f8,
                    KH_TILE_A,
                    k_bytes,
                    BM=BM,
                    resolved_rows=resolved_input_rows if rows is None else rows,
                    k_valid_bytes=(
                        None if K_VALID == INTER_MAX else K_VALID // (1 if is_f8 else 2)
                    ),
                )

        # Keep capacity for addressing and scheduling. Only atomic writes use
        # the EP valid token count, read on device on every Graph replay.
        write_limit = i32_M
        if const_expr(use_valid_token_count):
            valid_tokens = global_typed_ptr(arg_cumsum, T.i32)[1]
            write_limit = (valid_tokens < i32_M).select(valid_tokens, i32_M)

        def run_unit(unit_bx, mn_idx=None, issue_a=None, m_live=None, e_pre=None):
            _g2_set_mode(g2_fast_epi)
            _run_unit_body(unit_bx, mn_idx, issue_a, m_live, e_pre)
            _g2_set_mode(None)

        def _run_unit_body(unit_bx, mn_idx, issue_a=None, m_live=None, e_pre=None):
            if const_expr(g2_bdepth is not None):
                assert mn_idx is not None and g2_apre and aStages >= K_TILES_RT_MAX
                assert is_f8 and b_dtype == "fp4" and use_reduce and g2_bf16_lds
                _gemm2_body_deep(
                    lds_base_i32,
                    arg_ascale,
                    arg_bq,
                    arg_bscale,
                    arg_eids,
                    arg_stids,
                    arg_sweights,
                    arg_bias,
                    i32_M,
                    i32_max_m_blocks,
                    arg_out,
                    lane,
                    wave,
                    i32_inter,
                    i32_hidden,
                    mn_idx=mn_idx,
                    BM=BM,
                    BN=BN,
                    BK=BK,
                    INTER_MAX=INTER_MAX,
                    K_VALID=K_VALID,
                    topk=topk,
                    SBM=SBM,
                    g2_epi_lanes=g2_epi_lanes,
                    reduce_store_cache_modifier=_reduce_store_cache_modifier,
                    write_limit=write_limit,
                    B_DEPTH=g2_bdepth,
                    b_cm=int(g2_b_cm),
                    last_nt=int(g2_lastnt or 0),
                    c_lds_off=g2_c_off,
                    issue_a=issue_a,
                    m_live=m_live,
                    route_out_fp8=route_out_fp8,
                    g2_defer_weight=g2_defer_weight,
                    g2_out_pitch_align=g2_out_pitch_align,
                    g2_scale_blk=g2_scale_blk,
                    e_pre=e_pre,
                )
                return
            gemm2_body_v2(
                lds_base_i32,
                arg_ascale,
                arg_bq,
                arg_bscale,
                arg_eids,
                arg_stids,
                arg_sweights,
                arg_bias,
                i32_M,
                i32_max_m_blocks,
                arg_out,
                unit_bx,
                lane,
                wave,
                arg_aq,
                i32_inter,
                i32_hidden,
                BM=BM,
                BN=BN,
                BK=BK,
                use_nt=use_nt,
                INTER_MAX=INTER_MAX,
                K_VALID=K_VALID,
                aStages=aStages,
                a_slot_alias=a_slot_alias,
                a_dtype=a_dtype,
                b_dtype=b_dtype,
                use_reduce=use_reduce,
                topk=topk,
                SBM=SBM,
                g2_bhoist=g2_bhoist,
                g2_ascale_pf=g2_ascale_pf,
                g2_bf16_lds=g2_bf16_lds,
                g2_defer_weight=g2_defer_weight,
                g2_out_pitch_align=g2_out_pitch_align,
                g2_scale_blk=g2_scale_blk,
                route_out_fp8=route_out_fp8,
                route_out_fp4=route_out_fp4,
                g2_epi_lanes=g2_epi_lanes,
                g2_apre=g2_apre,
                enable_bias=enable_bias,
                nonatomic=use_scatter,
                scatter_out_fp4=scatter_out_fp4,
                scatter_lds_pairs=g2_scatter_lds_pairs,
                arg_out_scale=arg_out_scale,
                g2_prefetch_ids=g2_prefetch_ids,
                mn_idx=mn_idx,
                reduce_store_cache_modifier=_reduce_store_cache_modifier,
                resolved_input_rows=resolved_input_rows,
                output_n_base=output_n_base,
                output_width=output_width,
                write_limit=write_limit,
            )

        if const_expr(
            mn_idx is not None and FUSE_S2_APAD and g2_bdepth is not None and G2_NT == 1
        ):
            # one-launch tile: padding rows load nothing, the A loads go out after the
            # first weight loads, inside the tile body
            if const_expr(FUSE_S2_HSKIP and BM == 32 and SBM == BM):
                # the upper 16 rows are all padding when the first of them is: their
                # MFMAs, A reads and epilogue are skipped
                f_row0 = mn_idx[0] * fx.Int32(BM)
                f_loaded = load_pad_ids(f_row0)
                f_mid = global_typed_ptr(arg_stids, T.i32)[f_row0 + fx.Int32(BM // 2)]
                f_upper = (f_mid & fx.Int32(0x00FFFFFF)) < i32_M
                rocdl.sched_barrier(0)
                run_unit(
                    fx.Int32(0),
                    mn_idx=mn_idx,
                    issue_a=lambda: issue_all_a_loads(f_row0, rows=pad_rows(f_loaded)),
                    m_live=(f_upper, BM // 32),
                )
            else:
                _fused_apad_unit(
                    mn_idx, BM, load_pad_ids, pad_rows, issue_all_a_loads, run_unit
                )
        elif const_expr(mn_idx is not None):
            issue_all_a_loads(mn_idx[0] * fx.Int32(BM))
            rocdl.sched_barrier(0)
            run_unit(fx.Int32(0), mn_idx=mn_idx)
        elif const_expr(persist_flat):
            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            bound = _udiv(cumsum0, BM) * num_n_blocks
            grid_nb = fx.Int32(gpu.grid_dim.x)
            if bx_i32 < bound:
                unit_bx = _flat_persistent_tile(bx_i32, bound)
                issue_all_a_loads(_udiv(unit_bx, num_n_blocks) * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx)
            for iv in range(bx_i32 + grid_nb, bound, gpu.grid_dim.x):
                gpu.barrier()
                unit_bx = _flat_persistent_tile(fx.Int32(iv), bound)
                issue_all_a_loads(_udiv(unit_bx, num_n_blocks) * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx)
        elif const_expr(not persist and g2_spart < 0):
            # XCD-contiguous remap: workgroup bx runs on XCD bx % 8, so give each XCD one
            # contiguous run of (m, n) tiles, n fastest: an m-block's A rows and an
            # expert's down weights stay in that XCD's L2.
            early_path = bool(
                g2_early_eid
                and hskip
                and g2_apad
                and g2_bdepth is not None
                and G2_NT == 1
                and g2_spart != -1
                and not SBM > BM
            )
            if const_expr(not early_path):
                cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
                total_m_blocks = _udiv(cumsum0, BM)
                bound = total_m_blocks * fx.Int32(num_n_blocks)

            if const_expr(g2_spart == -1):
                if fx.Int32(bx_i32) < bound:
                    xunit = _flat_persistent_tile(bx_i32, bound)
                    xmb = _udiv(xunit, num_n_blocks)
                    xnb = xunit - xmb * fx.Int32(num_n_blocks)
                    issue_all_a_loads(xmb * fx.Int32(BM))
                    rocdl.sched_barrier(0)
                    run_unit(xunit, mn_idx=(xmb, xnb))
            elif const_expr(SBM > BM):
                # Sort block of MP = SBM // BM tiles: sort block q runs on XCD q % 8,
                # with all its n tiles, its MP tiles of one n next to each other (they
                # read the same weights). A tile past the first of its sort block whose
                # first row is padding has no rows and exits.
                MP = SBM // BM
                xcd = bx_i32 & fx.Int32(7)
                loc = bx_i32 >> fx.Int32(3)
                half = loc & fx.Int32(MP - 1)
                rest = loc >> fx.Int32(MP.bit_length() - 1)
                xq = _udiv(rest, num_n_blocks)
                ynb = rest - xq * fx.Int32(num_n_blocks)
                ymb = (xq * fx.Int32(8) + xcd) * fx.Int32(MP) + half
                if ymb < total_m_blocks:
                    first_tok = global_typed_ptr(arg_stids, T.i32)[ymb * fx.Int32(BM)]
                    tok_ok = (first_tok & fx.Int32(0x00FFFFFF)) < i32_M
                    if (half == fx.Int32(0)) | tok_ok:
                        yunit = ymb * fx.Int32(num_n_blocks) + ynb
                        issue_all_a_loads(ymb * fx.Int32(BM))
                        rocdl.sched_barrier(0)
                        run_unit(yunit, mn_idx=(ymb, ynb))
            else:
                # m-block m runs on XCD m % 8 with all its n tiles; the grid has
                # 8 spare m-blocks of workgroups, which exit.
                xcd = bx_i32 & fx.Int32(7)
                loc = bx_i32 >> fx.Int32(3)
                n_units = (
                    _udiv(num_n_blocks, G2_NT)
                    if const_expr(G2_NT > 1)
                    else num_n_blocks
                )
                xq = _udiv(loc, n_units)
                ynb = loc - xq * fx.Int32(n_units)
                ymb = xq * fx.Int32(8) + xcd
                e_early = None
                if const_expr(early_path):
                    # the expert id and the half-skip row load together with the block
                    # count (clamped into the arrays), not after its test
                    ymb_c = (ymb < i32_max_m_blocks).select(
                        ymb, i32_max_m_blocks - fx.Int32(1)
                    )
                    rocdl.sched_barrier(0)
                    e_early = rocdl.readfirstlane(
                        T.i32, _raw_ir(global_typed_ptr(arg_eids, T.i32)[ymb_c])
                    )
                    mid_early = global_typed_ptr(arg_stids, T.i32)[
                        ymb_c * fx.Int32(BM) + fx.Int32(BM // 2)
                    ]
                    cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
                    total_m_blocks = _udiv(cumsum0, BM)
                    rocdl.sched_barrier(0)
                    upper_early = (mid_early & fx.Int32(0x00FFFFFF)) < i32_M
                    # e >= 0 holds for every valid block: the test keeps both loads
                    # ahead of the branch, so their latencies overlap the block count's
                    live_ok = (ymb < total_m_blocks) & (
                        (fx.Int32(e_early) >= fx.Int32(0)) | upper_early
                    )
                else:
                    live_ok = ymb < total_m_blocks
                if live_ok:
                    yunit = ymb * fx.Int32(num_n_blocks) + ynb
                    if const_expr(e_early is not None):
                        pad_loaded = load_pad_ids(ymb * fx.Int32(BM))
                        upper_live = upper_early
                        rocdl.sched_barrier(0)
                        run_unit(
                            yunit,
                            mn_idx=(ymb, ynb),
                            issue_a=lambda: issue_all_a_loads(
                                ymb * fx.Int32(BM), rows=pad_rows(pad_loaded)
                            ),
                            m_live=(upper_live, BM // 32),
                            e_pre=e_early,
                        )
                    elif const_expr(g2_apad and g2_bdepth is not None and G2_NT == 1):
                        # the ids load now; the A loads go out after the first
                        # weight loads, inside the tile body
                        pad_loaded = load_pad_ids(ymb * fx.Int32(BM))
                        if const_expr(hskip):
                            # padding comes last in a block: the upper half is all
                            # padding when its first row is
                            mid_tok = global_typed_ptr(arg_stids, T.i32)[
                                ymb * fx.Int32(BM) + fx.Int32(BM // 2)
                            ]
                            upper_live = (mid_tok & fx.Int32(0x00FFFFFF)) < i32_M
                            rocdl.sched_barrier(0)
                            # tested inside the body once the prologue's loads are out
                            run_unit(
                                yunit,
                                mn_idx=(ymb, ynb),
                                issue_a=lambda: issue_all_a_loads(
                                    ymb * fx.Int32(BM), rows=pad_rows(pad_loaded)
                                ),
                                m_live=(upper_live, BM // 32),
                            )
                        else:
                            rocdl.sched_barrier(0)
                            run_unit(
                                yunit,
                                mn_idx=(ymb, ynb),
                                issue_a=lambda: issue_all_a_loads(
                                    ymb * fx.Int32(BM), rows=pad_rows(pad_loaded)
                                ),
                            )
                    else:
                        issue_all_a_loads(ymb * fx.Int32(BM))
                        rocdl.sched_barrier(0)
                    if const_expr(g2_apad and g2_bdepth is not None and G2_NT == 1):
                        pass
                    elif const_expr(G2_NT > 1):
                        run_unit(
                            yunit,
                            mn_idx=(ymb,)
                            + tuple(
                                ynb * fx.Int32(G2_NT) + fx.Int32(t)
                                for t in range(G2_NT)
                            ),
                        )
                    else:
                        run_unit(yunit, mn_idx=(ymb, ynb))
        elif const_expr(not persist and g2_spart == 0):
            # One-shot naive linear block->(m,n): issue A->LDS before the cumsum load (latency overlap).
            issue_all_a_loads(_udiv(bx_i32, num_n_blocks) * fx.Int32(BM))
            rocdl.sched_barrier(0)

            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(num_n_blocks)

            if fx.Int32(bx_i32) < bound:
                run_unit(bx_i32)
        elif const_expr(not persist):
            # One-shot with spatial-partitioner remap (g2_spart>0): needs M0=total_m_blocks so cumsum is read FIRST.
            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            bound = total_m_blocks * fx.Int32(num_n_blocks)

            if fx.Int32(bx_i32) < bound:
                m_block_idx, n_block_idx = _spart_output_tile_index(
                    bx_i32,
                    total_m_blocks,
                    num_n_blocks,
                    g2_group_num,
                    g2_m01,
                )
                unit_bx = m_block_idx * fx.Int32(num_n_blocks) + n_block_idx
                issue_all_a_loads(m_block_idx * fx.Int32(BM))
                rocdl.sched_barrier(0)
                run_unit(unit_bx, mn_idx=(m_block_idx, n_block_idx))
        else:
            # Persistent-m: fixed cu_num*num_n_blocks grid; each block grid-strides m-tiles by cu_num (aiter `_persist`).
            m_tile0 = _udiv(bx_i32, num_n_blocks)
            n_block = bx_i32 - m_tile0 * fx.Int32(num_n_blocks)
            c_stride = fx.Int32(cu_num)

            cumsum0 = global_typed_ptr(arg_cumsum, T.i32)[0]
            total_m_blocks = _udiv(cumsum0, BM)
            # ceil((total_m_blocks - m_tile0) / cu_num), clamped to 0 when m_tile0 >= total_m_blocks.
            diff = total_m_blocks - m_tile0
            rem = (diff > fx.Int32(0)).select(diff, fx.Int32(0))
            n_iters = _udiv(rem + c_stride - fx.Int32(1), c_stride)
            for _it in range(
                fx.Int32(0),
                n_iters,
                fx.Int32(1),
            ):
                m_block = m_tile0 + fx.Int32(_it) * c_stride
                unit_bx = m_block * fx.Int32(num_n_blocks) + n_block
                gpu.barrier()  # persist: separate prev-iter epilog C-slab LDS reads from this iter's A-load into the shared LDS union
                issue_all_a_loads(m_block * fx.Int32(BM))
                rocdl.sched_barrier(0)
                if fx.Int32(m_block) < total_m_blocks:
                    run_unit(unit_bx)

    @flyc.jit
    def _gemm2_tile(
        arg_aq,
        arg_ascale,
        arg_bq,
        arg_bscale,
        arg_eids,
        arg_stids,
        arg_sweights,
        arg_bias,
        arg_out,
        m_block_idx,
        n_block_idx,
        lane,
        wave,
        i32_M,
        i32_max_m_blocks,
        i32_inter,
        i32_hidden,
        lds,
    ):
        m_row = m_block_idx * fx.Int32(BM)
        resolved_rows = (
            ()
            if _input_row_resolver is None
            else resolve_input_rows(arg_stids, i32_M, m_row, wave, lane)
        )
        _gemm2_kernel_body(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_stids,
            arg_stids,
            arg_sweights,
            arg_bias,
            arg_out,
            arg_out,
            fx.Int32(0),
            lane,
            wave,
            i32_M,
            i32_max_m_blocks,
            i32_inter,
            i32_hidden,
            fx.Int32(0),
            lds,
            mn_idx=(m_block_idx, n_block_idx),
            resolved_input_rows=resolved_rows,
        )

    if _composition is not None:
        launch_gemm2 = _composition(
            module_name=name,
            emit_gemm2_tile=_gemm2_tile,
            shared_storage=SharedStorage,
        )
        if BM == 16:
            launch_gemm2.compile_hints["llvm_options"] = {"enable-post-misched": False}
        if is_f8:
            launch_gemm2.compile_hints.setdefault("llvm_options", {})[
                "greedy-reverse-local-assignment"
            ] = True
        return launch_gemm2

    @flyc.kernel(name=name, known_block_size=[256, 1, 1])
    def gemm2_kernel(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        arg_bias: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        i32_inter: fx.Int32,
        i32_hidden: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,  # e8m0 scales for out_dtype='fp4' scatter; unused otherwise
        i32_grid_blocks: fx.Int32,
    ):
        tx = gpu.thread_id("x")
        bx = gpu.block_id("x")
        tx_i32 = fx.Int32(tx)
        bx_i32 = fx.Int32(bx)
        lane = tx_i32 % 64
        wave = rocdl.readfirstlane(T.i32, tx_i32 // 64)
        lds = fx.SharedAllocator().allocate(SharedStorage).peek()
        _gemm2_kernel_body(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            arg_bias,
            arg_out,
            arg_out_scale,
            bx_i32,
            lane,
            wave,
            i32_M,
            i32_max_m_blocks,
            i32_inter,
            i32_hidden,
            i32_grid_blocks,
            lds,
        )

    @flyc.jit
    def launch_gemm2(
        arg_aq: fx.Int64,
        arg_ascale: fx.Int64,
        arg_bq: fx.Int64,
        arg_bscale: fx.Int64,
        arg_eids: fx.Int64,
        arg_cumsum: fx.Int64,
        arg_stids: fx.Int64,
        arg_sweights: fx.Int64,
        arg_bias: fx.Int64,
        i32_M: fx.Int32,
        i32_max_m_blocks: fx.Int32,
        i32_grid_blocks: fx.Int32,
        i32_inter: fx.Int32,
        i32_hidden: fx.Int32,
        arg_out: fx.Int64,
        arg_out_scale: fx.Int64,
        stream: fx.Stream,
    ):
        # i32_max_m_blocks sizes buffer resources; i32_grid_blocks bounds the launch to real m-blocks.
        num_n_blocks = fx.Int32(fx.Uint32(i32_hidden) // fx.Uint32(BN))
        if const_expr(persist_flat):
            total_work = i32_max_m_blocks * num_n_blocks
            grid_x = (total_work > fx.Int32(4 * cu_num)).select(
                fx.Int32(cu_num), total_work
            )
        elif const_expr(g2_spart == -2):
            grid_x = (i32_grid_blocks + fx.Int32(8 * (SBM // BM))) * (
                fx.Int32(fx.Uint32(num_n_blocks) // fx.Uint32(G2_NT))
                if const_expr(G2_NT > 1)
                else num_n_blocks
            )
        else:
            grid_x = i32_grid_blocks * num_n_blocks
        launcher = gemm2_kernel(
            arg_aq,
            arg_ascale,
            arg_bq,
            arg_bscale,
            arg_eids,
            arg_cumsum,
            arg_stids,
            arg_sweights,
            arg_bias,
            i32_M,
            i32_max_m_blocks,
            i32_inter,
            i32_hidden,
            arg_out,
            arg_out_scale,
            i32_grid_blocks,
        )
        if const_expr(g2_wpe is not None):
            ctx = CompilationContext.get_current()
            for op in ctx.gpu_module_body.operations:
                if hasattr(op, "attributes") and op.OPERATION_NAME == "gpu.func":
                    op.attributes["rocdl.waves_per_eu"] = convert_to_mlir_attr(
                        int(g2_wpe)
                    )
        launcher.launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)

    if is_f8 and (g2_greedy is None or g2_greedy):
        # a8w4 stage 2: reverse local assignment (see mxfp4_gemm1.py), new LLVM only.
        launch_gemm2.compile_hints.setdefault("llvm_options", {})[
            "greedy-reverse-local-assignment"
        ] = True
    if g2_llvm and (int(g2_llvm) & 1):
        launch_gemm2.compile_hints.setdefault("llvm_options", {})[
            "greedy-reverse-local-assignment"
        ] = True
    if g2_llvm and (int(g2_llvm) & 2):
        launch_gemm2.compile_hints.setdefault("llvm_options", {})[
            "amdgpu-kernarg-preload-count"
        ] = 16
    return launch_gemm2


# ---------------------------------------------------------------------------
# Part 4: the reduction kernel, out[t] = sum over the 7 routes of row t (from moe_reduce.py)
# ---------------------------------------------------------------------------
from aiter.ops.flydsl.kernels.kernels_common import ceildiv
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import (
    FP8OUT_PITCH_ALIGN,
    FP8OUT_SCALE_BLK,
    fp4out_row_bytes,
    fp8out_row_bytes,
    fp8out_scale_blk,
)

BLOCK = 256


FP8_VEC = 8  # fp8 values per 64b buffer load (also the store granularity)


@flyc.jit
def _moe_reduction_body(
    X: fx.Pointer,
    Y: fx.Pointer,
    expert_mask: fx.Pointer,
    topk_ids: fx.Pointer,
    topk_weights: fx.Pointer,
    i32_m_tokens: fx.Int32,
    topk: fx.Constexpr[int],
    model_dim: fx.Constexpr[int],
    dtype_str: fx.Constexpr[str],
    use_mask: fx.Constexpr[bool],
    num_experts: fx.Constexpr[int],
    skip_dropped: fx.Constexpr[bool],
    out_dtype_str: fx.Constexpr[str],
    use_weight: fx.Constexpr[bool],
    scale_blk: fx.Constexpr[int],
    fp8_row_stride: fx.Constexpr[int],
    NTHREADS: fx.Constexpr[int],
    streaming_loads: fx.Constexpr[bool],
    nt_store: fx.Constexpr[bool],
    sc_buf: fx.Constexpr[bool],
):
    # One tiled-copy reduce for every dtype. Dense (f16/bf16/f32) loads V elems
    # and extends to f32; fp8 route-out loads 8 fp8 bytes + their e8m0 microscale
    # and decodes to f32. Both then run the same masked f32 topk-accumulate
    # (uniform soffset = k*row_stride) and truncating store. row_stride differs:
    # an fp8 row is padded with its scale bytes ([N fp8 | N/scale_blk e8m0]).
    # fp4 route-out rows ([N/2 packed e2m1 | N/32 e8m0]) take the fp8 path with
    # half the value bytes: 4 bytes = 8 values per thread.
    is_fp4 = dtype_str == "fp4"
    is_fp8 = dtype_str == "fp8" or is_fp4
    pack = 2 if is_fp4 else 1
    if const_expr(is_fp8):
        in_elem, in_bytes, V = fx.Int8, 1, FP8_VEC
        row_stride = fp8_row_stride
        out_numeric = fx.Float16 if (out_dtype_str or "bf16") == "f16" else fx.BFloat16
        load_atom = fx.make_copy_atom(
            (fx.rocdl.BufferCopy32b if is_fp4 else fx.rocdl.BufferCopy64b)(
                2 if streaming_loads else 0
            ),
            fx.Int8,
        )
    else:
        in_elem = (
            fx.Float32
            if dtype_str == "f32"
            else (fx.Float16 if dtype_str == "f16" else fx.BFloat16)
        )
        in_bytes = 4 if dtype_str == "f32" else 2
        row_stride, out_numeric = model_dim, in_elem
        V = 128 // (8 * in_bytes)  # 4 (f32), 8 (16b)
        load_atom = fx.make_copy_atom(
            fx.rocdl.BufferCopy128b(2 if streaming_loads else 0), in_elem
        )
    out_bytes = out_numeric.width // 8
    TILE = NTHREADS * V
    store_atom = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(2 if nt_store else 0), out_numeric
    )

    token, tile, tid = gpu.block_id("x"), gpu.block_id("y"), gpu.thread_id("x")
    tok64 = fx.Int64(token)

    def _view(elem, ptr_i64, ncols, nbytes):  # 2D [1, ncols] V# buffer descriptor
        pt = fx.PointerType.get(
            elem.ir_type,
            address_space=fx.AddressSpace.Global,
            alignment=elem.width // 8,
        )
        view = fx.make_view(
            fx.inttoptr(pt, ptr_i64), fx.make_layout((1, ncols), (ncols, 1))
        )
        return fx.rocdl.make_buffer_tensor(view, num_records_bytes=fx.Int64(nbytes))

    # Fold the per-token byte offset into the base ptr: keeps voffsets i32-safe
    # for X > 4 GiB.
    x_row_bytes = topk * row_stride * in_bytes
    xbase = fx.Int64(ptrtoint(X)) + tok64 * fx.Int64(x_row_bytes)
    xbuf = _view(in_elem, xbase, model_dim // pack, x_row_bytes)
    ybuf = _view(
        out_numeric,
        fx.Int64(ptrtoint(Y)) + tok64 * fx.Int64(model_dim * out_bytes),
        model_dim,
        model_dim * out_bytes,
    )
    if const_expr(is_fp8):
        # e8m0 scales trail the values in each row (one byte per scale_blk elems).
        i8pt = fx.PointerType.get(
            fx.Int8.ir_type, address_space=fx.AddressSpace.Global, alignment=1
        )
        sc_ptr = fx.inttoptr(i8pt, xbase + fx.Int64(model_dim // pack))
    if const_expr(use_mask or skip_dropped):
        i32pt = fx.PointerType.get(
            T.i32, address_space=fx.AddressSpace.Global, alignment=4
        )
        tk_ptr = fx.inttoptr(
            i32pt, fx.Int64(ptrtoint(topk_ids)) + tok64 * fx.Int64(topk * 4)
        )
    if const_expr(use_mask):
        em_ptr = fx.inttoptr(i32pt, fx.Int64(ptrtoint(expert_mask)))
    if const_expr(use_weight):
        # Route weights deferred from the stage2 epilogue: scale each expert's
        # contribution here instead, so the GEMM stores unweighted rows.
        f32pt = fx.PointerType.get(
            T.f32, address_space=fx.AddressSpace.Global, alignment=4
        )
        tw_ptr = fx.inttoptr(
            f32pt, fx.Int64(ptrtoint(topk_weights)) + tok64 * fx.Int64(topk * 4)
        )

    # Tiled copy: NTHREADS threads across the tile, V contiguous elems per thread.
    tile_mn, tv_layout = fx.make_layout_tv(
        fx.make_layout((1, NTHREADS), (1, 1)), fx.make_layout((1, V), (1, 1))
    )
    # Loads tile packed bytes: V // pack per thread (the value tile for pack == 1).
    tile_in, tv_in = fx.make_layout_tv(
        fx.make_layout((1, NTHREADS), (1, 1)), fx.make_layout((1, V // pack), (1, 1))
    )
    thr_load = fx.make_tiled_copy(load_atom, tv_in, tile_in).get_slice(tid)
    thr_store = fx.make_tiled_copy(store_atom, tv_layout, tile_mn).get_slice(tid)

    def _decode_fp8(vfrag, scale):  # 8 fp8 bytes + its e8m0 scale -> Vector(8, f32)
        w = fx.Vector(fx.memref_load_vec(vfrag)).bitcast(fx.Int32)
        words = (w[0], w[0], w[1], w[1])
        lanes = []
        for pi in range_constexpr(4):
            pair = fx.Vector(fx.rocdl.cvt_pk_f32_fp8(T.f32x2, words[pi], bool(pi & 1)))
            lanes.append(pair[0] * scale)
            lanes.append(pair[1] * scale)
        return fx.Vector.from_elements(lanes, fx.Float32)

    def _decode_fp4(vfrag, scale):
        # 4 bytes of e2m1 pairs + their e8m0 scale -> Vector(8, f32)
        w = fx.Vector(fx.memref_load_vec(vfrag)).bitcast(fx.Int32)[0]
        lanes = []
        for b in range_constexpr(4):
            pair = fx.Vector(fx.rocdl.cvt_scalef32_pk_f32_fp4(T.f32x2, w, scale, b))
            lanes.append(pair[0])
            lanes.append(pair[1])
        return fx.Vector.from_elements(lanes, fx.Float32)

    def _reduce_tile():
        p_src = thr_load.partition_S(
            fx.slice(fx.zipped_divide(xbuf, tile_in), (None, (0, tile)))
        )
        p_dst = thr_store.partition_D(
            fx.slice(fx.zipped_divide(ybuf, tile_mn), (None, (0, tile)))
        )
        # topk rows share one per-thread voffset via a uniform scalar
        # soffset = k*row_stride, so the loads issue back-to-back.
        frags = [fx.make_fragment_like(p_src) for _ in range_constexpr(topk)]
        for k in range_constexpr(topk):
            fx.copy(load_atom, p_src, frags[k], soffset=fx.Int32(k * row_stride))
        if const_expr(is_fp8):
            sc_col = (
                fx.Int32(tile) * fx.Int32(TILE) + fx.Int32(tid) * fx.Int32(V)
            ) // fx.Int32(scale_blk)
            scales = []
            if const_expr(sc_buf):
                # byte buffer loads on the row's resource: one voffset, the route in
                # soffset, no 64-bit address math
                sc_rsrc = buffer_ops.create_buffer_resource_from_addr(
                    xbase.ir_value(), num_records_bytes=x_row_bytes
                )
                sc_off = sc_col + fx.Int32(model_dim // pack)
                for k in range_constexpr(topk):
                    raw = buffer_ops.buffer_load(
                        sc_rsrc,
                        sc_off,
                        vec_width=1,
                        dtype=fx.Int8,
                        soffset_bytes=fx.Int32(k * row_stride),
                    )
                    e8m0 = fx.Uint32(fx.Uint8(fx.Int8(raw)))
                    scales.append((e8m0 << 23).bitcast(fx.Float32))
            else:
                for k in range_constexpr(topk):
                    e8m0 = fx.Uint32(
                        fx.Uint8(sc_ptr[sc_col + fx.Int32(k * row_stride)])
                    )
                    scales.append((e8m0 << 23).bitcast(fx.Float32))

        acc = fx.full(V, 0.0, fx.Float32)
        for k in range_constexpr(topk):
            if const_expr(is_fp4):
                vk = _decode_fp4(frags[k], scales[k])
            elif const_expr(is_fp8):
                vk = _decode_fp8(frags[k], scales[k])
            else:
                vk = fx.Vector(fx.memref_load_vec(frags[k])).to(fx.Float32)
            if const_expr(use_weight):
                wk = tw_ptr[k]
                vk = fx.Vector.from_elements(
                    [vk[i] * wk for i in range_constexpr(V)], fx.Float32
                )
            if const_expr(use_mask):
                idx = tk_ptr[k]
                idx_valid = idx >= fx.Int32(0)
                safe_idx = idx_valid.select(idx, fx.Int32(0))
                vk = (idx_valid & (em_ptr[safe_idx] != fx.Int32(0))).select(
                    vk, fx.full(V, 0.0, fx.Float32)
                )
            if const_expr(skip_dropped):
                # Select, not multiply: a never-written row may hold NaN.
                vk = (tk_ptr[k] >= fx.Int32(0)).select(vk, fx.full(V, 0.0, fx.Float32))
            acc = acc + vk
        ofrag = fx.make_fragment_like(p_dst)
        fx.memref_store_vec(acc.to(out_numeric), ofrag)
        fx.copy(store_atom, ofrag, p_dst)

    # Skip column groups beyond model_dim.
    if const_expr(model_dim % TILE != 0):
        if fx.Int32(tile) * fx.Int32(TILE) + fx.Int32(tid) * fx.Int32(V) < fx.Int32(
            model_dim
        ):
            _reduce_tile()
    else:
        _reduce_tile()


def _pick_reduce_block(model_dim: int, V: int) -> int:
    need = ceildiv(model_dim, V)
    block = BLOCK
    while block < need and block < 1024:
        block *= 2
    return block


@functools.lru_cache(maxsize=1024)
def compile_moe_reduction(
    *,
    topk: int,
    model_dim: int,
    dtype_str: str = "f16",
    use_mask: bool = False,
    num_experts: int = 0,
    skip_dropped: bool = False,
    out_dtype_str: str | None = None,
    use_weight: bool = False,
    scale_blk: int | None = None,
    pitch_align: int | None = None,
    streaming_loads: bool = False,
    block_threads: int = 0,
    nt_store: bool = False,
    karg_preload: int = 0,
    sc_buf: bool = False,
):
    """Compile the topk-reduce launcher for one Constexpr set (cached per shape).

    Returns a ``@flyc.jit`` taking ``(X, Y, expert_mask, topk_ids, topk_weights,
    i32_m_tokens, stream)``; dispatch it through ``moe_kernels._run_compiled``. The
    launcher is a distinct object per shape, so the shim's per-exe ``_cf`` cache
    stays correct. streaming_loads opts into nontemporal contribution loads
    for buffers consumed once; the default retains the existing cache policy.
    """
    V = (
        FP8_VEC
        if dtype_str in ("fp8", "fp4")
        else 128 // (32 if dtype_str == "f32" else 16)
    )
    block = _pick_reduce_block(model_dim, V)
    if block_threads:
        block = int(block_threads)
    gy = ceildiv(model_dim, block * V)
    out_tag = out_dtype_str or dtype_str
    if dtype_str == "fp8":
        scale_blk = fp8out_scale_blk(model_dim) if scale_blk is None else int(scale_blk)
        if scale_blk % FP8_VEC:
            raise ValueError(f"scale_blk {scale_blk} must be a multiple of {FP8_VEC}")
        align = FP8OUT_PITCH_ALIGN if pitch_align is None else int(pitch_align)
        fp8_row_stride = fp8out_row_bytes(
            model_dim, scale_blk=scale_blk, pitch_align=align
        )
    elif dtype_str == "fp4":
        scale_blk = FP8OUT_SCALE_BLK
        align = FP8OUT_PITCH_ALIGN if pitch_align is None else int(pitch_align)
        fp8_row_stride = fp4out_row_bytes(model_dim, pitch_align=align)
    else:
        scale_blk, fp8_row_stride = FP8_VEC, model_dim

    kernel_name = (
        f"moe_reduction_{dtype_str}_{out_tag}_t{topk}_n{model_dim}"
        f"_m{int(use_mask)}e{num_experts if use_mask else 0}d{int(skip_dropped)}"
        f"_w{int(use_weight)}_s{scale_blk}_r{fp8_row_stride}_b{block}"
    )

    if streaming_loads:
        kernel_name += "_nt"
    if nt_store:
        kernel_name += "_nts"
    if karg_preload:
        kernel_name += f"_kp{int(karg_preload)}"
    if sc_buf:
        kernel_name += "_sb"

    @flyc.kernel(name=kernel_name, known_block_size=[block, 1, 1])
    def reduction_kernel(
        X: fx.Pointer,
        Y: fx.Pointer,
        expert_mask: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        i32_m_tokens: fx.Int32,
    ):
        _moe_reduction_body(
            X,
            Y,
            expert_mask,
            topk_ids,
            topk_weights,
            i32_m_tokens,
            topk,
            model_dim,
            dtype_str,
            use_mask,
            num_experts,
            skip_dropped,
            out_tag,
            use_weight,
            scale_blk,
            fp8_row_stride,
            block,
            streaming_loads,
            nt_store,
            sc_buf,
        )

    @flyc.jit
    def launch(
        X: fx.Pointer,
        Y: fx.Pointer,
        expert_mask: fx.Pointer,
        topk_ids: fx.Pointer,
        topk_weights: fx.Pointer,
        i32_m_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        reduction_kernel(
            X,
            Y,
            expert_mask,
            topk_ids,
            topk_weights,
            i32_m_tokens,
        ).launch(
            grid=(fx.Int64(i32_m_tokens), gy, 1), block=(block, 1, 1), stream=stream
        )

    if karg_preload:
        launch.compile_hints.setdefault("llvm_options", {})[
            "amdgpu-kernarg-preload-count"
        ] = int(karg_preload)
    return launch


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
# Reduction route loads with the nt bit (1) or as served (0)
RED_NT = 0
RED_NT_BY_CASE = {}
# Reduction output stores with the nt bit (1) or plain (0)
RED_NT_STORE = 0
RED_NT_STORE_BY_CASE = {}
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
    "RED_NT": 1,
    "RED_NT_STORE": 1,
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
    bf16_rows = plan.s2_config["out_dtype"] == "bf16"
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
        fuse_epi = _choice(FUSE_S2_EPI, FUSE_S2_EPI_BY_CASE, plan.case)
        if bf16_rows:
            fuse_epi = BF16_ROWS["FUSE_S2_EPI"]
        fe_cm, fe_mode = (None, None)
        if fuse_epi in (1, 2, 3, 4, 5):
            fe_cm = 0
            fe_mode = {1: "eager", 2: "lazy", 3: "late", 4: "latew", 5: "perm"}[
                fuse_epi
            ]
        elif fuse_epi == 6:
            fe_cm = 0
        config = dict(plan.s2_config)
        fuse_bn = _choice(FUSE_S2_BN, FUSE_S2_BN_BY_CASE, plan.case)
        if fuse_bn != 9:
            config["BN"] = fuse_bn
        fused = _build_v2(
            id(exe1),
            tuple(config[name] for name in G2_KEY),
            FUSE_OCC,
            fe_cm,
            fe_mode,
            _choice(FUSE_S2_DEEP, FUSE_S2_DEEP_BY_CASE, plan.case) or None,
            _choice(FUSE_S2_B_CM, FUSE_S2_B_CM_BY_CASE, plan.case),
            (
                _choice(FUSE_S2_ORDER, FUSE_S2_ORDER_BY_CASE, plan.case)
                if kwargs.get("xcd_swizzle") == 1
                else 0
            ),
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
        for name, value, by_case in (
            ("BN", S2_BN, S2_BN_BY_CASE),
            ("BK", S2_BK, S2_BK_BY_CASE),
            ("_reduce_store_cache_modifier", S2_STORE_CM, S2_STORE_CM_BY_CASE),
            ("use_nt", S2_B_NT, S2_B_NT_BY_CASE),
        ):
            chosen = _choice(value, by_case, plan.case)
            if chosen != 9:
                config[name] = chosen
        if bf16_rows:
            config["_reduce_store_cache_modifier"] = BF16_ROWS["S2_STORE_CM"]
        fast_epi = _choice(S2_FAST_EPI, S2_FAST_EPI_BY_CASE, plan.case)
        if bf16_rows:
            fast_epi = BF16_ROWS["S2_FAST_EPI"]
        if (
            fast_epi in (1, 2, 3, 4, 5)
            and config.get("_reduce_store_cache_modifier") is not None
        ):
            config["g2_fast_epi"] = {
                1: "eager",
                2: "lazy",
                3: "late",
                4: "latew",
                5: "perm",
            }[fast_epi]
        if _choice(S2_GREEDY, S2_GREEDY_BY_CASE, plan.case) == 0:
            config["g2_greedy"] = False
        s2_llvm = _choice(S2_LLVM, S2_LLVM_BY_CASE, plan.case)
        if s2_llvm:
            config["g2_llvm"] = s2_llvm
        wpe = _choice(S2_WAVES_PER_EU, S2_WAVES_PER_EU_BY_CASE, plan.case)
        if wpe != 9:
            config["g2_wpe"] = wpe
        if _choice(S2_A_RESIDENT, S2_A_RESIDENT_BY_CASE, plan.case):
            config["g2_astages"] = 1
            bdepth = _choice(S2_B_DEPTH, S2_B_DEPTH_BY_CASE, plan.case)
            if bdepth != 9:
                config["g2_bdepth"] = bdepth
                ntiles = _choice(S2_N_TILES, S2_N_TILES_BY_CASE, plan.case)
                if (
                    ntiles > 1
                    and spart == -2
                    and config.get("SBM") in (None, config["BM"])
                ):
                    config["g2_ntiles"] = ntiles
                if (
                    _choice(S2_A_PAD_OOB, S2_A_PAD_OOB_BY_CASE, plan.case)
                    and spart == -2
                ):
                    config["g2_apad"] = 1
                    if _choice(S2_HALF_SKIP, S2_HALF_SKIP_BY_CASE, plan.case):
                        config["g2_hskip"] = _choice(
                            S2_HALF_SKIP, S2_HALF_SKIP_BY_CASE, plan.case
                        )
                        if _choice(S2_EARLY_EID, S2_EARLY_EID_BY_CASE, plan.case):
                            config["g2_early_eid"] = 1
                if _choice(S2_LAST_NT, S2_LAST_NT_BY_CASE, plan.case):
                    config["g2_lastnt"] = _choice(
                        S2_LAST_NT, S2_LAST_NT_BY_CASE, plan.case
                    )
        s2_args = plan.s2_args
        s2_bm = _choice(S2_BM, S2_BM_BY_CASE, plan.case)
        if s2_bm != 9 and s2_bm < config["BM"] and spart == -2:
            mp = config["BM"] // s2_bm
            config["SBM"] = config.get("SBM") or config["BM"]
            config["BM"] = s2_bm
            s2_args = list(s2_args)
            s2_args[10] = s2_args[10] * mp
            s2_args[11] = s2_args[11] * mp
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
    if BF16_ROWS["RED_NT"] if bf16_rows else _choice(RED_NT, RED_NT_BY_CASE, plan.case):
        rkw["streaming_loads"] = True
    if (
        BF16_ROWS["RED_NT_STORE"]
        if bf16_rows
        else _choice(RED_NT_STORE, RED_NT_STORE_BY_CASE, plan.case)
    ):
        rkw["nt_store"] = True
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
