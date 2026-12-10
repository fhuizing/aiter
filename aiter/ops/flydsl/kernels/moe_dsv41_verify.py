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

# ---------------------------------------------------------------------------
# Part 2: stage 1 and stage 2 of one call in one launch (from moe_fused_s12.py)
# ---------------------------------------------------------------------------
import functools
import hashlib
import os

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.compiler.mlir_utils import convert_to_mlir_attr
from flydsl.expr import const_expr, gpu, ptrtoint, rocdl
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.kernels_common import create_llvm_ptr
from aiter.ops.flydsl.kernels.mixed_moe_gemm_2stage_common import (
    _FUSED_S12_BUILT,
    _FUSED_S12_HOOKS,
    compile_mixed_moe_gemm1_common,
)
from aiter.ops.flydsl.kernels.moe_reduce import compile_moe_reduction
from aiter.ops.flydsl.kernels.mxfp4_gemm_common import _udiv, global_typed_ptr
from aiter.ops.flydsl.kernels.mxmoe_dispatcher import (
    _spart_output_tile_index,
    compile_gemm2_a4w4_port,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled as _dispatch
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw
from aiter.ops.flydsl.moe_common import GateMode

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
    deep_kw = (
        {}
        if s2_deep is None
        else {"g2_a_resident": s2_deep, "g2_apad": bool(FUSE_S2_APAD)}
    )
    if s2_b_cm and FUSE_S2_LNT and s2_deep is not None:
        # nt only on the last block of an expert (most experts have one block): the
        # blocks before it leave their weights in L2 for the next block
        deep_kw["g2_lastnt"] = FUSE_S2_LNT
    elif s2_b_cm:
        deep_kw["g2_b_cm"] = s2_b_cm
    comp = compile_gemm2_a4w4_port(
        **deep_kw,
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
                    pre_kw = {"e_pre": e_pre_, "nxt_pre": nxt_pre_}
                else:
                    e_ok = fx.Uint32(
                        fx.Int32(global_typed_ptr(q_eids, T.i32)[m])
                    ) < fx.Uint32(E)
                    pre_kw = {}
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
                            **pre_kw,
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
                            **pre_kw,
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
                        **pre_kw,
                    )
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
