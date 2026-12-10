# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2025-2026 FlyDSL Project Contributors
"""Kernel choices for the MoE calls of DeepSeek-V4.1-Flash verify steps of DSpark (TP4:
MXFP8 activations x MXFP4 weights, hidden 5120, intermediate 640 with 64 padding, 385
experts, top-7) of 257 to 2,048 rows.

Such a call is launched with aiter's own builders: compile_mixed_moe_gemm1_common
(stage 1), moe_fused_s12._build_v2 (stage 1 and stage 2 in one launch, up to 512 rows),
compile_gemm2_a4w4_port (stage 2) and compile_moe_reduction (reduction), each given, on
top of the build arguments of the served kernel, schedule arguments that the served
builds leave at their defaults. These change the schedule, not the result: the output
has the bits of the served kernels on every case checked
(op_tests/flydsl_tests/test_moe_dsv41_verify.py). Stage 2 stores a route row as bf16, or
as MXFP8 with AITER_FLYDSL_STAGE2_FP8=1; both are taken, with the same choices.

The choices, by row-count range (_case; the tables _STAGE1, _ONE_LAUNCH, _STAGE2 and
_REDUCTION):
- stage 1: weight loads two K tiles ahead; rows of padding read past the end of the
  activations. Up to 1,536 rows, 2 waves per SIMD, XCD swizzle 1 and nt weight loads
  on the last block of an expert only. Two-launch path (above 512 rows): the first
  barrier waits for the activations only, a third LDS buffer for the activations; up to
  1,536 rows, kernel arguments preloaded; above 1,024 rows, a 64-row block whose upper
  half is padding skips that half; from 1,025 to 1,536 rows, runs of 4 blocks per XCD;
- one launch (up to 512 rows): stage-2 tiles of 512 columns with every K tile of the
  activations in its own LDS slot (no barrier between K steps), whose rows of padding
  load nothing, with nt weight and weight-scale loads on the last block of an expert,
  taken in the order in which stage 1 finishes the blocks, each loading its expert id
  with the first poll of its counter; kernel arguments preloaded;
- stage 2, two-launch path: each XCD runs whole sort blocks with all their output
  tiles; every K tile of the activations in its own LDS slot; rows of padding read past
  the end of the activations; a 64-row tile whose upper half is padding skips that half.
  Up to 1,536 rows, nt weight and weight-scale loads on the last block of an expert and
  kernel arguments preloaded; from 1,025 to 1,536 rows, the expert id loaded with the
  block count; above 1,536 rows, without greedy-reverse-local-assignment;
- reduction: workgroups of 640 threads; up to 1,536 rows, kernel arguments preloaded
  and, with MXFP8 route rows, the scale bytes read by buffer loads.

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

import contextlib
import functools
import importlib
import os
import threading
import types

import torch

import aiter.ops.flydsl.moe_kernels as _mk
from aiter import logger as _logger
from aiter.ops.flydsl.kernels import mixed_moe_gemm_2stage_common as _common
from aiter.ops.flydsl.kernels import moe_fused_s12 as _fused_s12
from aiter.ops.flydsl.kernels import moe_reduce as _moe_reduce
from aiter.ops.flydsl.kernels import mxmoe_dispatcher as _mxd
from aiter.ops.flydsl.kernels.moe_fused_s12 import G2_KEY, WS_INTS
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled as _dispatch
from aiter.ops.flydsl.kernels.tensor_shim import ptr_arg as _ptr_arg
from aiter.ops.flydsl.moe_common import GateMode

# ---------------------------------------------------------------------------
# Build choices
# ---------------------------------------------------------------------------
# A call of at most this many rows runs stage 1 and stage 2 in one launch.
_FUSE_MAX_ROWS = 512
# workgroups per CU that the LDS of the one-launch kernel allows
_FUSE_OCC = 3
# Stage-1 build arguments over the served ones, by range.
_STAGE1_TWO_LAUNCH = {
    "b_prefetch_depth": 2,
    "a_pad_oob": True,
    "s1_b0_late": True,
    "s1_a_ring3": True,
}
_STAGE1 = {
    "le512": {"b_prefetch_depth": 2, "a_pad_oob": True, "b_lnt": True},
    "le1024": {
        **_STAGE1_TWO_LAUNCH,
        "waves_per_eu": 2,
        "xcd_swizzle": 1,
        "b_nt": 2,
        "b_lnt": True,
        "karg_preload": 16,
    },
    "le1536": {
        **_STAGE1_TWO_LAUNCH,
        "waves_per_eu": 2,
        "b_nt": 2,
        "b_lnt": True,
        "karg_preload": 16,
        "half_dead_skip": True,
        "xcd_chunk": 4,
    },
    "gt1536": {**_STAGE1_TWO_LAUNCH, "half_dead_skip": True},
}
# Arguments of moe_fused_s12._build_v2 (up to 512 rows) and the stage-2 tile width.
_ONE_LAUNCH_BN = 512
_ONE_LAUNCH = {
    "a_resident": 2,
    "apad": True,
    "lastnt": 7,
    "xcd_order": True,
    "karg_preload": 8,
    "early_eid": True,
}
# Stage-2 build arguments over the served ones (two-launch path), by range. The tiles
# have 32 rows up to 1,024 rows and 64 above (g2_hskip).
_STAGE2_TWO_LAUNCH = {"g2_spart": -2, "g2_a_resident": 2, "g2_apad": True}
_STAGE2 = {
    "le1024": {**_STAGE2_TWO_LAUNCH, "g2_lastnt": 7, "g2_karg_preload": 16},
    "le1536": {
        **_STAGE2_TWO_LAUNCH,
        "g2_lastnt": 7,
        "g2_karg_preload": 16,
        "g2_hskip": True,
        "g2_early_eid": True,
    },
    "gt1536": {**_STAGE2_TWO_LAUNCH, "g2_hskip": True, "g2_greedy": False},
}
# Reduction build arguments over the served ones, by range (sc_buf: MXFP8 rows only).
_REDUCTION = {
    "le512": {"block_threads": 640, "karg_preload": 11, "sc_buf": True},
    "le1024": {"block_threads": 640, "karg_preload": 11, "sc_buf": True},
    "le1536": {"block_threads": 640, "karg_preload": 11, "sc_buf": True},
    "gt1536": {"block_threads": 640},
}


@functools.cache
def _stage1(kwargs_items):
    return _common.compile_mixed_moe_gemm1_common(**dict(kwargs_items))


@functools.cache
def _stage2(config_items):
    return _mxd.compile_gemm2_a4w4_port(**dict(config_items))


@functools.cache
def _reduction(kwargs_items):
    return _moe_reduce.compile_moe_reduction(**dict(kwargs_items))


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

    plan.case          the row-count range of the call (_case)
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
    exe1 = _stage1(tuple(sorted({**plan.s1_kwargs, **_STAGE1[plan.case]}.items())))
    if plan.rows <= _FUSE_MAX_ROWS:
        config = {**plan.s2_config, "BN": _ONE_LAUNCH_BN}
        fused = _fused_s12._build_v2(
            id(exe1), tuple(config[name] for name in G2_KEY), _FUSE_OCC, **_ONE_LAUNCH
        )
        _dispatch(fused, *_args_fused(plan))
        rec.append((fused, _args_fused))
    else:
        _dispatch(exe1, *plan.s1_args)
        rec.append((exe1, _args_s1))
        exe2 = _stage2(tuple(sorted({**plan.s2_config, **_STAGE2[plan.case]}.items())))
        _dispatch(exe2, *plan.s2_args)
        rec.append((exe2, _args_s2))
    rkw = {**plan.reduce_kwargs, **_REDUCTION[plan.case]}
    if rkw["dtype_str"] != "fp8":
        rkw.pop("sc_buf", None)
    exer = _reduction(tuple(sorted(rkw.items())))
    _dispatch(exer, *plan.reduce_args)
    rec.append((exer, _args_red))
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
# Use by a served fused_moe call
# ---------------------------------------------------------------------------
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
    """The row-count range of a call, the key of the build-choice tables. The choices
    of a range were measured at 384, 768 and 1,536 rows; above 1,536 rows those that
    gain up to there gain nothing and are off."""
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
