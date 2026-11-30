"""SM89 CUDA FlashAttention-2 + fused folded projections loader (Phase B M2, V3).

Loads realtime/cuda_fa2.dll via ctypes for zero-overhead, CUDA-graph-safe dispatch.
All 16 kernels accumulate in full FP32 (HMMA.16816.F32 + FP32 online softmax) with
0 B register spills, 0 LDL/STL, and zero-bank-conflict swizzled cp.async SMEM:
  - mode 0 (64x64 branchless, 2 CTAs/SM = 8w/SM): default for Fine (splits > 2) and K != V
  - mode 1 (32x64 2M x 2KV,   3 CTAs/SM = 12w/SM): default for Coarse (splits <= 2, K === V)
"""

import ctypes
import os
import warnings
from functools import lru_cache
from pathlib import Path

import torch

_DLL_PATH = Path(__file__).with_name("cuda_fa2.dll")
_FA2_PROBE_OK: bool | None = None


def cuda_fa2_enabled():
    global _FA2_PROBE_OK
    if os.environ.get("GMFSS_DISABLE_CUDA_FA2", "").strip().lower() in ("1", "true", "yes"):
        return False
    if _FA2_PROBE_OK is not None:
        return _FA2_PROBE_OK
    if not _DLL_PATH.is_file():
        _FA2_PROBE_OK = False
        return False
    try:
        _library()
    except (OSError, RuntimeError, AttributeError) as exc:
        warnings.warn(
            f"GMFSS CUDA FA2 unavailable ({_DLL_PATH.name}), falling back to Triton: {exc}"
        )
        _FA2_PROBE_OK = False
        return False
    _FA2_PROBE_OK = True
    return True


def _select_mode(splits, *, same_kv=True, paired=False):
    if not same_kv:
        return 0
    ov = os.environ.get("GMFSS_FA2_MODE", "").strip().lower()
    if ov == "64x64":
        return 0
    if ov == "32x64":
        return 1
    # Auto: 32x64 (3 CTAs/SM = 12w/SM) for Coarse single-pass (splits <= 2, not paired);
    # 64x64 branchless (2 CTAs/SM = 8w/SM, single-kernel fused) for Fine and paired passes.
    return 1 if (splits <= 2 and not paired) else 0


@lru_cache(maxsize=1)
def _library():
    lib = ctypes.CDLL(str(_DLL_PATH))
    p = ctypes.c_void_p
    i32 = ctypes.c_int
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    lib.fa2_init.argtypes = []
    lib.fa2_init.restype = i32

    lib.fa2_folded_uniform.argtypes = [
        p, p, p, p,          # Q, K, Out, Updated
        p, p, p, p, p,       # W_q, W_merge, ln_scale, ln_bias, W_cross
        i32, i32, i32,       # streams, num_wins, win_len
        i64, i64, i64,       # bq, bk, bo
        i64, i64,            # sq, sk
        f32,                 # eps
        i32, i32, i32,       # cross, paired, mode
        p,                   # cudaStream_t
    ]
    lib.fa2_folded_uniform.restype = i32

    lib.fa2_folded_ragged.argtypes = [
        p, p, p, p, p,       # Q, K, Out, Updated, Meta
        p, p, p, p, p,       # W_q, W_merge, ln_scale, ln_bias, W_cross
        i32, i32,            # streams, num_tiles
        i64, i64, i64,       # bq, bk, bo
        i64, i64,            # sq, sk
        f32,                 # eps
        i32, i32, i32,       # cross, paired, mode
        p,                   # cudaStream_t
    ]
    lib.fa2_folded_ragged.restype = i32

    lib.fa2_endpoint_attention.argtypes = [
        p, p, p, p,          # q0..q3
        p, p, p, p,          # k0..k3
        p, p, p, p,          # v0..v3
        p,                   # Out
        i32, i32, i32,       # streams, num_wins, win_len
        i64,                 # bo
        i32, i32,            # same_kv, mode
        p,                   # cudaStream_t
    ]
    lib.fa2_endpoint_attention.restype = i32

    lib.fa2_dense_tiled.argtypes = [
        p, p, p, p,          # Q, K, V, Out
        i32, i32, i32,       # streams, num_wins, win_len
        i64, i64, i64, i64,  # bq, bk, bv, bo
        i64, i64, i64,       # sq, sk, sv
        i32, i32, i32,       # swap, same_kv, mode
        p,                   # cudaStream_t
    ]
    lib.fa2_dense_tiled.restype = i32

    status = lib.fa2_init()
    if status:
        raise RuntimeError(f"GMFSS CUDA FA2 init failed with CUDA error {status}")
    return lib


def _checked(status, name):
    if status:
        raise RuntimeError(f"GMFSS CUDA FA2 {name} launch error {status}")


def _can_use_tensor(t):
    return (
        t.is_cuda
        and t.dtype == torch.float16
        and t.ndim == 3
        and t.shape[2] == 128
        and t.stride(2) == 1
        and (t.stride(1) & 7) == 0
        and t.stride(1) <= 65536
        and (t.stride(0) & 7) == 0
        and (t.data_ptr() & 15) == 0
    )


def _weights_ok(block):
    sa, ca = block.self_attn, block.cross_attn_ffn
    for w in (sa.q_proj.weight, sa.merge.weight, ca.q_proj.weight):
        if (
            not w.is_cuda
            or w.dtype != torch.float16
            or w.shape != (128, 128)
            or not w.is_contiguous()
            or (w.data_ptr() & 15) != 0
        ):
            return False
    for p in (sa.norm1.weight, sa.norm1.bias):
        if (
            not p.is_cuda
            or p.dtype != torch.float16
            or p.shape != (128,)
            or not p.is_contiguous()
            or (p.data_ptr() & 3) != 0
        ):
            return False
    return True


def _meta_ok(meta, device):
    return (
        meta is not None
        and meta.is_cuda
        and meta.device == device
        and meta.dtype == torch.int32
        and meta.is_contiguous()
    )


def can_run_folded(query, target, block, *, cross):
    if not cuda_fa2_enabled():
        return False
    if not (_can_use_tensor(query) and _can_use_tensor(target)):
        return False
    if query.device != target.device or query.shape != target.shape:
        return False
    if query.shape[0] not in (1, 2, 4):
        return False
    if not cross and not _weights_ok(block):
        return False
    return True


def folded_uniform(query, target, layout, block, *, cross, paired=False):
    sa, ca = block.self_attn, block.cross_attn_ffn
    streams = query.shape[0]
    num_wins = layout.splits * layout.splits
    win_len = layout.wh * layout.ww
    mode = _select_mode(layout.splits, paired=paired)
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    upd = out if cross else torch.empty_like(out)

    lib = _library()
    stream = torch.cuda.current_stream(query.device)
    _checked(
        lib.fa2_folded_uniform(
            query.data_ptr(),
            target.data_ptr(),
            out.data_ptr(),
            upd.data_ptr(),
            0 if cross else sa.q_proj.weight.data_ptr(),
            0 if cross else sa.merge.weight.data_ptr(),
            0 if cross else sa.norm1.weight.data_ptr(),
            0 if cross else sa.norm1.bias.data_ptr(),
            0 if cross else ca.q_proj.weight.data_ptr(),
            streams,
            num_wins,
            win_len,
            query.stride(0),
            target.stride(0),
            out.stride(0),
            query.stride(1),
            target.stride(1),
            float(sa.norm1.eps),
            int(bool(cross)),
            int(bool(paired)),
            mode,
            stream.cuda_stream,
        ),
        "fa2_folded_uniform",
    )
    return out if cross else (upd, out)


def folded_ragged_layout(query, target, layout, block, *, cross, paired=False):
    sa, ca = block.self_attn, block.cross_attn_ffn
    mode = _select_mode(layout.splits, paired=paired)
    meta = layout.subwin_tiles_64
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    upd = out if cross else torch.empty_like(out)

    lib = _library()
    stream = torch.cuda.current_stream(query.device)
    _checked(
        lib.fa2_folded_ragged(
            query.data_ptr(),
            target.data_ptr(),
            out.data_ptr(),
            upd.data_ptr(),
            meta.data_ptr(),
            0 if cross else sa.q_proj.weight.data_ptr(),
            0 if cross else sa.merge.weight.data_ptr(),
            0 if cross else sa.norm1.weight.data_ptr(),
            0 if cross else sa.norm1.bias.data_ptr(),
            0 if cross else ca.q_proj.weight.data_ptr(),
            query.shape[0],
            meta.shape[1],
            query.stride(0),
            target.stride(0),
            out.stride(0),
            query.stride(1),
            target.stride(1),
            float(sa.norm1.eps),
            int(bool(cross)),
            int(bool(paired)),
            mode,
            stream.cuda_stream,
        ),
        "fa2_folded_ragged",
    )
    return out if cross else (upd, out)


def can_run_ragged_layout(query, target, layout, block, *, cross):
    if not can_run_folded(query, target, block, cross=cross):
        return False
    return _meta_ok(getattr(layout, "subwin_tiles_64", None), query.device)


def can_run_endpoint(queries, keys, values):
    if not cuda_fa2_enabled():
        return False
    streams = len(queries)
    if streams not in (2, 4):
        return False
    dev = queries[0].device
    shape0 = queries[0].shape
    if len(shape0) != 3 or shape0[0] != 1 or shape0[2] != 128:
        return False
    for group in (queries, keys, values):
        for t in group:
            if (
                not t.is_cuda
                or t.device != dev
                or t.dtype != torch.float16
                or t.shape != shape0
                or not t.is_contiguous()
                or (t.data_ptr() & 15) != 0
            ):
                return False
    return True


def endpoint_attention_cuda(queries, keys, values, layout, *, same_kv):
    streams = len(queries)
    num_wins = layout.splits * layout.splits
    win_len = layout.wh * layout.ww
    out = queries[0].new_empty((streams, queries[0].shape[1], 128))
    mode = _select_mode(layout.splits, same_kv=same_kv)

    def pad4(seq):
        ptrs = [t.data_ptr() for t in seq]
        while len(ptrs) < 4:
            ptrs.append(ptrs[0])
        return ptrs

    qp = pad4(queries)
    kp = pad4(keys)
    vp = pad4(values)
    lib = _library()
    stream = torch.cuda.current_stream(queries[0].device)
    _checked(
        lib.fa2_endpoint_attention(
            qp[0], qp[1], qp[2], qp[3],
            kp[0], kp[1], kp[2], kp[3],
            vp[0], vp[1], vp[2], vp[3],
            out.data_ptr(),
            streams,
            num_wins,
            win_len,
            out.stride(0),
            int(bool(same_kv)),
            mode,
            stream.cuda_stream,
        ),
        "fa2_endpoint_attention",
    )
    return out


def can_run_dense(q, k, v, shift):
    if shift or not cuda_fa2_enabled():
        return False
    if not (_can_use_tensor(q) and _can_use_tensor(k) and _can_use_tensor(v)):
        return False
    if q.device != k.device or q.device != v.device:
        return False
    if q.shape != k.shape or q.shape != v.shape:
        return False
    return q.shape[0] in (1, 2, 4)


def dense_tiled_cuda(q, k, v, splits, wh, ww, swap, *, same_kv):
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    mode = _select_mode(splits, same_kv=same_kv)
    lib = _library()
    stream = torch.cuda.current_stream(q.device)
    _checked(
        lib.fa2_dense_tiled(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            q.shape[0],
            splits * splits,
            wh * ww,
            q.stride(0),
            k.stride(0),
            v.stride(0),
            out.stride(0),
            q.stride(1),
            k.stride(1),
            v.stride(1),
            int(bool(swap)),
            int(bool(same_kv)),
            mode,
            stream.cuda_stream,
        ),
        "fa2_dense_tiled",
    )
    return out
