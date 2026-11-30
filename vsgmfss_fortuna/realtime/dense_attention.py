"""Dense FP16 GMFlow window attention. Q/K/V are packed [streams,tokens,128]."""

import torch
import triton
import triton.language as tl

if __package__:
    from .phaseB_fa2 import (
        can_run_dense,
        can_run_endpoint,
        dense_tiled_cuda,
        endpoint_attention_cuda,
    )
else:
    from phaseB_fa2 import (
        can_run_dense,
        can_run_endpoint,
        dense_tiled_cuda,
        endpoint_attention_cuda,
    )


@triton.jit
def _step(
    q,
    K,
    V,
    maxval,
    norm,
    acc,
    ii,
    jj,
    c,
    WK: tl.constexpr,
    WV: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    SHIFT: tl.constexpr,
    last_y,
    last_x,
    MASK_END: tl.constexpr,
    HALF_PARTIALS: tl.constexpr,
    SAME_KV: tl.constexpr = False,
    FIRST: tl.constexpr = False,
):
    kk = K + jj[:, None] * WK + c[None, :]
    if MASK_END:
        k = tl.load(kk, jj[:, None] < H * W, 0)
        if SAME_KV:
            v = k
        else:
            v = tl.load(V + jj[:, None] * WV + c[None, :], jj[:, None] < H * W, 0)
    else:
        k = tl.load(kk)
        if SAME_KV:
            v = k
        else:
            v = tl.load(V + jj[:, None] * WV + c[None, :])
    # Scale in base two so both exponential operations cost a single EX2.
    if HALF_PARTIALS:
        scores = tl.dot(q, tl.trans(k), out_dtype=tl.float16).to(tl.float32)
    else:
        scores = tl.dot(q, tl.trans(k))
    scores *= 0.12751743082459868
    if SHIFT:
        iy = last_y & (ii // W >= H - H // 2)
        ix = last_x & (ii % W >= W - W // 2)
        jy = last_y & (jj // W >= H - H // 2)
        jx = last_x & (jj % W >= W - W // 2)
        scores += tl.where(
            (iy[:, None] != jy[None, :]) | (ix[:, None] != jx[None, :]),
            -144.26950408889634,
            0.0,
        )
    if MASK_END:
        scores = tl.where(jj[None, :] < H * W, scores, -float("inf"))
    if FIRST:
        m = tl.max(scores, 1)
        p = tl.exp2(scores - m[:, None])
        if HALF_PARTIALS:
            acc = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
        else:
            acc = tl.dot(p.to(tl.float16), v)
        return m, tl.sum(p, 1), acc
    m = tl.maximum(maxval, tl.max(scores, 1))
    p = tl.exp2(scores - m[:, None])
    alpha = tl.exp2(maxval - m)
    if HALF_PARTIALS:
        tile = tl.dot(p.to(tl.float16), v, out_dtype=tl.float16).to(tl.float32)
        acc = acc * alpha[:, None] + tile
    else:
        acc = tl.dot(p.to(tl.float16), v, acc * alpha[:, None])
    return m, norm * alpha + tl.sum(p, 1), acc


@triton.jit
def _stream_pointer(pointers, stream):
    if len(pointers) == 2:
        return tl.where(stream == 0, pointers[0], pointers[1])
    else:
        return tl.where(
            stream < 2,
            tl.where(stream == 0, pointers[0], pointers[1]),
            tl.where(stream == 2, pointers[2], pointers[3]),
        )


@triton.jit
def _dense(
    Q,
    K,
    V,
    O,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    WQ: tl.constexpr,
    WK: tl.constexpr,
    WV: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    SHIFT: tl.constexpr,
    SWAP: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    HALF_PARTIALS: tl.constexpr,
    ENDPOINTS: tl.constexpr = False,
    SAME_KV: tl.constexpr = False,
):
    wi = tl.program_id(1)
    stream = wi // (S * S)
    w = wi % (S * S)
    streams = tl.num_programs(1) // (S * S)
    target = (stream + streams // 2) % streams if SWAP else stream
    length: tl.constexpr = H * W
    ii = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.arange(0, 128)
    if ENDPOINTS:
        Q = _stream_pointer(Q, stream)
        K = _stream_pointer(K, target)
        if not SAME_KV:
            V = _stream_pointer(V, target)
    else:
        Q += stream * BQ
        K += target * BK
        if not SAME_KV:
            V += target * BV
    q = tl.load(
        Q + (w * length + ii[:, None]) * WQ + c[None, :],
        ii[:, None] < length,
        0,
    )
    kp = K + w * length * WK
    vp = kp if SAME_KV else V + w * length * WV
    maxval = tl.full((M,), -float("inf"), tl.float32)
    norm = tl.full((M,), 0.0, tl.float32)
    acc = tl.full((M, 128), 0.0, tl.float32)
    last_y = w // S == S - 1
    last_x = w % S == S - 1
    j = tl.arange(0, N)
    for block in range(length // N):
        jj = block * N + j
        maxval, norm, acc = _step(
            q,
            kp,
            vp,
            maxval,
            norm,
            acc,
            ii,
            jj,
            c,
            WK,
            WV,
            H,
            W,
            SHIFT,
            last_y,
            last_x,
            False,
            HALF_PARTIALS,
            SAME_KV,
            False,
        )
    if length % N:
        jj = (length // N) * N + j
        maxval, norm, acc = _step(
            q,
            kp,
            vp,
            maxval,
            norm,
            acc,
            ii,
            jj,
            c,
            WK,
            WV,
            H,
            W,
            SHIFT,
            last_y,
            last_x,
            True,
            HALF_PARTIALS,
            SAME_KV,
            False,
        )
    tl.store(
        O + (wi * length + ii[:, None]) * 128 + c[None, :],
        acc / norm[:, None],
        ii[:, None] < length,
    )


def tiled(q, k, v, splits, wh, ww, shift, swap, config, *, half_partials=False):
    same_kv = k.data_ptr() == v.data_ptr() and k.stride() == v.stride()
    if can_run_dense(q, k, v, shift):
        return dense_tiled_cuda(q, k, v, splits, wh, ww, swap, same_kv=same_kv)
    m, n, warps, stages = config
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    grid = (triton.cdiv(wh * ww, m), q.shape[0] * splits * splits)
    _dense[grid](
        q,
        k,
        v,
        out,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        q.stride(1),
        k.stride(1),
        v.stride(1),
        splits,
        wh,
        ww,
        shift,
        swap,
        m,
        n,
        half_partials,
        False,
        same_kv,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def endpoint_attention(states, layout, *, half_partials=False, tile_width=None):
    """First cross attention reads independent endpoint buffers without packing them."""
    queries, keys, values = (tuple(state[i] for state in states) for i in (1, 2, 3))
    same_kv = all(k.data_ptr() == v.data_ptr() for k, v in zip(keys, values))
    if can_run_endpoint(queries, keys, values):
        return endpoint_attention_cuda(queries, keys, values, layout, same_kv=same_kv)
    splits, h, w = layout.splits, layout.wh, layout.ww
    streams = len(states)
    output = queries[0].new_empty((streams, queries[0].shape[1], 128))
    if tile_width is None:
        tile_width = 128 if splits == 8 else 64
    _dense[(triton.cdiv(h * w, 128), streams * splits * splits)](
        queries,
        keys,
        values,
        output,
        0,
        0,
        0,
        128,
        128,
        128,
        splits,
        h,
        w,
        False,
        True,
        128,
        tile_width,
        half_partials,
        True,
        same_kv,
        num_warps=8,
        num_stages=2,
    )
    return output
