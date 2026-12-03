"""GMFlow matching and propagation on contiguous BHWC features, returning FP32 NCHW flow.

Uses zero-spill SM89 CUDA kernels (motion_sm89.dll) by default, with lazy Triton fallback.
"""

from functools import lru_cache

import torch

from .phaseC_motion import (
    global_corr_sym_cuda,
    global_prop_cuda,
    local_corr_r4_cuda,
    motion_sm89_enabled,
)


@lru_cache(maxsize=1)
def _load_triton_corr():
    import triton
    import triton.language as tl

    @triton.jit
    def _reduce(scores, valid, vx, vy):
        scores = tl.where(valid, scores, -float("inf"))
        maximum = tl.max(scores, 1)
        prob = tl.exp2((scores - maximum[:, None]) * 1.4426950408889634)
        return (
            maximum,
            tl.sum(prob, 1),
            tl.sum(prob * vx[None, :], 1),
            tl.sum(prob * vy[None, :], 1),
        )

    @triton.jit
    def _store_stats(T, idx, m, d, x, y, L: tl.constexpr):
        tl.store(T + idx, m, idx < L)
        tl.store(T + L + idx, d, idx < L)
        tl.store(T + 2 * L + idx, x, idx < L)
        tl.store(T + 3 * L + idx, y, idx < L)

    @triton.jit
    def _global(
        Q,
        K,
        V,
        T,
        H: tl.constexpr,
        W: tl.constexpr,
        MATCH: tl.constexpr,
        SYMMETRIC: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
    ):
        L: tl.constexpr = H * W
        mi, nj, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i, j = mi * M + tl.arange(0, M), nj * N + tl.arange(0, N)
        c = tl.arange(0, 128)
        target = 1 - b if MATCH else b
        q = tl.load(Q + ((b * L + i[:, None]) * 128 + c[None, :]), i[:, None] < L, 0)
        k = tl.load(K + ((target * L + j[:, None]) * 128 + c[None, :]), j[:, None] < L, 0)
        scores = tl.dot(q, tl.trans(k)) * 0.08838834764831845
        if MATCH:
            vx, vy = (j % W).to(tl.float32), (j // W).to(tl.float32)
        else:
            vx = tl.load(V + (2 * b) * L + j, j < L, 0).to(tl.float32)
            vy = tl.load(V + (2 * b + 1) * L + j, j < L, 0).to(tl.float32)
        m, d, x, y = _reduce(scores, j[None, :] < L, vx, vy)
        base = T + (b * tl.num_programs(1) + nj) * 4 * L
        _store_stats(base, i, m, d, x, y, L)
        if SYMMETRIC:
            m, d, x, y = _reduce(
                tl.trans(scores),
                i[None, :] < L,
                (i % W).to(tl.float32),
                (i // W).to(tl.float32),
            )
            base = T + (tl.num_programs(1) + mi) * 4 * L
            _store_stats(base, j, m, d, x, y, L)

    @triton.jit
    def _merge(
        T,
        O,
        H: tl.constexpr,
        W: tl.constexpr,
        P: tl.constexpr,
        BASE: tl.constexpr,
        MATCH: tl.constexpr,
        M: tl.constexpr,
        K: tl.constexpr,
    ):
        b = tl.program_id(1)
        length: tl.constexpr = H * W
        i = tl.program_id(0) * M + tl.arange(0, M)
        p = tl.arange(0, K)
        base = T + ((BASE + b * P + p[:, None]) * 4) * length + i[None, :]
        valid = (p[:, None] < P) & (i[None, :] < length)
        m = tl.load(base, valid, -float("inf"))
        scale = tl.exp2((m - tl.max(m, 0)[None, :]) * 1.4426950408889634)
        d = tl.sum(scale * tl.load(base + length, valid, 0.0), 0)
        x = tl.sum(scale * tl.load(base + 2 * length, valid, 0.0), 0) / d
        y = tl.sum(scale * tl.load(base + 3 * length, valid, 0.0), 0) / d
        if MATCH:
            x -= i % W
            y -= i // W
        tl.store(O + (b * 2) * length + i, x, i < length)
        tl.store(O + (b * 2 + 1) * length + i, y, i < length)

    @triton.jit
    def _prop(
        Q,
        K,
        V,
        T,
        H: tl.constexpr,
        W: tl.constexpr,
        M: tl.constexpr,
        N: tl.constexpr,
        STEPS: tl.constexpr,
    ):
        b = tl.program_id(2)
        part = tl.program_id(1)
        L: tl.constexpr = H * W
        i = tl.program_id(0) * M + tl.arange(0, M)
        c = tl.arange(0, 128)
        j0 = part * (STEPS * N) + tl.arange(0, N)
        q = tl.load(Q + ((b * L + i[:, None]) * 128 + c[None, :]), i[:, None] < L, 0)
        hi = tl.full((M,), -float("inf"), tl.float32)
        den = tl.full((M,), 0.0, tl.float32)
        x = tl.full((M,), 0.0, tl.float32)
        y = tl.full((M,), 0.0, tl.float32)
        for s in range(STEPS):
            j = j0 + s * N
            k = tl.load(K + ((b * L + j[:, None]) * 128 + c[None, :]), j[:, None] < L, 0)
            vx = tl.load(V + (2 * b) * L + j, j < L, 0).to(tl.float32)
            vy = tl.load(V + (2 * b + 1) * L + j, j < L, 0).to(tl.float32)
            scores = tl.dot(q, tl.trans(k)) * 0.08838834764831845
            scores = tl.where(j[None, :] < L, scores, -float("inf"))
            mx = tl.maximum(hi, tl.max(scores, 1))
            p = tl.exp(scores - mx[:, None])
            alpha = tl.exp(hi - mx)
            x = x * alpha + tl.sum(p * vx[None, :], 1)
            y = y * alpha + tl.sum(p * vy[None, :], 1)
            den = den * alpha + tl.sum(p, 1)
            hi = mx
        _store_stats(T + (b * tl.num_programs(1) + part) * 4 * L, i, hi, den, x, y, L)

    @triton.jit
    def _local(
        Q,
        K,
        V,
        O,
        H: tl.constexpr,
        W: tl.constexpr,
        R: tl.constexpr,
        MATCH: tl.constexpr,
        QH: tl.constexpr,
        QW: tl.constexpr,
        N: tl.constexpr,
    ):
        tile_x, tile_y, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i = tl.arange(0, QH * QW)
        x, y = tile_x * QW + i % QW, tile_y * QH + i // QW
        j = tl.arange(0, N)
        kw: tl.constexpr = QW + 2 * R
        kx = tile_x * QW - R + j % kw
        ky = tile_y * QH - R + j // kw
        c = tl.arange(0, 128)
        validq = (x < W) & (y < H)
        validk = (kx >= 0) & (kx < W) & (ky >= 0) & (ky < H) & (j < (QH + 2 * R) * kw)
        q = tl.load(
            Q + ((b * H + y[:, None]) * W + x[:, None]) * 128 + c[None, :],
            validq[:, None],
            0,
        )
        k = tl.load(
            K + ((b * H + ky[:, None]) * W + kx[:, None]) * 128 + c[None, :],
            validk[:, None],
            0,
        )
        scores = tl.dot(q, tl.trans(k)) * 0.08838834764831845
        dx = kx[None, :] - x[:, None]
        dy = ky[None, :] - y[:, None]
        mask = (tl.abs(dx) <= R) & (tl.abs(dy) <= R)
        if MATCH:
            mask = mask & validk[None, :]
        scores = tl.where(mask, scores, -float("inf"))
        p = tl.exp2((scores - tl.max(scores, 1)[:, None]) * 1.4426950408889634)
        d = tl.sum(p, 1)
        if MATCH:
            ox = tl.sum(p * dx, 1) / d
            oy = tl.sum(p * dy, 1) / d
        else:
            vx = tl.load(V + (2 * b * H + ky) * W + kx, validk, 0)
            vy = tl.load(V + ((2 * b + 1) * H + ky) * W + kx, validk, 0)
            ox = tl.sum(p * vx[None, :], 1) / d
            oy = tl.sum(p * vy[None, :], 1) / d
        dest = O + (2 * b * H + y) * W + x
        tl.store(dest, ox, validq)
        tl.store(dest + H * W, oy, validq)

    return triton, _global, _merge, _prop, _local


def _global_flow(q, k, flow, m, n, warps):
    triton, _global, _merge, _, _ = _load_triton_corr()
    b, h, w, _ = q.shape
    length = h * w
    match = flow is None
    symmetric = match and q is k
    qm, kn = triton.cdiv(length, m), triton.cdiv(length, n)
    parts = kn + (qm if symmetric else kn * (b - 1))
    stats = torch.empty((parts, 4, length), device=q.device, dtype=torch.float32)
    out = torch.empty((b, 2, h, w), device=q.device, dtype=torch.float32)
    _global[(qm, kn, 1 if symmetric else b)](
        q,
        k,
        q if match else flow,
        stats,
        h,
        w,
        match,
        symmetric,
        m,
        n,
        num_warps=warps,
        num_stages=1,
    )
    if symmetric and qm != kn:
        for direction, (p, base) in enumerate(((kn, 0), (qm, kn))):
            _merge[(triton.cdiv(length, 32), 1)](
                stats,
                out[direction:],
                h,
                w,
                p,
                base,
                match,
                32,
                triton.next_power_of_2(p),
            )
    else:
        _merge[(triton.cdiv(length, 32), b)](
            stats, out, h, w, kn, 0, match, 32, triton.next_power_of_2(kn)
        )
    return out


def _streaming_prop(q, k, v, m, n, steps, warps, stages):
    triton, _, _merge, _prop, _ = _load_triton_corr()
    b, h, w, _ = q.shape
    length = h * w
    parts = triton.cdiv(length, n * steps)
    stats = torch.empty((b, parts, 4, length), dtype=torch.float32, device=q.device)
    out = stats.new_empty((b, 2, h, w))
    _prop[(triton.cdiv(length, m), parts, b)](
        q, k, v, stats, h, w, m, n, steps, num_warps=warps, num_stages=stages
    )
    _merge[(triton.cdiv(length, 32), b)](
        stats, out, h, w, parts, 0, False, 32, triton.next_power_of_2(parts)
    )
    return out


def _local_flow(q, k, flow, qh, qw, warps):
    if (
        flow is None
        and motion_sm89_enabled()
        and q.is_cuda
        and q.dtype == torch.float16
        and k.dtype == torch.float16
        and q.shape[-1] == 128
    ):
        return local_corr_r4_cuda(q, k)
    triton, _, _, _, _local = _load_triton_corr()
    b, h, w, _ = q.shape
    match = flow is None
    r = 4 if match else 1
    n = triton.next_power_of_2((qh + 2 * r) * (qw + 2 * r))
    out = torch.empty((b, 2, h, w), device=q.device, dtype=torch.float32)
    _local[(triton.cdiv(w, qw), triton.cdiv(h, qh), b)](
        q,
        k,
        q if match else flow,
        out,
        h,
        w,
        r,
        match,
        qh,
        qw,
        n,
        num_warps=warps,
        num_stages=1,
    )
    return out


def global_flow(q, k, flow=None):
    if (
        motion_sm89_enabled()
        and q.is_cuda
        and q.dtype == torch.float16
        and q.shape[-1] == 128
    ):
        if flow is None and q is k and q.shape[0] == 2:
            return global_corr_sym_cuda(q.contiguous())
        if flow is not None and k.dtype == torch.float16 and flow.dtype == torch.float32:
            return global_prop_cuda(q, k, flow, split_k=4)
    if flow is None:
        return _global_flow(q, k, None, 128, 128, 4)
    return _streaming_prop(q, k, flow, 64, 64, 4, 4, 1)


def local_flow(q, k, flow=None):
    if (
        flow is None
        and motion_sm89_enabled()
        and q.is_cuda
        and q.dtype == torch.float16
        and k.dtype == torch.float16
        and q.shape[-1] == 128
    ):
        return local_corr_r4_cuda(q, k)
    return _local_flow(q, k, flow, 8, 4, 4)
