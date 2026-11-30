"""Tiled inference kernels for single-head GMFlow (128 channels)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _window(Q, K, V, O, S: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
            SHIFT: tl.constexpr, SWAP: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    window = tl.program_id(1)
    windows = tl.num_programs(1)
    length: tl.constexpr = H * W
    i = tl.program_id(0) * M + tl.arange(0, M)
    j0 = tl.arange(0, N)
    c = tl.arange(0, 128)
    target = (window + windows // 2) % windows if SWAP else window
    q = tl.load(Q + ((window * length + i[:, None]) * 128 + c[None, :]),
                i[:, None] < length, 0)
    last_y = window // S % S == S - 1
    last_x = window % S == S - 1
    if SHIFT:
        iy = last_y & (i // W >= H - H // 2)
        ix = last_x & (i % W >= W - W // 2)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0, tl.float32)
    acc = tl.full((M, 128), 0, tl.float32)
    for start in range(triton.cdiv(length, N)):
        j = start * N + j0
        offset = (target * length + j[:, None]) * 128 + c[None, :]
        k = tl.load(K + offset, j[:, None] < length, 0)
        v = tl.load(V + offset, j[:, None] < length, 0)
        scores = tl.dot(q, tl.trans(k)) * 0.08838834764831845
        if SHIFT:
            jy = last_y & (j // W >= H - H // 2)
            jx = last_x & (j % W >= W - W // 2)
            scores += tl.where((iy[:, None] != jy[None, :]) | (ix[:, None] != jx[None, :]), -100., 0.)
        scores = tl.where(j[None, :] < length, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        p = tl.exp(scores - new_max[:, None])
        alpha = tl.exp(maximum - new_max)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        maximum = new_max
    tl.store(O + ((window * length + i[:, None]) * 128 + c[None, :]),
             acc / denom[:, None], i[:, None] < length)


def window_attention(q, k, v, splits, wh, ww, shift, swap):
    out = torch.empty_like(q)
    grid = (triton.cdiv(wh * ww, 32), q.numel() // (wh * ww * 128))
    _window[grid](q, k, v, out, splits, wh, ww, shift, swap, 32, 64, num_stages=2)
    return out


@triton.jit
def _global_parts(Q, K, V, Tmp, H: tl.constexpr, W: tl.constexpr, MATCH: tl.constexpr,
                  PART: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    b = tl.program_id(2)
    part = tl.program_id(1)
    length: tl.constexpr = H * W
    i = tl.program_id(0) * M + tl.arange(0, M)
    j0 = part * PART + tl.arange(0, N)
    c = tl.arange(0, 128)
    q = tl.load(Q + (b * length + i[:, None]) * 128 + c[None, :], i[:, None] < length, 0)
    target = 1 - b if MATCH else b
    maximum = tl.full((M,), -float("inf"), tl.float32)
    denom = tl.full((M,), 0., tl.float32)
    ax = tl.full((M,), 0., tl.float32)
    ay = tl.full((M,), 0., tl.float32)
    for step in range(PART // N):
        j = j0 + step * N
        k = tl.load(K + (target * length + j[:, None]) * 128 + c[None, :], j[:, None] < length, 0)
        s = tl.dot(q, tl.trans(k)) * 0.08838834764831845
        s = tl.where(j[None, :] < length, s, -float("inf"))
        m = tl.maximum(maximum, tl.max(s, 1))
        p = tl.exp(s - m[:, None])
        scale = tl.exp(maximum - m)
        if MATCH:
            vx, vy = (j % W).to(tl.float32), (j // W).to(tl.float32)
        else:
            vx = tl.load(V + (b * 2) * length + j, j < length, 0)
            vy = tl.load(V + (b * 2 + 1) * length + j, j < length, 0)
        ax = ax * scale + tl.sum(p * vx[None, :], 1)
        ay = ay * scale + tl.sum(p * vy[None, :], 1)
        denom = denom * scale + tl.sum(p, 1)
        maximum = m
    base = Tmp + ((b * tl.num_programs(1) + part) * 4) * length + i
    tl.store(base, maximum, i < length)
    tl.store(base + length, denom, i < length)
    tl.store(base + 2 * length, ax, i < length)
    tl.store(base + 3 * length, ay, i < length)


@triton.jit
def _merge_parts(Tmp, O, H: tl.constexpr, W: tl.constexpr, P: tl.constexpr,
                 MATCH: tl.constexpr, M: tl.constexpr, K: tl.constexpr):
    b = tl.program_id(1)
    length: tl.constexpr = H * W
    i = tl.program_id(0) * M + tl.arange(0, M)
    p = tl.arange(0, K)
    base = Tmp + ((b * P + p[:, None]) * 4) * length + i[None, :]
    valid = (p[:, None] < P) & (i[None, :] < length)
    m = tl.load(base, valid, -float("inf"))
    scale = tl.exp(m - tl.max(m, 0)[None, :])
    d = tl.sum(scale * tl.load(base + length, valid, 0.), 0)
    x = tl.sum(scale * tl.load(base + 2 * length, valid, 0.), 0) / d
    y = tl.sum(scale * tl.load(base + 3 * length, valid, 0.), 0) / d
    if MATCH:
        x -= i % W
        y -= i // W
    tl.store(O + (b * 2) * length + i, x, i < length)
    tl.store(O + (b * 2 + 1) * length + i, y, i < length)


def global_flow(q, k, flow=None):
    b, h, w, _ = q.shape
    parts = triton.cdiv(h * w, 512)
    tmp = torch.empty((b, parts, 4, h * w), dtype=torch.float32, device=q.device)
    out = tmp.new_empty((b, 2, h, w))
    _global_parts[(triton.cdiv(h * w, 32), parts, b)](
        q, k, q if flow is None else flow, tmp, h, w, flow is None, 512, 32, 64, num_stages=2)
    _merge_parts[(triton.cdiv(h * w, 64), b)](
        tmp, out, h, w, parts, flow is None, 64, triton.next_power_of_2(parts))
    return out


@triton.jit
def _local(Q, K, V, O, H: tl.constexpr, W: tl.constexpr, R: tl.constexpr,
           MATCH: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    b = tl.program_id(2)
    y = tl.program_id(1)
    x0 = tl.program_id(0) * M
    x = x0 + tl.arange(0, M)
    j = x0 - R + tl.arange(0, N)
    c = tl.arange(0, 128)
    q = tl.load(Q + ((b * H + y) * W + x[:, None]) * 128 + c[None, :], x[:, None] < W, 0)
    dx = j[None, :] - x[:, None]
    maximum = tl.full((M,), -1.e20, tl.float32)
    denom = tl.full((M,), 0., tl.float32)
    ax = tl.full((M,), 0., tl.float32)
    ay = tl.full((M,), 0., tl.float32)
    for row in tl.static_range(2 * R + 1):
        dy = row - R
        p = (b * H + y + dy) * W + j
        inside = (y + dy >= 0) & (y + dy < H) & (j >= 0) & (j < W)
        k = tl.load(K + p[:, None] * 128 + c[None, :], inside[:, None], 0)
        s = tl.dot(q, tl.trans(k)) * 0.08838834764831845
        valid = tl.abs(dx) <= R
        if MATCH:
            valid = valid & inside[None, :]
        s = tl.where(valid, s, -1.e20)
        m = tl.maximum(maximum, tl.max(s, 1))
        weight = tl.where(valid, tl.exp(s - m[:, None]), 0.)
        scale = tl.exp(maximum - m)
        total = tl.sum(weight, 1)
        if MATCH:
            ax = ax * scale + tl.sum(weight * dx, 1)
            ay = ay * scale + total * dy
        else:
            vx = tl.load(V + p + b * H * W, inside, 0)
            vy = tl.load(V + p + (b + 1) * H * W, inside, 0)
            ax = ax * scale + tl.sum(weight * vx[None, :], 1)
            ay = ay * scale + tl.sum(weight * vy[None, :], 1)
        denom = denom * scale + total
        maximum = m
    dest = O + (b * 2 * H + y) * W + x
    tl.store(dest, ax / denom, x < W)
    tl.store(dest + H * W, ay / denom, x < W)


def local_flow(q, k, flow=None):
    b, h, w, _ = q.shape
    out = torch.empty((b, 2, h, w), device=q.device, dtype=torch.float32)
    match = flow is None
    _local[(triton.cdiv(w, 16), h, b)](q, k, q if match else flow, out, h, w,
                                        4 if match else 1, match, 16, 32)
    return out


@triton.jit
def _convex(
    Mask,
    Flow,
    O,
    H: tl.constexpr,
    W: tl.constexpr,
    SM0: tl.constexpr,
    SM1: tl.constexpr,
    SM2: tl.constexpr,
    SM3: tl.constexpr,
    TW: tl.constexpr,
    HWC: tl.constexpr,
):
    tx = tl.program_id(0)
    yc = tl.program_id(1)
    b = tl.program_id(2)
    xc = tx * TW + tl.arange(0, TW)
    sub = tl.arange(0, 16)
    valid_x = xc < W
    mask_base = Mask + b * SM0 + yc * SM2
    flow_x_base = Flow + (b * 2) * H * W
    flow_y_base = Flow + (b * 2 + 1) * H * W
    mx = tl.full((TW, 16), -float("inf"), tl.float32)
    den = tl.full((TW, 16), 0.0, tl.float32)
    ax = tl.full((TW, 16), 0.0, tl.float32)
    ay = tl.full((TW, 16), 0.0, tl.float32)
    for o in tl.static_range(9):
        if HWC:
            logit = tl.load(
                mask_base + xc[:, None] * SM3 + (o * 16 + sub[None, :]) * SM1,
                valid_x[:, None],
                0.0,
            ).to(tl.float32)
        else:
            logit = tl.trans(
                tl.load(
                    mask_base + (o * 16 + sub[:, None]) * SM1 + xc[None, :] * SM3,
                    valid_x[None, :],
                    0.0,
                ).to(tl.float32)
            )
        logit = logit * 1.4426950408889634
        dy = o // 3 - 1
        dx = o % 3 - 1
        xx = xc + dx
        yy = yc + dy
        in_f = valid_x & (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
        fx = tl.load(flow_x_base + yy * W + xx, in_f, 0.0)
        fy = tl.load(flow_y_base + yy * W + xx, in_f, 0.0)
        if o == 0:
            valid0 = logit > -float("inf")
            mx = logit
            den = tl.where(valid0, 1.0, 0.0)
            ax = tl.where(valid0, tl.broadcast_to(fx[:, None], (TW, 16)), 0.0)
            ay = tl.where(valid0, tl.broadcast_to(fy[:, None], (TW, 16)), 0.0)
        else:
            mx2 = tl.maximum(mx, logit)
            finite_mx2 = mx2 > -float("inf")
            w = tl.where(finite_mx2, tl.exp2(logit - mx2), 0.0)
            alpha = tl.where(finite_mx2, tl.exp2(mx - mx2), 0.0)
            den = den * alpha + w
            ax = ax * alpha + w * fx[:, None]
            ay = ay * alpha + w * fy[:, None]
            mx = mx2
    inv = 4.0 / den
    ox = tl.reshape(tl.trans(tl.reshape(ax * inv, (TW, 4, 4)), (1, 0, 2)), (4, 4 * TW))
    oy = tl.reshape(tl.trans(tl.reshape(ay * inv, (TW, 4, 4)), (1, 0, 2)), (4, 4 * TW))
    sy = tl.arange(0, 4)[:, None]
    ox_idx = tx * (4 * TW) + tl.arange(0, 4 * TW)[None, :]
    out_valid = ox_idx < 4 * W
    out_off = (yc * 4 + sy) * (4 * W) + ox_idx
    tl.store(O + (b * 2) * (16 * H * W) + out_off, ox.to(O.dtype.element_ty), out_valid)
    tl.store(O + (b * 2 + 1) * (16 * H * W) + out_off, oy.to(O.dtype.element_ty), out_valid)


def convex(mask, flow):
    b, _, h, w = flow.shape
    out = mask.new_empty((b, 2, 4 * h, 4 * w))
    tw = 16
    hwc = mask.stride(1) == 1
    _convex[(triton.cdiv(w, tw), h, b)](
        mask,
        flow,
        out,
        h,
        w,
        mask.stride(0),
        mask.stride(1),
        mask.stride(2),
        mask.stride(3),
        tw,
        hwc,
        num_warps=4,
    )
    return out

