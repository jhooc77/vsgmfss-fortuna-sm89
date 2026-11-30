"""Pack both 544x960 MetricNet directions directly from RGB and bidirectional flow."""

import torch, triton
import triton.language as tl


@triton.jit
def _corners(gx, gy, H: tl.constexpr, W: tl.constexpr):
    x = (gx + 1.0) * 0.5 * (W - 1)
    y = (gy + 1.0) * 0.5 * (H - 1)
    ix = tl.floor(x).to(tl.int32)
    iy = tl.floor(y).to(tl.int32)
    rx = x - ix.to(tl.float32)
    ry = y - iy.to(tl.float32)
    lx = (ix + 1).to(tl.float32) - x
    ly = (iy + 1).to(tl.float32) - y
    return ix, iy, rx, ry, lx, ly


@triton.jit
def _sample(ptr, ix, iy, rx, ry, lx, ly, H: tl.constexpr, W: tl.constexpr):
    origin = ptr + iy * W + ix
    a = tl.load(origin, (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H), 0).to(tl.float32)
    b = tl.load(origin + 1, (ix >= -1) & (ix < W - 1) & (iy >= 0) & (iy < H), 0).to(
        tl.float32
    )
    c = tl.load(origin + W, (ix >= 0) & (ix < W) & (iy >= -1) & (iy < H - 1), 0).to(
        tl.float32
    )
    d = tl.load(
        origin + W + 1, (ix >= -1) & (ix < W - 1) & (iy >= -1) & (iy < H - 1), 0
    ).to(tl.float32)
    top = tl.fma(b, rx * ly, a * (lx * ly))
    partial = tl.fma(c, lx * ry, top)
    return tl.fma(d, rx * ry, partial)


@triton.jit
def _metric(Grid, A, B, F, G, Out, H: tl.constexpr, W: tl.constexpr, M: tl.constexpr):
    p = tl.program_id(0) * M + tl.arange(0, M)
    side = tl.program_id(1)
    size: tl.constexpr = H * W
    image = tl.where(side == 0, A, B)
    opposite = tl.where(side == 0, B, A)
    flow = tl.where(side == 0, F, G)
    other = tl.where(side == 0, G, F)
    dx = tl.load(flow + p).to(tl.float32)
    dy = tl.load(flow + size + p).to(tl.float32)
    nx = dx * (2.0 / (W - 1))
    ny = dy * (2.0 / (H - 1))
    # RGB backwarp uses the original linspace grid plus normalized flow.
    ix, iy, rx, ry, lx, ly = _corners(
        tl.load(Grid + p) + nx, tl.load(Grid + size + p) + ny, H, W
    )
    error = tl.full((M,), 0.0, tl.float32)
    for ch in tl.static_range(3):
        src = tl.load(image + ch * size + p).to(tl.float32)
        sampled = _sample(opposite + ch * size, ix, iy, rx, ry, lx, ly, H, W)
        error += tl.abs(src - sampled)
        tl.store(Out + (side * 3 + ch) * size + p, src)
    value = (error * (1.0 / 3.0)).to(tl.float16).to(tl.uint16, bitcast=True)
    tl.store(
        Out + (6 + side) * size + p,
        (value | 0x8000).to(tl.uint16).to(tl.float16, bitcast=True),
    )
    tl.store(Out + (8 + side * 2) * size + p, nx)
    tl.store(Out + (9 + side * 2) * size + p, ny)
    # Flow consistency uses pixel coordinates before normalization.
    gx = ((p % W).to(tl.float32) + dx) * 2.0 * (1.0 / (W - 1)) - 1.0
    gy = ((p // W).to(tl.float32) + dy) * 2.0 * (1.0 / (H - 1)) - 1.0
    fx, fy, ax, ay, bx, by = _corners(gx, gy, H, W)
    vx = _sample(other, fx, fy, ax, ay, bx, by, H, W)
    vy = _sample(other + size, fx, fy, ax, ay, bx, by, H, W)
    ex = tl.load(other + p).to(tl.float32)
    ey = tl.load(other + size + p).to(tl.float32)
    threshold = 0.5 + 0.01 * (
        tl.sqrt_rn(dx * dx + dy * dy) + tl.sqrt_rn(ex * ex + ey * ey)
    )
    dx += vx
    dy += vy
    tl.store(
        Out + (12 + side) * size + p,
        (tl.sqrt_rn(dx * dx + dy * dy) > threshold).to(tl.float32),
    )


def pack_metric(grid, first, second, forward, backward):
    height, width = 544, 960
    output = first.new_empty((1, 14, height, width), dtype=torch.float16)
    with torch.cuda.device(first.device):
        _metric[(height * width // 128, 2)](
            grid,
            first,
            second,
            forward,
            backward,
            output,
            height,
            width,
            128,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output
