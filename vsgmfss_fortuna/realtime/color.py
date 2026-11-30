"""Progressive, limited-range BT.709 4:2:0 conversion with left-sited Lanczos3 chroma."""

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


class NativeEndpoints(NamedTuple):
    """Fused YUV->endpoint outputs bypassing the 24.9 MB FP32 1080p RGB round-trip."""

    full: torch.Tensor
    rgb: torch.Tensor
    normalized: torch.Tensor


NATIVE_RGB = "native_rgb"
NATIVE_PHASE16 = "native_phase16"


def _weights(center, scale, bicubic=False):
    start = math.floor(center) - 3 * scale + 1

    def sinc(x):
        return math.sin(math.pi * x) / (math.pi * x) if x else 1.0

    def kernel(x):
        if not bicubic:
            return sinc(x) * sinc(x / 3)
        x = abs(x)
        if x < 1:
            return 1.5 * x**3 - 2.5 * x**2 + 1.0
        if x < 2:
            return -0.5 * x**3 + 2.5 * x**2 - 4 * x + 2.0
        return 0.0

    weights = [kernel((center - i) / scale) for i in range(start, start + 6 * scale)]
    return tuple(w / sum(weights) for w in weights)


@triton.jit
def _reflect(i, n: tl.constexpr):
    return tl.where(i < 0, -i - 1, tl.where(i >= n, 2 * n - 1 - i, i))


@triton.jit
def _up_x(
    src,
    tmp,
    H: tl.constexpr,
    W: tl.constexpr,
    Even: tl.constexpr,
    Odd: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0) * B + tl.arange(0, B)
    plane = tl.program_id(1)
    x = p % W
    y = p // W
    root = src + H * W + plane * H * W // 4
    v = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(6):
        j = _reflect(x // 2 - 2 + k, W // 2)
        v += tl.load(root + y * (W // 2) + j, p < H * W // 2, 0.0).to(
            tl.float32
        ) * tl.where(x % 2 == 0, Even[k], Odd[k])
    tl.store(tmp + plane * H * W // 2 + p, v, p < H * W // 2)


@triton.jit
def _up_rgb(
    src,
    tmp,
    rgb,
    H: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    Even: tl.constexpr,
    Odd: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0) * B + tl.arange(0, B)
    x = p % W
    y = p // W
    cb = tl.full((B,), 0.0, tl.float32)
    cr = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(6):
        j = _reflect(y // 2 - 2 - (y % 2 == 0).to(tl.int32) + k, H // 2)
        c = tl.where(y % 2 == 0, Even[k], Odd[k])
        cb += c * tl.load(tmp + j * W + x, p < H * W, 0.0)
        cr += c * tl.load(tmp + H * W // 2 + j * W + x, p < H * W, 0.0)
    cb = (cb - 128 * S) / (224 * S)
    cr = (cr - 128 * S) / (224 * S)
    l = (tl.load(src + p, p < H * W, 0.0).to(tl.float32) - 16 * S) / (219 * S)
    r = l + 1.5748 * cr
    b = l + 1.8556 * cb
    g = l - (0.0722 * 1.8556 / 0.7152) * cb - (0.2126 * 1.5748 / 0.7152) * cr
    for c in tl.static_range(3):
        v = r if c == 0 else (g if c == 1 else b)
        tl.store(rgb + c * H * W + p, tl.minimum(tl.maximum(v, 0.0), 1.0), p < H * W)


@triton.jit
def _down_y(rgb, dest, chroma, N: tl.constexpr, S: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    r = tl.load(rgb + p, p < N, 0.0).to(tl.float32)
    g = tl.load(rgb + N + p, p < N, 0.0).to(tl.float32)
    b = tl.load(rgb + 2 * N + p, p < N, 0.0).to(tl.float32)
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    value = libdevice.rint(y * (219 * S) + 16 * S)
    tl.store(dest + p, tl.minimum(tl.maximum(value, 0.0), 256 * S - 1), p < N)
    tl.store(chroma + p, (b - y) / 1.8556, p < N)
    tl.store(chroma + N + p, (r - y) / 1.5748, p < N)


@triton.jit
def _down_pass(
    src,
    dest,
    H: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    Weights: tl.constexpr,
    Vertical: tl.constexpr,
    B: tl.constexpr,
):
    p = tl.program_id(0) * B + tl.arange(0, B)
    plane = tl.program_id(1)
    x = p % (W // 2)
    y = p // (W // 2)
    v = tl.full((B,), 0.0, tl.float32)
    for k in tl.static_range(12):
        if Vertical:
            idx = _reflect(y * 2 - 5 + k, H) * (W // 2) + x
            base = src + plane * H * W // 2
            valid = p < H * W // 4
        else:
            idx = y * W + _reflect(x * 2 - 5 + k, W)
            base = src + plane * H * W
            valid = p < H * W // 2
        v += tl.load(base + idx, valid, 0.0) * Weights[k]
    if Vertical:
        value = libdevice.rint(v * (224 * S) + 128 * S)
        tl.store(
            dest + H * W + plane * H * W // 4 + p,
            tl.minimum(tl.maximum(value, 0.0), 256 * S - 1),
            p < H * W // 4,
        )
    else:
        tl.store(dest + plane * H * W // 2 + p, v, p < H * W // 2)


FILTERS = {
    kind: tuple(
        _weights(center, scale, kind == "bicubic")
        for center, scale in ((0, 1), (0.5, 1), (-0.25, 1), (0.25, 1), (0, 2), (0.5, 2))
    )
    for kind in ("lanczos", "bicubic")
}


@triton.jit
def _eval_rgb_row(
    src,
    tmp,
    sy,
    x,
    mask_x,
    BX: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    Even: tl.constexpr,
    Odd: tl.constexpr,
):
    cb = tl.full((BX, 2), 0.0, tl.float32)
    cr = tl.full((BX, 2), 0.0, tl.float32)
    even = (sy % 2) == 0
    base_j = sy // 2 - 2 - even.to(tl.int32)
    for k in tl.static_range(6):
        j = _reflect(base_j + k, H // 2)
        c = tl.where(even, Even[k], Odd[k])
        cb += c * tl.load(tmp + j * W + x, mask_x, 0.0)
        cr += c * tl.load(tmp + H * W // 2 + j * W + x, mask_x, 0.0)
    cb = (cb - 128 * S) / (224 * S)
    cr = (cr - 128 * S) / (224 * S)
    l = (tl.load(src + sy * W + x, mask_x, 0.0).to(tl.float32) - 16 * S) / (219 * S)
    r = tl.minimum(tl.maximum(l + 1.5748 * cr, 0.0), 1.0)
    b = tl.minimum(tl.maximum(l + 1.8556 * cb, 0.0), 1.0)
    g = tl.minimum(
        tl.maximum(
            l - (0.0722 * 1.8556 / 0.7152) * cb - (0.2126 * 1.5748 / 0.7152) * cr,
            0.0,
        ),
        1.0,
    )
    return r, g, b


@triton.jit
def _up_rgb_endpoints(
    src,
    tmp,
    full,
    half,
    norm,
    S: tl.constexpr,
    Even: tl.constexpr,
    Odd: tl.constexpr,
    PHASE16: tl.constexpr,
    BX: tl.constexpr,
):
    H: tl.constexpr = 1080
    W: tl.constexpr = 1920
    py = tl.program_id(1)
    px = tl.program_id(0) * BX + tl.arange(0, BX)
    mask_px = px < 960
    x = px[:, None] * 2 + tl.arange(0, 2)[None, :]
    mask_x = x < W

    r0 = 2 * py
    r1 = r0 + 1
    y0 = tl.maximum(tl.fma(r0.to(tl.float32) + 0.5, 1080.0 / 1088.0, -0.5), 0.0)
    u0 = y0.to(tl.int32)
    l0 = tl.minimum(u0 + 1, 1079)
    f0 = y0 - u0

    y1 = tl.maximum(tl.fma(r1.to(tl.float32) + 0.5, 1080.0 / 1088.0, -0.5), 0.0)
    u1 = y1.to(tl.int32)
    l1 = tl.minimum(u1 + 1, 1079)
    f1 = y1 - u1

    ru0, gu0, bu0 = _eval_rgb_row(src, tmp, u0, x, mask_x, BX, H, W, S, Even, Odd)
    rl0, gl0, bl0 = _eval_rgb_row(src, tmp, l0, x, mask_x, BX, H, W, S, Even, Odd)

    r_top = tl.fma(1.0 - f0, ru0, f0 * rl0)
    g_top = tl.fma(1.0 - f0, gu0, f0 * gl0)
    b_top = tl.fma(1.0 - f0, bu0, f0 * bl0)

    if u1 == u0:
        ru1, gu1, bu1 = ru0, gu0, bu0
    else:
        ru1, gu1, bu1 = rl0, gl0, bl0

    if l1 == l0:
        rl1, gl1, bl1 = rl0, gl0, bl0
    else:
        rl1, gl1, bl1 = _eval_rgb_row(src, tmp, l1, x, mask_x, BX, H, W, S, Even, Odd)

    r_bot = tl.fma(1.0 - f1, ru1, f1 * rl1)
    g_bot = tl.fma(1.0 - f1, gu1, f1 * gl1)
    b_bot = tl.fma(1.0 - f1, bu1, f1 * bl1)

    ra, rb = tl.split(r_top)
    ga, gb = tl.split(g_top)
    ba, bb = tl.split(b_top)
    rc, rd = tl.split(r_bot)
    gc, gd = tl.split(g_bot)
    bc, bd = tl.split(b_bot)

    if PHASE16:
        R = tl.join(tl.join(ra, rc), tl.join(rb, rd))  # (BX, fy, fx)
        G = tl.join(tl.join(ga, gc), tl.join(gb, gd))
        B = tl.join(tl.join(ba, bc), tl.join(bb, bd))
        Z = tl.zeros((BX, 2, 2), dtype=tl.float32)
        packed = tl.reshape(tl.join(tl.join(R, B), tl.join(G, Z)), (BX, 16))
        tl.store(
            full + (py * 960 + px[:, None]) * 16 + tl.arange(0, 16)[None, :],
            packed.to(tl.float16),
            mask_px[:, None],
        )
    else:
        plane = 1088 * W
        tl.store(full + r0 * W + x, r_top.to(tl.float16), mask_x)
        tl.store(full + r1 * W + x, r_bot.to(tl.float16), mask_x)
        tl.store(full + plane + r0 * W + x, g_top.to(tl.float16), mask_x)
        tl.store(full + plane + r1 * W + x, g_bot.to(tl.float16), mask_x)
        tl.store(full + 2 * plane + r0 * W + x, b_top.to(tl.float16), mask_x)
        tl.store(full + 2 * plane + r1 * W + x, b_bot.to(tl.float16), mask_x)

    rm = tl.fma(0.5, tl.fma(0.5, ra, 0.5 * rb), 0.5 * tl.fma(0.5, rc, 0.5 * rd)).to(tl.float16)
    gm = tl.fma(0.5, tl.fma(0.5, ga, 0.5 * gb), 0.5 * tl.fma(0.5, gc, 0.5 * gd)).to(tl.float16)
    bm = tl.fma(0.5, tl.fma(0.5, ba, 0.5 * bb), 0.5 * tl.fma(0.5, bc, 0.5 * bd)).to(tl.float16)

    pix = py * 960 + px
    tl.store(half + pix, rm, mask_px)
    tl.store(half + 544 * 960 + pix, gm, mask_px)
    tl.store(half + 2 * 544 * 960 + pix, bm, mask_px)

    rn = tl.div_rn(rm.to(tl.float32) - 0.485, 0.229).to(tl.float16)
    gn = tl.div_rn(gm.to(tl.float32) - 0.456, 0.224).to(tl.float16)
    bn = tl.div_rn(bm.to(tl.float32) - 0.406, 0.225).to(tl.float16)
    tl.store(norm + pix * 3 + 0, rn, mask_px)
    tl.store(norm + pix * 3 + 1, gn, mask_px)
    tl.store(norm + pix * 3 + 2, bn, mask_px)


def to_rgb(packed, h, w, bits, kernel="lanczos", *, dtype=torch.float16):
    UX0, UX1, UY0, UY1, _, _ = FILTERS[kernel]
    if dtype in (NATIVE_RGB, NATIVE_PHASE16):
        if (h, w) == (1080, 1920):
            phase16 = dtype == NATIVE_PHASE16
            tmp = torch.empty((2, h // 2, w), device=packed.device, dtype=torch.float32)
            if phase16:
                full = torch.empty(
                    (1, 16, 544, 960),
                    device=packed.device,
                    dtype=torch.float16,
                    memory_format=torch.channels_last,
                )
            else:
                full = torch.empty(
                    (1, 3, 1088, 1920), device=packed.device, dtype=torch.float16
                )
            half = torch.empty((1, 3, 544, 960), device=packed.device, dtype=torch.float16)
            norm = torch.empty((1, 544, 960, 3), device=packed.device, dtype=torch.float16)
            with torch.cuda.device(packed.device):
                _up_x[(triton.cdiv(h * w // 2, 256), 2)](packed, tmp, h, w, UX0, UX1, 256)
                _up_rgb_endpoints[(triton.cdiv(960, 64), 544)](
                    packed,
                    tmp,
                    full,
                    half,
                    norm,
                    1 << (bits - 8),
                    UY0,
                    UY1,
                    phase16,
                    64,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            return NativeEndpoints(full, half, norm)
        dtype = torch.float32
    rgb = torch.empty((1, 3, h, w), device=packed.device, dtype=dtype)
    tmp = torch.empty((2, h // 2, w), device=packed.device, dtype=torch.float32)
    _up_x[(triton.cdiv(h * w // 2, 256), 2)](packed, tmp, h, w, UX0, UX1, 256)
    _up_rgb[(triton.cdiv(h * w, 256),)](
        packed, tmp, rgb, h, w, 1 << (bits - 8), UY0, UY1, 256
    )
    return rgb


def to_yuv(rgb, bits, kernel="lanczos"):
    DX, DY = FILTERS[kernel][-2:]
    h, w = rgb.shape[-2:]
    dest = torch.empty(
        h * w * 3 // 2,
        device=rgb.device,
        dtype=torch.uint8 if bits == 8 else torch.uint16,
    )
    tmp = torch.empty((2, h, w), device=rgb.device, dtype=torch.float32)
    half = torch.empty((2, h, w // 2), device=rgb.device, dtype=torch.float32)
    scale = 1 << (bits - 8)
    _down_y[(triton.cdiv(h * w, 256),)](rgb, dest, tmp, h * w, scale, 256)
    _down_pass[(triton.cdiv(h * w // 2, 256), 2)](
        tmp, half, h, w, scale, DX, False, 256
    )
    _down_pass[(triton.cdiv(h * w // 4, 256), 2)](
        half, dest, h, w, scale, DY, True, 256
    )
    return dest
