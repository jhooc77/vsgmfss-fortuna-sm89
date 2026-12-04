"""Progressive, limited-range BT.709 4:2:0 conversion with left-sited Lanczos3 chroma.

Phase C Full Dynamic Any-Resolution SM89: ``NATIVE_PHASE16`` / ``NATIVE_RGB``
dispatches to the single-kernel Zero-Triton SM89 CUDA ``yuv_to_endpoints`` /
``yuv_to_endpoints_1080p`` kernels in ``encoder_l2_engine.dll`` for ANY even
``(h, w) >= (128, 128)`` (eliminating the intermediate HBM buffer and all Triton
prep launches in steady-state playback across 480p-4K). Triton kernels are lazily
imported only for unsupported bit depths, ``to_yuv``, or legacy fallback callers.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import NamedTuple

import torch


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


FILTERS = {
    kind: tuple(
        _weights(center, scale, kind == "bicubic")
        for center, scale in ((0, 1), (0.5, 1), (-0.25, 1), (0.25, 1), (0, 2), (0.5, 2))
    )
    for kind in ("lanczos", "bicubic")
}

_CUDA_FILTERS = {
    kind: tuple((ctypes.c_float * 6)(*FILTERS[kind][i]) for i in range(4))
    for kind in FILTERS
}

_CUDA_LIB_UNLOADED = object()
_CUDA_LIB = _CUDA_LIB_UNLOADED
_TRITON_KERNELS: dict[str, object] | None = None


def _get_cuda_lib():
    global _CUDA_LIB
    if _CUDA_LIB is not _CUDA_LIB_UNLOADED:
        return _CUDA_LIB
    dll = Path(__file__).with_name("encoder_l2_engine.dll")
    if not dll.is_file():
        _CUDA_LIB = None
        return None
    try:
        from .phaseC_encoder import load_encoder_l2_library

        _CUDA_LIB = load_encoder_l2_library(dll)
    except OSError:
        _CUDA_LIB = None
    return _CUDA_LIB


def _load_triton_kernels() -> dict[str, object]:
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS

    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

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
            R = tl.join(tl.join(ra, rc), tl.join(rb, rd))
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

    _TRITON_KERNELS = {
        "triton": triton,
        "_reflect": _reflect,
        "_up_x": _up_x,
        "_up_rgb": _up_rgb,
        "_down_y": _down_y,
        "_down_pass": _down_pass,
        "_eval_rgb_row": _eval_rgb_row,
        "_up_rgb_endpoints": _up_rgb_endpoints,
    }
    return _TRITON_KERNELS


def __getattr__(name: str):
    if name in (
        "_reflect",
        "_up_x",
        "_up_rgb",
        "_down_y",
        "_down_pass",
        "_eval_rgb_row",
        "_up_rgb_endpoints",
    ):
        return _load_triton_kernels()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _expected_yuv_dtype(bits: int) -> torch.dtype:
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise ValueError(f"Expected integer YUV bit depth, got {bits!r}")
    if bits == 8:
        return torch.uint8
    if bits in (10, 12, 16):
        return torch.uint16
    raise ValueError(f"Unsupported YUV bit depth {bits}; expected one of (8, 10, 12, 16)")


def _validate_packed_yuv(packed: torch.Tensor, h: int, w: int, bits: int, kernel: str) -> tuple[int, int, int]:
    if kernel not in FILTERS:
        raise ValueError(f"Unsupported chroma kernel {kernel!r}; expected one of {tuple(FILTERS)}")
    if isinstance(h, bool) or isinstance(w, bool) or not isinstance(h, int) or not isinstance(w, int):
        raise ValueError(f"Expected integer frame dimensions (h, w), got ({h!r}, {w!r})")
    if h <= 0 or w <= 0 or (h % 2) != 0 or (w % 2) != 0:
        raise ValueError(f"4:2:0 YUV requires positive even dimensions, got {w}x{h}")
    expected_dtype = _expected_yuv_dtype(bits)
    if not isinstance(packed, torch.Tensor):
        raise TypeError(f"Expected packed YUV torch.Tensor, got {type(packed).__name__}")
    if not packed.is_cuda:
        raise ValueError(f"Expected packed YUV CUDA tensor, got device={packed.device}")
    if packed.dtype != expected_dtype:
        raise ValueError(
            f"Expected packed YUV dtype {expected_dtype} for {bits}-bit input, got {packed.dtype}"
        )
    if not packed.is_contiguous():
        raise ValueError("Expected contiguous packed YUV buffer")
    expected_numel = (h * w * 3) // 2
    if packed.numel() != expected_numel:
        raise ValueError(
            f"Expected packed YUV buffer of {expected_numel} elements for {w}x{h} 4:2:0, "
            f"got {packed.numel()}"
        )
    return h, w, bits


def to_rgb(packed, h, w, bits, kernel="lanczos", *, dtype=torch.float16):
    h, w, bits = _validate_packed_yuv(packed, h, w, bits, kernel)
    if dtype in (NATIVE_RGB, NATIVE_PHASE16):
        if h >= 128 and w >= 128:
            h_pad = ((h + 63) // 64) * 64
            w_pad = ((w + 63) // 64) * 64
            l1_h = h_pad // 2
            l1_w = w_pad // 2
            phase16 = dtype == NATIVE_PHASE16

            lib = _get_cuda_lib() if (bits in (8, 10) and kernel in _CUDA_FILTERS) else None
            use_1080p_fast = (h, w) == (1080, 1920)
            can_cuda = lib is not None and (use_1080p_fast or hasattr(lib, "yuv_to_endpoints"))

            if can_cuda:
                if phase16:
                    full = torch.empty(
                        (1, 16, l1_h, l1_w),
                        device=packed.device,
                        dtype=torch.float16,
                        memory_format=torch.channels_last,
                    )
                else:
                    full = torch.empty(
                        (1, 3, h_pad, w_pad), device=packed.device, dtype=torch.float16
                    )
                half = torch.empty((1, 3, l1_h, l1_w), device=packed.device, dtype=torch.float16)
                norm = torch.empty((1, l1_h, l1_w, 3), device=packed.device, dtype=torch.float16)

                ux0, ux1, uy0, uy1 = _CUDA_FILTERS[kernel]
                with torch.cuda.device(packed.device):
                    stream = torch.cuda.current_stream(packed.device)
                    packed.record_stream(stream)
                    full.record_stream(stream)
                    half.record_stream(stream)
                    norm.record_stream(stream)
                    if use_1080p_fast:
                        err = lib.yuv_to_endpoints_1080p(
                            packed.data_ptr(),
                            full.data_ptr(),
                            half.data_ptr(),
                            norm.data_ptr(),
                            int(bits),
                            1 if phase16 else 0,
                            ux0,
                            ux1,
                            uy0,
                            uy1,
                            stream.cuda_stream,
                        )
                        if err:
                            raise RuntimeError(f"yuv_to_endpoints_1080p CUDA error {err}")
                    else:
                        err = lib.yuv_to_endpoints(
                            packed.data_ptr(),
                            full.data_ptr(),
                            half.data_ptr(),
                            norm.data_ptr(),
                            int(h),
                            int(w),
                            int(h_pad),
                            int(w_pad),
                            int(bits),
                            1 if phase16 else 0,
                            ux0,
                            ux1,
                            uy0,
                            uy1,
                            stream.cuda_stream,
                        )
                        if err:
                            raise RuntimeError(f"yuv_to_endpoints CUDA error {err}")
                return NativeEndpoints(full, half, norm)

            if use_1080p_fast:
                # Fallback to Triton for unsupported bit depth / missing DLL on 1080p.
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
                UX0, UX1, UY0, UY1, _, _ = FILTERS[kernel]
                tk = _load_triton_kernels()
                triton = tk["triton"]
                tmp = torch.empty((2, h // 2, w), device=packed.device, dtype=torch.float32)
                with torch.cuda.device(packed.device):
                    tk["_up_x"][(triton.cdiv(h * w // 2, 256), 2)](packed, tmp, h, w, UX0, UX1, 256)
                    tk["_up_rgb_endpoints"][(triton.cdiv(960, 64), 544)](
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

    UX0, UX1, UY0, UY1, _, _ = FILTERS[kernel]
    tk = _load_triton_kernels()
    triton = tk["triton"]
    rgb = torch.empty((1, 3, h, w), device=packed.device, dtype=dtype)
    tmp = torch.empty((2, h // 2, w), device=packed.device, dtype=torch.float32)
    with torch.cuda.device(packed.device):
        tk["_up_x"][(triton.cdiv(h * w // 2, 256), 2)](packed, tmp, h, w, UX0, UX1, 256)
        tk["_up_rgb"][(triton.cdiv(h * w, 256),)](
            packed, tmp, rgb, h, w, 1 << (bits - 8), UY0, UY1, 256
        )
    return rgb


def to_yuv(rgb, bits, kernel="lanczos"):
    if kernel not in FILTERS:
        raise ValueError(f"Unsupported chroma kernel {kernel!r}; expected one of {tuple(FILTERS)}")
    dest_dtype = _expected_yuv_dtype(bits)
    if not isinstance(rgb, torch.Tensor):
        raise TypeError(f"Expected RGB torch.Tensor, got {type(rgb).__name__}")
    if not rgb.is_cuda:
        raise ValueError(f"Expected RGB CUDA tensor, got device={rgb.device}")
    if rgb.ndim != 4 or rgb.shape[0] != 1 or rgb.shape[1] != 3:
        raise ValueError(f"Expected RGB tensor of shape [1, 3, H, W], got {tuple(rgb.shape)}")
    h, w = int(rgb.shape[-2]), int(rgb.shape[-1])
    if h <= 0 or w <= 0 or (h % 2) != 0 or (w % 2) != 0:
        raise ValueError(f"4:2:0 YUV requires positive even dimensions, got {w}x{h}")
    if not rgb.is_contiguous():
        rgb = rgb.contiguous()
    DX, DY = FILTERS[kernel][-2:]
    tk = _load_triton_kernels()
    triton = tk["triton"]
    dest = torch.empty(
        h * w * 3 // 2,
        device=rgb.device,
        dtype=dest_dtype,
    )
    tmp = torch.empty((2, h, w), device=rgb.device, dtype=torch.float32)
    half = torch.empty((2, h, w // 2), device=rgb.device, dtype=torch.float32)
    scale = 1 << (bits - 8)
    with torch.cuda.device(rgb.device):
        tk["_down_y"][(triton.cdiv(h * w, 256),)](rgb, dest, tmp, h * w, scale, 256)
        tk["_down_pass"][(triton.cdiv(h * w // 2, 256), 2)](
            tmp, half, h, w, scale, DX, False, 256
        )
        tk["_down_pass"][(triton.cdiv(h * w // 4, 256), 2)](
            half, dest, h, w, scale, DY, True, 256
        )
    return dest
