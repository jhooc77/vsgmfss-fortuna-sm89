"""Pack 1088-row GridNet RGB into the player's 1080p BT.709 4:2:0 frame."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .color import FILTERS, _down_pass, _reflect


@triton.jit
def _resize_channel(plane, x, upper, lower, fraction):
    a = tl.minimum(
        1.0, tl.maximum(0.0, tl.load(plane + upper * 1920 + x).to(tl.float32))
    )
    b = tl.minimum(
        1.0, tl.maximum(0.0, tl.load(plane + lower * 1920 + x).to(tl.float32))
    )
    # Torch returns an FP16 image before the matrix conversion.
    return tl.fma(1.0 - fraction, a, fraction * b).to(tl.float16).to(tl.float32)


@triton.jit
def _horizontal(rgb, dest, chroma, weights: tl.constexpr, scale: tl.constexpr):
    tile: tl.constexpr = 240
    width: tl.constexpr = 1920
    plane: tl.constexpr = width * 1088
    group = tl.program_id(0)
    row = tl.program_id(1)
    # A 256-pixel tile holds 240 luma outputs and the downsampling filter's halo.
    offset = tl.arange(0, 256)
    x = group * tile + offset - 6
    sx = _reflect(x, width)
    sy = tl.fma(row.to(tl.float32) + 0.5, 1088.0 / 1080.0, -0.5)
    upper = sy.to(tl.int32)
    lower = tl.minimum(upper + 1, 1087)
    fraction = sy - upper
    r = _resize_channel(rgb, sx, upper, lower, fraction)
    g = _resize_channel(rgb + plane, sx, upper, lower, fraction)
    b = _resize_channel(rgb + 2 * plane, sx, upper, lower, fraction)
    # This FMA order agrees with the existing planar RGB converter.
    y = tl.fma(0.0722, b, tl.fma(0.2126, r, 0.7152 * g))
    luma = libdevice.rint(tl.fma(y, 219.0 * scale, 16.0 * scale))
    tl.store(dest + row * width + x, luma, (offset >= 6) & (offset < tile + 6))
    cb = (b - y) / 1.8556
    cr = (r - y) / 1.5748
    i = tl.arange(0, 128)
    u = tl.full((128,), 0.0, tl.float32)
    v = tl.full((128,), 0.0, tl.float32)
    for tap in tl.static_range(12):
        sample = tl.minimum(i * 2 + 1 + tap, 255)
        u = tl.fma(tl.gather(cb, sample, 0), weights[tap], u)
        v = tl.fma(tl.gather(cr, sample, 0), weights[tap], v)
    p = row * 960 + group * (tile // 2) + i
    tl.store(chroma + p, u, i < tile // 2)
    tl.store(chroma + 1080 * 960 + p, v, i < tile // 2)


def pack_native_yuv(rgb, bits, kernel, *, dest=None):
    """Consume an unrounded GridNet output on the caller's CUDA stream."""
    if (
        rgb.shape != (1, 3, 1088, 1920)
        or rgb.dtype != torch.float16
        or not rgb.is_contiguous()
        or not rgb.is_cuda
    ):
        raise ValueError("Expected the contiguous CUDA half-precision GridNet output")
    if bits not in (8, 10):
        raise ValueError("Expected an 8- or 10-bit output")
    dx, dy = FILTERS[kernel][-2:]
    scale = 1 << (bits - 8)
    chroma = torch.empty((2, 1080, 960), device=rgb.device, dtype=torch.float32)
    length = 1080 * 1920 * 3 // 2
    dtype = torch.uint8 if bits == 8 else torch.uint16
    if dest is None:
        dest = torch.empty(length, device=rgb.device, dtype=dtype)
    elif (
        dest.shape != (length,) or dest.dtype != dtype or not dest.is_contiguous()
        or (dest.device != rgb.device and not (dest.device.type == "cpu" and dest.is_pinned()))
    ):
        raise ValueError("Expected a contiguous YUV buffer on the GPU or in pinned host memory")
    with torch.cuda.device(rgb.device):
        _horizontal[(8, 1080)](
            rgb, dest, chroma, dx, scale, num_warps=1, enable_fp_fusion=False
        )
        _down_pass[(triton.cdiv(1080 * 1920 // 4, 256), 2)](
            chroma, dest, 1080, 1920, scale, dy, True, 256
        )
    return dest
