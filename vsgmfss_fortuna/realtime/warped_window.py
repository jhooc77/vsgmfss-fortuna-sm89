"""Sample the opposite endpoint straight into GMFlow's first fine window.

Uses CUDA motion_warped_sample (motion_sm89.dll) by default, with lazy Triton fallback.
"""

from functools import lru_cache

import torch

from .phaseC_motion import motion_sm89_enabled, warped_sample_cuda


@lru_cache(maxsize=1)
def _load_triton_sample():
    import triton
    import triton.language as tl

    @triton.jit
    def _read(
        F,
        y,
        x,
        c,
        H: tl.constexpr,
        W: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        valid,
    ):
        return tl.load(
            F + (y * S2 + x * S3)[:, None] + c[None, :] * S1,
            (valid & (x >= 0) & (x < W) & (y >= 0) & (y < H))[:, None],
            0,
        ).to(tl.float32)

    @triton.jit
    def _sample(
        F0,
        F1,
        Flow,
        WinPos,
        Order,
        Out,
        H: tl.constexpr,
        W: tl.constexpr,
        WIN_LEN: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        M: tl.constexpr,
    ):
        stream = tl.program_id(1)
        src = tl.where(stream == 0, F1, F0)
        i = tl.program_id(0) * M + tl.arange(0, M)
        c = tl.arange(0, 128)
        valid = i < H * W
        ras = tl.load(Order + i, valid, 0)
        y = ras // W
        x = ras % W
        flow = Flow + stream * 2 * H * W + ras
        gx = tl.div_rn((x.to(tl.float32) + tl.load(flow, valid, 0.0)) * 2.0, (W - 1) * 1.0) - 1.0
        gy = (
            tl.div_rn((y.to(tl.float32) + tl.load(flow + H * W, valid, 0.0)) * 2.0, (H - 1) * 1.0) - 1.0
        )
        xx = (gx + 1.0) * 0.5 * (W - 1)
        yy = (gy + 1.0) * 0.5 * (H - 1)
        x0 = tl.floor(xx).to(tl.int32)
        y0 = tl.floor(yy).to(tl.int32)
        left = (x0 + 1).to(tl.float32) - xx
        right = xx - x0.to(tl.float32)
        top = (y0 + 1).to(tl.float32) - yy
        bottom = yy - y0.to(tl.float32)
        value = _read(src, y0, x0, c, H, W, S1, S2, S3, valid) * (left * top)[:, None]
        value = tl.fma(
            _read(src, y0, x0 + 1, c, H, W, S1, S2, S3, valid),
            (right * top)[:, None],
            value,
        )
        value = tl.fma(
            _read(src, y0 + 1, x0, c, H, W, S1, S2, S3, valid),
            (left * bottom)[:, None],
            value,
        )
        value = tl.fma(
            _read(src, y0 + 1, x0 + 1, c, H, W, S1, S2, S3, valid),
            (right * bottom)[:, None],
            value,
        ).to(tl.float16)
        position = tl.load(
            WinPos + (i % WIN_LEN)[:, None] * 128 + c[None, :],
            valid[:, None],
            0,
        )
        tl.store(
            Out + ((stream * H * W + i[:, None]) * 128 + c[None, :]),
            value + position,
            valid[:, None],
        )

    return triton, _sample


def packed(fines, flow, layout, rows=16):
    a, b = fines
    _, channels, h, w = a.shape
    assert channels == 128 and a.shape == b.shape and a.stride() == b.stride()
    assert flow.shape == (2, 2, h, w) and flow.is_contiguous()
    if (
        motion_sm89_enabled()
        and a.is_cuda
        and a.dtype == torch.float16
        and flow.dtype == torch.float32
    ):
        return warped_sample_cuda(fines, flow, layout)
    triton, _sample = _load_triton_sample()
    out = a.new_empty((2, h * w, 128))
    _sample[(triton.cdiv(h * w, rows), 2)](
        a,
        b,
        flow,
        layout.window_position,
        layout.pack,
        out,
        h,
        w,
        layout.wh * layout.ww,
        *a.stride()[1:],
        rows,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
