"""Full native two-GEMM feed-forward block with both LayerNorm epilogues in one GPU kernel."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _affine(x, w, b, eps: tl.constexpr):
    x = x.to(tl.float32)
    center = x - (tl.sum(x, 1) / 128)[:, None]
    norm = center * tl.rsqrt((tl.sum(center * center, 1) / 128 + eps)[:, None])
    return (norm * w[None, :] + b[None, :]).to(tl.float16)


@triton.jit
def _block(
    X,
    Msg,
    W,
    V,
    N1,
    B1,
    N2,
    B2,
    Order,
    Out,
    L: tl.constexpr,
    E1: tl.constexpr,
    E2: tl.constexpr,
    M: tl.constexpr,
    H: tl.constexpr,
):
    stream = tl.program_id(1)
    row = tl.program_id(0) * M + tl.arange(0, M)
    c = tl.arange(0, 128)
    jj = tl.arange(0, H)
    idx = (stream * L + row[:, None]) * 128 + c[None, :]
    x = tl.load(X + idx, row[:, None] < L, 0)
    message = _affine(
        tl.load(Msg + idx, row[:, None] < L, 0), tl.load(N1 + c), tl.load(B1 + c), E1
    )
    acc = tl.full((M, 128), 0, tl.float32)
    for tile in range(1024 // H):
        h = tile * H + jj
        wx = tl.load(W + c[:, None] * 1024 + h[None, :])
        wm = tl.load(W + (c[:, None] + 128) * 1024 + h[None, :])
        # Round each short tensor-core product separately before the FP32 sum.
        hx = tl.dot(x, wx, out_dtype=tl.float16).to(tl.float32)
        hm = tl.dot(message, wm, out_dtype=tl.float16).to(tl.float32)
        hidden = (hx + hm).to(tl.float16).to(tl.float32)
        active = (0.5 * hidden * (1.0 + libdevice.erf(hidden * 0.7071067811865476))).to(
            tl.float16
        )
        weight = tl.load(V + h[:, None] * 128 + c[None, :])
        acc += tl.dot(active, weight, out_dtype=tl.float16).to(tl.float32)
    normalized = _affine(acc.to(tl.float16), tl.load(N2 + c), tl.load(B2 + c), E2)
    dest = tl.load(Order + row, row < L, 0)
    tl.store(
        Out + ((stream * L + dest[:, None]) * 128 + c[None, :]),
        normalized + x,
        row[:, None] < L,
    )


def feed_forward(x, msg, ca, order):
    m, h, warps = 64, 32, 4
    b, l, _ = x.shape
    out = torch.empty_like(x)
    _block[(triton.cdiv(l, m), b)](
        x,
        msg,
        ca.mlp.expansion,
        ca.mlp.contraction,
        ca.norm1.weight,
        ca.norm1.bias,
        ca.norm2.weight,
        ca.norm2.bias,
        order,
        out,
        l,
        ca.norm1.eps,
        ca.norm2.eps,
        m,
        h,
        num_warps=warps,
        num_stages=1,
    )
    return out
