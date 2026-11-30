import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _ffn(
    X, S, W, V, O, N: tl.constexpr, BM: tl.constexpr, BH: tl.constexpr, BK: tl.constexpr
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.arange(0, 128)
    k0 = tl.arange(0, BK)
    j = tl.arange(0, BH)
    acc = tl.full((BM, 128), 0, tl.float32)
    for start in range(1024 // BH):
        h = start * BH + j
        hval = tl.full((BM, BH), 0, tl.float32)
        for i in tl.static_range(128 // BK):
            k = i * BK + k0
            a = tl.load(X + m[:, None] * 128 + k[None, :], m[:, None] < N, 0)
            b = tl.load(W + k[:, None] * 1024 + h[None, :])
            hval = tl.dot(a, b, hval)
        for i in tl.static_range(128 // BK):
            k = i * BK + k0
            a = tl.load(S + m[:, None] * 128 + k[None, :], m[:, None] < N, 0)
            b = tl.load(W + (k[:, None] + 128) * 1024 + h[None, :])
            hval = tl.dot(a, b, hval)
        hidden = hval.to(tl.float16).to(tl.float32)
        act = (0.5 * hidden * (1.0 + libdevice.erf(hidden * 0.7071067811865476))).to(
            tl.float16
        )
        v = tl.load(V + h[:, None] * 128 + c[None, :])
        acc = tl.dot(act, v, acc)
    tl.store(O + m[:, None] * 128 + c[None, :], acc, m[:, None] < N)


def fused(x, s, w, v, bm=64, bh=64, bk=64, warps=4):
    n = x.numel() // 128
    o = torch.empty_like(x)
    _ffn[(triton.cdiv(n, bm),)](
        x, s, w, v, o, n, bm, bh, bk, num_warps=warps, num_stages=1
    )
    return o
