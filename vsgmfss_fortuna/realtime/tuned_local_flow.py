"""Pack the mask input while applying GMFlow's learned local propagation.

Uses zero-spill SM89 CUDA kernels (motion_sm89.dll) by default, with lazy Triton fallback.
"""

from functools import lru_cache

import torch

from .phaseC_motion import (
    local_corr_r4_cuda,
    local_prop_r1_cuda,
    motion_sm89_enabled,
)


def _check_finite(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite value detected in folded local buffer {name}")
    return tensor


def prepare_folded_local(layer, *, weights=None):
    """Precompute folded Q/K local-propagation weights in FP64 on target device before graph capture."""
    if hasattr(layer, "local_qk_t"):
        if not hasattr(layer, "local_qk_t_t"):
            layer.register_buffer(
                "local_qk_t_t", layer.local_qk_t.T.contiguous(), persistent=False
            )
        return (layer.local_qk_t, layer.local_bqk, layer.local_wbk, layer.local_cbk)
    device = layer.q_proj.weight.device
    if weights is not None and "feature_flow_attn.q_proj.weight" in weights:
        qw = weights["feature_flow_attn.q_proj.weight"].to(device=device, dtype=torch.float64)
        qb = weights["feature_flow_attn.q_proj.bias"].to(device=device, dtype=torch.float64)
        kw = weights["feature_flow_attn.k_proj.weight"].to(device=device, dtype=torch.float64)
        kb = weights["feature_flow_attn.k_proj.bias"].to(device=device, dtype=torch.float64)
    else:
        qw = layer.q_proj.weight.detach().to(device=device, dtype=torch.float64)
        qb = layer.q_proj.bias.detach().to(device=device, dtype=torch.float64)
        kw = layer.k_proj.weight.detach().to(device=device, dtype=torch.float64)
        kb = layer.k_proj.bias.detach().to(device=device, dtype=torch.float64)
    qk_t = _check_finite((qw.T @ kw).to(device=device, dtype=torch.float16).contiguous(), "local_qk_t")
    qk_t_t = _check_finite(qk_t.T.contiguous(), "local_qk_t_t")
    bqk = _check_finite((kw.T @ qb).to(device=device, dtype=torch.float16).contiguous(), "local_bqk")
    wbk = _check_finite((kb @ qw).to(device=device, dtype=torch.float32).contiguous(), "local_wbk")
    cbk = _check_finite((kb @ qb).to(device=device, dtype=torch.float32).reshape(1).contiguous(), "local_cbk")
    layer.register_buffer("local_qk_t", qk_t, persistent=False)
    layer.register_buffer("local_qk_t_t", qk_t_t, persistent=False)
    layer.register_buffer("local_bqk", bqk, persistent=False)
    layer.register_buffer("local_wbk", wbk, persistent=False)
    layer.register_buffer("local_cbk", cbk, persistent=False)
    return (qk_t, bqk, wbk, cbk)


@lru_cache(maxsize=1)
def _load_triton_prop():
    import triton
    import triton.language as tl

    @triton.jit
    def _prop(
        Source,
        Fine,
        Coarse,
        WeightQKT,
        BiasQK,
        WeightBK,
        ConstBK,
        Out,
        Packed,
        H: tl.constexpr,
        W: tl.constexpr,
        QH: tl.constexpr,
        QW: tl.constexpr,
        N: tl.constexpr,
        PAD_C: tl.constexpr,
    ):
        tx, ty, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        i = tl.arange(0, QH * QW)
        j = tl.arange(0, N)
        c = tl.arange(0, 128)
        x = tx * QW + i % QW
        y = ty * QH + i // QW
        kx = tx * QW - 1 + j % (QW + 2)
        ky = ty * QH - 1 + j // (QW + 2)
        valid = (x < W) & (y < H)
        inside = (kx >= 0) & (kx < W) & (ky >= 0) & (ky < H) & (j < (QW + 2) * (QH + 2))
        ip = (b * H + y) * W + x
        jp = (b * H + ky) * W + kx
        src = tl.load(Source + ip[:, None] * 128 + c[None, :], valid[:, None], 0)
        key = tl.load(Source + jp[:, None] * 128 + c[None, :], inside[:, None], 0)
        qkt = tl.load(WeightQKT + c[:, None] * 128 + c[None, :])
        q = (tl.dot(src, qkt) + tl.load(BiasQK + c)[None, :]).to(tl.float16)
        wbk = tl.load(WeightBK + c)
        bias = tl.sum(src.to(tl.float32) * wbk[None, :], 1) + tl.load(ConstBK)
        scores = tl.dot(q, tl.trans(key)) + tl.where(inside[None, :], bias[:, None], 0.0)
        near = (tl.abs(kx[None, :] - x[:, None]) <= 1) & (
            tl.abs(ky[None, :] - y[:, None]) <= 1
        )
        scores = tl.where(near, scores * 0.12751743082459868, -float("inf"))
        p = tl.exp2(scores - tl.max(scores, 1)[:, None])
        den = tl.sum(p, 1)
        for ch in tl.static_range(2):
            at = ((b * 2 + ch) * H + ky) * W + kx
            f = tl.load(Fine + at, inside, 0.0) + tl.load(Coarse + at, inside, 0.0)
            v = tl.sum(p * f[None, :], 1) / den
            tl.store(Out + ((b * 2 + ch) * H + y) * W + x, v, valid)
            tl.store(Packed + ip * PAD_C + ch, v, valid)
        tl.store(Packed + ip[:, None] * PAD_C + 2 + c[None, :], src, valid[:, None])
        if PAD_C > 130:
            pad = tl.arange(0, 8)
            tl.store(
                Packed + ip[:, None] * PAD_C + 130 + pad[None, :],
                0.0,
                valid[:, None] & (pad[None, :] < PAD_C - 130),
            )

    return triton, _prop


def local_propagation(source, target, coarse, layer, *, pad_channels=130):
    """Return FP32 flow and optional NHWC input of the learned upsampling mask."""
    if pad_channels not in (None, 130, 136):
        raise ValueError(f"pad_channels must be None, 130, or 136, got {pad_channels}")
    qkt, bqk, wbk, cbk = prepare_folded_local(layer)
    if (
        motion_sm89_enabled()
        and source.is_cuda
        and source.dtype == torch.float16
        and target.dtype == torch.float16
        and source.shape[-1] == 128
    ):
        match = local_corr_r4_cuda(source, target)
        return local_prop_r1_cuda(
            source,
            match,
            coarse,
            layer.local_qk_t_t,
            bqk,
            wbk,
            cbk,
            pad_channels=pad_channels,
        )
    if pad_channels is None:
        pad_channels = 130
    from .native_correlation import _local_flow

    triton, _prop = _load_triton_prop()
    match = _local_flow(source, target, None, 4, 8, 4)
    batch, height, width, _ = source.shape
    output = torch.empty_like(match)
    packed = source.new_empty((batch, height, width, pad_channels))
    rows, columns = 4, 8
    with torch.cuda.device(source.device):
        _prop[(triton.cdiv(width, columns), triton.cdiv(height, rows), batch)](
            source,
            match,
            coarse,
            qkt,
            bqk,
            wbk,
            cbk,
            output,
            packed,
            height,
            width,
            rows,
            columns,
            triton.next_power_of_2((rows + 2) * (columns + 2)),
            pad_channels,
            num_warps=4,
            num_stages=1,
        )
    return output, packed
