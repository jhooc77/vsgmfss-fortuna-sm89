"""SM89 GMFlow projection kernels with SM89 CUDA Fused FFN primary path and lazy Triton fallback."""

from functools import lru_cache

import torch

from .phaseC_motion import can_run_ffn_sm89, fused_ffn_cuda


@lru_cache(maxsize=1)
def _load_triton_kernels():
    import triton
    from triton.language import range as kernel_range
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language._layouts import (
        BlockedLayout,
        DotOperandLayout,
        NVMMADistributedLayout,
        SliceLayout,
    )
    from triton.experimental.gluon.language.nvidia.ampere import mma_v2

    from .packed_weights import load_packed_rhs

    @gluon.jit
    def _project(
        x,
        Weight,
        input_channels,
        channels,
        ROWS: gl.constexpr,
        TOKEN_LAYOUT: gl.constexpr,
        MMA_LAYOUT: gl.constexpr,
    ):
        a = gl.convert_layout(x, gl.constexpr(DotOperandLayout(0, MMA_LAYOUT, k_width=2)))
        w = gl.load(Weight + input_channels[:, None] * 128 + channels[None, :])
        b = gl.convert_layout(
            gl.permute(w, (1, 0)), gl.constexpr(DotOperandLayout(1, MMA_LAYOUT, k_width=2))
        )
        zero = gl.full((ROWS, 128), 0.0, gl.float32, layout=gl.constexpr(MMA_LAYOUT))
        return gl.convert_layout(mma_v2(a, b, zero).to(gl.float16), TOKEN_LAYOUT)

    @gluon.jit
    def _norm(x, s, b, eps: gl.constexpr):
        values = x.to(gl.float32)
        centered = values - (gl.sum(values, 1) / 128)[:, None]
        variance = gl.sum(centered * centered, 1) / 128
        return (centered * gl.rsqrt(variance[:, None] + eps) * s[None, :] + b[None, :]).to(
            gl.float16
        )

    @gluon.jit
    def _merge_query(
        A,
        X,
        W,
        U,
        Scale,
        Bias,
        Updated,
        Query,
        TOKENS: gl.constexpr,
        EPS: gl.constexpr,
        ROWS: gl.constexpr,
        ROW_WARPS: gl.constexpr,
        COLUMN_WARPS: gl.constexpr,
    ):
        TOKEN_LAYOUT: gl.constexpr = BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
        MMA_LAYOUT: gl.constexpr = NVMMADistributedLayout(
            [2, 0], [ROW_WARPS, COLUMN_WARPS], [16, 8]
        )
        row = gl.program_id(0) * ROWS + gl.arange(
            0, ROWS, layout=gl.constexpr(SliceLayout(1, TOKEN_LAYOUT))
        )
        input_channels = gl.arange(
            0, 128, layout=gl.constexpr(SliceLayout(1, TOKEN_LAYOUT))
        )
        channels = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, TOKEN_LAYOUT)))
        offsets = row[:, None] * 128 + channels[None, :]
        a = gl.load(A + offsets, row[:, None] < TOKENS, 0)
        res = gl.load(X + offsets, row[:, None] < TOKENS, 0)
        projected = _project(a, W, input_channels, channels, ROWS, TOKEN_LAYOUT, MMA_LAYOUT)
        value = (
            _norm(projected, gl.load(Scale + channels), gl.load(Bias + channels), EPS) + res
        )
        q = _project(value, U, input_channels, channels, ROWS, TOKEN_LAYOUT, MMA_LAYOUT)
        gl.store(Updated + offsets, value, row[:, None] < TOKENS)
        gl.store(Query + offsets, q, row[:, None] < TOKENS)

    @gluon.jit
    def _merge_feed_forward(
        X,
        A,
        Merge,
        W,
        V,
        N1,
        B1,
        N2,
        B2,
        Order,
        Y,
        LENGTH: gl.constexpr,
        EPS1: gl.constexpr,
        EPS2: gl.constexpr,
        ROWS: gl.constexpr,
        ROW_WARPS: gl.constexpr,
        COLUMN_WARPS: gl.constexpr,
        ENDPOINTS: gl.constexpr,
        TUNED: gl.constexpr,
        Packed,
        PACKED: gl.constexpr,
        GROUPED: gl.constexpr = False,
    ):
        TOKEN_LAYOUT: gl.constexpr = BlockedLayout([1, 8], [2, 16], [4, 1], [1, 0])
        WEIGHT_LAYOUT: gl.constexpr = BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
        MMA_LAYOUT: gl.constexpr = NVMMADistributedLayout(
            [2, 0], [ROW_WARPS, COLUMN_WARPS], [16, 8]
        )
        NORM_LAYOUT: gl.constexpr = NVMMADistributedLayout([2, 0], [1, 4], [16, 8])
        OPERAND_A: gl.constexpr = DotOperandLayout(0, MMA_LAYOUT, k_width=2)
        OPERAND_B: gl.constexpr = DotOperandLayout(1, MMA_LAYOUT, k_width=2)
        stream = gl.program_id(1)
        row = gl.program_id(0) * ROWS + gl.arange(
            0, ROWS, layout=gl.constexpr(SliceLayout(1, TOKEN_LAYOUT))
        )
        input_channels = gl.arange(
            0, 128, layout=gl.constexpr(SliceLayout(1, TOKEN_LAYOUT))
        )
        channels = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, TOKEN_LAYOUT)))
        offsets = (stream * LENGTH + row[:, None]) * 128 + channels[None, :]
        a = gl.load(A + offsets, row[:, None] < LENGTH, 0)
        if ENDPOINTS:
            if len(X) == 2:
                source = gl.where(stream == 0, X[0], X[1])
            else:
                source = gl.where(
                    stream < 2,
                    gl.where(stream == 0, X[0], X[1]),
                    gl.where(stream == 2, X[2], X[3]),
                )
            x = gl.load(
                source + row[:, None] * 128 + channels[None, :], row[:, None] < LENGTH, 0
            )
        else:
            x = gl.load(X + offsets, row[:, None] < LENGTH, 0)
        merged = _project(
            a, Merge, input_channels, channels, ROWS, TOKEN_LAYOUT, MMA_LAYOUT
        )
        msg = _norm(merged, gl.load(N1 + channels), gl.load(B1 + channels), EPS1)
        source_tiles = gl.convert_layout(x, OPERAND_A)
        message_tiles = gl.convert_layout(msg, OPERAND_A)
        WIDTH: gl.constexpr = 64 if TUNED else 32
        in_channel = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(1, WEIGHT_LAYOUT)))
        hidden_column = gl.arange(
            0, WIDTH, layout=gl.constexpr(SliceLayout(0, WEIGHT_LAYOUT))
        )
        hidden_row = gl.arange(0, WIDTH, layout=gl.constexpr(SliceLayout(1, TOKEN_LAYOUT)))
        zero = gl.full((ROWS, WIDTH), 0.0, gl.float16, layout=MMA_LAYOUT)
        contract_zero = gl.full((ROWS, 128), 0.0, gl.float16, layout=MMA_LAYOUT)
        acc = gl.full((ROWS, 128), 0.0, gl.float32, layout=MMA_LAYOUT)
        grouped: gl.constexpr = GROUPED
        early: gl.constexpr = PACKED and (LENGTH == 8160 or not ENDPOINTS)
        stages: gl.constexpr = 2 if grouped and ENDPOINTS else 1
        unroll: gl.constexpr = 2 if grouped and ENDPOINTS and LENGTH == 8160 else 1
        for tile in kernel_range(
            1024 // WIDTH, loop_unroll_factor=unroll, num_stages=stages
        ):
            if PACKED:
                up_offset = tile * (3 if grouped else 2) * 128 * WIDTH
                down_offset = (
                    (tile * 3 + 2) * WIDTH * 128
                    if grouped
                    else 256 * 1024 + tile * WIDTH * 128
                )
                source_weights = load_packed_rhs(Packed + up_offset, 128, WIDTH, MMA_LAYOUT)
                message_weights = load_packed_rhs(
                    Packed + up_offset + 128 * WIDTH, 128, WIDTH, MMA_LAYOUT
                )
                if early:
                    early_down = load_packed_rhs(
                        Packed + down_offset, WIDTH, 128, MMA_LAYOUT
                    )
            else:
                weights = in_channel[:, None] * 1024 + tile * WIDTH + hidden_column[None, :]
                source_weights = gl.convert_layout(gl.load(W + weights), OPERAND_B)
                message_weights = gl.convert_layout(
                    gl.load(W + 128 * 1024 + weights), OPERAND_B
                )
            if TUNED and LENGTH == 8160:
                zero32 = gl.full((ROWS, WIDTH), 0.0, gl.float32, layout=MMA_LAYOUT)
                proj = mma_v2(source_tiles, source_weights, zero32)
                hidden = (
                    mma_v2(message_tiles, message_weights, proj)
                    .to(gl.float16)
                    .to(gl.float32)
                )
            else:
                source_product = mma_v2(source_tiles, source_weights, zero).to(gl.float32)
                message_product = mma_v2(message_tiles, message_weights, zero).to(
                    gl.float32
                )
                hidden = (source_product + message_product).to(gl.float16).to(gl.float32)
            if TUNED:
                square = gl.minimum(hidden * hidden, 25.0)
                phase = hidden * (
                    0.7976781825246404
                    + square
                    * (
                        0.036744133862345714
                        + square
                        * (-0.00025861728368548861 - square * 0.0000083791157854673334)
                    )
                )
                th = gl.inline_asm_elementwise(
                    "tanh.approx.f32 $0,$1;",
                    constraints="=f,f",
                    args=[phase],
                    dtype=gl.float32,
                    is_pure=True,
                    pack=1,
                )
                activation = (0.5 * hidden * (1.0 + th)).to(gl.float16)
            else:
                activation = (
                    0.5 * hidden * (1.0 + gl.erf(hidden * 0.7071067811865476))
                ).to(gl.float16)
            activated = gl.convert_layout(activation, OPERAND_A)
            if PACKED:
                down = early_down if early else load_packed_rhs(Packed + down_offset, WIDTH, 128, MMA_LAYOUT)
            else:
                weight = gl.load(
                    V + (tile * WIDTH + hidden_row[:, None]) * 128 + channels[None, :]
                )
                down = gl.convert_layout(weight, OPERAND_B)
            if TUNED:
                acc = mma_v2(activated, down, acc)
            else:
                acc += mma_v2(activated, down, contract_zero).to(gl.float32)
        norm_channel = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, NORM_LAYOUT)))
        normalized = _norm(
            gl.convert_layout(acc.to(gl.float16), NORM_LAYOUT),
            gl.load(N2 + norm_channel),
            gl.load(B2 + norm_channel),
            EPS2,
        )
        dest = gl.load(Order + row, row < LENGTH, 0)
        gl.store(
            Y + ((stream * LENGTH + dest[:, None]) * 128 + channels[None, :]),
            gl.convert_layout(normalized, TOKEN_LAYOUT) + x,
            row[:, None] < LENGTH,
        )

    return triton, _merge_query, _merge_feed_forward


def merge_query(attention, source, self_attention, cross_attention, splits):
    triton, _merge_query, _ = _load_triton_kernels()
    rows, row_warps, column_warps = (64, 4, 1) if splits == 8 else (32, 2, 2)
    tokens = source.numel() // 128
    updated = torch.empty_like(source)
    query = torch.empty_like(source)
    _merge_query[(triton.cdiv(tokens, rows),)](
        attention,
        source,
        self_attention.merge.weight,
        cross_attention.q_proj.weight,
        self_attention.norm1.weight,
        self_attention.norm1.bias,
        updated,
        query,
        tokens,
        self_attention.norm1.eps,
        rows,
        row_warps,
        column_warps,
        num_warps=4,
    )
    return updated, query


def merge_feed_forward(source, attention, layer, order, *, tuned=False):
    if can_run_ffn_sm89(source, attention, layer, order):
        return fused_ffn_cuda(source, attention, layer, order)
    triton, _, _merge_feed_forward = _load_triton_kernels()
    endpoints = isinstance(source, tuple)
    batch, length, _ = attention.shape
    packed = getattr(layer, "packed_ff_weights", None) if tuned else None
    grouped = (
        packed is not None
        and (length == 8160 or endpoints)
        and hasattr(layer, "packed_ff_grouped")
    )
    if grouped:
        packed = layer.packed_ff_grouped
    output = torch.empty_like(attention)
    _merge_feed_forward[(triton.cdiv(length, 64), batch)](
        source,
        attention,
        layer.merge.weight,
        layer.mlp.expansion,
        layer.mlp.contraction,
        layer.norm1.weight,
        layer.norm1.bias,
        layer.norm2.weight,
        layer.norm2.bias,
        order,
        output,
        length,
        layer.norm1.eps,
        layer.norm2.eps,
        64,
        4,
        1,
        num_warps=4,
        ENDPOINTS=endpoints,
        TUNED=tuned,
        Packed=layer.mlp.expansion if packed is None else packed,
        PACKED=packed is not None,
        GROUPED=grouped,
        num_stages=1,
    )
    return output
