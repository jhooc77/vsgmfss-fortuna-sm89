"""Load immutable SM89 feed-forward weights in FP16 MMA operand order."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import (
    DistributedLinearLayout,
    DotOperandLayout,
    SliceLayout,
)


def _pack_tiles(tiles, channels, columns):
    # In an m16n8k16 B operand, each lane holds k offsets 0, 1, 8, 9 for
    # one output column. Put the same lane's next eight-column tile beside it
    # so one aligned 16-byte load supplies both MMA fragments.
    tiles = tiles.reshape(-1, channels // 16, 2, 4, 2, columns // 16, 2, 8)
    return tiles.permute(0, 1, 5, 7, 3, 6, 2, 4).contiguous().view(-1)


def pack_feed_forward(layer):
    expansion = layer.mlp.expansion.reshape(2, 128, 16, 64).permute(2, 0, 1, 3)
    up = _pack_tiles(expansion, 128, 64)
    down = _pack_tiles(layer.mlp.contraction, 64, 128)
    grouped = torch.cat((up.view(16, -1), down.view(16, -1)), dim=1).flatten()
    layer.register_buffer("packed_ff_grouped", grouped, persistent=False)
    layer.register_buffer("packed_ff_weights", torch.cat((up, down)), persistent=False)


@gluon.jit
def load_packed_rhs(pointer, K: gl.constexpr, N: gl.constexpr, MMA: gl.constexpr):
    k_regs: gl.constexpr = [[16, 0], [32, 0], [64, 0]] if K == 128 else [[16, 0], [32, 0]]
    n_regs: gl.constexpr = [[0, 8], [0, 16], [0, 32], [0, 64]] if N == 128 else [[0, 8], [0, 16], [0, 32]]
    layout: gl.constexpr = DistributedLinearLayout(
        [[1, 0], [8, 0]] + n_regs + k_regs,
        [[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]],
        [[0, 0], [0, 0]], [], [K, N],
    )
    k = gl.arange(0, K, layout=gl.constexpr(SliceLayout(1, layout)))[:, None]
    n = gl.arange(0, N, layout=gl.constexpr(SliceLayout(0, layout)))[None, :]
    lane = (n % 8) * 4 + (k % 8) // 2
    block = (k // 16) * (N // 16) + n // 16
    element = ((n // 8) % 2) * 4 + ((k // 8) % 2) * 2 + k % 2
    address = pointer + (block * 32 + lane) * 8 + element
    values = gl.inline_asm_elementwise(
        "ld.global.nc.v4.b32 {$0,$1,$2,$3},[$4];",
        constraints="=r,=r,=r,=r,l,l,l,l,l,l,l,l",
        args=[address], dtype=gl.float16, is_pure=True, pack=8,
    )
    return gl.convert_layout(values, gl.constexpr(DotOperandLayout(1, MMA, k_width=2)))

