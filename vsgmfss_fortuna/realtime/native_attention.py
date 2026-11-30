"""Native GMFlow window attention with dense FP16 inputs and the stock finite shift bias.

Construct NativeWindowAttention(device) once before CUDA graph capture. Call it with
the installed window_attention signature. Noncontiguous Q/K/V may have different
batch and token strides. The 128 channels must have unit stride.
"""

import torch
import torch.nn.functional as F
from torch import nn

from vsgmfss_fortuna.realtime.flow_kernels import (
    window_attention as installed_attention,
)

from .dense_attention import tiled


def shift_bias(splits, h, w, device):
    # Original finite additive mask. Padding makes each row eight-element aligned for cuDNN.
    y = torch.arange(h, device=device).repeat_interleave(w)
    x = torch.arange(w, device=device).repeat(h)
    win = torch.arange(splits * splits, device=device)[:, None]
    regions = ((win // splits == splits - 1) & (y >= h - h // 2)).byte() * 2
    regions += ((win % splits == splits - 1) & (x >= w - w // 2)).byte()
    mask = (regions[:, :, None] != regions[:, None, :]).half().mul_(-100)
    length = h * w
    if length % 8:
        mask = F.pad(mask, (0, 8 - length % 8))[..., :length]
    return mask.unsqueeze(0)


def cudnn(q, k, v, bias):
    # Direct cuDNN frontend op avoids SDPA backend re-selection during graph construction.
    return torch.ops.aten._scaled_dot_product_cudnn_attention.default(
        q, k, v, bias, False, 0.0, False, False
    )[0]


class NativeWindowAttention(nn.Module):
    def __init__(self, device="cuda"):
        super().__init__()
        self.half_partials = torch.cuda.get_device_capability(device) == (8, 9)
        if self.half_partials:
            return
        for s, h, w in [(2, 34, 60), (8, 17, 30)]:
            self.register_buffer(
                f"mask{s}", shift_bias(s, h, w, device), persistent=False
            )

    def forward(self, q, k, v, splits, wh, ww, shift, swap):
        native = (splits, wh, ww) in ((2, 34, 60), (8, 17, 30))
        if not native or any(t.stride(-1) != 1 for t in (q, k, v)):
            return installed_attention(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                splits,
                wh,
                ww,
                shift,
                swap,
            )
        if self.half_partials:
            tile_width = 128 if splits == 8 and not shift else 64
            return tiled(
                q,
                k,
                v,
                splits,
                wh,
                ww,
                shift,
                swap,
                (128, tile_width, 8, 2),
                half_partials=True,
            )
        if swap or (splits == 8 and not shift):
            return tiled(q, k, v, splits, wh, ww, shift, swap, (128, 64, 8, 2))
        mask = getattr(self, f"mask{splits}") if shift else None
        shape = (q.shape[0], splits * splits, wh * ww, 128)
        out = cudnn(q.view(shape), k.view(shape), v.view(shape), mask)
        return out.reshape(q.shape).contiguous()
