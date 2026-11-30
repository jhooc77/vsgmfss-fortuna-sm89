"""Fixed-size GMFSS Base motion inference for RGB FP16 CUDA inputs in [0, 1].

    motion = FullFlow()
    flow = motion(a, b)  # [2, 2, 544, 960], FP16, in input pixels

Pass size=(height, width) to choose positive multiples of 32. Each instance and
its CUDA graph specialize to one size. Warm up before capture and call on the
same GPU as the weights. Both output components are in motion-input pixels.
"""
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from vsgmfss_fortuna import model_dir
from vsgmfss_fortuna.gmflow.gmflow import GMFlow
from vsgmfss_fortuna.gmflow.position import PositionEmbeddingSine

if __package__:
    from .flow_kernels import convex, global_flow, local_flow, window_attention
else:
    from flow_kernels import convex, global_flow, local_flow, window_attention


class _ChannelNorm(nn.Module):
    """InstanceNorm with one group per channel and FP32 reduction."""
    def __init__(self, eps):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        return F.group_norm(x, x.shape[1], eps=self.eps)


def _replace_instance_norm(module):
    for name, child in module.named_children():
        if isinstance(child, nn.InstanceNorm2d):
            assert not child.affine and not child.track_running_stats
            setattr(module, name, _ChannelNorm(child.eps))
        else:
            _replace_instance_norm(child)


class _Windows(nn.Module):
    """Index maps among raster order and the two Swin window orders."""
    def __init__(self, h, w, splits):
        super().__init__()
        self.h, self.w, self.splits = h, w, splits
        self.wh, self.ww = h // splits, w // splits
        grid = torch.arange(h * w).reshape(h, w)
        shifted = torch.roll(grid, (-(self.wh // 2), -(self.ww // 2)), (0, 1))

        def pack(p):
            return p.reshape(splits, self.wh, splits, self.ww).permute(0, 2, 1, 3).reshape(-1)

        order = pack(grid)
        shifted_order = pack(shifted)
        self.register_buffer("pack", order)
        self.register_buffer("to_shifted", order.argsort()[shifted_order])
        self.register_buffer("from_shifted", shifted_order.argsort()[order])
        self.register_buffer("unpack_final", shifted_order.argsort())
        tile = PositionEmbeddingSine(64)(torch.empty(1, 1, self.wh, self.ww))
        self.register_buffer("position", tile.repeat(1, 1, splits, splits).half())
        # Contiguous [wh*ww, 128] window-local position table (shared by all windows).
        self.register_buffer(
            "window_position",
            tile[0].permute(1, 2, 0).reshape(self.wh * self.ww, 128).contiguous().half(),
            persistent=False,
        )

        # Contiguous disjoint shifted sub-windows (exact connected components of
        # Swin's shifted mask == 0), sorted longest-first for wave balance.
        sh, sw = self.wh // 2, self.ww // 2
        h_bounds = [0] + [sh + k * self.wh for k in range(splits)] + [h]
        w_bounds = [0] + [sw + k * self.ww for k in range(splits)] + [w]
        blocks = []
        for yi in range(len(h_bounds) - 1):
            y0, y1 = h_bounds[yi], h_bounds[yi + 1]
            for xi in range(len(w_bounds) - 1):
                x0, x1 = w_bounds[xi], w_bounds[xi + 1]
                blocks.append(((y1 - y0) * (x1 - x0), y0, y1, x0, x1))
        blocks.sort(key=lambda b: (-b[0], b[1], b[3]))
        chunks = []
        spans = []
        offset = 0
        for length, y0, y1, x0, x1 in blocks:
            chunks.append(grid[y0:y1, x0:x1].reshape(-1))
            spans.append((offset, length))
            offset += length
        subwin_raster = torch.cat(chunks)
        self.subwin_spans = tuple(spans)
        # Scatter maps used at the end of _merge_feed_forward (Y[dest] = val[row]).
        self.register_buffer("subwin_from_unshf", subwin_raster.argsort()[order], persistent=False)
        self.register_buffer("subwin_to_unshf", order.argsort()[subwin_raster], persistent=False)
        self.register_buffer("subwin_final_scatter", subwin_raster, persistent=False)

        def build_tiles(span_list, block_m):
            offs, lens, rows = [], [], []
            for off, length in span_list:
                for row0 in range(0, length, block_m):
                    offs.append(off)
                    lens.append(length)
                    rows.append(row0)
            return torch.tensor([offs, lens, rows], dtype=torch.int32)

        self.register_buffer("subwin_tiles_128", build_tiles(spans, 128), persistent=False)
        self.register_buffer("subwin_tiles_64", build_tiles(spans, 64), persistent=False)
        small_spans = [
            s for s in spans if s[1] < 128 or (s[1] <= 270 and 0 < (s[1] % 128) <= 64)
        ]
        large_spans = [s for s in spans if s not in small_spans]
        if small_spans and large_spans:
            self.register_buffer("subwin_large_128", build_tiles(large_spans, 128), persistent=False)
            self.register_buffer("subwin_small_64", build_tiles(small_spans, 64), persistent=False)
            self.subwin_large_min = min(s[1] for s in large_spans)
            self.subwin_small_min = min(s[1] for s in small_spans)
        else:
            self.subwin_large_128 = None
            self.subwin_small_64 = None
            self.subwin_large_min = min(s[1] for s in spans)
            self.subwin_small_min = 0

    def attend(self, layer, x, target, swap):
        message = window_attention(
            layer.q_proj(x), layer.k_proj(target), layer.v_proj(target),
            self.splits, self.wh, self.ww, layer.with_shift, swap)
        message = layer.norm1(layer.merge(message))
        if layer.no_ffn:
            return x + message
        # The fine transform has four streams. Bound the expanded FFN temporary.
        outputs = []
        for src, msg in zip(x.split(1), message.split(1)):
            ff = layer.mlp(torch.cat((src, msg), dim=-1))
            outputs.append(src + layer.norm2(ff))
        return torch.cat(outputs)

    def forward(self, features, layers):
        b = features.shape[0]
        x = (features + self.position).flatten(2).transpose(1, 2).index_select(1, self.pack)
        for i, block in enumerate(layers):
            if i:
                x = x.index_select(1, self.to_shifted if i % 2 else self.from_shifted)
            # The target is the *previous* state of the opposite stream.
            updated = self.attend(block.self_attn, x, x, False)
            x = self.attend(block.cross_attn_ffn, updated, x, True)
        return x.index_select(1, self.unpack_final).reshape(b, self.h, self.w, 128)


class FullFlow(nn.Module):
    def __init__(self, weights=None, device="cuda", *, size=(544, 960)):
        super().__init__()
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(not isinstance(n, int) or n <= 0 or n % 32 for n in size)):
            raise ValueError("size must be (height, width) in positive multiples of 32")
        h, w = size
        self.size = (h, w)
        model = GMFlow()
        model.load_state_dict(torch.load(weights or Path(model_dir) / "flownet.pkl",
                                         weights_only=True, map_location="cpu"))
        _replace_instance_norm(model.backbone)
        self.model = model.half().to(memory_format=torch.channels_last)
        self.coarse = _Windows(h // 8, w // 8, 2)
        self.fine = _Windows(h // 4, w // 4, 8)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))
        y, x = torch.meshgrid(torch.arange(self.fine.h), torch.arange(self.fine.w), indexing="ij")
        self.register_buffer("xy", torch.stack((x, y), dim=-1).float())
        self.register_buffer("span", torch.tensor([self.fine.w - 1, self.fine.h - 1], dtype=torch.float32))
        self.requires_grad_(False).eval().to(device=device)

    @torch.inference_mode()
    def forward(self, a, b):
        """Return A-to-B then B-to-A, with x then y components."""
        for tensor in (a, b):
            if (tensor.shape != (1, 3, *self.size) or tensor.dtype != torch.float16
                    or not tensor.is_cuda or tensor.device != self.mean.device):
                raise ValueError(f"Expected two FP16 CUDA tensors of shape {(1, 3, *self.size)} on the model GPU")
        images = ((torch.cat((a, b)).float() - self.mean) / self.std).to(
            dtype=torch.float16, memory_format=torch.channels_last)
        fine, coarse = self.model.backbone(images)
        layers = self.model.transformer.layers
        coarse = self.coarse(coarse, layers)
        prop = self.model.feature_flow_attn
        flow = global_flow(coarse, coarse)
        q = prop.q_proj(coarse)
        flow = global_flow(q, prop.k_proj(q), flow)
        flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.
        grid = (self.xy + flow.permute(0, 2, 3, 1)) * 2. / self.span - 1.
        warped = F.grid_sample(fine.flip((0,)).float(), grid, align_corners=True).half()
        fine = self.fine(torch.cat((fine, warped)), layers)
        source, target = fine.chunk(2)
        flow = flow + local_flow(source, target)
        flow = local_flow(prop.q_proj(source), prop.k_proj(source), flow)
        mask = self.model.upsampler(torch.cat((flow.half(), source.permute(0, 3, 1, 2)), dim=1)
                                    .contiguous(memory_format=torch.channels_last))
        return convex(mask, flow)

