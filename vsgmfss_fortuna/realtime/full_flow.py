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

_ATTN_SCALE = 0.08838834764831845  # 128 ** -0.5


def _load_triton_flow_kernels():
    if __package__:
        from .flow_kernels import convex, global_flow, local_flow, window_attention
    else:
        from flow_kernels import convex, global_flow, local_flow, window_attention
    return window_attention, global_flow, local_flow, convex


def _window_attention_torch(q, k, v, splits, wh, ww, shift, swap):
    """Zero-Triton CUDA Swin window attention matching `flow_kernels.window_attention`."""
    b, total, c = q.shape
    length = wh * ww
    if swap:
        k = k.roll(b // 2, dims=0)
        v = v.roll(b // 2, dims=0)
    if not shift:
        n_win = splits * splits
        q4 = q.reshape(b, n_win, length, c)
        k4 = k.reshape(b, n_win, length, c)
        v4 = v.reshape(b, n_win, length, c)
        out = F.scaled_dot_product_attention(q4, k4, v4, scale=_ATTN_SCALE)
        return out.reshape(b, total, c)

    qw = q.reshape(b, splits, splits, length, c)
    kw = k.reshape(b, splits, splits, length, c)
    vw = v.reshape(b, splits, splits, length, c)
    out = torch.empty_like(qw)

    pos = torch.arange(length, device=q.device)
    iy = (pos // ww) >= (wh - wh // 2)
    ix = (pos % ww) >= (ww - ww // 2)
    zero = torch.zeros((), device=q.device, dtype=q.dtype)
    neg = torch.tensor(-100.0, device=q.device, dtype=q.dtype)

    if splits > 1:
        s1 = splits - 1
        # Interior windows have zero cyclic-shift mask.
        out[:, :s1, :s1] = F.scaled_dot_product_attention(
            qw[:, :s1, :s1].reshape(b, s1 * s1, length, c),
            kw[:, :s1, :s1].reshape(b, s1 * s1, length, c),
            vw[:, :s1, :s1].reshape(b, s1 * s1, length, c),
            scale=_ATTN_SCALE,
        ).reshape(b, s1, s1, length, c)

        # Bottom-row non-corner windows mask across vertical wrap only.
        mask_y = torch.where(iy[:, None] != iy[None, :], neg, zero).view(1, 1, length, length)
        out[:, s1:, :s1] = F.scaled_dot_product_attention(
            qw[:, s1:, :s1].reshape(b, s1, length, c),
            kw[:, s1:, :s1].reshape(b, s1, length, c),
            vw[:, s1:, :s1].reshape(b, s1, length, c),
            attn_mask=mask_y,
            scale=_ATTN_SCALE,
        ).reshape(b, 1, s1, length, c)

        # Right-column non-corner windows mask across horizontal wrap only.
        mask_x = torch.where(ix[:, None] != ix[None, :], neg, zero).view(1, 1, length, length)
        out[:, :s1, s1:] = F.scaled_dot_product_attention(
            qw[:, :s1, s1:].reshape(b, s1, length, c),
            kw[:, :s1, s1:].reshape(b, s1, length, c),
            vw[:, :s1, s1:].reshape(b, s1, length, c),
            attn_mask=mask_x,
            scale=_ATTN_SCALE,
        ).reshape(b, s1, 1, length, c)

    # Bottom-right corner window masks across both vertical and horizontal wraps.
    mask_xy = torch.where(
        (iy[:, None] != iy[None, :]) | (ix[:, None] != ix[None, :]), neg, zero
    ).view(1, 1, length, length)
    out[:, -1:, -1:] = F.scaled_dot_product_attention(
        qw[:, -1:, -1:].reshape(b, 1, length, c),
        kw[:, -1:, -1:].reshape(b, 1, length, c),
        vw[:, -1:, -1:].reshape(b, 1, length, c),
        attn_mask=mask_xy,
        scale=_ATTN_SCALE,
    ).reshape(b, 1, 1, length, c)
    return out.reshape(b, total, c)


def _global_flow_torch(q, k, flow=None):
    """Zero-Triton chunked CUDA global correlation / propagation matching `flow_kernels.global_flow`."""
    b, h, w, c = q.shape
    length = h * w
    match = flow is None
    q_flat = q.reshape(b, length, c).float()
    k_src = k.flip(0) if match else k
    k_t = k_src.reshape(b, length, c).transpose(1, 2).float()
    if match:
        idx = torch.arange(length, device=q.device, dtype=torch.float32)
        coords = torch.stack((idx % w, torch.div(idx, w, rounding_mode="floor")), dim=-1)
        v_mat = coords.unsqueeze(0).expand(b, length, 2)
    else:
        v_mat = flow.float().reshape(b, 2, length).transpose(1, 2)

    out = torch.empty((b, length, 2), device=q.device, dtype=torch.float32)
    chunk = 512
    for i0 in range(0, length, chunk):
        i1 = min(i0 + chunk, length)
        scores = torch.bmm(q_flat[:, i0:i1], k_t) * _ATTN_SCALE
        probs = torch.softmax(scores, dim=-1)
        out[:, i0:i1] = torch.bmm(probs, v_mat)
    if match:
        out = out - coords.unsqueeze(0)
    return out.transpose(1, 2).reshape(b, 2, h, w).contiguous()


def _local_flow_torch(q, k, flow=None):
    """Zero-Triton CUDA local correlation (R=4) / propagation (R=1) matching `flow_kernels.local_flow`."""
    b, h, w, _ = q.shape
    match = flow is None
    r = 4 if match else 1
    k_num = (2 * r + 1) ** 2
    q_f = q.float()
    k_f = k.float()
    # MATCH masks out-of-bounds with -1e20; PROP loads zero keys -> score 0.0.
    scores = torch.full(
        (b, k_num, h, w),
        -1.0e20 if match else 0.0,
        device=q.device,
        dtype=torch.float32,
    )
    o = 0
    for dy in range(-r, r + 1):
        y0_q = max(0, -dy)
        y1_q = min(h, h - dy)
        y0_k = y0_q + dy
        y1_k = y1_q + dy
        for dx in range(-r, r + 1):
            x0_q = max(0, -dx)
            x1_q = min(w, w - dx)
            x0_k = x0_q + dx
            x1_k = x1_q + dx
            if y1_q > y0_q and x1_q > x0_q:
                scores[:, o, y0_q:y1_q, x0_q:x1_q] = (
                    (q_f[:, y0_q:y1_q, x0_q:x1_q] * k_f[:, y0_k:y1_k, x0_k:x1_k]).sum(dim=-1)
                    * _ATTN_SCALE
                )
            o += 1
    probs = torch.softmax(scores, dim=1)
    if match:
        dx_vals = torch.tensor(
            [dx for _dy in range(-r, r + 1) for dx in range(-r, r + 1)],
            device=q.device,
            dtype=torch.float32,
        ).view(1, k_num, 1, 1)
        dy_vals = torch.tensor(
            [dy for dy in range(-r, r + 1) for _dx in range(-r, r + 1)],
            device=q.device,
            dtype=torch.float32,
        ).view(1, k_num, 1, 1)
        ox = (probs * dx_vals).sum(dim=1)
        oy = (probs * dy_vals).sum(dim=1)
        return torch.stack((ox, oy), dim=1)
    unfolded = F.unfold(flow.float(), kernel_size=3, padding=1).view(b, 2, 9, h, w)
    return (probs.unsqueeze(1) * unfolded).sum(dim=2)


def _convex_torch(mask, flow):
    """Zero-Triton CUDA 4x convex upsampling matching `flow_kernels.convex`."""
    b, _, h, w = flow.shape
    weights = torch.softmax(mask.float().reshape(b, 1, 9, 4, 4, h, w), dim=2)
    up_flow = F.unfold(4.0 * flow.float(), kernel_size=3, padding=1).view(b, 2, 9, 1, 1, h, w)
    return (
        (weights * up_flow)
        .sum(dim=2)
        .permute(0, 1, 4, 2, 5, 3)
        .reshape(b, 2, 4 * h, 4 * w)
        .to(dtype=mask.dtype)
        .contiguous()
    )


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


def _normalize_device(device):
    if device is None:
        return None
    if isinstance(device, int) and not isinstance(device, bool):
        return torch.device("cuda", device)
    return torch.device(device)


class _Windows(nn.Module):
    """Index maps among raster order and the two Swin window orders."""
    def __init__(self, h, w, splits, *, window_attn_fn=_window_attention_torch, device=None):
        super().__init__()
        self.h, self.w, self.splits = h, w, splits
        self.wh, self.ww = h // splits, w // splits
        self._window_attn_fn = window_attn_fn
        dev = _normalize_device(device)
        grid = torch.arange(h * w, device=dev).reshape(h, w)
        shifted = torch.roll(grid, (-(self.wh // 2), -(self.ww // 2)), (0, 1))

        def pack(p):
            return p.reshape(splits, self.wh, splits, self.ww).permute(0, 2, 1, 3).reshape(-1)

        order = pack(grid)
        shifted_order = pack(shifted)
        self.register_buffer("pack", order)
        self.register_buffer("to_shifted", order.argsort()[shifted_order])
        self.register_buffer("from_shifted", shifted_order.argsort()[order])
        self.register_buffer("unpack_final", shifted_order.argsort())
        tile = PositionEmbeddingSine(64)(torch.empty(1, 1, self.wh, self.ww, device=dev))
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
            return torch.tensor([offs, lens, rows], dtype=torch.int32, device=dev)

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
        message = self._window_attn_fn(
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
    def __init__(self, weights=None, device="cuda", *, size=(544, 960), use_triton=False):
        super().__init__()
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(not isinstance(n, int) or n <= 0 or n % 32 for n in size)):
            raise ValueError("size must be (height, width) in positive multiples of 32")
        h, w = size
        self.size = (h, w)
        if use_triton:
            try:
                win_fn, glob_fn, loc_fn, conv_fn = _load_triton_flow_kernels()
            except ImportError:
                win_fn, glob_fn, loc_fn, conv_fn = (
                    _window_attention_torch,
                    _global_flow_torch,
                    _local_flow_torch,
                    _convex_torch,
                )
        else:
            win_fn, glob_fn, loc_fn, conv_fn = (
                _window_attention_torch,
                _global_flow_torch,
                _local_flow_torch,
                _convex_torch,
            )
        self._window_attention = win_fn
        self._global_flow = glob_fn
        self._local_flow = loc_fn
        self._convex = conv_fn

        if weights is None:
            if __package__:
                from .faithful import resolve_checkpoint

                weights_path = resolve_checkpoint("flownet.pkl")
            else:
                weights_path = Path(model_dir) / "flownet.pkl"
        else:
            weights_path = Path(weights)

        target_device = _normalize_device(device)
        model = GMFlow()
        model.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"))
        _replace_instance_norm(model.backbone)
        self.model = model.to(device=target_device).half().to(memory_format=torch.channels_last)
        self.coarse = _Windows(
            h // 8, w // 8, 2, window_attn_fn=self._window_attention, device=target_device
        )
        self.fine = _Windows(
            h // 4, w // 4, 8, window_attn_fn=self._window_attention, device=target_device
        )
        self.register_buffer(
            "mean",
            torch.tensor([.485, .456, .406], device=target_device).reshape(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([.229, .224, .225], device=target_device).reshape(1, 3, 1, 1),
        )
        y, x = torch.meshgrid(
            torch.arange(self.fine.h, device=target_device),
            torch.arange(self.fine.w, device=target_device),
            indexing="ij",
        )
        self.register_buffer("xy", torch.stack((x, y), dim=-1).float())
        self.register_buffer(
            "span",
            torch.tensor([self.fine.w - 1, self.fine.h - 1], dtype=torch.float32, device=target_device),
        )
        self.requires_grad_(False).eval().to(device=target_device)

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
        flow = self._global_flow(coarse, coarse)
        q = prop.q_proj(coarse)
        flow = self._global_flow(q, prop.k_proj(q), flow)
        flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2.
        grid = (self.xy + flow.permute(0, 2, 3, 1)) * 2. / self.span - 1.
        warped = F.grid_sample(fine.flip((0,)).float(), grid, align_corners=True).half()
        fine = self.fine(torch.cat((fine, warped)), layers)
        source, target = fine.chunk(2)
        flow = flow + self._local_flow(source, target)
        flow = self._local_flow(prop.q_proj(source), prop.k_proj(source), flow)
        mask = self.model.upsampler(torch.cat((flow.half(), source.permute(0, 3, 1, 2)), dim=1)
                                    .contiguous(memory_format=torch.channels_last))
        return self._convex(mask, flow)

