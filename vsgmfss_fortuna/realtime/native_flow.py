"""Full-resolution GMFlow with cached CNN endpoints and six dense blocks per scale."""

from functools import lru_cache
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

from .full_flow import FullFlow
from .native_correlation import global_flow, local_flow
from .native_stages import NativeBackbone, NativeUpsampler

try:
    from . import native_transform
except ImportError:
    native_transform = None


@lru_cache(maxsize=1)
def _load_triton_native_flow():
    import triton
    import triton.language as tl

    @triton.jit
    def _norm(
        Message,
        Source,
        Weight,
        Bias,
        Out,
        Order,
        L: tl.constexpr,
        EPS: tl.constexpr,
        ADD: tl.constexpr,
        REORDER: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        channel = tl.arange(0, 128)
        stream = tl.program_id(1)
        source_row = tl.load(Order + row, row < L, 0) if REORDER else row
        address = (stream * L + source_row[:, None]) * 128 + channel[None, :]
        x = tl.load(Message + address, row[:, None] < L, 0).to(tl.float32)
        centered = x - (tl.sum(x, 1) / 128)[:, None]
        variance = tl.sum(centered * centered, 1) / 128
        norm = centered * tl.rsqrt(variance[:, None] + EPS)
        value = (
            norm * tl.load(Weight + channel)[None, :] + tl.load(Bias + channel)[None, :]
        ).to(tl.float16)
        if ADD:
            value += tl.load(Source + address, row[:, None] < L, 0)
        output_address = (stream * L + row[:, None]) * 128 + channel[None, :]
        tl.store(Out + output_address, value, row[:, None] < L)

    @triton.jit
    def _pack(
        F,
        WinPos,
        Map,
        Y,
        C: tl.constexpr,
        W: tl.constexpr,
        L: tl.constexpr,
        WIN_LEN: tl.constexpr,
        S0: tl.constexpr,
        S1: tl.constexpr,
        S2: tl.constexpr,
        S3: tl.constexpr,
        R: tl.constexpr,
    ):
        i = tl.program_id(0) * R + tl.arange(0, R)
        b = tl.program_id(1)
        c = tl.arange(0, C)
        valid = i < L
        ras = tl.load(Map + i, valid, 0)
        h = ras // W
        w = ras % W
        x = tl.load(
            F + b * S0 + c[None, :] * S1 + h[:, None] * S2 + w[:, None] * S3,
            valid[:, None],
            0,
        )
        pos = tl.load(
            WinPos + (i % WIN_LEN)[:, None] * C + c[None, :],
            valid[:, None],
            0,
        )
        tl.store(Y + (b * L + i[:, None]) * C + c[None, :], x + pos, valid[:, None])

    return triton, _norm, _pack


def normalize(message, source, norm, *, add=True, order=None):
    triton, _norm, _ = _load_triton_native_flow()
    batch, length, _ = source.shape
    out = torch.empty_like(source)
    _norm[(triton.cdiv(length, 8), batch)](
        message,
        source,
        norm.weight,
        norm.bias,
        out,
        source if order is None else order,
        length,
        norm.eps,
        add,
        order is not None,
        8,
        num_warps=4,
    )
    return out


def pack_windows(features, layout, rows=16):
    triton, _, _pack = _load_triton_native_flow()
    b, c, h, w = features.shape
    l = h * w
    y = features.new_empty((b, l, c))
    _pack[(triton.cdiv(l, rows), b)](
        features,
        layout.window_position,
        layout.pack,
        y,
        c,
        w,
        l,
        layout.wh * layout.ww,
        *features.stride(),
        rows,
        num_warps=4,
    )
    return y


class NativeFlow(FullFlow):
    def __init__(
        self,
        directory,
        device,
        *,
        encoder_plan=None,
        backbone=None,
        size=(544, 960),
        weights=None,
    ):
        super().__init__(weights=weights, device=device, size=size)
        self._attention_device = device
        self._lazy_attention = None
        self.use_fused_projections = (
            native_transform is not None
            and torch.cuda.get_device_capability(device) == (8, 9)
        )
        if backbone is None:
            root = Path(directory)
            if encoder_plan is None and not (root / "encoder1.plan").is_file():
                if (root / "encoder1_kernel.plan").is_file():
                    encoder_plan = "encoder1_kernel.plan"
                else:
                    phaseb_plan = root / "encoder1_phaseB_nhwc.plan"
                    phaseb_dll = Path(__file__).with_name("encoder_in_plugin.dll")
                    if phaseb_plan.is_file() and phaseb_dll.is_file():
                        try:
                            from .phaseB_encoder import PhaseBBackbone

                            backbone = PhaseBBackbone(
                                1,
                                plan_path=phaseb_plan,
                                device=device,
                                dll_path=phaseb_dll,
                            )
                        except (RuntimeError, ValueError, OSError) as exc:
                            warnings.warn(
                                f"GMFSS failed to load {phaseb_plan.name}: {exc}"
                            )
            if backbone is None:
                backbone = NativeBackbone(
                    1, directory=directory, device=device, plan_name=encoder_plan
                )
        self.model.backbone = backbone
        self.model.upsampler = NativeUpsampler(directory=directory, device=device)
        for layout in (self.coarse, self.fine):
            layout.register_buffer(
                "final_scatter", layout.unpack_final.argsort(), persistent=False
            )
        for block in self.model.transformer.layers:
            sa, ca = block.self_attn, block.cross_attn_ffn
            # These five projections consume the same tokens. A single GEMM reads them once.
            layers = (sa.q_proj, sa.k_proj, sa.v_proj, ca.k_proj, ca.v_proj)
            block.register_buffer(
                "input_projections",
                torch.cat([layer.weight for layer in layers]),
                persistent=False,
            )
            mlp = block.cross_attn_ffn.mlp
            mlp.register_buffer(
                "expansion", mlp[0].weight.T.contiguous(), persistent=False
            )
            mlp.register_buffer(
                "contraction", mlp[2].weight.T.contiguous(), persistent=False
            )

    @property
    def attention(self):
        if self._lazy_attention is None:
            from .native_attention import NativeWindowAttention

            self._lazy_attention = NativeWindowAttention(self._attention_device)
        return self._lazy_attention

    @attention.setter
    def attention(self, value):
        self._lazy_attention = value

    def encode(self, image):
        return self.model.backbone.encode(image)

    def attend(self, layout, layer, source, target, swap):
        attention = self.attention(
            layer.q_proj(source),
            layer.k_proj(target),
            layer.v_proj(target),
            layout.splits,
            layout.wh,
            layout.ww,
            layer.with_shift,
            swap,
        )
        return layer.merge(attention)

    def first_state(self, features, layout):
        """Compute the first self attention and projections independent of the other frame."""
        from .native_transform import merge_query

        block = self.model.transformer.layers[0]
        source = pack_windows(features, layout)
        q, k, v, cross_k, cross_v = F.linear(source, block.input_projections).split(
            128, -1
        )
        att = self.attention(q, k, v, layout.splits, layout.wh, layout.ww, False, False)
        updated, query = merge_query(
            att, source, block.self_attn, block.cross_attn_ffn, layout.splits
        )
        return updated, query, cross_k.contiguous(), cross_v.contiguous()

    def feed_forward(self, source, attention, layer, order):
        return native_transform.merge_feed_forward(source, attention, layer, order)

    def finish_first(self, states, layout):
        from .dense_attention import endpoint_attention

        attention = endpoint_attention(states, layout)
        sources = tuple(state[0] for state in states)
        layer = self.model.transformer.layers[0].cross_attn_ffn
        tokens = self.feed_forward(
            sources, attention, layer, layout.from_shifted
        )
        return self.transform_blocks(tokens, layout, start=1)

    def transform(self, features, layout):
        return self.transform_blocks(pack_windows(features, layout), layout, start=0)

    def transform_blocks(self, x, layout, start):
        batch = x.shape[0]
        layers = self.model.transformer.layers
        for index in range(start, len(layers)):
            block = layers[index]
            sa, ca = block.self_attn, block.cross_attn_ffn
            q, k, v, cross_k, cross_v = F.linear(x, block.input_projections).split(
                128, dim=-1
            )
            window = (layout.splits, layout.wh, layout.ww)
            attention = self.attention(q, k, v, *window, sa.with_shift, False)
            if self.use_fused_projections:
                updated, query = native_transform.merge_query(
                    attention, x, sa, ca, layout.splits
                )
            else:
                updated = normalize(sa.merge(attention), x, sa.norm1)
                query = ca.q_proj(updated)
            attention = self.attention(
                query, cross_k, cross_v, *window, ca.with_shift, True
            )
            # The fused kernel writes the full result in the next window's row order.
            if index + 1 == len(layers):
                destination = layout.final_scatter
            else:
                destination = layout.to_shifted if index % 2 else layout.from_shifted
            if self.use_fused_projections:
                x = self.feed_forward(
                    updated, attention, ca, destination
                )
            else:
                from .native_block import feed_forward

                x = feed_forward(updated, ca.merge(attention), ca, destination)
        return x.reshape(batch, layout.h, layout.w, 128)

    def _warp(self, fine, flow):
        grid = (self.xy + flow.permute(0, 2, 3, 1)) * 2 / self.span - 1
        return F.grid_sample(fine.flip((0,)).float(), grid, align_corners=True).half()

    def warped_first_state(self, fines, flow):
        return self.first_state(self._warp(torch.cat(fines), flow), self.fine)

    @torch.inference_mode()
    def from_features(self, fines, coarses, first_states=None):
        if first_states is None:
            coarse = self.transform(torch.cat(coarses), self.coarse)
        else:
            coarse = self.finish_first(
                tuple(state[:4] for state in first_states), self.coarse
            )
        prop = self.model.feature_flow_attn
        flow = global_flow(coarse, coarse)
        queries = prop.q_proj(coarse)
        flow = global_flow(queries, prop.k_proj(queries), flow)
        flow = (
            F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=True) * 2
        )
        if first_states is None:
            fine = torch.cat(fines)
            warped = self._warp(fine, flow)
            transformed = self.transform(torch.cat((fine, warped)), self.fine)
        else:
            warped_states = self.warped_first_state(fines, flow)
            states = [state[4:] for state in first_states]
            states.extend(
                tuple(t[i : i + 1] for t in warped_states)
                for i in range(warped_states[0].shape[0])
            )
            transformed = self.finish_first(states, self.fine)
        source, target = transformed.chunk(2)
        return self.refine_flow(source, target, flow)

    def refine_flow(self, source, target, flow):
        from .flow_kernels import convex

        prop = self.model.feature_flow_attn
        flow = flow + local_flow(source, target)
        flow = local_flow(prop.q_proj(source), prop.k_proj(source), flow)
        features = torch.cat((flow.permute(0, 2, 3, 1).half(), source), dim=-1).permute(
            0, 3, 1, 2
        )
        return convex(self.model.upsampler(features), flow)

    @torch.inference_mode()
    def forward(self, first, second):
        a, b = self.encode(first), self.encode(second)
        return self.from_features((a[0], b[0]), (a[1], b[1]))
