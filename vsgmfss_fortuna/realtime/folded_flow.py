"""GMFlow with folded linear projections and a direct fine-window sampler on SM89."""

from pathlib import Path
import warnings
import torch
from . import native_transform
from .folded_attention import window, window_shifted
from .flow_kernels import convex
from .tuned_local_flow import local_propagation, prepare_folded_local
from .full_flow import model_dir
from .native_flow import NativeFlow, pack_windows
from .warped_window import packed


class FoldedFlow(NativeFlow):
    @torch.no_grad()
    def __init__(self, directory, device):
        backbone = None
        phaseb_plan = Path(directory) / "encoder1_phaseB_nhwc.plan"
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
                    f"GMFSS failed to load {phaseb_plan.name}, falling back to legacy encoder: {exc}"
                )
                backbone = None
        encoder = Path(directory) / "encoder1_kernel.plan"
        super().__init__(
            directory,
            device,
            encoder_plan=encoder.name if encoder.is_file() else None,
            backbone=backbone,
        )
        weights = torch.load(
            Path(model_dir) / "flownet.pkl", weights_only=True, map_location="cpu"
        )
        from .packed_weights import pack_feed_forward

        for i, block in enumerate(self.model.transformer.layers):
            if self.use_fused_projections:
                pack_feed_forward(block.cross_attn_ffn)
            for name in ("self_attn", "cross_attn_ffn"):
                layer = getattr(block, name)
                prefix = f"transformer.layers.{i}.{name}."

                def weight(role):
                    return weights[prefix + role + ".weight"].double()

                layer.q_proj.weight.copy_(weight("k_proj").T @ weight("q_proj"))
                layer.merge.weight.copy_(weight("merge") @ weight("v_proj"))

            # Each self-attention tile reads these immutable matrices in K-by-N order.
            for name, projection in (
                ("self_query_t", block.self_attn.q_proj),
                ("self_merge_t", block.self_attn.merge),
                ("cross_query_t", block.cross_attn_ffn.q_proj),
            ):
                block.register_buffer(name, projection.weight.T.contiguous(), persistent=False)

        # Precompute folded Q/K buffers for fine local flow propagation before graph capture.
        prepare_folded_local(self.model.feature_flow_attn, weights=weights)

    def refine_flow(self, source, target, flow):
        upsampler = self.model.upsampler
        hwc8 = getattr(upsampler, "hwc8_io", False) and getattr(upsampler, "in_channels", 130) == 136
        flow, packed = local_propagation(
            source,
            target,
            flow,
            self.model.feature_flow_attn,
            pad_channels=136 if hwc8 else 130,
        )
        return convex(upsampler(packed.permute(0, 3, 1, 2)), flow)

    def feed_forward(self, source, attention, layer, order):
        return native_transform.merge_feed_forward(
            source, attention, layer, order, tuned=True
        )

    def _first_packed(self, x, layout):
        u, q = window(x, x, layout, self.model.transformer.layers[0], cross=False)
        return u, q, x, x

    def first_state(self, features, layout):
        return self._first_packed(pack_windows(features, layout), layout)

    def warped_first_state(self, fines, flow):
        return self._first_packed(packed(fines, flow, self.fine), self.fine)

    def finish_first(self, states, layout):
        from .dense_attention import endpoint_attention

        attention = endpoint_attention(states, layout)
        sources = tuple(state[0] for state in states)
        layer = self.model.transformer.layers[0].cross_attn_ffn
        tokens = self.feed_forward(
            sources, attention, layer, layout.subwin_from_unshf
        )
        return self.transform_blocks(tokens, layout, start=1)

    def transform_blocks(self, x, layout, start):
        batch = x.shape[0]
        layers = self.model.transformer.layers
        for i in range(start, len(layers)):
            block = layers[i]
            if block.self_attn.with_shift:
                updated, attention = window_shifted(
                    x, x, layout, block, cross=False, paired=True
                )
            elif layout.splits == 8:
                updated, attention = window(x, x, layout, block, cross=False, paired=True)
            else:
                updated, query = window(x, x, layout, block, cross=False)
                attention = window(query, x, layout, block, cross=True)
            if i == len(layers) - 1:
                order = layout.subwin_final_scatter
            else:
                order = layout.subwin_to_unshf if i % 2 else layout.subwin_from_unshf
            x = self.feed_forward(updated, attention, block.cross_attn_ffn, order)
        return x.reshape(batch, layout.h, layout.w, 128)
