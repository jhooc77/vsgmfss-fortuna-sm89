"""GMFlow with folded linear projections and Zero-TRT, Zero-Triton SM89 CUDA kernels."""

import os
from pathlib import Path
import warnings

import torch

from . import native_transform
from .folded_attention import window, window_shifted
from .full_flow import model_dir
from .native_flow import NativeFlow, pack_windows
from .phaseB_fa2 import (
    can_run_endpoint,
    endpoint_attention_cuda,
    pack_fa2_weights_sm89,
)
from .phaseC_motion import (
    coarse_prop_qk_cuda,
    global_corr_sym_cuda,
    global_prop_cuda,
    motion_sm89_enabled,
    pack_ffn_weights_sm89,
    pack_windows_cuda,
    prepare_layout_i32,
    upsample2x_mul2_cuda,
)
from .tuned_local_flow import local_propagation, prepare_folded_local
from .warped_window import packed


def _phasec_encoder_enabled() -> bool:
    if os.environ.get("GMFSS_DISABLE_PHASEC_ENCODER", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return False
    return Path(__file__).with_name("encoder_l2_engine.dll").is_file()


def _check_finite_weight(tensor: torch.Tensor, name: str) -> None:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite value detected after FP16 fold for {name}")


class FoldedFlow(NativeFlow):
    @torch.no_grad()
    def __init__(self, directory, device, *, size: tuple[int, int] = (544, 960)):
        if (
            not isinstance(size, (tuple, list))
            or len(size) != 2
            or any(
                isinstance(n, bool) or not isinstance(n, int) or n < 64 or (n % 32) != 0
                for n in size
            )
        ):
            raise ValueError(
                f"FoldedFlow size must be (height, width) >= (64, 64) divisible by 32, got {size!r}"
            )
        h1, w1 = int(size[0]), int(size[1])
        is_1080p = (h1, w1) == (544, 960)
        root = Path(directory) if directory is not None else None
        if root is not None and (root / "flownet.pkl").is_file():
            flownet_path = root / "flownet.pkl"
        elif (Path(model_dir) / "flownet.pkl").is_file():
            flownet_path = Path(model_dir) / "flownet.pkl"
        else:
            from .faithful import resolve_checkpoint

            flownet_path = resolve_checkpoint("flownet.pkl")
        backbone = None

        # 1. Prefer Phase C Track 3 Zero-TRT SM89 CNNEncoder (requires zero .plan files).
        if _phasec_encoder_enabled():
            try:
                from .phaseC_encoder import PhaseCEncoder

                backbone = PhaseCEncoder(
                    1, height=h1, width=w1, weights_path=flownet_path, device=device
                )
            except (ImportError, RuntimeError, ValueError, OSError) as exc:
                if not is_1080p:
                    raise RuntimeError(
                        f"PhaseCEncoder is required for non-1080p FoldedFlow size {(h1, w1)}: {exc}"
                    ) from exc
                warnings.warn(
                    f"GMFSS failed to load PhaseCEncoder, falling back to legacy encoder: {exc}"
                )
                backbone = None
        elif not is_1080p:
            raise RuntimeError(
                f"PhaseCEncoder (encoder_l2_engine.dll) is required for non-1080p FoldedFlow size {(h1, w1)}"
            )

        # 2. Legacy Phase B TRT encoder fallback (only for 1080p when PhaseCEncoder is unavailable).
        encoder_plan = None
        if backbone is None and root is not None:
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
                        f"GMFSS failed to load {phaseb_plan.name}, falling back to legacy encoder: {exc}"
                    )
                    backbone = None
            encoder = root / "encoder1_kernel.plan"
            encoder_plan = encoder.name if encoder.is_file() else None

        super().__init__(
            directory if directory is not None else Path(__file__).resolve().parent,
            device,
            encoder_plan=encoder_plan,
            backbone=backbone,
            size=(h1, w1),
            weights=flownet_path,
        )

        weights = torch.load(
            flownet_path, weights_only=True, map_location="cpu"
        )
        fold_device = self.mean.device
        use_sm89 = motion_sm89_enabled()
        pack_feed_forward = None
        if not use_sm89 and self.use_fused_projections:
            from .packed_weights import pack_feed_forward as _pack_ff

            pack_feed_forward = _pack_ff

        for i, block in enumerate(self.model.transformer.layers):
            for name in ("self_attn", "cross_attn_ffn"):
                layer = getattr(block, name)
                prefix = f"transformer.layers.{i}.{name}."

                def weight(role):
                    return weights[prefix + role + ".weight"].to(
                        device=fold_device, dtype=torch.float64
                    )

                layer.q_proj.weight.copy_(weight("k_proj").T @ weight("q_proj"))
                layer.merge.weight.copy_(weight("merge") @ weight("v_proj"))
                _check_finite_weight(layer.q_proj.weight, f"{prefix}q_proj.weight")
                _check_finite_weight(layer.merge.weight, f"{prefix}merge.weight")

            # Pack SM89 FFN & FA2 LDG weights AFTER folding merge.weight = merge @ v_proj!
            if use_sm89:
                pack_ffn_weights_sm89(block.cross_attn_ffn)
                pack_fa2_weights_sm89(block)
            elif pack_feed_forward is not None:
                pack_feed_forward(block.cross_attn_ffn)

            # Each self-attention tile reads these immutable matrices in K-by-N order.
            for name, projection in (
                ("self_query_t", block.self_attn.q_proj),
                ("self_merge_t", block.self_attn.merge),
                ("cross_query_t", block.cross_attn_ffn.q_proj),
            ):
                block.register_buffer(
                    name, projection.weight.T.contiguous(), persistent=False
                )

        # Precompute int32 window index tables before CUDA Graph capture.
        prepare_layout_i32(self.coarse)
        prepare_layout_i32(self.fine)

        # Precompute folded Q/K buffers for fine local flow propagation before graph capture.
        prepare_folded_local(self.model.feature_flow_attn, weights=weights)

    def refine_flow(self, source, target, flow):
        upsampler = self.model.upsampler
        if getattr(upsampler, "zero_trt", False) and motion_sm89_enabled():
            flow, _ = local_propagation(
                source,
                target,
                flow,
                self.model.feature_flow_attn,
                pad_channels=None,
            )
            return upsampler.upsample_direct(flow, source)
        from .flow_kernels import convex

        hwc8 = (
            getattr(upsampler, "hwc8_io", False)
            and getattr(upsampler, "in_channels", 130) == 136
        )
        flow, mask_in = local_propagation(
            source,
            target,
            flow,
            self.model.feature_flow_attn,
            pad_channels=136 if hwc8 else 130,
        )
        return convex(upsampler(mask_in.permute(0, 3, 1, 2)), flow)

    def feed_forward(self, source, attention, layer, order):
        return native_transform.merge_feed_forward(
            source, attention, layer, order, tuned=True
        )

    def _first_packed(self, x, layout):
        u, q = window(x, x, layout, self.model.transformer.layers[0], cross=False)
        return u, q, x, x

    def first_state(self, features, layout):
        if motion_sm89_enabled():
            return self._first_packed(pack_windows_cuda(features, layout), layout)
        return self._first_packed(pack_windows(features, layout), layout)

    def transform(self, features, layout):
        if motion_sm89_enabled():
            return self.transform_blocks(pack_windows_cuda(features, layout), layout, start=0)
        return self.transform_blocks(pack_windows(features, layout), layout, start=0)

    def warped_first_state(self, fines, flow):
        return self._first_packed(packed(fines, flow, self.fine), self.fine)

    def finish_first(self, states, layout):
        queries, keys, values = (tuple(state[i] for state in states) for i in (1, 2, 3))
        same_kv = all(k.data_ptr() == v.data_ptr() for k, v in zip(keys, values))
        if (
            can_run_endpoint(queries, keys, values)
            and layout.splits * layout.splits * layout.wh * layout.ww == queries[0].shape[1]
        ):
            attention = endpoint_attention_cuda(queries, keys, values, layout, same_kv=same_kv)
        else:
            from .dense_attention import endpoint_attention

            attention = endpoint_attention(states, layout)
        sources = tuple(state[0] for state in states)
        layer = self.model.transformer.layers[0].cross_attn_ffn
        order = (
            getattr(layout, "subwin_from_unshf_i32", layout.subwin_from_unshf)
            if motion_sm89_enabled()
            else layout.subwin_from_unshf
        )
        tokens = self.feed_forward(sources, attention, layer, order)
        return self.transform_blocks(tokens, layout, start=1)

    def transform_blocks(self, x, layout, start):
        batch = x.shape[0]
        layers = self.model.transformer.layers
        use_i32 = motion_sm89_enabled()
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
                order = (
                    getattr(layout, "subwin_final_scatter_i32", layout.subwin_final_scatter)
                    if use_i32
                    else layout.subwin_final_scatter
                )
            elif i % 2:
                order = (
                    getattr(layout, "subwin_to_unshf_i32", layout.subwin_to_unshf)
                    if use_i32
                    else layout.subwin_to_unshf
                )
            else:
                order = (
                    getattr(layout, "subwin_from_unshf_i32", layout.subwin_from_unshf)
                    if use_i32
                    else layout.subwin_from_unshf
                )
            x = self.feed_forward(updated, attention, block.cross_attn_ffn, order)
        return x.reshape(batch, layout.h, layout.w, 128)

    @torch.inference_mode()
    def from_features(self, fines, coarses, first_states=None):
        if not motion_sm89_enabled():
            return super().from_features(fines, coarses, first_states=first_states)
        if first_states is None:
            coarse = self.transform(torch.cat(coarses), self.coarse)
        else:
            coarse = self.finish_first(
                tuple(state[:4] for state in first_states), self.coarse
            )
        prop = self.model.feature_flow_attn
        flow = global_corr_sym_cuda(coarse)
        queries, keys = coarse_prop_qk_cuda(coarse, prop)
        flow = global_prop_cuda(queries, keys, flow, split_k=8)
        flow = upsample2x_mul2_cuda(flow)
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
