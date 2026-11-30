"""Build all Phase B TensorRT engines directly from GMFSS Base PyTorch checkpoints.

Generates inside `vsgmfss_fortuna.realtime.build.cache_dir()`:
  1. encoder1_phaseB_nhwc.plan         (S4: HWC8 FP32-acc Conv3x3 + InstanceNorm2d IPluginV3)
  2. mask_native_hwc8_1920x1088.plan   (S7A: 136ch->144ch HWC8 2-layer upsample mask, 0 Reformat)
  3. fusion_native_heads_1920x1088.json (3 scalar head PReLU slopes applied inside CUDA projection)
  4. fusion_phaseB_1920x1088.plan      (S2+S5: GridNet with upXX+joinedConv IPluginV3, pre-tail HWC8)

Requires compiled SM89 DLLs from `scripts/build_dlls.ps1` and GMFSS Base checkpoints
(`flownet.pkl`, `fusionnet_base.pkl`, `feat_base.pkl`, `metric_base.pkl`) under
`vsgmfss_fortuna/models/`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
import torch
from torch import nn

from vsgmfss_fortuna import model_dir
from vsgmfss_fortuna.FusionNet_b import GridNet
from vsgmfss_fortuna.realtime.build import cache_dir
from vsgmfss_fortuna.realtime.native_grid import _join_branches
from vsgmfss_fortuna.realtime.phaseB_encoder import build_phaseB_encoder_plan
from vsgmfss_fortuna.realtime.phaseB_fusion_up import (
    S2_BLOCKS,
    apply_s2_plugin_surgery,
    load_gridnet_up_plugin,
)
from vsgmfss_fortuna.realtime.phaseB_tail_yuv import (
    TAIL_CUTOFF_NODE,
    TAIL_FEAT_OUTPUT_NAME,
    strip_tail_from_onnx,
)
from vsgmfss_fortuna.util import MyPReLU


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def _replace_prelu_with_scalar_leaky_relu(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, MyPReLU):
            slope = float(child.weight.detach().float().item())
            setattr(module, name, nn.LeakyReLU(slope))
        else:
            _replace_prelu_with_scalar_leaky_relu(child)


class _TailPrefixOnly(nn.Module):
    """Retains GridNet's tail prefix conv + LeakyReLU; S5 CUDA computes the RGB tail + YUV."""

    def __init__(self, orig_tail: nn.Module):
        super().__init__()
        self.prefix = orig_tail.conv_before_upsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prefix(x)


def export_gridnet_pretail_onnx(fusion_ckpt: Path) -> tuple[onnx.ModelProto, dict[str, float]]:
    """Export GridNet directly from fusionnet_base.pkl with joined branches and pre-tail output."""
    sd = torch.load(fusion_ckpt, map_location="cpu", weights_only=True)
    heads_slopes = {
        "input1": float(torch.tensor(sd["residual_model_head1.0.weight"].item(), dtype=torch.float16).item()),
        "input2": float(torch.tensor(sd["residual_model_head2.0.weight"].item(), dtype=torch.float16).item()),
        "input3": float(torch.tensor(sd["residual_model_head3.0.weight"].item(), dtype=torch.float16).item()),
    }

    model = GridNet().eval()
    model.load_state_dict(sd)
    _replace_prelu_with_scalar_leaky_relu(model)
    model.residual_model_tail = _TailPrefixOnly(model.residual_model_tail)
    # Input1/2/3 head LeakyReLU slopes are fused into native_projection_interleaved.dll.
    model.residual_model_head1[0] = nn.Identity()
    model.residual_model_head2[0] = nn.Identity()
    model.residual_model_head3[0] = nn.Identity()

    dummy = (
        torch.zeros((1, 12, 544, 960), dtype=torch.float32),
        torch.zeros((1, 128, 544, 960), dtype=torch.float32),
        torch.zeros((1, 256, 272, 480), dtype=torch.float32),
        torch.zeros((1, 384, 136, 240), dtype=torch.float32),
    )
    buf = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            buf,
            input_names=["input0", "input1", "input2", "input3"],
            output_names=[TAIL_FEAT_OUTPUT_NAME],
            opset_version=18,
            dynamo=False,
        )
    om = onnx.load_from_string(buf.getvalue())
    _join_branches(om.graph)
    onnx.checker.check_model(om)
    return om, heads_slopes


def verify_onnx_matches_phaseb(om: onnx.ModelProto) -> None:
    nodes = {n.name for n in om.graph.node}
    outputs = {o for n in om.graph.node for o in n.output}
    inits = {i.name for i in om.graph.initializer}
    assert TAIL_CUTOFF_NODE in nodes, f"Missing {TAIL_CUTOFF_NODE}"
    for b in S2_BLOCKS:
        for t in (b.in0_tensor, b.in1_tensor, b.in2_tensor, b.out0_tensor):
            assert t in outputs, f"{b.name}: missing tensor {t}"
        if b.out1_tensor is not None:
            assert b.out1_tensor in outputs, f"{b.name}: missing out1 {b.out1_tensor}"
        for w in (b.deconv_w, b.deconv_b, b.joined_w, b.joined_b):
            assert w in inits, f"{b.name}: missing initializer {w}"


def build_mask_hwc8_plan(flow_ckpt: Path, out_path: Path) -> None:
    """Build S7A 136ch->144ch HWC8 FP16 upsampler mask TensorRT engine (2 layers, 0 Reformat)."""
    sd = torch.load(flow_ckpt, map_location="cpu", weights_only=True)
    w0 = sd["upsampler.0.weight"].float().numpy()  # (256, 130, 3, 3)
    b0 = sd["upsampler.0.bias"].float().numpy()    # (256,)
    w2 = sd["upsampler.2.weight"].float().numpy()  # (144, 256, 1, 1)
    b2 = sd["upsampler.2.bias"].float().numpy()    # (144,)

    w0_pad = np.zeros((256, 136, 3, 3), dtype=np.float32)
    w0_pad[:, :130] = w0

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)

    inp = network.add_input("packed", trt.float16, (2, 136, 136, 240))
    inp.allowed_formats = 1 << int(trt.TensorFormat.HWC8)

    c0 = network.add_convolution_nd(
        inp, 256, (3, 3), trt.Weights(np.ascontiguousarray(w0_pad)), trt.Weights(np.ascontiguousarray(b0))
    )
    c0.padding_nd = (1, 1)
    relu = network.add_activation(c0.get_output(0), trt.ActivationType.RELU)

    c2 = network.add_convolution_nd(
        relu.get_output(0), 144, (1, 1), trt.Weights(np.ascontiguousarray(w2)), trt.Weights(np.ascontiguousarray(b2))
    )
    out = c2.get_output(0)
    out.name = "mask"
    out.dtype = trt.float16
    out.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    network.mark_output(out)

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    config.tiling_optimization_level = trt.TilingOptimizationLevel.FAST
    config.max_aux_streams = 0
    config.avg_timing_iterations = 8
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 << 20)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build mask_native_hwc8_1920x1088.plan")
    _atomic_write_bytes(out_path, bytes(plan))
    print(f"[OK] Saved {out_path} ({len(plan):,} bytes)", flush=True)


def build_unified_fusion_plan(
    fusion_ckpt: Path,
    out_plan: Path,
    out_heads_json: Path,
    *,
    timing_cache: Path | None = None,
    avg_timing: int = 8,
) -> None:
    """Build unified S2 + S5 fusion_phaseB_1920x1088.plan directly from fusionnet_base.pkl."""
    load_gridnet_up_plugin()
    om, heads_slopes = export_gridnet_pretail_onnx(fusion_ckpt)
    verify_onnx_matches_phaseb(om)
    om = strip_tail_from_onnx(om)

    out_heads_json.parent.mkdir(parents=True, exist_ok=True)
    out_heads_json.write_text(json.dumps(heads_slopes), encoding="utf-8")
    print(f"[OK] Saved {out_heads_json}", flush=True)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(om.SerializeToString()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed:\n" + "\n".join(errs))

    for i in range(network.num_inputs):
        t = network.get_input(i)
        if t.name in ("input1", "input2", "input3"):
            t.dtype = trt.float16
            t.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
        else:
            t.dtype = trt.float16
    for i in range(network.num_outputs):
        t = network.get_output(i)
        t.dtype = trt.float16
        t.allowed_formats = 1 << int(trt.TensorFormat.HWC8)

    apply_s2_plugin_surgery(
        network,
        om,
        bands_l2=1,
        bands_l1=1,
        tile_mode_l2=48,
        tile_mode_l1=52,
    )

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    config.tiling_optimization_level = trt.TilingOptimizationLevel.FAST
    config.max_aux_streams = 0
    config.avg_timing_iterations = avg_timing
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2500 << 20)

    if timing_cache is not None and timing_cache.is_file():
        tc = config.create_timing_cache(timing_cache.read_bytes())
        config.set_timing_cache(tc, False)
    else:
        tc = config.create_timing_cache(b"")
        config.set_timing_cache(tc, False)

    print(f"Building {out_plan.name} (opt=3, avg_timing={avg_timing}, this takes ~3-5 min)...", flush=True)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build {out_plan.name}")
    _atomic_write_bytes(out_plan, bytes(plan))
    if timing_cache is not None and not timing_cache.is_file():
        tc_out = config.get_timing_cache()
        if tc_out is not None:
            _atomic_write_bytes(timing_cache, bytes(tc_out.serialize()))
    print(f"[OK] Saved {out_plan} ({len(plan):,} bytes)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stages",
        nargs="+",
        choices=["encoder", "mask", "fusion"],
        default=["encoder", "mask", "fusion"],
        help="Engines to build (default: all 3 Phase B plans)",
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="Override TensorRT cache directory")
    ap.add_argument("--timing-cache", type=Path, default=None, help="Optional fusion TensorRT timing cache")
    ap.add_argument("--avg-timing", type=int, default=8, help="TensorRT avg_timing_iterations for fusion")
    ap.add_argument("--check-onnx", action="store_true", help="CPU-only check of exported GridNet ONNX topology")
    args = ap.parse_args()

    models_root = Path(model_dir)
    flow_ckpt = models_root / "flownet.pkl"
    fusion_ckpt = models_root / "fusionnet_base.pkl"

    if args.check_onnx:
        om, slopes = export_gridnet_pretail_onnx(fusion_ckpt)
        verify_onnx_matches_phaseb(om)
        print("CPU ONNX verification PASS:", slopes)
        return

    dest_dir = args.out_dir if args.out_dir is not None else cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"Target TensorRT cache: {dest_dir}", flush=True)

    if "encoder" in args.stages:
        enc_out = dest_dir / "encoder1_phaseB_nhwc.plan"
        print(f"Building {enc_out.name}...", flush=True)
        build_phaseB_encoder_plan(output_path=enc_out, checkpoint=flow_ckpt)
        print(f"[OK] Saved {enc_out}", flush=True)

    if "mask" in args.stages:
        build_mask_hwc8_plan(flow_ckpt, dest_dir / "mask_native_hwc8_1920x1088.plan")

    if "fusion" in args.stages:
        build_unified_fusion_plan(
            fusion_ckpt,
            dest_dir / "fusion_phaseB_1920x1088.plan",
            dest_dir / "fusion_native_heads_1920x1088.json",
            timing_cache=args.timing_cache,
            avg_timing=args.avg_timing,
        )

    print("\nAll requested Phase B TensorRT plans built successfully!", flush=True)


if __name__ == "__main__":
    main()
