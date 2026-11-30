"""Phase B S2: 3-Input L2-Band Fused IPluginV3 for GridNet up04/05/14/15 + Add_11/13/15/17.

Exposes clean composable APIs:
  - load_gridnet_up_plugin()
  - apply_s2_plugin_surgery(network, onnx_model, ...)
  - build_s2_plan(...)
so bench-verifier can combine S2 + S5 into a unified fusion_phaseB_1920x1088.plan.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
import tensorrt as trt
import torch
import torch.nn.functional as F

PLUGIN_NAME = "GridNetUpJoinedFused"
PLUGIN_VERSION = "1"
PLUGIN_NAMESPACE = ""

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
PLUGIN_DLL = HERE / "gridnet_up_plugin.dll"
JOINEDTAIL_ONNX = REPO_ROOT / "models" / "realtime_v1" / "joinedtail.onnx"
LIVE_PKG = REPO_ROOT
DEFAULT_PLAN_DIR = REPO_ROOT / "models" / "realtime_v1"


@dataclass(frozen=True)
class S2BlockSpec:
    name: str
    c_in: int
    c_out: int
    h_in: int
    w_in: int
    in0_tensor: str
    in1_tensor: str
    in2_tensor: str
    out0_tensor: str
    out1_tensor: str | None
    deconv_w: str
    deconv_b: str
    joined_w: str
    joined_b: str
    in_leaky_node: str | None
    up_leaky_node: str
    out0_leaky_node: str | None
    out1_leaky_node: str | None


# Topological order matching joinedtail.onnx (zero Concat, zero standalone PWN).
S2_BLOCKS: tuple[S2BlockSpec, ...] = (
    S2BlockSpec(
        name="s2_up14_add11",
        c_in=192,
        c_out=128,
        h_in=136,
        w_in=240,
        in0_tensor="/Add_8_output_0",
        in1_tensor="/residual_model_14/residual_model_14.2/LeakyRelu_output_0",
        in2_tensor="/Add_5_output_0",
        out0_tensor="/Add_11_output_0",
        out1_tensor="/residual_model_15/residual_model_15.0/LeakyRelu_output_0",
        deconv_w="upsample_model_14.1.weight",
        deconv_b="upsample_model_14.1.bias",
        joined_w="/Add_11/joinedw",
        joined_b="/Add_11/joinedb",
        in_leaky_node="/upsample_model_14/upsample_model_14.0/LeakyRelu",
        up_leaky_node="/upsample_model_14/upsample_model_14.2/LeakyRelu",
        out0_leaky_node=None,
        out1_leaky_node="/residual_model_15/residual_model_15.0/LeakyRelu",
    ),
    S2BlockSpec(
        name="s2_up04_add13",
        c_in=128,
        c_out=64,
        h_in=272,
        w_in=480,
        in0_tensor="/Add_11_output_0",
        in1_tensor="/residual_model_04/residual_model_04.2/LeakyRelu_output_0",
        in2_tensor="/Add_1_output_0",
        out0_tensor="/Add_13_output_0",
        out1_tensor="/residual_model_05/residual_model_05.0/LeakyRelu_output_0",
        deconv_w="upsample_model_04.1.weight",
        deconv_b="upsample_model_04.1.bias",
        joined_w="/Add_13/joinedw",
        joined_b="/Add_13/joinedb",
        in_leaky_node="/upsample_model_04/upsample_model_04.0/LeakyRelu",
        up_leaky_node="/upsample_model_04/upsample_model_04.2/LeakyRelu",
        out0_leaky_node=None,
        out1_leaky_node="/residual_model_05/residual_model_05.0/LeakyRelu",
    ),
    S2BlockSpec(
        name="s2_up15_add15",
        c_in=192,
        c_out=128,
        h_in=136,
        w_in=240,
        in0_tensor="/Add_9_output_0",
        in1_tensor="/residual_model_15/residual_model_15.2/LeakyRelu_output_0",
        in2_tensor="/Add_11_output_0",
        out0_tensor="/upsample_model_05/upsample_model_05.0/LeakyRelu_output_0",
        out1_tensor=None,
        deconv_w="upsample_model_15.1.weight",
        deconv_b="upsample_model_15.1.bias",
        joined_w="/Add_15/joinedw",
        joined_b="/Add_15/joinedb",
        in_leaky_node="/upsample_model_15/upsample_model_15.0/LeakyRelu",
        up_leaky_node="/upsample_model_15/upsample_model_15.2/LeakyRelu",
        out0_leaky_node="/upsample_model_05/upsample_model_05.0/LeakyRelu",
        out1_leaky_node=None,
    ),
    S2BlockSpec(
        name="s2_up05_add17",
        c_in=128,
        c_out=64,
        h_in=272,
        w_in=480,
        in0_tensor="/upsample_model_05/upsample_model_05.0/LeakyRelu_output_0",
        in1_tensor="/residual_model_05/residual_model_05.2/LeakyRelu_output_0",
        in2_tensor="/Add_13_output_0",
        out0_tensor="/Add_17_output_0",
        out1_tensor=None,
        deconv_w="upsample_model_05.1.weight",
        deconv_b="upsample_model_05.1.bias",
        joined_w="/Add_17/joinedw",
        joined_b="/Add_17/joinedb",
        in_leaky_node=None,
        up_leaky_node="/upsample_model_05/upsample_model_05.2/LeakyRelu",
        out0_leaky_node=None,
        out1_leaky_node=None,
    ),
)


def pack_deconv_weights(w_onnx: np.ndarray) -> np.ndarray:
    """Pack ConvTranspose2d(4x4, s=2, p=1) weight [C_in, C_out, 4, 4] FP16 -> [4, 4*C_out, C_in] FP16.

    Exact shifted 2x2 patch mapping:
      p = dy*2 + dx (input patch offset {cy-1+dy, cx-1+dx})
      q = qy*2 + qx (output subpixel {2*cy-1+qy, 2*cx-1+qx})
      ky = 2 + qy - 2*dy,  kx = 2 + qx - 2*dx
      packed[p, q*C_out + co, ci] = W_onnx[ci, co, ky, kx]
    Works identically for both BK=32 and BK=64 without repacking.
    """
    c_in, c_out, kh, kw = w_onnx.shape
    assert (kh, kw) == (4, 4) and c_in % 32 == 0 and c_out % 32 == 0
    w = np.ascontiguousarray(w_onnx, dtype=np.float16)
    packed = np.empty((4, 4 * c_out, c_in), dtype=np.float16)
    for dy in range(2):
        for dx in range(2):
            p = dy * 2 + dx
            for qy in range(2):
                ky = 2 + qy - 2 * dy
                for qx in range(2):
                    kx = 2 + qx - 2 * dx
                    q = qy * 2 + qx
                    packed[p, q * c_out : (q + 1) * c_out, :] = w[:, :, ky, kx].T
    return np.ascontiguousarray(packed)


def pack_joined_weights(w_onnx: np.ndarray) -> np.ndarray:
    """Pack joined 3x3 Conv weight [C_out, 2*C_out, 3, 3] FP16 -> [18, C_out, C_out] FP16.

    packed[src*9 + ky*3 + kx, co, ci] = W_onnx[co, src*C_out + ci, ky, kx].
    Works identically for both BK=32 and BK=64 and cc-outer K-ordering without repacking.
    """
    c_out, c_in_total, kh, kw = w_onnx.shape
    assert c_in_total == 2 * c_out and (kh, kw) == (3, 3) and c_out % 32 == 0
    w = np.ascontiguousarray(w_onnx, dtype=np.float16)
    packed = np.empty((18, c_out, c_out), dtype=np.float16)
    for src in range(2):
        c0 = src * c_out
        for tap in range(9):
            ky, kx = divmod(tap, 3)
            packed[src * 9 + tap, :, :] = w[:, c0 : c0 + c_out, ky, kx]
    return np.ascontiguousarray(packed)


def _extract_onnx_block_params(model: onnx.ModelProto, spec: S2BlockSpec) -> dict:
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    nodes = {n.name: n for n in model.graph.node}

    def get_alpha(node_name: str | None) -> float:
        if node_name is None:
            return 0.0
        n = nodes[node_name]
        assert n.op_type == "LeakyRelu", f"Expected LeakyRelu for {node_name}, got {n.op_type}"
        for a in n.attribute:
            if a.name == "alpha":
                return float(a.f)
        return 0.01

    w_deconv_raw = inits[spec.deconv_w]
    b_deconv_raw = inits[spec.deconv_b]
    w_joined_raw = inits[spec.joined_w]
    b_joined_raw = inits[spec.joined_b]

    return {
        "w_deconv_raw": w_deconv_raw,
        "b_deconv_raw": b_deconv_raw,
        "w_joined_raw": w_joined_raw,
        "b_joined_raw": b_joined_raw,
        "w_deconv_packed": pack_deconv_weights(w_deconv_raw),
        "b_deconv_f32": np.ascontiguousarray(b_deconv_raw, dtype=np.float32),
        "w_joined_packed": pack_joined_weights(w_joined_raw),
        "b_joined_f32": np.ascontiguousarray(b_joined_raw, dtype=np.float32),
        "alpha_in": get_alpha(spec.in_leaky_node),
        "alpha_up": get_alpha(spec.up_leaky_node),
        "alpha_out0": get_alpha(spec.out0_leaky_node),
        "alpha_out1": get_alpha(spec.out1_leaky_node),
    }


def load_gridnet_up_plugin(dll_path: Path = PLUGIN_DLL) -> trt.IPluginCreatorV3One:
    """Idempotently load gridnet_up_plugin.dll into TensorRT's plugin registry."""
    reg = trt.get_plugin_registry()
    creator = reg.get_creator(PLUGIN_NAME, PLUGIN_VERSION, PLUGIN_NAMESPACE)
    if creator is not None:
        return creator
    handle = reg.load_library(str(Path(dll_path).resolve()))
    creator = reg.get_creator(PLUGIN_NAME, PLUGIN_VERSION, PLUGIN_NAMESPACE)
    if creator is None:
        raise RuntimeError(f"Failed to register {PLUGIN_NAME} from {dll_path} (handle={handle})")
    return creator


def _make_plugin_fields(
    spec: S2BlockSpec,
    params: dict,
    *,
    num_bands: int,
    tile_mode: int,
) -> tuple[trt.PluginFieldCollection, list]:
    """Create PluginFieldCollection and return (fc, keepalive_arrays)."""
    i32 = lambda v: np.array([v], dtype=np.int32)
    f32 = lambda v: np.array([v], dtype=np.float32)

    keepalive = [
        i32(spec.c_in),
        i32(spec.c_out),
        i32(spec.h_in),
        i32(spec.w_in),
        i32(num_bands),
        i32(2 if spec.out1_tensor is not None else 1),
        i32(1 if spec.in_leaky_node is not None else 0),
        i32(1 if spec.out0_leaky_node is not None else 0),
        i32(tile_mode),
        f32(params["alpha_in"]),
        f32(params["alpha_up"]),
        f32(params["alpha_out0"]),
        f32(params["alpha_out1"]),
        np.ascontiguousarray(params["w_deconv_packed"], dtype=np.float16),
        np.ascontiguousarray(params["b_deconv_f32"], dtype=np.float32),
        np.ascontiguousarray(params["w_joined_packed"], dtype=np.float16),
        np.ascontiguousarray(params["b_joined_f32"], dtype=np.float32),
    ]
    names_types = [
        ("c_in", trt.PluginFieldType.INT32),
        ("c_out", trt.PluginFieldType.INT32),
        ("h_in", trt.PluginFieldType.INT32),
        ("w_in", trt.PluginFieldType.INT32),
        ("num_bands", trt.PluginFieldType.INT32),
        ("num_outputs", trt.PluginFieldType.INT32),
        ("has_in_leaky", trt.PluginFieldType.INT32),
        ("out0_has_leaky", trt.PluginFieldType.INT32),
        ("tile_mode", trt.PluginFieldType.INT32),
        ("alpha_in", trt.PluginFieldType.FLOAT32),
        ("alpha_up", trt.PluginFieldType.FLOAT32),
        ("alpha_out0", trt.PluginFieldType.FLOAT32),
        ("alpha_out1", trt.PluginFieldType.FLOAT32),
        ("w_deconv_packed", trt.PluginFieldType.FLOAT16),
        ("b_deconv", trt.PluginFieldType.FLOAT32),
        ("w_joined_packed", trt.PluginFieldType.FLOAT16),
        ("b_joined", trt.PluginFieldType.FLOAT32),
    ]
    fields = [
        trt.PluginField(name, arr, ftype)
        for (name, ftype), arr in zip(names_types, keepalive, strict=True)
    ]
    return trt.PluginFieldCollection(fields), keepalive


def apply_s2_plugin_surgery(
    network: trt.INetworkDefinition,
    onnx_model: onnx.ModelProto,
    *,
    bands_l2: int = 1,
    bands_l1: int = 1,
    tile_mode_l2: int = 48,
    tile_mode_l1: int = 52,
    dll_path: Path = PLUGIN_DLL,
) -> dict[str, trt.ILayer]:
    """Replace GridNet up14/04/15/05 + Add_11/13/15/17 subgraphs in `network` with S2 IPluginV3.

    Composable with S5 tail surgery: ends cleanly at `/Add_17_output_0`, leaving
    `/residual_model_tail/prefix/prefix.0/Conv` and all preceding residual/head layers intact.
    """
    creator = load_gridnet_up_plugin(dll_path)

    # Snapshot existing layers & tensor map before adding plugin layers.
    existing_layers = [network.get_layer(i) for i in range(network.num_layers)]
    tensors: dict[str, trt.ITensor] = {}
    for i in range(network.num_inputs):
        t = network.get_input(i)
        tensors[t.name] = t
    for layer in existing_layers:
        for oi in range(layer.num_outputs):
            t = layer.get_output(oi)
            if t is not None and t.name:
                tensors[t.name] = t

    rewired: dict[str, trt.ITensor] = {}
    added_layers: dict[str, trt.ILayer] = {}

    for spec in S2_BLOCKS:
        params = _extract_onnx_block_params(onnx_model, spec)
        num_bands = bands_l2 if spec.c_out == 128 else bands_l1
        tile_mode = tile_mode_l2 if spec.c_out == 128 else tile_mode_l1
        fc, keepalive = _make_plugin_fields(spec, params, num_bands=num_bands, tile_mode=tile_mode)
        plugin = creator.create_plugin(spec.name, fc, trt.TensorRTPhase.BUILD)
        del keepalive
        if plugin is None:
            raise RuntimeError(f"create_plugin returned None for {spec.name}")

        in_tensors = [
            rewired.get(spec.in0_tensor, tensors[spec.in0_tensor]),
            rewired.get(spec.in1_tensor, tensors[spec.in1_tensor]),
            rewired.get(spec.in2_tensor, tensors[spec.in2_tensor]),
        ]
        layer = network.add_plugin_v3(in_tensors, [], plugin)
        layer.name = spec.name
        out0 = layer.get_output(0)
        out0.name = f"{spec.name}_out0"
        rewired[spec.out0_tensor] = out0
        if spec.out1_tensor is not None:
            out1 = layer.get_output(1)
            out1.name = f"{spec.name}_out1"
            rewired[spec.out1_tensor] = out1
        added_layers[spec.name] = layer

    # Rewire every surviving downstream consumer in the pre-existing TRT graph.
    rewire_count = 0
    for layer in existing_layers:
        for ii in range(layer.num_inputs):
            inp = layer.get_input(ii)
            if inp is not None and inp.name in rewired:
                layer.set_input(ii, rewired[inp.name])
                rewire_count += 1

    if rewire_count == 0:
        raise RuntimeError("S2 surgery rewired 0 downstream consumers — check tensor names")
    return added_layers


def build_s2_plan(
    *,
    onnx_path: Path = JOINEDTAIL_ONNX,
    out_plan: Path = DEFAULT_PLAN_DIR / "fusion_phaseB_s2_1920x1088.plan",
    timing_cache_in: Path | None = None,
    timing_cache_out: Path | None = None,
    bands_l2: int = 1,
    bands_l1: int = 1,
    tile_mode_l2: int = 48,
    tile_mode_l1: int = 52,
    avg_timing_iterations: int = 8,
    workspace_mb: int = 2500,
    dll_path: Path = PLUGIN_DLL,
) -> bytes:
    """Build fusion_phaseB_s2_1920x1088.plan matching live opt3tile builder settings."""
    out_plan.parent.mkdir(parents=True, exist_ok=True)
    probe = out_plan.with_suffix(out_plan.suffix + ".tmp")
    probe.write_bytes(b"")
    probe.unlink(missing_ok=True)
    load_gridnet_up_plugin(dll_path)
    model = onnx.load(str(onnx_path))

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.SerializeToString()):
        raise RuntimeError([str(parser.get_error(i)) for i in range(parser.num_errors)])

    for i in range(network.num_inputs):
        t = network.get_input(i)
        if t.name != "input0":
            t.allowed_formats = 1 << int(trt.TensorFormat.HWC8)

    apply_s2_plugin_surgery(
        network,
        model,
        bands_l2=bands_l2,
        bands_l1=bands_l1,
        tile_mode_l2=tile_mode_l2,
        tile_mode_l1=tile_mode_l1,
        dll_path=dll_path,
    )

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    config.tiling_optimization_level = trt.TilingOptimizationLevel.FAST
    config.max_aux_streams = 0
    config.avg_timing_iterations = avg_timing_iterations
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

    if timing_cache_in is not None and timing_cache_in.is_file():
        cache = config.create_timing_cache(timing_cache_in.read_bytes())
        if not config.set_timing_cache(cache, False):
            raise RuntimeError(f"Timing cache rejected: {timing_cache_in}")
    else:
        cache = config.create_timing_cache(b"")
        config.set_timing_cache(cache, False)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    elapsed = time.perf_counter() - t0
    if plan is None:
        raise RuntimeError("TensorRT failed to build fusion_phaseB_s2 plan")
    plan_bytes = bytes(plan)

    out_plan.parent.mkdir(parents=True, exist_ok=True)
    out_plan.write_bytes(plan_bytes)
    if timing_cache_out is not None:
        timing_cache_out.parent.mkdir(parents=True, exist_ok=True)
        timing_cache_out.write_bytes(bytes(config.get_timing_cache().serialize()))
    print(
        f"Built {out_plan} ({len(plan_bytes)/1e6:.2f} MB) in {elapsed:.1f}s "
        f"[bands_l2={bands_l2}, bands_l1={bands_l1}, tile_mode_l2={tile_mode_l2}, tile_mode_l1={tile_mode_l1}]",
        flush=True,
    )
    return plan_bytes


# ============================================================================
# Standalone Verification & Benchmarking Utilities
# ============================================================================

def _load_standalone_lib(dll_path: Path = PLUGIN_DLL):
    lib = ctypes.CDLL(str(dll_path))
    lib.gridnet_up_init_standalone.argtypes = []
    lib.gridnet_up_init_standalone.restype = ctypes.c_int
    lib.gridnet_up_get_workspace_standalone.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.gridnet_up_get_workspace_standalone.restype = ctypes.c_size_t
    ptr = ctypes.c_void_p
    i32 = ctypes.c_int
    f32 = ctypes.c_float
    lib.gridnet_up_run_standalone.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
        i32, i32, i32, i32, i32, i32, i32, i32,
        f32, f32, f32, f32, i32, ptr,
    ]
    lib.gridnet_up_run_standalone.restype = i32
    rc = lib.gridnet_up_init_standalone()
    if rc != 0:
        raise RuntimeError(f"gridnet_up_init_standalone failed: {rc}")
    return lib


def query_gpu_telemetry() -> str:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=clocks.gr,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.sw_power_cap",
            "--format=csv,noheader",
        ],
        text=True,
    )
    return out.strip()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@torch.inference_mode()
def reference_block_fp32(
    up_in_nhwc: torch.Tensor,
    res_in_nhwc: torch.Tensor,
    skip_nhwc: torch.Tensor,
    params: dict,
    spec: S2BlockSpec,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact PyTorch FP32 reference for one S2 block (no TF32)."""
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    try:
        x_up = up_in_nhwc.permute(0, 3, 1, 2).float()
        x_res = res_in_nhwc.permute(0, 3, 1, 2).float()
        x_skip = skip_nhwc.permute(0, 3, 1, 2).float()

        if spec.in_leaky_node is not None:
            x_up = F.leaky_relu(x_up, negative_slope=params["alpha_in"])

        wd = torch.from_numpy(params["w_deconv_raw"].astype(np.float32)).cuda()
        bd = torch.from_numpy(params["b_deconv_raw"].astype(np.float32)).cuda()
        u = F.conv_transpose2d(x_up, wd, bd, stride=2, padding=1)
        u = F.leaky_relu(u, negative_slope=params["alpha_up"])

        cat = torch.cat([u, x_res], dim=1)
        wj = torch.from_numpy(params["w_joined_raw"].astype(np.float32)).cuda()
        bj = torch.from_numpy(params["b_joined_raw"].astype(np.float32)).cuda()
        y = F.conv2d(cat, wj, bj, stride=1, padding=1) + x_skip

        if spec.out0_leaky_node is not None:
            out0 = F.leaky_relu(y, negative_slope=params["alpha_out0"])
        else:
            out0 = y

        out1 = None
        if spec.out1_tensor is not None:
            out1 = F.leaky_relu(y, negative_slope=params["alpha_out1"])

        return out0.permute(0, 2, 3, 1).contiguous(), (
            out1.permute(0, 2, 3, 1).contiguous() if out1 is not None else None
        )
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32


@torch.inference_mode()
def verify_standalone(
    bands_l2: int = 1,
    bands_l1: int = 1,
    tile_mode_l2: int = 48,
    tile_mode_l1: int = 52,
) -> None:
    lib = _load_standalone_lib()
    model = onnx.load(str(JOINEDTAIL_ONNX))
    torch.manual_seed(1234)
    st = torch.cuda.Stream()

    print(f"=== Standalone S2 Accuracy & Seam Verification (GPU: {query_gpu_telemetry()}) ===", flush=True)
    for spec in S2_BLOCKS:
        params = _extract_onnx_block_params(model, spec)
        num_bands = bands_l2 if spec.c_out == 128 else bands_l1
        tile_mode = tile_mode_l2 if spec.c_out == 128 else tile_mode_l1
        h_out, w_out = spec.h_in * 2, spec.w_in * 2

        up_in = (torch.randn((1, spec.h_in, spec.w_in, spec.c_in), device="cuda", dtype=torch.float16) * 0.5).contiguous()
        res_in = (torch.randn((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16) * 0.5).contiguous()
        skip = (torch.randn((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16) * 0.5).contiguous()

        wd_gpu = torch.from_numpy(params["w_deconv_packed"]).cuda().contiguous()
        bd_gpu = torch.from_numpy(params["b_deconv_f32"]).cuda().contiguous()
        wj_gpu = torch.from_numpy(params["w_joined_packed"]).cuda().contiguous()
        bj_gpu = torch.from_numpy(params["b_joined_f32"]).cuda().contiguous()

        ws_bytes = lib.gridnet_up_get_workspace_standalone(spec.c_out, spec.h_in, spec.w_in, num_bands, tile_mode)
        ws = torch.empty((ws_bytes,), device="cuda", dtype=torch.uint8)
        out0 = torch.empty((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16)
        out1 = (
            torch.empty((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16)
            if spec.out1_tensor is not None
            else None
        )

        # Also compare num_bands vs 1-band full-frame (must be 0.0 bit-identical at every seam!)
        ws_full_bytes = lib.gridnet_up_get_workspace_standalone(spec.c_out, spec.h_in, spec.w_in, 1, tile_mode)
        ws_full = torch.empty((ws_full_bytes,), device="cuda", dtype=torch.uint8)
        out0_full = torch.empty_like(out0)
        out1_full = torch.empty_like(out1) if out1 is not None else None
        rows_per_band = ((spec.h_in + num_bands - 1) // num_bands) * 2

        def run_once(nb, w_buf, o0, o1):
            rc = lib.gridnet_up_run_standalone(
                up_in.data_ptr(), res_in.data_ptr(), skip.data_ptr(),
                wd_gpu.data_ptr(), bd_gpu.data_ptr(),
                wj_gpu.data_ptr(), bj_gpu.data_ptr(),
                w_buf.data_ptr(), o0.data_ptr(), o1.data_ptr() if o1 is not None else 0,
                spec.c_in, spec.c_out, spec.h_in, spec.w_in,
                nb, 2 if o1 is not None else 1,
                1 if spec.in_leaky_node is not None else 0,
                1 if spec.out0_leaky_node is not None else 0,
                params["alpha_in"], params["alpha_up"],
                params["alpha_out0"], params["alpha_out1"],
                tile_mode, st.cuda_stream,
            )
            assert rc == 0, f"Kernel error {rc}"

        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            run_once(num_bands, ws, out0, out1)
            run_once(1, ws_full, out0_full, out1_full)

            # Also test CUDA graph capture + replay!
            out0_graph = torch.empty_like(out0)
            out1_graph = torch.empty_like(out1) if out1 is not None else None
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=st):
                run_once(num_bands, ws, out0_graph, out1_graph)
            g.replay()
        torch.cuda.synchronize()

        ref0, ref1 = reference_block_fp32(up_in, res_in, skip, params, spec)
        diff0 = (out0.float() - ref0).abs()
        seam_rows = sorted({
            r
            for b in range(1, num_bands)
            for r in (b * rows_per_band - 1, b * rows_per_band)
            if 0 <= r < h_out
        })
        border_rows = [0, h_out - 1]
        seam_max = float(diff0[:, seam_rows, :, :].max()) if seam_rows else 0.0
        border_max = float(max(diff0[:, border_rows, :, :].max(), diff0[:, :, [0, w_out - 1], :].max()))
        band_vs_full = float((out0 - out0_full).abs().max())
        graph_vs_eager = float((out0 - out0_graph).abs().max())
        psnr0 = float(-10.0 * torch.log10((out0.float() - ref0).square().mean().clamp(min=1e-12)))

        msg = (
            f"  [{spec.name}] b={num_bands} tm={tile_mode} | "
            f"out0 vs FP32: MAE={float(diff0.mean()):.3e} max={float(diff0.max()):.3e} "
            f"PSNR={psnr0:.2f}dB seam_max={seam_max:.3e} border_max={border_max:.3e} | "
            f"band_vs_1band_max={band_vs_full:.1e} graph_vs_eager={graph_vs_eager:.1e}"
        )
        if out1 is not None and ref1 is not None:
            diff1 = (out1.float() - ref1).abs()
            b1_full = float((out1 - out1_full).abs().max())
            msg += f" | out1: MAE={float(diff1.mean()):.3e} max={float(diff1.max()):.3e} band_vs_1b={b1_full:.1e}"
        print(msg, flush=True)
        assert band_vs_full == 0.0, f"NON-ZERO BAND SEAM DIFF in {spec.name}: {band_vs_full}"
        assert graph_vs_eager == 0.0, f"NON-ZERO GRAPH DIFF in {spec.name}: {graph_vs_eager}"


@torch.inference_mode()
def bench_standalone(warmup: int = 40, iters: int = 120) -> None:
    lib = _load_standalone_lib()
    model = onnx.load(str(JOINEDTAIL_ONNX))
    torch.manual_seed(42)

    print(f"=== Standalone S2 CUDA-Graph Sweep (GPU: {query_gpu_telemetry()}) ===", flush=True)
    # Prepare tensors for all 4 blocks
    prepared = []
    for spec in S2_BLOCKS:
        params = _extract_onnx_block_params(model, spec)
        h_out, w_out = spec.h_in * 2, spec.w_in * 2
        prepared.append((
            spec,
            params,
            torch.randn((1, spec.h_in, spec.w_in, spec.c_in), device="cuda", dtype=torch.float16).contiguous(),
            torch.randn((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16).contiguous(),
            torch.randn((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16).contiguous(),
            torch.from_numpy(params["w_deconv_packed"]).cuda().contiguous(),
            torch.from_numpy(params["b_deconv_f32"]).cuda().contiguous(),
            torch.from_numpy(params["w_joined_packed"]).cuda().contiguous(),
            torch.from_numpy(params["b_joined_f32"]).cuda().contiguous(),
            torch.empty((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16),
            torch.empty((1, h_out, w_out, spec.c_out), device="cuda", dtype=torch.float16)
            if spec.out1_tensor is not None
            else None,
        ))
    ws = torch.empty((192 * 1024 * 1024,), device="cuda", dtype=torch.uint8)

    def time_block(idx: int, num_bands: int, tile_mode: int) -> float:
        spec, params, up_in, res_in, skip, wd, bd, wj, bj, o0, o1 = prepared[idx]
        need_ws = lib.gridnet_up_get_workspace_standalone(spec.c_out, spec.h_in, spec.w_in, num_bands, tile_mode)
        assert need_ws <= ws.numel(), f"Workspace {need_ws} > {ws.numel()}"
        st = torch.cuda.Stream()
        with torch.cuda.stream(st):
            for _ in range(5):
                rc = lib.gridnet_up_run_standalone(
                    up_in.data_ptr(), res_in.data_ptr(), skip.data_ptr(),
                    wd.data_ptr(), bd.data_ptr(), wj.data_ptr(), bj.data_ptr(),
                    ws.data_ptr(), o0.data_ptr(), o1.data_ptr() if o1 is not None else 0,
                    spec.c_in, spec.c_out, spec.h_in, spec.w_in,
                    num_bands, 2 if o1 is not None else 1,
                    1 if spec.in_leaky_node is not None else 0,
                    1 if spec.out0_leaky_node is not None else 0,
                    params["alpha_in"], params["alpha_up"],
                    params["alpha_out0"], params["alpha_out1"],
                    tile_mode, st.cuda_stream,
                )
                assert rc == 0
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=st):
                lib.gridnet_up_run_standalone(
                    up_in.data_ptr(), res_in.data_ptr(), skip.data_ptr(),
                    wd.data_ptr(), bd.data_ptr(), wj.data_ptr(), bj.data_ptr(),
                    ws.data_ptr(), o0.data_ptr(), o1.data_ptr() if o1 is not None else 0,
                    spec.c_in, spec.c_out, spec.h_in, spec.w_in,
                    num_bands, 2 if o1 is not None else 1,
                    1 if spec.in_leaky_node is not None else 0,
                    1 if spec.out0_leaky_node is not None else 0,
                    params["alpha_in"], params["alpha_up"],
                    params["alpha_out0"], params["alpha_out1"],
                    tile_mode, st.cuda_stream,
                )
            for _ in range(warmup):
                g.replay()
            st.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(st)
            for _ in range(iters):
                g.replay()
            e1.record(st)
            st.synchronize()
            return e0.elapsed_time(e1) / iters

    print("  --- Stage 1 (Deconv 2D-Tiled 4-Warp) Tile Sweep ---", flush=True)
    for s1 in (0, 1, 2):
        t_l2_0 = time_block(0, 1, (1 << 8) | (s1 << 4))
        t_l2_2 = time_block(2, 1, (1 << 8) | (s1 << 4))
        t_l1_1 = time_block(1, 2, (1 << 8) | (s1 << 4))
        t_l1_3 = time_block(3, 2, (1 << 8) | (s1 << 4))
        print(
            f"  S1 mode={s1}: up14={t_l2_0:.4f} ({25.67/t_l2_0:.1f}TF), up15={t_l2_2:.4f} | "
            f"up04(b2)={t_l1_1:.4f} ({34.23/t_l1_1:.1f}TF), up05(b2)={t_l1_3:.4f} | "
            f"4xDeconv={t_l2_0+t_l2_2+t_l1_1+t_l1_3:.4f} ms",
            flush=True,
        )

    print("  --- Stage 2 (Joined 3x3 2D-Tiled cc-Outer 4-Warp) Tile Sweep ---", flush=True)
    for s2_l2 in (0, 1, 2):
        t_a11 = time_block(0, 1, (2 << 8) | s2_l2)
        t_a15 = time_block(2, 1, (2 << 8) | s2_l2)
        print(
            f"  S2 L2 mode={s2_l2} (b=1): Add11={t_a11:.4f} ({77.01/t_a11:.1f}TF), "
            f"Add15={t_a15:.4f} ({77.01/t_a15:.1f}TF) | sum={t_a11+t_a15:.4f} ms",
            flush=True,
        )
    for s2_l1 in (0, 1, 2, 3):
        t_a13 = time_block(1, 2, (2 << 8) | s2_l1)
        t_a17 = time_block(3, 2, (2 << 8) | s2_l1)
        print(
            f"  S2 L1 mode={s2_l1} (b=2): Add13={t_a13:.4f} ({77.01/t_a13:.1f}TF), "
            f"Add17={t_a17:.4f} ({77.01/t_a17:.1f}TF) | sum={t_a13+t_a17:.4f} ms",
            flush=True,
        )

    print("  --- Combined Fused Band Sweep ---", flush=True)
    for b_l2 in (1, 2):
        for s1 in (0, 1, 2):
            for s2_l2 in (0, 1, 2):
                tm = (s1 << 4) | s2_l2
                t0 = time_block(0, b_l2, tm)
                t2 = time_block(2, b_l2, tm)
                print(f"  L2 b={b_l2} s1={s1} s2={s2_l2}: up14+Add11={t0:.4f}, up15+Add15={t2:.4f} (sum={t0+t2:.4f} ms)", flush=True)
    for b_l1 in (1, 2, 4):
        for s1 in (0, 1, 2):
            for s2_l1 in (0, 1, 2, 3):
                tm = (s1 << 4) | s2_l1
                t1 = time_block(1, b_l1, tm)
                t3 = time_block(3, b_l1, tm)
                print(f"  L1 b={b_l1} s1={s1} s2={s2_l1}: up04+Add13={t1:.4f}, up05+Add17={t3:.4f} (sum={t1+t3:.4f} ms)", flush=True)
    print(f"End telemetry: {query_gpu_telemetry()}", flush=True)


class _ListProfiler(trt.IProfiler):
    def __init__(self):
        super().__init__()
        self.totals: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def report_layer_time(self, layer_name: str, ms: float):
        self.totals[layer_name] = self.totals.get(layer_name, 0.0) + ms
        self.counts[layer_name] = self.counts.get(layer_name, 0) + 1


class _PlanRunner:
    def __init__(self, plan_bytes: bytes):
        load_gridnet_up_plugin()
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.rt = trt.Runtime(self.logger)
        self.engine = self.rt.deserialize_cuda_engine(plan_bytes)
        if self.engine is None:
            raise RuntimeError("Failed to deserialize TensorRT plan")
        self.ctx = self.engine.create_execution_context()
        self.ins = []
        self.outs = []
        for n in self.engine:
            shape = tuple(self.engine.get_tensor_shape(n))
            fmt = (
                torch.channels_last
                if self.engine.get_tensor_format(n) == trt.TensorFormat.HWC8
                else torch.contiguous_format
            )
            entry = (n, shape, fmt)
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                self.ins.append(entry)
            else:
                self.outs.append(entry)

    def run(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        st = torch.cuda.current_stream()
        outs = {}
        for n, shape, fmt in self.ins:
            t = inputs[n]
            assert tuple(t.shape) == shape and t.is_contiguous(memory_format=fmt)
            self.ctx.set_tensor_address(n, t.data_ptr())
        for n, shape, fmt in self.outs:
            t = torch.empty(shape, device="cuda", dtype=torch.float16, memory_format=fmt)
            outs[n] = t
            self.ctx.set_tensor_address(n, t.data_ptr())
        assert self.ctx.execute_async_v3(st.cuda_stream)
        return outs

    def profile_layers(self, inputs: dict[str, torch.Tensor], warmup: int = 10, iters: int = 30) -> dict[str, float]:
        st = torch.cuda.current_stream()
        pctx = self.engine.create_execution_context()
        outs = {}
        for n, _, _ in self.ins:
            pctx.set_tensor_address(n, inputs[n].data_ptr())
        for n, shape, fmt in self.outs:
            t = torch.empty(shape, device="cuda", dtype=torch.float16, memory_format=fmt)
            outs[n] = t
            pctx.set_tensor_address(n, t.data_ptr())
        for _ in range(warmup):
            assert pctx.execute_async_v3(st.cuda_stream)
        torch.cuda.synchronize()
        prof = _ListProfiler()
        pctx.profiler = prof
        for _ in range(iters):
            assert pctx.execute_async_v3(st.cuda_stream)
        torch.cuda.synchronize()
        del pctx
        return {k: v / prof.counts[k] for k, v in prof.totals.items()}

    def bench_graph_ms(self, inputs: dict[str, torch.Tensor], warmup: int = 40, iters: int = 150) -> float:
        st = torch.cuda.Stream()
        with torch.cuda.stream(st):
            outs = {}
            for n, _, _ in self.ins:
                self.ctx.set_tensor_address(n, inputs[n].data_ptr())
            for n, shape, fmt in self.outs:
                t = torch.empty(shape, device="cuda", dtype=torch.float16, memory_format=fmt)
                outs[n] = t
                self.ctx.set_tensor_address(n, t.data_ptr())
            for _ in range(5):
                assert self.ctx.execute_async_v3(st.cuda_stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=st):
                assert self.ctx.execute_async_v3(st.cuda_stream)
            for _ in range(warmup):
                g.replay()
            st.synchronize()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record(st)
            for _ in range(iters):
                g.replay()
            e1.record(st)
            st.synchronize()
            return e0.elapsed_time(e1) / iters


@torch.inference_mode()
def verify_and_bench_plan(
    s2_plan_path: Path,
    *,
    live_plan_path: Path | None = None,
    warmup: int = 40,
    iters: int = 150,
    json_out: Path | None = None,
) -> dict:
    if live_plan_path is None:
        dev = torch.cuda.get_device_name().replace(" ", "_")
        live_plan_path = (
            LIVE_PKG / "models" / "realtime_v1" / f"{dev}_trt{trt.__version__}" / "fusion_native_kernel_1920x1088.plan"
        )

    s2_bytes = s2_plan_path.read_bytes()
    live_bytes = live_plan_path.read_bytes()
    live_r = _PlanRunner(live_bytes)
    s2_r = _PlanRunner(s2_bytes)

    # EngineInspector check on Live and S2 plans
    live_insp = live_r.engine.create_engine_inspector()
    live_info = json.loads(live_insp.get_engine_information(trt.LayerInformationFormat.JSON))
    live_layers = live_info.get("Layers", [])
    live_reformats = [l["Name"] for l in live_layers if l.get("LayerType") == "Reformat"]

    insp = s2_r.engine.create_engine_inspector()
    s2_info = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
    s2_layers = s2_info.get("Layers", [])
    bad_layers = [
        l["Name"]
        for l in s2_layers
        if any(k in l.get("Name", "") for k in ("upsample_model_", "Add_11", "Add_13", "Add_15", "Add_17"))
        and l.get("LayerType") != "PluginV3"
    ]
    plugin_layers = [l["Name"] for l in s2_layers if l.get("LayerType") == "PluginV3"]
    all_s2_reformats = [l["Name"] for l in s2_layers if l.get("LayerType") == "Reformat"]
    s2_reformats = [
        name
        for name in all_s2_reformats
        if any(k in name for k in ("s2_", "upsample_", "Add_11", "Add_13", "Add_15", "Add_17", "joined"))
    ]
    print(f"\n=== S2 EngineInspector (live={len(live_layers)} -> s2={len(s2_layers)} layers) ===", flush=True)
    print(f"  PluginV3 layers ({len(plugin_layers)}): {plugin_layers}", flush=True)
    print(f"  Unexpected remaining up/Add layers ({len(bad_layers)}): {bad_layers}", flush=True)
    print(f"  All Reformat layers: live={len(live_reformats)} -> s2={len(all_s2_reformats)} ({all_s2_reformats})", flush=True)
    print(f"  Reformat/Copy layers touching S2 ({len(s2_reformats)}): {s2_reformats}", flush=True)

    # Realistic GridNet inputs + exact Stock FP32 GridNet gold comparison
    sys.path.insert(0, str(LIVE_PKG.parent))
    from vsgmfss_fortuna.FusionNet_b import GridNet
    from vsgmfss_fortuna.realtime.build import native_activations

    slopes = json.loads(
        (live_plan_path.parent / "fusion_native_heads_1920x1088.json").read_text(encoding="utf8")
    )
    torch.manual_seed(77)
    raw0 = torch.rand((1, 12, 544, 960), device="cuda", dtype=torch.float16)
    raw1 = torch.randn((1, 128, 544, 960), device="cuda", dtype=torch.float16) * 0.2
    raw2 = torch.randn((1, 256, 272, 480), device="cuda", dtype=torch.float16) * 0.2
    raw3 = torch.randn((1, 384, 136, 240), device="cuda", dtype=torch.float16) * 0.2

    gold_m = GridNet().eval()
    gold_m.load_state_dict(
        torch.load(LIVE_PKG / "models" / "fusionnet_base.pkl", map_location="cpu", weights_only=True)
    )
    native_activations(gold_m)
    gold_m = gold_m.cuda().to(memory_format=torch.channels_last)
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    gold_out = gold_m(
        raw0.float().contiguous(memory_format=torch.channels_last),
        raw1.float().contiguous(memory_format=torch.channels_last),
        raw2.float().contiguous(memory_format=torch.channels_last),
        raw3.float().contiguous(memory_format=torch.channels_last),
    )
    torch.backends.cudnn.allow_tf32 = prev_tf32
    del gold_m

    ins = {
        "input0": raw0.contiguous(),
        "input1": F.leaky_relu(raw1, slopes["input1"]).contiguous(memory_format=torch.channels_last),
        "input2": F.leaky_relu(raw2, slopes["input2"]).contiguous(memory_format=torch.channels_last),
        "input3": F.leaky_relu(raw3, slopes["input3"]).contiguous(memory_format=torch.channels_last),
    }

    live_out = live_r.run(ins)["image"].float()
    s2_out = s2_r.run(ins)["image"].float()
    torch.cuda.synchronize()

    # Mutated-input full-plan CUDA-graph replay vs eager exactness check
    st_g = torch.cuda.Stream()
    g_ins = {k: v.clone() for k, v in ins.items()}
    g_out_buf = torch.empty_like(s2_out, dtype=torch.float16)
    st_g.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st_g):
        for n, _, _ in s2_r.ins:
            s2_r.ctx.set_tensor_address(n, g_ins[n].data_ptr())
        s2_r.ctx.set_tensor_address("image", g_out_buf.data_ptr())
        assert s2_r.ctx.execute_async_v3(st_g.cuda_stream)
        g_plan = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_plan, stream=st_g):
            assert s2_r.ctx.execute_async_v3(st_g.cuda_stream)
        # Mutate inputs in-place and replay graph vs fresh eager run
        for k in g_ins:
            g_ins[k].mul_(0.75).add_(0.05)
        g_plan.replay()
    torch.cuda.synchronize()
    eager_mut = s2_r.run(g_ins)["image"]
    torch.cuda.synchronize()
    plan_graph_diff = float((g_out_buf - eager_mut).abs().max())
    print(f"  Full-plan mutated CUDA-graph vs eager max_abs: {plan_graph_diff:.1e}", flush=True)
    assert plan_graph_diff == 0.0, f"Full-plan CUDA-graph replay mismatch: {plan_graph_diff}"

    d_live_gold = (live_out - gold_out).abs()
    d_s2_gold = (s2_out - gold_out).abs()
    d_s2_live = (s2_out - live_out).abs()

    psnr_live_gold = float(-10.0 * torch.log10(d_live_gold.square().mean().clamp(min=1e-12)))
    psnr_s2_gold = float(-10.0 * torch.log10(d_s2_gold.square().mean().clamp(min=1e-12)))
    psnr_s2_live = float(-10.0 * torch.log10(d_s2_live.square().mean().clamp(min=1e-12)))

    # Check seam rows in 1088p output (2x of 544p seams: 136->272, 272->544, 408->816, etc.)
    seam_y_1088 = [y for r in (68, 136, 204, 272, 340, 408, 476) for y in (2 * r - 2, 2 * r - 1, 2 * r, 2 * r + 1)]
    seam_err_s2_gold = float(d_s2_gold[:, :, seam_y_1088, :].max())
    seam_err_live_gold = float(d_live_gold[:, :, seam_y_1088, :].max())

    print("\n=== Full GridNet Numerical Parity ===", flush=True)
    print(f"  live vs FP32 gold: PSNR={psnr_live_gold:.3f} dB, MAE={float(d_live_gold.mean()):.3e}, max={float(d_live_gold.max()):.3e}, seam_max={seam_err_live_gold:.3e}", flush=True)
    print(f"  S2   vs FP32 gold: PSNR={psnr_s2_gold:.3f} dB, MAE={float(d_s2_gold.mean()):.3e}, max={float(d_s2_gold.max()):.3e}, seam_max={seam_err_s2_gold:.3e}", flush=True)
    print(f"  S2   vs live     : PSNR={psnr_s2_live:.3f} dB, MAE={float(d_s2_live.mean()):.3e}, max={float(d_s2_live.max()):.3e}", flush=True)

    # Per-layer IProfiler breakdown
    live_prof = live_r.profile_layers(ins)
    s2_prof = s2_r.profile_layers(ins)

    def _is_live_s2_target(k: str) -> bool:
        if "residual_model_24.3" in k or "residual_model_25.3" in k:
            return False
        return any(
            t in k
            for t in (
                "upsample_model_",
                "Add_11",
                "Add_13",
                "Add_15",
                "Add_17",
                "residual_model_15.0/LeakyRelu",
                "residual_model_05.0/LeakyRelu",
            )
        )

    live_target_ms = sum(v for k, v in live_prof.items() if _is_live_s2_target(k))
    live_body_ms = sum(v for k, v in live_prof.items() if not _is_live_s2_target(k))
    s2_plugin_ms = sum(v for k, v in s2_prof.items() if k.startswith("s2_"))
    s2_body_ms = sum(v for k, v in s2_prof.items() if not k.startswith("s2_"))

    print("\n=== Per-Layer IProfiler Comparison ===", flush=True)
    print(f"  Live target (up04/05/14/15 + PWN + Add_11/13/15/17): {live_target_ms:.4f} ms", flush=True)
    print(f"  S2   plugins (4 x GridNetUpJoinedFused):             {s2_plugin_ms:.4f} ms  (delta {s2_plugin_ms - live_target_ms:+.4f} ms)", flush=True)
    for k, v in s2_prof.items():
        if k.startswith("s2_"):
            print(f"    {k}: {v:.4f} ms", flush=True)
    print(f"  Live non-S2 body + tail:                             {live_body_ms:.4f} ms", flush=True)
    print(f"  S2   non-S2 body + tail (tactic drift check!):       {s2_body_ms:.4f} ms  (drift {s2_body_ms - live_body_ms:+.4f} ms)", flush=True)
    # Print top per-layer body tactic diffs
    common_keys = [k for k in live_prof if k in s2_prof and not k.startswith("s2_") and not _is_live_s2_target(k)]
    drifts = sorted(((s2_prof[k] - live_prof[k], k) for k in common_keys), key=lambda x: abs(x[0]), reverse=True)
    for dm, k in drifts[:8]:
        if abs(dm) >= 0.01:
            print(f"    drift {dm:+.4f} ms ({live_prof[k]:.4f} -> {s2_prof[k]:.4f}): {k}", flush=True)

    # Interleaved A/B/B/A CUDA-graph timing
    t_telem_pre = query_gpu_telemetry()
    a1 = live_r.bench_graph_ms(ins, warmup=warmup, iters=iters)
    b1 = s2_r.bench_graph_ms(ins, warmup=warmup, iters=iters)
    b2 = s2_r.bench_graph_ms(ins, warmup=warmup, iters=iters)
    a2 = live_r.bench_graph_ms(ins, warmup=warmup, iters=iters)
    t_telem_post = query_gpu_telemetry()

    live_ms = 0.5 * (a1 + a2)
    s2_ms = 0.5 * (b1 + b2)
    delta_ms = s2_ms - live_ms
    print("\n=== Full End-to-End CUDA-Graph A/B/B/A ===", flush=True)
    print(f"  Live fusion_native_kernel: {live_ms:.4f} ms ({a1:.4f}, {a2:.4f})", flush=True)
    print(f"  S2   fusion_phaseB_s2:     {s2_ms:.4f} ms ({b1:.4f}, {b2:.4f})", flush=True)
    print(f"  NET DELTA:                 {delta_ms:+.4f} ms/pair", flush=True)
    print(f"  GPU telemetry pre={t_telem_pre} | post={t_telem_post}", flush=True)

    result = {
        "plan_path": str(s2_plan_path),
        "plan_bytes": len(s2_bytes),
        "plan_sha256": sha256_bytes(s2_bytes),
        "dll_sha256": sha256_bytes(PLUGIN_DLL.read_bytes()),
        "num_layers": len(s2_layers),
        "plugin_layers": plugin_layers,
        "bad_layers": bad_layers,
        "accuracy": {
            "psnr_live_vs_fp32": psnr_live_gold,
            "psnr_s2_vs_fp32": psnr_s2_gold,
            "psnr_s2_vs_live": psnr_s2_live,
            "mae_s2_vs_fp32": float(d_s2_gold.mean()),
            "max_s2_vs_fp32": float(d_s2_gold.max()),
            "seam_max_s2_vs_fp32": seam_err_s2_gold,
            "seam_max_live_vs_fp32": seam_err_live_gold,
        },
        "iprofiler": {
            "live_target_ms": live_target_ms,
            "s2_plugin_ms": s2_plugin_ms,
            "plugin_delta_ms": s2_plugin_ms - live_target_ms,
            "live_body_ms": live_body_ms,
            "s2_body_ms": s2_body_ms,
            "body_drift_ms": s2_body_ms - live_body_ms,
            "s2_plugins": {k: v for k, v in s2_prof.items() if k.startswith("s2_")},
            "live_layers": live_prof,
            "s2_layers": s2_prof,
        },
        "graph_abba": {
            "live_a1_ms": a1,
            "live_a2_ms": a2,
            "live_mean_ms": live_ms,
            "s2_b1_ms": b1,
            "s2_b2_ms": b2,
            "s2_mean_ms": s2_ms,
            "delta_ms": delta_ms,
            "telemetry_pre": t_telem_pre,
            "telemetry_post": t_telem_post,
        },
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(result, indent=2), encoding="utf8")
        print(f"Saved report -> {json_out}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-standalone", action="store_true")
    ap.add_argument("--bench-standalone", action="store_true")
    ap.add_argument("--build-plan", action="store_true")
    ap.add_argument("--verify-plan", action="store_true")
    ap.add_argument("--bands-l2", type=int, default=1)
    ap.add_argument("--bands-l1", type=int, default=1)
    ap.add_argument("--tile-mode-l2", type=int, default=48)
    ap.add_argument("--tile-mode-l1", type=int, default=52)
    ap.add_argument("--avg-timing", type=int, default=8)
    ap.add_argument("--out-plan", type=Path, default=DEFAULT_PLAN_DIR / "fusion_phaseB_s2_1920x1088.plan")
    ap.add_argument("--timing-cache-in", type=Path, default=None)
    ap.add_argument("--timing-cache-out", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    if args.verify_standalone:
        verify_standalone(args.bands_l2, args.bands_l1, args.tile_mode_l2, args.tile_mode_l1)
    if args.bench_standalone:
        bench_standalone()
    if args.build_plan:
        build_s2_plan(
            out_plan=args.out_plan,
            timing_cache_in=args.timing_cache_in,
            timing_cache_out=args.timing_cache_out,
            bands_l2=args.bands_l2,
            bands_l1=args.bands_l1,
            tile_mode_l2=args.tile_mode_l2,
            tile_mode_l1=args.tile_mode_l1,
            avg_timing_iterations=args.avg_timing,
        )
    if args.verify_plan:
        verify_and_bench_plan(args.out_plan, json_out=args.json_out)


if __name__ == "__main__":
    main()
