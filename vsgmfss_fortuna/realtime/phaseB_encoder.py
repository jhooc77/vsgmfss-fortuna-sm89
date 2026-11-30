"""Phase B S4: NHWC (HWC8) FP32-acc 2D-Halo Conv3x3 + InstanceNorm2d IPluginV3 GMFlow encoder.

Eliminates:
  - All 28 backbone NCHW<->HWC8 Reformat kernels around Myelin InstanceNorm2d (31 -> 1 Reformat).
  - All 13 slow Myelin InstanceNorm2d + 10 __myl_Move kernels (replaced by SM89 HWC8
    shifted Chan-Welford FP32-acc InstanceNorm2d+ReLU[+Add+ReLU] IPluginV3 layers, with
    IN Pass-1 stats fused directly into the 9 stride=1 3x3 conv epilogues).
  - All 12 legacy sm75_xmma stride=1 3x3 convs (replaced by SM89 2D-halo cp.async +
    ldmatrix + mma.m16n8k16 strict FP32-acc 3x3 conv IPluginV3 — ~+6.2 dB over live TRT).
  - Redundant trident_conv/Conv_1 (proven bit-exact coarse === fine[:, :, ::2, ::2])
    and both output Transpose/Reformat kernels (fine is output directly in HWC8).

Exact 5-line integration hook for realtime/folded_flow.py (after super().__init__):
    from .phaseB_encoder import PhaseBBackbone
    phaseb_enc = Path(directory) / "encoder1_phaseB_nhwc.plan"
    if phaseb_enc.is_file():
        self.model.backbone = PhaseBBackbone(1, plan_path=phaseb_enc, device=device)
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DEFAULT_DLL = ROOT / "encoder_in_plugin.dll"
DEFAULT_STAGED_PLAN = (
    ROOT.parent / "models" / "realtime_v1" / "encoder1_phaseB_nhwc.plan"
)

IN_MODE_RELU = 0
IN_MODE_RELU_ADD_RELU = 1
IN_MODE_DUAL_IN_RELU_ADD_RELU = 2

_PLUGIN_LOCK = threading.Lock()
_PLUGIN_HANDLES: list[object] = []
_CTYPES_CACHE: dict[Path, ctypes.CDLL] = {}


def load_encoder_in_plugin(dll_path: str | Path | None = None) -> None:
    """Idempotently load and register the EncoderInstanceNormNHWC IPluginV3 DLL."""
    path = Path(dll_path) if dll_path is not None else DEFAULT_DLL
    if not path.is_file():
        raise FileNotFoundError(f"Missing encoder IPluginV3 DLL: {path}")
    with _PLUGIN_LOCK:
        reg = trt.get_plugin_registry()
        if reg.get_creator("EncoderInstanceNormNHWC", "1", "") is not None:
            return
        handle = reg.load_library(str(path.resolve()))
        if handle is None:
            # Re-check in case another call registered concurrently.
            if reg.get_creator("EncoderInstanceNormNHWC", "1", "") is None:
                raise RuntimeError(f"TensorRT failed to load plugin library: {path}")
            return
        _PLUGIN_HANDLES.append(handle)


def load_encoder_in_ctypes(dll_path: str | Path | None = None) -> ctypes.CDLL:
    """Load encoder_in_plugin.dll via ctypes for direct CUDA kernel unit tests."""
    path = (Path(dll_path) if dll_path is not None else DEFAULT_DLL).resolve()
    with _PLUGIN_LOCK:
        lib = _CTYPES_CACHE.get(path)
        if lib is not None:
            return lib
        lib = ctypes.CDLL(str(path))
        i32, f32, ptr = ctypes.c_int32, ctypes.c_float, ctypes.c_void_p
        lib.in_nhwc_workspace_bytes.argtypes = [i32, i32, i32, i32, i32]
        lib.in_nhwc_workspace_bytes.restype = ctypes.c_size_t
        lib.launch_in_nhwc_fp16.argtypes = [
            ptr, ptr, ptr, ptr, i32, i32, i32, i32, i32, f32, ptr
        ]
        lib.launch_in_nhwc_fp16.restype = i32
        lib.launch_nhwc3_to_hwc8_fp16.argtypes = [ptr, ptr, i32, i32, i32, ptr]
        lib.launch_nhwc3_to_hwc8_fp16.restype = i32
        lib.launch_sm89_conv3x3_fp16.argtypes = [
            ptr, ptr, ptr, i32, i32, i32, i32, i32, i32, i32, ptr
        ]
        lib.launch_sm89_conv3x3_fp16.restype = i32
        lib.conv3x3_fused_workspace_bytes.argtypes = [i32, i32, i32, i32, i32]
        lib.conv3x3_fused_workspace_bytes.restype = ctypes.c_size_t
        lib.launch_sm89_conv3x3_fused_fp16.argtypes = [
            ptr, ptr, ptr, ptr, ptr, i32, i32, i32, i32, i32, i32, i32, f32, i32, ptr
        ]
        lib.launch_sm89_conv3x3_fused_fp16.restype = i32
        _CTYPES_CACHE[path] = lib
        return lib


def pack_conv3x3_weight(weight: torch.Tensor) -> np.ndarray:
    """Pack [Co, Ci, 3, 3] conv weights into [(Ci//32)*9, Co, 32] FP16 for V6 halo SM89 plugin."""
    co, ci, kh, kw = weight.shape
    if kh != 3 or kw != 3 or (ci % 32) != 0 or co not in (64, 96, 128):
        raise ValueError(f"Unsupported conv3x3 weight shape for SM89 plugin: {tuple(weight.shape)}")
    w = (
        weight.detach()
        .to(device="cpu", dtype=torch.float16)
        .reshape(co, ci // 32, 32, 3, 3)
        .permute(1, 3, 4, 0, 2)
        .reshape((ci // 32) * 9, co, 32)
        .contiguous()
    )
    return np.ascontiguousarray(w.numpy(), dtype=np.float16)


def _use_sm89_for_layer(use_sm89_conv3x3: bool | set[str] | tuple[str, ...], name: str) -> bool:
    if isinstance(use_sm89_conv3x3, bool):
        return use_sm89_conv3x3
    return any(name == p or name.startswith(p) for p in use_sm89_conv3x3)


def _add_sm89_conv3x3(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    weights: dict[str, torch.Tensor],
    prefix: str,
    *,
    stride: int,
    in_mode: int = -1,
    skip: trt.ITensor | None = None,
    eps: float = 1e-5,
    keep_alive: list[np.ndarray],
    used_keys: set[str],
    name: str,
) -> trt.ITensor:
    w_key = f"{prefix}.weight"
    if w_key not in weights:
        raise KeyError(f"Missing weight {w_key}")
    used_keys.add(w_key)
    w_packed = pack_conv3x3_weight(weights[w_key])
    keep_alive.append(w_packed)
    co = int(weights[w_key].shape[0])

    c_layer = network.add_constant(w_packed.shape, trt.Weights(w_packed))
    if c_layer is None:
        raise RuntimeError(f"Failed to add weight constant for {name}")
    c_layer.name = f"{name}/w_packed"
    w_tensor = c_layer.get_output(0)
    w_tensor.name = f"{name}/w_packed_out"

    reg = trt.get_plugin_registry()
    creator = reg.get_creator("EncoderSM89Conv3x3NHWC", "1", "")
    if creator is None:
        raise RuntimeError("EncoderSM89Conv3x3NHWC creator not registered")
    co_arr = np.array([co], dtype=np.int32)
    stride_arr = np.array([stride], dtype=np.int32)
    in_mode_arr = np.array([in_mode], dtype=np.int32)
    eps_arr = np.array([eps], dtype=np.float32)
    fc = trt.PluginFieldCollection(
        [
            trt.PluginField("co", co_arr, trt.PluginFieldType.INT32),
            trt.PluginField("stride", stride_arr, trt.PluginFieldType.INT32),
            trt.PluginField("in_mode", in_mode_arr, trt.PluginFieldType.INT32),
            trt.PluginField("eps", eps_arr, trt.PluginFieldType.FLOAT32),
        ]
    )
    plugin = creator.create_plugin(name, fc, trt.TensorRTPhase.BUILD)
    if plugin is None:
        raise RuntimeError(f"Failed to create EncoderSM89Conv3x3NHWC plugin for {name}")
    inputs = [inp, w_tensor, skip] if in_mode == 1 else [inp, w_tensor]
    if in_mode == 1 and skip is None:
        raise ValueError(f"Fused conv3x3+IN mode=1 requires skip tensor for {name}")
    layer = network.add_plugin_v3(inputs, [], plugin)
    if layer is None:
        raise RuntimeError(f"Failed to add SM89 conv3x3 plugin layer {name}")
    layer.name = name
    out = layer.get_output(0)
    out.name = f"{name}_out"
    return out


def _add_conv(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    weights: dict[str, torch.Tensor],
    prefix: str,
    *,
    stride: int = 1,
    padding: int = 1,
    has_bias: bool = False,
    keep_alive: list[np.ndarray],
    used_keys: set[str],
    name: str,
) -> trt.ITensor:
    w_key = f"{prefix}.weight"
    if w_key not in weights:
        raise KeyError(f"Missing weight {w_key}")
    used_keys.add(w_key)
    w_np = np.ascontiguousarray(weights[w_key].detach().cpu().numpy(), dtype=np.float32)
    keep_alive.append(w_np)
    co, _, kh, kw = w_np.shape

    if has_bias:
        b_key = f"{prefix}.bias"
        if b_key not in weights:
            raise KeyError(f"Missing bias {b_key}")
        used_keys.add(b_key)
        b_np = np.ascontiguousarray(weights[b_key].detach().cpu().numpy(), dtype=np.float32)
        keep_alive.append(b_np)
        bias_w = trt.Weights(b_np)
    else:
        bias_w = trt.Weights()

    layer = network.add_convolution_nd(
        inp,
        co,
        trt.DimsHW(kh, kw),
        trt.Weights(w_np),
        bias_w,
    )
    if layer is None:
        raise RuntimeError(f"Failed to add convolution {name}")
    layer.name = name
    layer.stride_nd = trt.DimsHW(stride, stride)
    layer.padding_nd = trt.DimsHW(padding, padding)
    out = layer.get_output(0)
    out.name = f"{name}_out"
    return out


def _add_in_plugin(
    network: trt.INetworkDefinition,
    inputs: list[trt.ITensor],
    mode: int,
    *,
    eps: float = 1e-5,
    in_place: bool = True,
    name: str,
) -> trt.ITensor:
    reg = trt.get_plugin_registry()
    creator = reg.get_creator("EncoderInstanceNormNHWC", "1", "")
    if creator is None:
        raise RuntimeError("EncoderInstanceNormNHWC creator not registered")
    mode_arr = np.array([mode], dtype=np.int32)
    eps_arr = np.array([eps], dtype=np.float32)
    ip_arr = np.array([1 if in_place else 0], dtype=np.int32)
    fc = trt.PluginFieldCollection(
        [
            trt.PluginField("mode", mode_arr, trt.PluginFieldType.INT32),
            trt.PluginField("eps", eps_arr, trt.PluginFieldType.FLOAT32),
            trt.PluginField("in_place", ip_arr, trt.PluginFieldType.INT32),
        ]
    )
    plugin = creator.create_plugin(name, fc, trt.TensorRTPhase.BUILD)
    if plugin is None:
        raise RuntimeError(f"Failed to create EncoderInstanceNormNHWC plugin for {name}")
    layer = network.add_plugin_v3(inputs, [], plugin)
    if layer is None:
        raise RuntimeError(f"Failed to add plugin layer {name}")
    layer.name = name
    out = layer.get_output(0)
    out.name = f"{name}_out"
    return out


def _add_nhwc3_to_hwc8(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    *,
    out_channels: int = 8,
    name: str = "input_nhwc3_to_hwc8",
) -> trt.ITensor:
    reg = trt.get_plugin_registry()
    creator = reg.get_creator("EncoderNHWC3ToHWC8", "1", "")
    if creator is None:
        raise RuntimeError("EncoderNHWC3ToHWC8 creator not registered")
    out_c_arr = np.array([out_channels], dtype=np.int32)
    fc = trt.PluginFieldCollection(
        [trt.PluginField("out_channels", out_c_arr, trt.PluginFieldType.INT32)]
    )
    plugin = creator.create_plugin(name, fc, trt.TensorRTPhase.BUILD)
    if plugin is None:
        raise RuntimeError(f"Failed to create EncoderNHWC3ToHWC8 plugin for {name}")
    layer = network.add_plugin_v3([inp], [], plugin)
    if layer is None:
        raise RuntimeError(f"Failed to add plugin layer {name}")
    layer.name = name
    out = layer.get_output(0)
    out.name = f"{name}_out"
    return out


def _add_resblock(
    network: trt.INetworkDefinition,
    x: trt.ITensor,
    weights: dict[str, torch.Tensor],
    prefix: str,
    *,
    stride: int,
    has_downsample: bool,
    keep_alive: list[np.ndarray],
    used_keys: set[str],
    eps: float = 1e-5,
    in_place: bool = True,
    use_sm89_conv3x3: bool | set[str] | tuple[str, ...] = False,
    fuse_conv_in: bool | set[str] | tuple[str, ...] = True,
) -> trt.ITensor:
    c1_name = f"{prefix}/conv1"
    if stride == 1 and _use_sm89_for_layer(use_sm89_conv3x3, c1_name):
        if _use_sm89_for_layer(fuse_conv_in, c1_name):
            y = _add_sm89_conv3x3(
                network, x, weights, f"{prefix}.conv1",
                stride=1, in_mode=IN_MODE_RELU, eps=eps,
                keep_alive=keep_alive, used_keys=used_keys, name=f"{prefix}/conv1_in_relu",
            )
        else:
            y = _add_sm89_conv3x3(
                network, x, weights, f"{prefix}.conv1",
                stride=1, in_mode=-1, eps=eps,
                keep_alive=keep_alive, used_keys=used_keys, name=c1_name,
            )
            y = _add_in_plugin(network, [y], IN_MODE_RELU, eps=eps, in_place=in_place, name=f"{prefix}/norm1_relu")
    else:
        y = _add_conv(
            network, x, weights, f"{prefix}.conv1",
            stride=stride, padding=1, has_bias=False,
            keep_alive=keep_alive, used_keys=used_keys, name=c1_name,
        )
        y = _add_in_plugin(network, [y], IN_MODE_RELU, eps=eps, in_place=in_place, name=f"{prefix}/norm1_relu")

    c2_name = f"{prefix}/conv2"
    use_c2_sm89 = _use_sm89_for_layer(use_sm89_conv3x3, c2_name)
    if not has_downsample and use_c2_sm89 and _use_sm89_for_layer(fuse_conv_in, c2_name):
        return _add_sm89_conv3x3(
            network, y, weights, f"{prefix}.conv2",
            stride=1, in_mode=IN_MODE_RELU_ADD_RELU, skip=x, eps=eps,
            keep_alive=keep_alive, used_keys=used_keys, name=f"{prefix}/conv2_in_add_relu",
        )

    if use_c2_sm89:
        y = _add_sm89_conv3x3(
            network, y, weights, f"{prefix}.conv2",
            stride=1, in_mode=-1, eps=eps,
            keep_alive=keep_alive, used_keys=used_keys, name=c2_name,
        )
    else:
        y = _add_conv(
            network, y, weights, f"{prefix}.conv2",
            stride=1, padding=1, has_bias=False,
            keep_alive=keep_alive, used_keys=used_keys, name=c2_name,
        )
    if has_downsample:
        ds = _add_conv(
            network, x, weights, f"{prefix}.downsample.0",
            stride=stride, padding=0, has_bias=True,
            keep_alive=keep_alive, used_keys=used_keys, name=f"{prefix}/downsample.0",
        )
        return _add_in_plugin(
            network, [y, ds], IN_MODE_DUAL_IN_RELU_ADD_RELU,
            eps=eps, in_place=in_place, name=f"{prefix}/dual_norm_add_relu",
        )
    return _add_in_plugin(
        network, [y, x], IN_MODE_RELU_ADD_RELU,
        eps=eps, in_place=in_place, name=f"{prefix}/norm2_add_relu",
    )


def build_phaseB_encoder_plan(
    output_path: str | Path = DEFAULT_STAGED_PLAN,
    *,
    weights_path: str | Path | None = None,
    dll_path: str | Path | None = None,
    batch: int = 1,
    height: int = 544,
    width: int = 960,
    input_mode: str = "shuffle",
    in_place: bool = True,
    use_sm89_conv3x3: bool | set[str] | tuple[str, ...] = True,
    fuse_conv_in: bool | set[str] | tuple[str, ...] = ("layer2.", "layer3."),
    opt_level: int = 3,
    avg_timing_iterations: int = 4,
    tactic_sources: int | None = None,
    log_severity: trt.Logger.Severity = trt.Logger.WARNING,
) -> tuple[Path, str]:
    """Build the Phase B S4 HWC8 encoder1 TensorRT plan directly from flownet.pkl."""
    load_encoder_in_plugin(dll_path)

    if weights_path is None:
        weights_path = ROOT.parent / "models" / "flownet.pkl"
    weights_path = Path(weights_path)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    backbone_weights = {
        k[len("backbone."):]: v for k, v in state.items() if k.startswith("backbone.")
    }
    if not backbone_weights:
        raise RuntimeError(f"No backbone.* weights found in {weights_path}")

    logger = trt.Logger(log_severity)
    builder = trt.Builder(logger)
    network = builder.create_network(0)

    keep_alive: list[np.ndarray] = []
    used_keys: set[str] = set()

    # Input matches Phase A P2/S8 ep.normalized: [batch, 544, 960, 3] FP16 LINEAR.
    image = network.add_input("image", trt.float16, (batch, height, width, 3))
    image.allowed_formats = 1 << int(trt.TensorFormat.LINEAR)

    if input_mode == "pad8":
        x = _add_nhwc3_to_hwc8(network, image, out_channels=8)
        # Zero-pad conv1 weights (64, 3, 7, 7) -> (64, 8, 7, 7) (bit-exact with zeroed ch3..7).
        conv1_w = backbone_weights["conv1.weight"]
        conv1_w_pad = torch.zeros((64, 8, 7, 7), dtype=conv1_w.dtype)
        conv1_w_pad[:, :3] = conv1_w
        backbone_weights = dict(backbone_weights)
        backbone_weights["conv1.weight"] = conv1_w_pad
    elif input_mode == "pad_hwc8":
        x = _add_nhwc3_to_hwc8(network, image, out_channels=3)
    elif input_mode == "shuffle":
        shuf = network.add_shuffle(image)
        shuf.name = "input_nhwc_to_nchw"
        shuf.first_transpose = (0, 3, 1, 2)
        x = shuf.get_output(0)
        x.name = "input_nchw"
    else:
        raise ValueError(f"Unknown input_mode: {input_mode!r}")

    # Stem: 7x7 stride 2 -> HWC8 FP32-acc InstanceNorm2d + ReLU.
    x = _add_conv(
        network, x, backbone_weights, "conv1",
        stride=2, padding=3, has_bias=False,
        keep_alive=keep_alive, used_keys=used_keys, name="encoder/conv1",
    )
    x = _add_in_plugin(network, [x], IN_MODE_RELU, in_place=in_place, name="encoder/norm1_relu")

    # Layer 1 (272x480, C=64)
    x = _add_resblock(
        network, x, backbone_weights, "layer1.0",
        stride=1, has_downsample=False, keep_alive=keep_alive, used_keys=used_keys,
        in_place=in_place, use_sm89_conv3x3=use_sm89_conv3x3, fuse_conv_in=fuse_conv_in,
    )
    x = _add_resblock(
        network, x, backbone_weights, "layer1.1",
        stride=1, has_downsample=False, keep_alive=keep_alive, used_keys=used_keys,
        in_place=in_place, use_sm89_conv3x3=use_sm89_conv3x3, fuse_conv_in=fuse_conv_in,
    )

    # Layer 2 (136x240, C=96)
    x = _add_resblock(
        network, x, backbone_weights, "layer2.0",
        stride=2, has_downsample=True, keep_alive=keep_alive, used_keys=used_keys,
        in_place=in_place, use_sm89_conv3x3=use_sm89_conv3x3, fuse_conv_in=fuse_conv_in,
    )
    x = _add_resblock(
        network, x, backbone_weights, "layer2.1",
        stride=1, has_downsample=False, keep_alive=keep_alive, used_keys=used_keys,
        in_place=in_place, use_sm89_conv3x3=use_sm89_conv3x3, fuse_conv_in=fuse_conv_in,
    )

    # Layer 3 (136x240, C=128; stride=1 for num_output_scales=2)
    x = _add_resblock(
        network, x, backbone_weights, "layer3.0",
        stride=1, has_downsample=True, keep_alive=keep_alive, used_keys=used_keys,
        in_place=in_place, use_sm89_conv3x3=use_sm89_conv3x3, fuse_conv_in=fuse_conv_in,
    )
    x = _add_resblock(
        network, x, backbone_weights, "layer3.1",
        stride=1, has_downsample=False, keep_alive=keep_alive, used_keys=used_keys,
        in_place=in_place, use_sm89_conv3x3=use_sm89_conv3x3, fuse_conv_in=fuse_conv_in,
    )

    # Head: 1x1 conv2 + single 3x3 trident_conv branch (stride=1).
    # Redundant trident_conv/Conv_1 (stride=2, identical weights) is dropped;
    # coarse is exact zero-copy slice fine[:, :, ::2, ::2].
    x = _add_conv(
        network, x, backbone_weights, "conv2",
        stride=1, padding=0, has_bias=True,
        keep_alive=keep_alive, used_keys=used_keys, name="encoder/conv2",
    )
    if _use_sm89_for_layer(use_sm89_conv3x3, "encoder/trident_conv"):
        fine = _add_sm89_conv3x3(
            network, x, backbone_weights, "trident_conv",
            stride=1, in_mode=-1, keep_alive=keep_alive, used_keys=used_keys, name="encoder/trident_conv",
        )
    else:
        fine = _add_conv(
            network, x, backbone_weights, "trident_conv",
            stride=1, padding=1, has_bias=False,
            keep_alive=keep_alive, used_keys=used_keys, name="encoder/trident_conv",
        )

    unused = sorted(set(backbone_weights.keys()) - used_keys)
    if unused:
        raise RuntimeError(f"Unused backbone weights in builder: {unused}")

    fine.name = "fine"
    network.mark_output(fine)
    fine.dtype = trt.float16
    fine.allowed_formats = 1 << int(trt.TensorFormat.HWC8)

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    if in_place:
        config.set_preview_feature(trt.PreviewFeature.ALIASED_PLUGIN_IO_10_03, True)
    config.builder_optimization_level = opt_level
    config.avg_timing_iterations = avg_timing_iterations
    config.max_aux_streams = 0
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if tactic_sources is not None:
        config.set_tactic_sources(tactic_sources)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT failed to build Phase B encoder1 plan")

    data = bytes(serialized)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    sha256 = hashlib.sha256(data).hexdigest()
    return dest, sha256


class _PhaseBPlan:
    """Minimal TRT v3 execution wrapper with HWC8/LINEAR FP16 binding support."""

    def __init__(self, path: str | Path, device: str | torch.device, *, dll_path: str | Path | None = None):
        load_encoder_in_plugin(dll_path)
        self.device = torch.empty(0, device=device).device
        if self.device.type != "cuda":
            raise ValueError("TensorRT stages require a CUDA device")
        self.plan_path = Path(path)
        with torch.cuda.device(self.device):
            self.logger = trt.Logger(trt.Logger.ERROR)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(self.plan_path.read_bytes())
            if self.engine is None:
                raise RuntimeError(f"Could not deserialize {self.plan_path}")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"Could not create execution context for {self.plan_path}")

        inputs, self.outputs = [], []
        for name in self.engine:
            shape = tuple(self.engine.get_tensor_shape(name))
            trt_fmt = self.engine.get_tensor_format(name)
            if self.engine.get_tensor_dtype(name) != trt.float16 or trt_fmt not in (
                trt.TensorFormat.LINEAR,
                trt.TensorFormat.HWC8,
            ):
                raise ValueError(f"Expected LINEAR or HWC8 FP16 binding for {name}")
            if trt_fmt == trt.TensorFormat.HWC8 and shape[1] % 8 != 0:
                raise ValueError(f"HWC8 binding {name} requires C % 8 == 0, got {shape}")
            fmt = (
                torch.channels_last
                if trt_fmt == trt.TensorFormat.HWC8
                else torch.contiguous_format
            )
            entry = (name, shape, fmt)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                inputs.append(entry)
            else:
                self.outputs.append(entry)
        (self.input,) = inputs

    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        input_name, shape, in_fmt = self.input
        if x.shape != shape or x.dtype != torch.float16 or x.device != self.device:
            raise ValueError(f"Expected FP16 input of shape {shape} on {self.device}, got {tuple(x.shape)}")
        if not x.is_contiguous(memory_format=in_fmt):
            x = x.contiguous(memory_format=in_fmt)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            outputs = {
                name: torch.empty(
                    out_shape,
                    device=self.device,
                    dtype=torch.float16,
                    memory_format=out_fmt,
                )
                for name, out_shape, out_fmt in self.outputs
            }
            self.context.set_tensor_address(input_name, x.data_ptr())
            for name, value in outputs.items():
                self.context.set_tensor_address(name, value.data_ptr())
            x.record_stream(stream)
            if not self.context.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("Phase B encoder TensorRT execution failed")
        return outputs


class PhaseBBackbone(nn.Module):
    """Drop-in replacement for NativeBackbone using Phase B S4 HWC8 encoder1 plan.

    Accepts Phase A P2/S8 ep.normalized ([B, 544, 960, 3] FP16 NHWC) via
    encode_normalized(nhwc), or [B, 3, 544, 960] FP16 RGB via encode(rgb).
    Returns (fine, coarse) as:
      - fine:   [B, 128, 136, 240] FP16 channels_last (HWC8 direct TRT output)
      - coarse: [B, 128, 68, 120]  FP16 zero-copy slice fine[:, :, ::2, ::2]
    """

    def __init__(
        self,
        batch: int = 1,
        *,
        plan_path: str | Path | None = None,
        directory: str | Path = ROOT,
        device: str | torch.device = "cuda",
        plan_name: str | None = None,
        dll_path: str | Path | None = None,
    ):
        super().__init__()
        if batch not in (1, 2):
            raise ValueError("Phase B GMFlow encoder supports batch 1 or 2")
        self.batch = batch
        resolved = (
            Path(plan_path)
            if plan_path is not None
            else Path(directory) / (plan_name or f"encoder{batch}_phaseB_nhwc.plan")
        )
        self.plan = _PhaseBPlan(resolved, device, dll_path=dll_path)

    def _run(self, nhwc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.plan(nhwc)
        fine = outputs["fine"]
        if fine.shape[1] != 128 and fine.shape[-1] == 128:
            fine = fine.permute(0, 3, 1, 2)
        if "coarse" in outputs:
            coarse = outputs["coarse"]
            if coarse.shape[1] != 128 and coarse.shape[-1] == 128:
                coarse = coarse.permute(0, 3, 1, 2)
        else:
            # Exact mathematical equivalence: stride-2 trident_conv branch shares
            # identical 3x3 weights & padding=1 with stride-1 fine branch.
            coarse = fine[:, :, ::2, ::2]
        return fine, coarse

    @torch.inference_mode()
    def forward(self, normalized: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self._run(normalized.permute(0, 2, 3, 1))

    @torch.inference_mode()
    def encode_normalized(self, nhwc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            nhwc.shape != (self.batch, 544, 960, 3)
            or nhwc.dtype != torch.float16
            or nhwc.device != self.plan.device
        ):
            raise ValueError(
                f"Expected normalized FP16 NHWC [{self.batch},544,960,3] on {self.plan.device}"
            )
        return self._run(nhwc)

    @torch.inference_mode()
    def encode(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        import triton
        from .native_stages import _normalize_rgb

        if (
            rgb.shape != (self.batch, 3, 544, 960)
            or rgb.dtype != torch.float16
            or rgb.device != self.plan.device
        ):
            raise ValueError(
                f"Expected FP16 RGB [{self.batch},3,544,960] on {self.plan.device}"
            )
        normalized = rgb.new_empty((self.batch, 544, 960, 3))
        with torch.cuda.device(rgb.device):
            _normalize_rgb[(triton.cdiv(544 * 960, 256), self.batch)](
                rgb, normalized, *rgb.stride(), 256
            )
        return self._run(normalized)


def inspect_plan(plan_path: str | Path, *, dll_path: str | Path | None = None) -> dict:
    """Return layer breakdown, Reformat count, and binding summary via TRT EngineInspector."""
    load_encoder_in_plugin(dll_path)
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(Path(plan_path).read_bytes())
    if engine is None:
        raise RuntimeError(f"Could not deserialize {plan_path}")
    inspector = engine.create_engine_inspector()
    info_raw = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    info = json.loads(info_raw)
    layers = info.get("Layers", [])
    by_type: dict[str, int] = {}
    reformats: list[str] = []
    for layer in layers:
        if isinstance(layer, str):
            lname = layer
            ltype = "Reformat" if "Reformat" in lname else "Unknown"
        else:
            lname = layer.get("Name", "")
            ltype = layer.get("LayerType", "Unknown")
        by_type[ltype] = by_type.get(ltype, 0) + 1
        if "Reformat" in ltype or "Reformat" in lname:
            reformats.append(lname)
    bindings = []
    for name in engine:
        bindings.append(
            {
                "name": name,
                "shape": list(engine.get_tensor_shape(name)),
                "dtype": str(engine.get_tensor_dtype(name)),
                "format": str(engine.get_tensor_format(name)),
                "mode": str(engine.get_tensor_mode(name)),
            }
        )
    return {
        "plan": str(plan_path),
        "bytes": Path(plan_path).stat().st_size,
        "num_layers": engine.num_layers,
        "device_memory_bytes": engine.device_memory_size_v2,
        "by_layer_type": by_type,
        "reformat_count": len(reformats),
        "reformat_layers": reformats,
        "bindings": bindings,
        "layers": layers,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT_STAGED_PLAN)
    cli.add_argument("--weights", type=Path, default=None)
    cli.add_argument("--dll", type=Path, default=DEFAULT_DLL)
    cli.add_argument("--input-mode", choices=("pad_hwc8", "pad8", "shuffle"), default="shuffle")
    cli.add_argument("--no-sm89-conv3x3", action="store_true", default=False)
    cli.add_argument("--no-fuse-conv-in", action="store_true", default=False)
    cli.add_argument("--opt-level", type=int, default=3)
    cli.add_argument("--avg-timing", type=int, default=4)
    args = cli.parse_args()
    dest, sha = build_phaseB_encoder_plan(
        args.output,
        weights_path=args.weights,
        dll_path=args.dll,
        input_mode=args.input_mode,
        use_sm89_conv3x3=not args.no_sm89_conv3x3,
        fuse_conv_in=not args.no_fuse_conv_in,
        opt_level=args.opt_level,
        avg_timing_iterations=args.avg_timing,
    )
    print(f"Built {dest} ({dest.stat().st_size} bytes, sha256={sha})")


if __name__ == "__main__":
    main()
