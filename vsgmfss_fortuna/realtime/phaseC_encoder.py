"""Phase C Track 3: Standalone Zero-TRT, Zero-Triton SM89 GMFlow CNNEncoder.

Replaces ``encoder1_phaseB_nhwc.plan`` (TensorRT) + ``encoder_in_plugin.dll``
with a pure SM89 CUDA engine (``encoder_l2_engine.dll``):
  - 100% FP16->FP32 HMMA (mma.sync.aligned.m16n8k16), 0 HMMA16, 0 QMMA, 0 sm75_xmma.
  - 0B register spill (0 LDL / 0 STL), 0 active TensorRT plans, 0 Triton kernels.
  - Fuses InstanceNorm2d Pass-1 stats into every pre-IN conv epilogue and fuses
    IN+ReLU / IN+Add+ReLU directly into downstream conv prologues.
  - Loads weights directly from ``flownet.pkl`` with ``weights_only=True`` and
    strict post-cast FP16 finiteness validation.
  - Exposes exact ``PhaseBBackbone`` contract:
      * ``encode_normalized(nhwc)`` / ``run(nhwc)``: ``[B, 544, 960, 3]`` FP16 ->
        ``(fine [B, 128, 136, 240] FP16 channels_last, coarse [B, 128, 68, 120] FP16)``
      * ``encode(rgb)``: ``[B, 3, 544, 960]`` FP16 -> CUDA ImageNet norm -> ``encode_normalized``
      * ``forward(normalized_nchw)``: ``[B, 3, 544, 960]`` FP16 -> ``encode_normalized``
"""

from __future__ import annotations

from collections.abc import Mapping
import ctypes
import math
import threading
from pathlib import Path

import torch
from torch import nn

from .. import model_dir

ROOT = Path(__file__).resolve().parent
DEFAULT_DLL = ROOT / "encoder_l2_engine.dll"

_LIB_LOCK = threading.Lock()
_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


class _EncoderL2Weights(ctypes.Structure):
    _fields_ = [
        ("conv1_w", ctypes.c_void_p),
        ("l1_0_c1_w", ctypes.c_void_p),
        ("l1_0_c2_w", ctypes.c_void_p),
        ("l1_1_c1_w", ctypes.c_void_p),
        ("l1_1_c2_w", ctypes.c_void_p),
        ("l2_0_c1_w", ctypes.c_void_p),
        ("l2_0_c2_w", ctypes.c_void_p),
        ("l2_0_ds_w", ctypes.c_void_p),
        ("l2_0_ds_b", ctypes.c_void_p),
        ("l2_1_c1_w", ctypes.c_void_p),
        ("l2_1_c2_w", ctypes.c_void_p),
        ("l3_0_c1_w", ctypes.c_void_p),
        ("l3_0_c2_w", ctypes.c_void_p),
        ("l3_0_ds_w", ctypes.c_void_p),
        ("l3_0_ds_b", ctypes.c_void_p),
        ("l3_1_c1_w", ctypes.c_void_p),
        ("l3_1_c2_w", ctypes.c_void_p),
        ("conv2_w", ctypes.c_void_p),
        ("conv2_b", ctypes.c_void_p),
        ("trident_w", ctypes.c_void_p),
        ("eps", ctypes.c_float),
    ]


def load_encoder_l2_library(dll_path: str | Path | None = None) -> ctypes.CDLL:
    """Load encoder_l2_engine.dll once with full ctypes signatures."""
    path = (Path(dll_path) if dll_path is not None else DEFAULT_DLL).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase C encoder DLL: {path}")
    with _LIB_LOCK:
        lib = _LIB_CACHE.get(path)
        if lib is not None:
            return lib
        lib = ctypes.CDLL(str(path))
        ptr = ctypes.c_void_p
        i32 = ctypes.c_int32
        i64 = ctypes.c_int64
        f32p = ctypes.POINTER(ctypes.c_float)

        lib.encoder_l2_init.argtypes = []
        lib.encoder_l2_init.restype = i32

        lib.encoder_l2_workspace_bytes.argtypes = [i32, i32, i32]
        lib.encoder_l2_workspace_bytes.restype = ctypes.c_size_t

        lib.encoder_l2_run.argtypes = [
            ptr,
            ctypes.POINTER(_EncoderL2Weights),
            ptr,
            ptr,
            i32,
            i32,
            i32,
            ptr,
        ]
        lib.encoder_l2_run.restype = i32

        lib.yuv_to_endpoints_1080p.argtypes = [
            ptr,
            ptr,
            ptr,
            ptr,
            i32,
            i32,
            f32p,
            f32p,
            f32p,
            f32p,
            ptr,
        ]
        lib.yuv_to_endpoints_1080p.restype = i32

        if hasattr(lib, "yuv_to_endpoints"):
            lib.yuv_to_endpoints.argtypes = [
                ptr,
                ptr,
                ptr,
                ptr,
                i32,
                i32,
                i32,
                i32,
                i32,
                i32,
                f32p,
                f32p,
                f32p,
                f32p,
                ptr,
            ]
            lib.yuv_to_endpoints.restype = i32

        lib.normalize_rgb_nchw_to_nhwc_fp16.argtypes = [
            ptr,
            ptr,
            i32,
            i32,
            i32,
            i64,
            i64,
            i64,
            i64,
            ptr,
        ]
        lib.normalize_rgb_nchw_to_nhwc_fp16.restype = i32

        _LIB_CACHE[path] = lib
        return lib


def _default_weights_path() -> Path:
    local = Path(model_dir) / "flownet.pkl"
    if local.is_file():
        return local
    nested = Path(model_dir) / "train_log_base" / "flownet.pkl"
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"Could not locate flownet.pkl at {local} or {nested}")


def _check_finite(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"Non-finite weight detected after cast for {name}")
    return tensor


def _pack_conv1_7x7(w_f32: torch.Tensor, device: torch.device, name: str) -> torch.Tensor:
    """Pack [64, 3, 7, 7] conv1 weight -> [7, 2, 64, 16] FP16 (4 x-taps x 4 padded ch per ks)."""
    if tuple(w_f32.shape) != (64, 3, 7, 7):
        raise ValueError(f"Expected {name} shape (64, 3, 7, 7), got {tuple(w_f32.shape)}")
    packed = torch.zeros((7, 2, 64, 4, 4), dtype=torch.float32)
    # w_f32: [co, c, ky, kx] -> permute to [ky, co, kx, c]
    wt = w_f32.detach().float().permute(2, 0, 3, 1).contiguous()
    packed[:, 0, :, 0:4, 0:3] = wt[:, :, 0:4, :]
    packed[:, 1, :, 0:3, 0:3] = wt[:, :, 4:7, :]
    out = packed.reshape(7, 2, 64, 16).to(device=device, dtype=torch.float16).contiguous()
    return _check_finite(out, name)


def _pack_conv3x3(w_f32: torch.Tensor, device: torch.device, name: str) -> torch.Tensor:
    """Pack [Co, Ci, 3, 3] weight -> [(Ci // 32) * 9, Co, 32] FP16."""
    if w_f32.ndim != 4:
        raise ValueError(f"Unsupported 3x3 weight shape for {name}: {tuple(w_f32.shape)}")
    co, ci, kh, kw = w_f32.shape
    if kh != 3 or kw != 3 or ci <= 0 or (ci % 32) != 0 or co not in (64, 96, 128):
        raise ValueError(f"Unsupported 3x3 weight shape for {name}: {tuple(w_f32.shape)}")
    out = (
        w_f32.detach()
        .float()
        .reshape(co, ci // 32, 32, 3, 3)
        .permute(1, 3, 4, 0, 2)
        .reshape((ci // 32) * 9, co, 32)
        .to(device=device, dtype=torch.float16)
        .contiguous()
    )
    return _check_finite(out, name)


def _pack_conv3x3_bk64(w_f32: torch.Tensor, device: torch.device, name: str) -> torch.Tensor:
    """Pack [Co, Ci, 3, 3] (Ci%64==0) weight -> [(Ci // 64) * 9, Co, 64] FP16."""
    if w_f32.ndim != 4:
        raise ValueError(f"Expected 4D weight for {name}, got {tuple(w_f32.shape)}")
    co, ci, kh, kw = w_f32.shape
    if kh != 3 or kw != 3 or co <= 0 or ci <= 0 or (ci % 64) != 0:
        raise ValueError(f"Expected {name} shape (Co, Ci%64==0, 3, 3), got {tuple(w_f32.shape)}")
    out = (
        w_f32.detach()
        .float()
        .reshape(co, ci // 64, 64, 9)
        .permute(1, 3, 0, 2)
        .reshape((ci // 64) * 9, co, 64)
        .to(device=device, dtype=torch.float16)
        .contiguous()
    )
    return _check_finite(out, name)


def _pack_conv1x1(w_f32: torch.Tensor, device: torch.device, name: str) -> torch.Tensor:
    """Pack [Co, Ci, 1, 1] weight -> [Ci // 32, Co, 32] FP16."""
    if w_f32.ndim != 4:
        raise ValueError(f"Unsupported 1x1 weight shape for {name}: {tuple(w_f32.shape)}")
    co, ci, kh, kw = w_f32.shape
    if kh != 1 or kw != 1 or ci <= 0 or (ci % 32) != 0 or co not in (96, 128):
        raise ValueError(f"Unsupported 1x1 weight shape for {name}: {tuple(w_f32.shape)}")
    out = (
        w_f32.detach()
        .float()
        .reshape(co, ci // 32, 32)
        .permute(1, 0, 2)
        .to(device=device, dtype=torch.float16)
        .contiguous()
    )
    return _check_finite(out, name)


def _pack_bias(
    b_f32: torch.Tensor,
    device: torch.device,
    name: str,
    expected_channels: int | None = None,
) -> torch.Tensor:
    if b_f32.ndim != 1:
        raise ValueError(f"Expected 1D bias for {name}, got shape {tuple(b_f32.shape)}")
    if expected_channels is not None and tuple(b_f32.shape) != (expected_channels,):
        raise ValueError(
            f"Expected bias shape ({expected_channels},) for {name}, got {tuple(b_f32.shape)}"
        )
    out = b_f32.detach().float().to(device=device).contiguous()
    return _check_finite(out, name)


class PhaseCEncoder(nn.Module):
    """Standalone Zero-TRT, Zero-Triton SM89 GMFlow CNNEncoder drop-in."""

    HEIGHT = 544
    WIDTH = 960

    def __init__(
        self,
        batch: int = 1,
        *,
        height: int = 544,
        width: int = 960,
        weights_path: str | Path | None = None,
        device: str | torch.device = "cuda",
        dll_path: str | Path | None = None,
        eps: float = 1e-5,
    ):
        super().__init__()
        if batch not in (1, 2):
            raise ValueError(f"PhaseCEncoder supports batch 1 or 2, got {batch}")
        if (
            isinstance(height, bool)
            or isinstance(width, bool)
            or not isinstance(height, int)
            or not isinstance(width, int)
        ):
            raise ValueError(f"Expected integer L1 dimensions (height, width), got ({height!r}, {width!r})")
        if height < 8 or width < 8 or (height % 8) != 0 or (width % 8) != 0:
            raise ValueError(
                f"PhaseCEncoder requires height>=8, width>=8 divisible by 8, got ({height}, {width})"
            )
        self.batch = int(batch)
        self.height = int(height)
        self.width = int(width)
        self.device = torch.empty(0, device=device).device
        if self.device.type != "cuda":
            raise ValueError("PhaseCEncoder requires a CUDA device")
        if isinstance(eps, bool):
            raise ValueError(f"PhaseCEncoder requires finite eps > 0, got {eps!r}")
        self.eps = float(eps)
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"PhaseCEncoder requires finite eps > 0, got {eps!r}")

        self._lib = load_encoder_l2_library(dll_path)
        with torch.cuda.device(self.device):
            err = self._lib.encoder_l2_init()
            if err:
                raise RuntimeError(f"encoder_l2_init failed with CUDA error {err}")
            self._last_done_event = torch.cuda.Event(enable_timing=False)
        self._last_stream_id: int = 0

        ckpt = Path(weights_path) if weights_path is not None else _default_weights_path()
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        if not isinstance(state, Mapping):
            raise ValueError(f"Expected checkpoint state_dict mapping in {ckpt}, got {type(state).__name__}")
        bk = {k[len("backbone."):]: v for k, v in state.items() if isinstance(k, str) and k.startswith("backbone.")}
        if not bk:
            raise RuntimeError(f"No backbone.* weights found in {ckpt}")

        used: set[str] = set()

        def take(key: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
            if key not in bk:
                raise KeyError(f"Missing backbone weight {key} in {ckpt}")
            tensor = bk[key]
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"Expected torch.Tensor for backbone.{key}, got {type(tensor).__name__}")
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(
                    f"Expected backbone.{key} shape {expected_shape}, got {tuple(tensor.shape)}"
                )
            used.add(key)
            return tensor

        dev = self.device
        self._tensors: dict[str, torch.Tensor] = {
            "conv1_w": _pack_conv1_7x7(take("conv1.weight", (64, 3, 7, 7)), dev, "conv1.weight"),
            "l1_0_c1_w": _pack_conv3x3(take("layer1.0.conv1.weight", (64, 64, 3, 3)), dev, "layer1.0.conv1.weight"),
            "l1_0_c2_w": _pack_conv3x3(take("layer1.0.conv2.weight", (64, 64, 3, 3)), dev, "layer1.0.conv2.weight"),
            "l1_1_c1_w": _pack_conv3x3(take("layer1.1.conv1.weight", (64, 64, 3, 3)), dev, "layer1.1.conv1.weight"),
            "l1_1_c2_w": _pack_conv3x3(take("layer1.1.conv2.weight", (64, 64, 3, 3)), dev, "layer1.1.conv2.weight"),
            "l2_0_c1_w": _pack_conv3x3_bk64(take("layer2.0.conv1.weight", (96, 64, 3, 3)), dev, "layer2.0.conv1.weight"),
            "l2_0_c2_w": _pack_conv3x3(take("layer2.0.conv2.weight", (96, 96, 3, 3)), dev, "layer2.0.conv2.weight"),
            "l2_0_ds_w": _pack_conv1x1(take("layer2.0.downsample.0.weight", (96, 64, 1, 1)), dev, "layer2.0.downsample.0.weight"),
            "l2_0_ds_b": _pack_bias(take("layer2.0.downsample.0.bias", (96,)), dev, "layer2.0.downsample.0.bias", 96),
            "l2_1_c1_w": _pack_conv3x3(take("layer2.1.conv1.weight", (96, 96, 3, 3)), dev, "layer2.1.conv1.weight"),
            "l2_1_c2_w": _pack_conv3x3(take("layer2.1.conv2.weight", (96, 96, 3, 3)), dev, "layer2.1.conv2.weight"),
            "l3_0_c1_w": _pack_conv3x3(take("layer3.0.conv1.weight", (128, 96, 3, 3)), dev, "layer3.0.conv1.weight"),
            "l3_0_c2_w": _pack_conv3x3(take("layer3.0.conv2.weight", (128, 128, 3, 3)), dev, "layer3.0.conv2.weight"),
            "l3_0_ds_w": _pack_conv1x1(take("layer3.0.downsample.0.weight", (128, 96, 1, 1)), dev, "layer3.0.downsample.0.weight"),
            "l3_0_ds_b": _pack_bias(take("layer3.0.downsample.0.bias", (128,)), dev, "layer3.0.downsample.0.bias", 128),
            "l3_1_c1_w": _pack_conv3x3(take("layer3.1.conv1.weight", (128, 128, 3, 3)), dev, "layer3.1.conv1.weight"),
            "l3_1_c2_w": _pack_conv3x3(take("layer3.1.conv2.weight", (128, 128, 3, 3)), dev, "layer3.1.conv2.weight"),
            "conv2_w": _pack_conv1x1(take("conv2.weight", (128, 128, 1, 1)), dev, "conv2.weight"),
            "conv2_b": _pack_bias(take("conv2.bias", (128,)), dev, "conv2.bias", 128),
            "trident_w": _pack_conv3x3(take("trident_conv.weight", (128, 128, 3, 3)), dev, "trident_conv.weight"),
        }

        unused = sorted(set(bk.keys()) - used)
        if unused:
            raise RuntimeError(f"Unused backbone weights in {ckpt}: {unused}")

        self._c_weights = _EncoderL2Weights(
            **{k: v.data_ptr() for k, v in self._tensors.items()},
            eps=self.eps,
        )

        ws_bytes = int(self._lib.encoder_l2_workspace_bytes(self.batch, self.height, self.width))
        self._workspace = torch.empty(ws_bytes, dtype=torch.uint8, device=self.device)

    @property
    def workspace_bytes(self) -> int:
        return int(self._workspace.numel())

    @torch.inference_mode()
    def encode_normalized_into(
        self, nhwc: torch.Tensor, fine: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            tuple(nhwc.shape) != (self.batch, self.height, self.width, 3)
            or nhwc.dtype != torch.float16
            or nhwc.device != self.device
        ):
            raise ValueError(
                f"Expected normalized FP16 NHWC [{self.batch},{self.height},{self.width},3] on {self.device}, "
                f"got {tuple(nhwc.shape)} {nhwc.dtype} {nhwc.device}"
            )
        if not nhwc.is_contiguous():
            nhwc = nhwc.contiguous()
        fine_h = self.height // 4
        fine_w = self.width // 4
        if (
            tuple(fine.shape) != (self.batch, 128, fine_h, fine_w)
            or fine.dtype != torch.float16
            or fine.device != self.device
            or not fine.is_contiguous(memory_format=torch.channels_last)
        ):
            raise ValueError(
                f"Expected fine output FP16 channels_last [{self.batch},128,{fine_h},{fine_w}] on {self.device}"
            )
        sn, sc, sh, sw = fine.stride()
        if (
            sc != 1
            or sw != 128
            or sh != fine_w * 128
            or (self.batch > 1 and sn != fine_h * fine_w * 128)
            or (fine.data_ptr() % 16) != 0
        ):
            raise ValueError(
                f"Expected 16-byte aligned channels_last fine output buffer, "
                f"got ptr={hex(fine.data_ptr())} stride={fine.stride()}"
            )
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            stream_id = int(stream.cuda_stream)
            if not capturing and self._last_stream_id not in (0, stream_id):
                stream.wait_event(self._last_done_event)
            nhwc.record_stream(stream)
            fine.record_stream(stream)
            self._workspace.record_stream(stream)
            err = self._lib.encoder_l2_run(
                nhwc.data_ptr(),
                ctypes.byref(self._c_weights),
                self._workspace.data_ptr(),
                fine.data_ptr(),
                self.batch,
                self.height,
                self.width,
                stream.cuda_stream,
            )
            if err:
                raise RuntimeError(f"encoder_l2_run failed with CUDA error {err}")
            if not capturing:
                self._last_done_event.record(stream)
                self._last_stream_id = stream_id
        coarse = fine[:, :, ::2, ::2]
        return fine, coarse

    @torch.inference_mode()
    def encode_normalized(self, nhwc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fine = torch.empty(
            (self.batch, 128, self.height // 4, self.width // 4),
            device=self.device,
            dtype=torch.float16,
            memory_format=torch.channels_last,
        )
        return self.encode_normalized_into(nhwc, fine)

    run = encode_normalized

    @torch.inference_mode()
    def forward(self, normalized: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            tuple(normalized.shape) != (self.batch, 3, self.height, self.width)
            or normalized.dtype != torch.float16
            or normalized.device != self.device
        ):
            raise ValueError(
                f"Expected normalized FP16 NCHW [{self.batch},3,{self.height},{self.width}] on {self.device}, "
                f"got {tuple(normalized.shape)} {normalized.dtype} {normalized.device}"
            )
        return self.encode_normalized(normalized.permute(0, 2, 3, 1).contiguous())

    @torch.inference_mode()
    def encode(self, rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            tuple(rgb.shape) != (self.batch, 3, self.height, self.width)
            or rgb.dtype != torch.float16
            or rgb.device != self.device
        ):
            raise ValueError(
                f"Expected FP16 RGB [{self.batch},3,{self.height},{self.width}] on {self.device}, "
                f"got {tuple(rgb.shape)} {rgb.dtype} {rgb.device}"
            )
        normalized = rgb.new_empty((self.batch, self.height, self.width, 3))
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            rgb.record_stream(stream)
            normalized.record_stream(stream)
            sb, sc, sh, sw = rgb.stride()
            err = self._lib.normalize_rgb_nchw_to_nhwc_fp16(
                rgb.data_ptr(),
                normalized.data_ptr(),
                self.batch,
                self.height,
                self.width,
                sb,
                sc,
                sh,
                sw,
                stream.cuda_stream,
            )
            if err:
                raise RuntimeError(f"normalize_rgb_nchw_to_nhwc_fp16 failed with CUDA error {err}")
        return self.encode_normalized(normalized)


PhaseCBackbone = PhaseCEncoder
