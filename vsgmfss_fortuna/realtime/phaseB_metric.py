"""Phase C Direct SM89 L2-Resident Shrinking-Halo MetricNet Engine.

Drop-in replacement for ``NativeMetric`` (``metric_native_kernel_1920x1088.plan`` +
``pack_metric``). Fuses warp-paired bidirectional geometry packing (16ch HWC8),
all five 3x3 convolutions:
  - L0 (16->64): TH=8 2-CTA/SM (16w/SM + 64 KB L1)
  - L1-L3 (64->64): BK=32 3-CTA/SM (12w/SM + 64 KB L1) with zero-LDG split residual skip
  - L4 (64->2): TH=8 BK=32 3-CTA/SM (24w/SM) with in-register PReLU & fused FP32 tanh(x)*10
inside L2-resident horizontal bands (< 34 MiB ping-pong scratchpad << 48 MiB RTX 4070 Ti L2).

Shrinking-halo bounds (RF = 5 px) guarantee 100% mathematical bit-for-bit identity
with full-frame 5-layer convolution across all band seams.
"""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from functools import lru_cache
import math
from pathlib import Path

import torch

H_NATIVE = 544
W_NATIVE = 960
DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "models" / "metric_base.pkl"
DLL_PATH = Path(__file__).resolve().with_name("metric_l2_engine.dll")

# Internal warp-paired direction-grouped 16ch input layout produced by pack_metric_band_kernel:
#   even lane (side 0, ch 0..7):  [im0_R, im0_G, im0_B, -err0, fnx, fny, occ0, 0]
#   odd  lane (side 1, ch 8..15): [im1_R, im1_G, im1_B, -err1, bnx, bny, occ1, 0]
METRIC_IN_DIR_SLOTS = (0, 1, 2, 6, 8, 9, 12, None, 3, 4, 5, 7, 10, 11, 13, None)


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(DLL_PATH))
    ptr = ctypes.c_void_p
    c_int = ctypes.c_int
    c_float = ctypes.c_float

    lib.metric_l2_init.argtypes = []
    lib.metric_l2_init.restype = c_int

    lib.metric_l2_workspace_bytes.argtypes = [c_int, c_int, c_int]
    lib.metric_l2_workspace_bytes.restype = ctypes.c_size_t

    lib.metric_l2_run.argtypes = [
        ptr, ptr,            # grid_x, grid_y
        ptr, ptr,            # im0, im1
        ptr, ptr, c_int,     # fwd, bwd, fp32_flow
        ptr, ptr,            # w0, b0
        ptr, ptr, c_float,   # w1_bk32, b1, s1
        ptr, ptr, c_float,   # w2_bk32, b2, s2
        ptr, ptr, c_float,   # w3_bk32, b3, s3
        ptr, ptr, c_float,   # w4, b4, s4
        ptr, ptr,            # workspace, out_planar_fp32
        c_int, c_int,        # H, W
        c_int,               # num_bands
        ptr,                 # cudaStream_t
    ]
    lib.metric_l2_run.restype = c_int

    lib.metric_l2_run_from_nchw14.argtypes = [
        ptr,                 # in_nchw14
        ptr, ptr,            # w0, b0
        ptr, ptr, c_float,   # w1_bk32, b1, s1
        ptr, ptr, c_float,   # w2_bk32, b2, s2
        ptr, ptr, c_float,   # w3_bk32, b3, s3
        ptr, ptr, c_float,   # w4, b4, s4
        ptr, ptr,            # workspace, out_planar_fp32
        c_int, c_int,        # H, W
        c_int,               # num_bands
        ptr,                 # cudaStream_t
    ]
    lib.metric_l2_run_from_nchw14.restype = c_int

    lib.metric_pack_hwc16.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr, c_int, ptr, c_int, c_int, c_int, c_int, ptr
    ]
    lib.metric_pack_hwc16.restype = c_int

    lib.metric_conv_l0.argtypes = [
        ptr, ptr, ptr, ptr, c_int, c_int, c_int, c_int, ptr
    ]
    lib.metric_conv_l0.restype = c_int

    lib.metric_conv_l123.argtypes = [
        ptr, ptr, ptr, ptr, c_int, c_int, c_int, c_int, c_float, ptr
    ]
    lib.metric_conv_l123.restype = c_int

    lib.metric_conv_l4.argtypes = [
        ptr, ptr, ptr, ptr, c_int, c_int, c_int, c_int, c_int, c_int, c_float, ptr
    ]
    lib.metric_conv_l4.restype = c_int

    return lib


def _check_finite(t: torch.Tensor, name: str) -> torch.Tensor:
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError(f"Non-finite weight detected after cast for {name}")
    return t


def _require_tensor(
    state_dict: Mapping[str, torch.Tensor],
    key: str,
    expected_shape: tuple[int, ...],
    *,
    allow_scalar: bool = False,
) -> torch.Tensor:
    if key not in state_dict:
        raise KeyError(f"Missing MetricNet checkpoint key {key!r}")
    tensor = state_dict[key]
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"Expected torch.Tensor for {key!r}, got {type(tensor).__name__}")
    shape = tuple(tensor.shape)
    if allow_scalar:
        if shape not in (expected_shape, ()):
            raise ValueError(
                f"Expected {key!r} shape {expected_shape} or (), got {shape}"
            )
    elif shape != expected_shape:
        raise ValueError(f"Expected {key!r} shape {expected_shape}, got {shape}")
    return tensor


def pack_conv3x3_c16(weight: torch.Tensor, *, channel_slots=None, name: str = "metric_in.weight") -> torch.Tensor:
    """Pack [CO%64==0, CI<=16, 3, 3] Conv2d weight -> [CO/64, 9, 64, 16] FP16."""
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D weight for {name}, got shape {tuple(weight.shape)}")
    co, ci, kh, kw = weight.shape
    if co <= 0 or co % 64 != 0 or ci <= 0 or ci > 16 or (kh, kw) != (3, 3):
        raise ValueError(f"Expected [CO%64==0, CI<=16, 3, 3] for {name}, got {tuple(weight.shape)}")
    w = torch.zeros((co, 16, 3, 3), dtype=torch.float16, device=weight.device)
    if channel_slots is None:
        w[:, :ci].copy_(weight.to(torch.float16))
    else:
        if len(channel_slots) > 16:
            raise ValueError(f"Expected at most 16 channel_slots for {name}, got {len(channel_slots)}")
        for dst_ch, src_ch in enumerate(channel_slots):
            if src_ch is not None:
                if not (0 <= src_ch < ci):
                    raise ValueError(
                        f"channel_slots[{dst_ch}]={src_ch} out of range for {name} with ci={ci}"
                    )
                w[:, dst_ch].copy_(weight[:, src_ch].to(torch.float16))
    return _check_finite(w.reshape(co // 64, 64, 16, 9).permute(0, 3, 1, 2).contiguous(), name)


def pack_conv3x3_c64(weight: torch.Tensor, name: str = "metric_c64.weight") -> torch.Tensor:
    """Pack [CO%64==0, CI%64==0, 3, 3] Conv2d weight -> [CI/64, CO/64, 9, 64, 64] FP16."""
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D weight for {name}, got shape {tuple(weight.shape)}")
    co, ci, kh, kw = weight.shape
    if co <= 0 or co % 64 != 0 or ci <= 0 or ci % 64 != 0 or (kh, kw) != (3, 3):
        raise ValueError(f"Expected [CO%64==0, CI%64==0, 3, 3] for {name}, got {tuple(weight.shape)}")
    return _check_finite(
        weight.to(torch.float16)
        .reshape(co // 64, 64, ci // 64, 64, 9)
        .permute(2, 0, 4, 1, 3)
        .contiguous(),
        name,
    )


def pack_conv3x3_c64_bk32(weight: torch.Tensor, name: str = "metric_c64_bk32.weight") -> torch.Tensor:
    """Pack [64, 64, 3, 3] Conv2d weight -> [2(kh), 9(tap), 64(n), 32(k)] FP16 for 3-CTA/SM BK=32."""
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D weight for {name}, got shape {tuple(weight.shape)}")
    co, ci, kh, kw = weight.shape
    if (co, ci, kh, kw) != (64, 64, 3, 3):
        raise ValueError(f"Expected [64, 64, 3, 3] for {name}, got {tuple(weight.shape)}")
    return _check_finite(
        weight.to(torch.float16)
        .reshape(64, 2, 32, 9)
        .permute(1, 3, 0, 2)
        .contiguous(),
        name,
    )


def pack_conv3x3_out2(weight: torch.Tensor, name: str = "metric_out.1.weight") -> torch.Tensor:
    """Pack [2, CI%64==0, 3, 3] Conv2d weight -> [CI/64, 9, 2, 64] FP16 (zero padding)."""
    if weight.ndim != 4:
        raise ValueError(f"Expected 4D weight for {name}, got shape {tuple(weight.shape)}")
    co, ci, kh, kw = weight.shape
    if co != 2 or ci <= 0 or ci % 64 != 0 or (kh, kw) != (3, 3):
        raise ValueError(f"Expected [2, CI%64==0, 3, 3] for {name}, got {tuple(weight.shape)}")
    return _check_finite(
        weight.to(torch.float16)
        .reshape(2, ci // 64, 64, 9)
        .permute(1, 3, 0, 2)
        .contiguous(),
        name,
    )


class MetricL2Engine:
    """Drop-in L2-resident SM89 MetricNet engine matching NativeMetric's API."""

    @staticmethod
    def _default_num_bands(height: int, width: int) -> int:
        """Select optimal L2-resident band count so ping-pong buffers fit <= 44.5 MiB."""
        if (height, width) == (H_NATIVE, W_NATIVE):
            return 3
        raw_bytes = height * width * 128
        bands = max(1, math.ceil(raw_bytes / (20 * 1024 * 1024)))
        return min(bands, height)

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        state_dict: dict[str, torch.Tensor] | None = None,
        device: torch.device | str | None = None,
        height: int = H_NATIVE,
        width: int = W_NATIVE,
        num_bands: int | None = None,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.empty(0, device=device).device
        if self.device.type != "cuda":
            raise ValueError(f"MetricL2Engine requires a CUDA device, got {self.device}")
        if (
            isinstance(height, bool)
            or isinstance(width, bool)
            or not isinstance(height, int)
            or not isinstance(width, int)
        ):
            raise ValueError(f"Expected integer L1 dimensions (height, width), got ({height!r}, {width!r})")
        self.height = int(height)
        self.width = int(width)
        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"Expected positive height/width, got height={self.height}, width={self.width}"
            )
        if num_bands is None:
            self.num_bands = self._default_num_bands(self.height, self.width)
        else:
            if isinstance(num_bands, bool) or not isinstance(num_bands, int):
                raise ValueError(f"Expected integer num_bands >= 1, got {num_bands!r}")
            self.num_bands = int(num_bands)
        if self.num_bands < 1:
            raise ValueError(
                f"Expected positive height/width and num_bands>=1, "
                f"got height={self.height}, width={self.width}, num_bands={self.num_bands}"
            )

        # Compatibility attributes queried by NativeMidpoint
        self.use_fused_geometry = torch.cuda.get_device_capability(self.device) >= (8, 0)
        self.pixels = torch.empty(0, device=self.device, dtype=torch.float32)

        if state_dict is None:
            path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state_dict, Mapping):
            raise ValueError(
                f"Expected MetricNet state_dict mapping, got {type(state_dict).__name__}"
            )

        self.w0 = pack_conv3x3_c16(
            _require_tensor(state_dict, "metric_in.weight", (64, 14, 3, 3)),
            channel_slots=METRIC_IN_DIR_SLOTS,
            name="metric_in.weight",
        ).to(self.device)
        self.b0 = _check_finite(
            _require_tensor(state_dict, "metric_in.bias", (64,))
            .to(dtype=torch.float32, device=self.device)
            .contiguous(),
            "metric_in.bias",
        )

        self.s1 = float(
            _check_finite(
                _require_tensor(state_dict, "metric_net1.0.weight", (1,), allow_scalar=True).float(),
                "metric_net1.0.weight",
            ).item()
        )
        self.w1 = pack_conv3x3_c64_bk32(
            _require_tensor(state_dict, "metric_net1.1.weight", (64, 64, 3, 3)),
            "metric_net1.1.weight",
        ).to(self.device)
        self.b1 = _check_finite(
            _require_tensor(state_dict, "metric_net1.1.bias", (64,))
            .to(dtype=torch.float32, device=self.device)
            .contiguous(),
            "metric_net1.1.bias",
        )

        self.s2 = float(
            _check_finite(
                _require_tensor(state_dict, "metric_net2.0.weight", (1,), allow_scalar=True).float(),
                "metric_net2.0.weight",
            ).item()
        )
        self.w2 = pack_conv3x3_c64_bk32(
            _require_tensor(state_dict, "metric_net2.1.weight", (64, 64, 3, 3)),
            "metric_net2.1.weight",
        ).to(self.device)
        self.b2 = _check_finite(
            _require_tensor(state_dict, "metric_net2.1.bias", (64,))
            .to(dtype=torch.float32, device=self.device)
            .contiguous(),
            "metric_net2.1.bias",
        )

        self.s3 = float(
            _check_finite(
                _require_tensor(state_dict, "metric_net3.0.weight", (1,), allow_scalar=True).float(),
                "metric_net3.0.weight",
            ).item()
        )
        self.w3 = pack_conv3x3_c64_bk32(
            _require_tensor(state_dict, "metric_net3.1.weight", (64, 64, 3, 3)),
            "metric_net3.1.weight",
        ).to(self.device)
        self.b3 = _check_finite(
            _require_tensor(state_dict, "metric_net3.1.bias", (64,))
            .to(dtype=torch.float32, device=self.device)
            .contiguous(),
            "metric_net3.1.bias",
        )

        self.s4 = float(
            _check_finite(
                _require_tensor(state_dict, "metric_out.0.weight", (1,), allow_scalar=True).float(),
                "metric_out.0.weight",
            ).item()
        )
        self.w4 = pack_conv3x3_out2(
            _require_tensor(state_dict, "metric_out.1.weight", (2, 64, 3, 3)),
            "metric_out.1.weight",
        ).to(self.device)
        self.b4 = _check_finite(
            _require_tensor(state_dict, "metric_out.1.bias", (2,))
            .to(dtype=torch.float32, device=self.device)
            .contiguous(),
            "metric_out.1.bias",
        )

        # 1D linspace coordinate grids (6 KB total vs 4.18 MB 2D meshgrid)
        self.grid_x = torch.linspace(-1.0, 1.0, self.width, device=self.device, dtype=torch.float32)
        self.grid_y = torch.linspace(-1.0, 1.0, self.height, device=self.device, dtype=torch.float32)

        self._lib = _library()
        with torch.cuda.device(self.device):
            err = self._lib.metric_l2_init()
            if err:
                raise RuntimeError(f"metric_l2_init failed with CUDA error {err}")
            self._last_done_event = torch.cuda.Event(enable_timing=False)
        self._last_stream_id: int = 0
        ws_bytes = int(self._lib.metric_l2_workspace_bytes(self.height, self.width, self.num_bands))
        self.workspace_bytes = ws_bytes
        self.workspace = torch.empty(ws_bytes, device=self.device, dtype=torch.uint8)

    def _validate_out(self, out: torch.Tensor) -> None:
        expected = (1, 2, self.height, self.width)
        if (
            tuple(out.shape) != expected
            or out.dtype != torch.float32
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"Expected contiguous FP32 CUDA output tensor of shape {expected} on {self.device}, "
                f"got shape={tuple(out.shape)} dtype={out.dtype} device={out.device} contiguous={out.is_contiguous()}"
            )

    def run_into(
        self,
        im0: torch.Tensor,
        im1: torch.Tensor,
        fwd: torch.Tensor,
        bwd: torch.Tensor,
        out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run banded MetricNet writing FP32 [1, 2, H, W] into ``out``. CUDA-graph safe."""
        self._validate_out(out)
        if (
            im0.shape != (1, 3, self.height, self.width)
            or im1.shape != (1, 3, self.height, self.width)
            or fwd.shape != (1, 2, self.height, self.width)
            or bwd.shape != (1, 2, self.height, self.width)
        ):
            raise ValueError(
                f"Expected im0/im1 [1,3,{self.height},{self.width}] and fwd/bwd [1,2,{self.height},{self.width}]"
            )
        if (
            im0.device != self.device
            or im1.device != self.device
            or fwd.device != self.device
            or bwd.device != self.device
        ):
            raise ValueError(
                f"Expected im0/im1/fwd/bwd on {self.device}, got "
                f"{(im0.device, im1.device, fwd.device, bwd.device)}"
            )
        if im0.dtype != torch.float16 or im1.dtype != torch.float16:
            im0 = im0.half()
            im1 = im1.half()
        if fwd.dtype != bwd.dtype or fwd.dtype not in (torch.float32, torch.float16):
            raise TypeError("fwd and bwd must share FP32 or FP16 dtype")
        if not im0.is_contiguous():
            im0 = im0.contiguous()
        if not im1.is_contiguous():
            im1 = im1.contiguous()
        if not fwd.is_contiguous():
            fwd = fwd.contiguous()
        if not bwd.is_contiguous():
            bwd = bwd.contiguous()

        fp32_flow = int(fwd.dtype == torch.float32)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            stream_id = int(stream.cuda_stream)
            if not capturing and self._last_stream_id not in (0, stream_id):
                stream.wait_event(self._last_done_event)
            for t in (im0, im1, fwd, bwd, out, self.workspace):
                t.record_stream(stream)
            code = self._lib.metric_l2_run(
                self.grid_x.data_ptr(),
                self.grid_y.data_ptr(),
                im0.data_ptr(),
                im1.data_ptr(),
                fwd.data_ptr(),
                bwd.data_ptr(),
                fp32_flow,
                self.w0.data_ptr(), self.b0.data_ptr(),
                self.w1.data_ptr(), self.b1.data_ptr(), self.s1,
                self.w2.data_ptr(), self.b2.data_ptr(), self.s2,
                self.w3.data_ptr(), self.b3.data_ptr(), self.s3,
                self.w4.data_ptr(), self.b4.data_ptr(), self.s4,
                self.workspace.data_ptr(),
                out.data_ptr(),
                self.height,
                self.width,
                self.num_bands,
                stream.cuda_stream,
            )
            if code:
                raise RuntimeError(f"metric_l2_run CUDA error {code}")
            if not capturing:
                self._last_done_event.record(stream)
                self._last_stream_id = stream_id
        return out.split(1, dim=1)

    def __call__(
        self,
        im0: torch.Tensor,
        im1: torch.Tensor,
        fwd: torch.Tensor,
        bwd: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.empty((1, 2, self.height, self.width), device=self.device, dtype=torch.float32)
        return self.run_into(im0, im1, fwd, bwd, out)

    def run_from_nchw14(
        self,
        packed_nchw14: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the 5-layer banded CNN directly on pre-packed FP16 [1, 14, H, W] input."""
        if (
            packed_nchw14.shape != (1, 14, self.height, self.width)
            or packed_nchw14.dtype != torch.float16
            or packed_nchw14.device != self.device
        ):
            raise ValueError(
                f"Expected FP16 [1,14,{self.height},{self.width}] on {self.device}, "
                f"got {tuple(packed_nchw14.shape)} {packed_nchw14.dtype} {packed_nchw14.device}"
            )
        if not packed_nchw14.is_contiguous():
            packed_nchw14 = packed_nchw14.contiguous()
        if out is None:
            out = torch.empty((1, 2, self.height, self.width), device=self.device, dtype=torch.float32)
        else:
            self._validate_out(out)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            stream_id = int(stream.cuda_stream)
            if not capturing and self._last_stream_id not in (0, stream_id):
                stream.wait_event(self._last_done_event)
            for t in (packed_nchw14, out, self.workspace):
                t.record_stream(stream)
            code = self._lib.metric_l2_run_from_nchw14(
                packed_nchw14.data_ptr(),
                self.w0.data_ptr(), self.b0.data_ptr(),
                self.w1.data_ptr(), self.b1.data_ptr(), self.s1,
                self.w2.data_ptr(), self.b2.data_ptr(), self.s2,
                self.w3.data_ptr(), self.b3.data_ptr(), self.s3,
                self.w4.data_ptr(), self.b4.data_ptr(), self.s4,
                self.workspace.data_ptr(),
                out.data_ptr(),
                self.height,
                self.width,
                self.num_bands,
                stream.cuda_stream,
            )
            if code:
                raise RuntimeError(f"metric_l2_run_from_nchw14 CUDA error {code}")
            if not capturing:
                self._last_done_event.record(stream)
                self._last_stream_id = stream_id
        return out.split(1, dim=1)


def create_metric_l2_engine(**kwargs) -> MetricL2Engine:
    """Factory returning a drop-in Phase C Direct SM89 MetricL2Engine."""
    return MetricL2Engine(**kwargs)
