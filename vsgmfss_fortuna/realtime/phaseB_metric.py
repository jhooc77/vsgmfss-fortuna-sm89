"""Phase B S1: 4-Band L2-Resident Shrinking-Halo SM89 MetricNet Engine.

Drop-in replacement for ``NativeMetric`` (``metric_native_kernel_1920x1088.plan`` +
``pack_metric``). Fuses warp-paired bidirectional geometry packing (16ch HWC8),
all five 3x3 convolutions (SM89 cp.async + ldmatrix + mma.sync.m16n8k16 FP32-acc
with prologue PReLU & zero-LDG SMEM residual skip), and final FP32
``tanh(logits) * 10`` inside 4 horizontal L2-resident bands (< 34 MiB ping-pong
scratchpad << 48 MiB RTX 4070 Ti L2).

Shrinking-halo bounds (RF = 5 px) guarantee 100% mathematical bit-for-bit identity
with full-frame 5-layer convolution across all band seams.
"""

from __future__ import annotations

import ctypes
from functools import lru_cache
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

    lib.metric_l2_workspace_bytes.argtypes = [c_int, c_int, c_int]
    lib.metric_l2_workspace_bytes.restype = ctypes.c_size_t

    lib.metric_l2_run.argtypes = [
        ptr, ptr,            # grid_x, grid_y
        ptr, ptr,            # im0, im1
        ptr, ptr, c_int,     # fwd, bwd, fp32_flow
        ptr, ptr,            # w0, b0
        ptr, ptr, c_float,   # w1, b1, s1
        ptr, ptr, c_float,   # w2, b2, s2
        ptr, ptr, c_float,   # w3, b3, s3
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
        ptr, ptr, c_float,   # w1, b1, s1
        ptr, ptr, c_float,   # w2, b2, s2
        ptr, ptr, c_float,   # w3, b3, s3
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


def pack_conv3x3_c16(weight: torch.Tensor, *, channel_slots=None) -> torch.Tensor:
    """Pack [CO%64==0, CI<=16, 3, 3] Conv2d weight -> [CO/64, 9, 64, 16] FP16."""
    co, ci, kh, kw = weight.shape
    if co % 64 != 0 or ci > 16 or (kh, kw) != (3, 3):
        raise ValueError(f"Expected [CO%64==0, CI<=16, 3, 3], got {tuple(weight.shape)}")
    w = torch.zeros((co, 16, 3, 3), dtype=torch.float16, device=weight.device)
    if channel_slots is None:
        w[:, :ci].copy_(weight.to(torch.float16))
    else:
        for dst_ch, src_ch in enumerate(channel_slots):
            if src_ch is not None:
                w[:, dst_ch].copy_(weight[:, src_ch].to(torch.float16))
    return w.reshape(co // 64, 64, 16, 9).permute(0, 3, 1, 2).contiguous()


def pack_conv3x3_c64(weight: torch.Tensor) -> torch.Tensor:
    """Pack [CO%64==0, CI%64==0, 3, 3] Conv2d weight -> [CI/64, CO/64, 9, 64, 64] FP16."""
    co, ci, kh, kw = weight.shape
    if co % 64 != 0 or ci % 64 != 0 or (kh, kw) != (3, 3):
        raise ValueError(f"Expected [CO%64==0, CI%64==0, 3, 3], got {tuple(weight.shape)}")
    return (
        weight.to(torch.float16)
        .reshape(co // 64, 64, ci // 64, 64, 9)
        .permute(2, 0, 4, 1, 3)
        .contiguous()
    )


def pack_conv3x3_out2(weight: torch.Tensor) -> torch.Tensor:
    """Pack [2, CI%64==0, 3, 3] Conv2d weight -> [CI/64, 9, 2, 64] FP16 (zero padding)."""
    co, ci, kh, kw = weight.shape
    if co != 2 or ci % 64 != 0 or (kh, kw) != (3, 3):
        raise ValueError(f"Expected [2, CI%64==0, 3, 3], got {tuple(weight.shape)}")
    return (
        weight.to(torch.float16)
        .reshape(2, ci // 64, 64, 9)
        .permute(1, 3, 0, 2)
        .contiguous()
    )


class MetricL2Engine:
    """Drop-in 4-band L2-resident SM89 MetricNet engine matching NativeMetric's API."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        state_dict: dict[str, torch.Tensor] | None = None,
        device: torch.device | str | None = None,
        height: int = H_NATIVE,
        width: int = W_NATIVE,
        num_bands: int = 4,
    ) -> None:
        if device is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        else:
            self.device = torch.device(device)
        self.height = int(height)
        self.width = int(width)
        self.num_bands = int(num_bands)

        # Compatibility attributes queried by NativeMidpoint
        self.use_fused_geometry = torch.cuda.get_device_capability(self.device) >= (8, 0)
        self.pixels = torch.empty(0, device=self.device, dtype=torch.float32)

        if state_dict is None:
            path = Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS
            state_dict = torch.load(path, map_location="cpu", weights_only=True)

        self.w0 = pack_conv3x3_c16(
            state_dict["metric_in.weight"], channel_slots=METRIC_IN_DIR_SLOTS
        ).to(self.device)
        self.b0 = state_dict["metric_in.bias"].to(dtype=torch.float32, device=self.device).contiguous()

        self.s1 = float(state_dict["metric_net1.0.weight"].item())
        self.w1 = pack_conv3x3_c64(state_dict["metric_net1.1.weight"]).to(self.device)
        self.b1 = state_dict["metric_net1.1.bias"].to(dtype=torch.float32, device=self.device).contiguous()

        self.s2 = float(state_dict["metric_net2.0.weight"].item())
        self.w2 = pack_conv3x3_c64(state_dict["metric_net2.1.weight"]).to(self.device)
        self.b2 = state_dict["metric_net2.1.bias"].to(dtype=torch.float32, device=self.device).contiguous()

        self.s3 = float(state_dict["metric_net3.0.weight"].item())
        self.w3 = pack_conv3x3_c64(state_dict["metric_net3.1.weight"]).to(self.device)
        self.b3 = state_dict["metric_net3.1.bias"].to(dtype=torch.float32, device=self.device).contiguous()

        self.s4 = float(state_dict["metric_out.0.weight"].item())
        self.w4 = pack_conv3x3_out2(state_dict["metric_out.1.weight"]).to(self.device)
        self.b4 = state_dict["metric_out.1.bias"].to(dtype=torch.float32, device=self.device).contiguous()

        # 1D linspace coordinate grids (6 KB total vs 4.18 MB 2D meshgrid)
        self.grid_x = torch.linspace(-1.0, 1.0, self.width, device=self.device, dtype=torch.float32)
        self.grid_y = torch.linspace(-1.0, 1.0, self.height, device=self.device, dtype=torch.float32)

        self._lib = _library()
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
        if packed_nchw14.shape != (1, 14, self.height, self.width) or packed_nchw14.dtype != torch.float16:
            raise ValueError(f"Expected FP16 [1,14,{self.height},{self.width}]")
        if not packed_nchw14.is_contiguous():
            packed_nchw14 = packed_nchw14.contiguous()
        if out is None:
            out = torch.empty((1, 2, self.height, self.width), device=self.device, dtype=torch.float32)
        else:
            self._validate_out(out)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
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
        return out.split(1, dim=1)


def create_metric_l2_engine(**kwargs) -> MetricL2Engine:
    """Factory returning a drop-in Phase B S1 MetricL2Engine."""
    return MetricL2Engine(**kwargs)
