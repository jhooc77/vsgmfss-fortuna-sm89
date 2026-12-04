"""Phase B S5: Fused GridNet Tail + 1088->1080 Bilinear + BT.709 + YUV420P8/P10.

Drop-in runtime & ONNX/TRT builder module (strictly disjoint from native_stages.py,
native_synthesis.py, and yuv.py for clean integration with S2 in bench-verifier).
"""

from __future__ import annotations

import atexit
import ctypes
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import threading
from typing import Optional

import numpy as np
import torch

from .color import FILTERS
from .native_grid import _region

ROOT = Path(__file__).resolve().parent
PKG_ROOT = ROOT.parent
DEFAULT_CHECKPOINT = PKG_ROOT / "models" / "fusionnet_base.pkl"
DEFAULT_JOINEDTAIL_ONNX = (
    PKG_ROOT / "최적화 자료" / "2026-11-30" / "실험 기록" / "joinedtail.onnx"
)
TAIL_CUTOFF_NODE = "/residual_model_tail/prefix/prefix.1/LeakyRelu"
TAIL_FEAT_OUTPUT_NAME = "tail_feat"


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    dll_path = ROOT / "tail_yuv_fused.dll"
    lib = ctypes.CDLL(str(dll_path))
    ptr = ctypes.c_void_p
    c_int = ctypes.c_int

    lib.tail_yuv_fused_configure.argtypes = []
    lib.tail_yuv_fused_configure.restype = c_int

    lib.tail_yuv_get_occupancy.argtypes = [ctypes.POINTER(c_int), ctypes.POINTER(c_int)]
    lib.tail_yuv_get_occupancy.restype = c_int

    lib.tail_yuv_resolve_host_ptr.argtypes = [ptr, ctypes.POINTER(ptr)]
    lib.tail_yuv_resolve_host_ptr.restype = c_int

    lib.tail_yuv_fused_run.argtypes = [
        ptr,  # tail_feat_hwc8
        ptr,  # w_mid_mid
        ptr,  # b_mid_mid
        ptr,  # w_lo_mid
        ptr,  # b_lo_mid
        ptr,  # w_hi_mid
        ptr,  # b_hi_mid
        ptr,  # w_mid_lo
        ptr,  # b_mid_lo
        ptr,  # w_mid_hi
        ptr,  # b_mid_hi
        ptr,  # w_corners
        ptr,  # b_corners
        ptr,  # chroma_workspace
        ptr,  # dest_ptr
        c_int,  # dest_is_host_pinned
        c_int,  # bits
        ctypes.POINTER(ctypes.c_float),  # dx_host
        ctypes.POINTER(ctypes.c_float),  # dy_host
        c_int,  # b_row_mode
        ptr,  # stream_ptr
    ]
    lib.tail_yuv_fused_run.restype = c_int

    lib.tail_yuv_fused_stage1_band.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
        ptr, ptr, c_int, c_int, c_int, c_int, c_int, ptr,
    ]
    lib.tail_yuv_fused_stage1_band.restype = c_int

    lib.tail_yuv_fused_stage2.argtypes = [
        ptr, ptr, c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ptr,
    ]
    lib.tail_yuv_fused_stage2.restype = c_int

    lib.tail_yuv_fused_run_hw.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
        ptr, ptr, c_int, c_int,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        c_int, c_int, c_int, c_int, c_int, ptr,
    ]
    lib.tail_yuv_fused_run_hw.restype = c_int

    lib.tail_yuv_fused_stage1_band_hw.argtypes = [
        ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr, ptr,
        ptr, ptr, c_int, c_int, c_int, c_int, c_int,
        c_int, c_int, c_int, c_int, ptr,
    ]
    lib.tail_yuv_fused_stage1_band_hw.restype = c_int

    lib.tail_yuv_fused_stage2_hw.argtypes = [
        ptr, ptr, c_int, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        c_int, c_int, ptr,
    ]
    lib.tail_yuv_fused_stage2_hw.restype = c_int
    return lib


_CONFIGURED_DEVICES: set[int] = set()
_PENDING_MAPPED_LOCK = threading.Lock()
_PENDING_MAPPED_DESTS: list[tuple[torch.Tensor, torch.cuda.Event]] = []


def _prune_or_drain_mapped_dests(sync: bool = False) -> None:
    with _PENDING_MAPPED_LOCK:
        if not _PENDING_MAPPED_DESTS:
            return
        if sync:
            pending = list(_PENDING_MAPPED_DESTS)
            _PENDING_MAPPED_DESTS.clear()
        else:
            remaining: list[tuple[torch.Tensor, torch.cuda.Event]] = []
            for buf, ev in _PENDING_MAPPED_DESTS:
                try:
                    if not ev.query():
                        remaining.append((buf, ev))
                except Exception:
                    pass
            _PENDING_MAPPED_DESTS[:] = remaining
            return
    for _buf, ev in pending:
        try:
            ev.synchronize()
        except Exception:
            pass


def _retain_mapped_dest(dest: torch.Tensor, stream: torch.cuda.Stream) -> None:
    _prune_or_drain_mapped_dests(sync=False)
    ev = torch.cuda.Event(enable_timing=False)
    ev.record(stream)
    with _PENDING_MAPPED_LOCK:
        _PENDING_MAPPED_DESTS.append((dest, ev))


atexit.register(_prune_or_drain_mapped_dests, True)


def _ensure_configured(device: torch.device) -> None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _CONFIGURED_DEVICES:
        with torch.cuda.device(device):
            code = _library().tail_yuv_fused_configure()
            if code != 0:
                raise RuntimeError(f"tail_yuv_fused_configure failed with CUDA error {code}")
        _CONFIGURED_DEVICES.add(idx)


def _compose_region_fp64(
    expand_w: np.ndarray,
    expand_b: np.ndarray,
    last_w: np.ndarray,
    last_b: np.ndarray,
    vertical: str,
    horizontal: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose expand(64->256,3x3) -> PixelShuffle(2) -> conv_last(64->3,3x3) in FP64."""
    y_phases, _, y_origin, _ = _region(vertical, 544)
    x_phases, _, x_origin, _ = _region(horizontal, 960)
    height = 2 * len(y_phases)
    width = 2 * len(x_phases)
    weight = np.zeros((3, len(y_phases), len(x_phases), 64, height, width), dtype=np.float64)
    bias = np.broadcast_to(last_b[:, None, None], weight.shape[:3]).copy()
    for iy, (py, coarse_y) in enumerate(y_phases):
        for ix, (px, coarse_x) in enumerate(x_phases):
            for ky in range(3):
                if (vertical, ky) in (("lo", 0), ("hi", 2)):
                    continue
                dy, fy = divmod(py + ky - 1, 2)
                for kx in range(3):
                    if (horizontal, kx) in (("lo", 0), ("hi", 2)):
                        continue
                    dx, fx = divmod(px + kx - 1, 2)
                    rgb = last_w[:, :, ky, kx]
                    block = np.einsum("of,fcij->ocij", rgb, expand_w[:, fy, fx], optimize=True)
                    bias[:, iy, ix] += rgb @ expand_b[:, fy, fx]
                    for j in range(3):
                        y = coarse_y + dy + j - 1 - y_origin
                        if 0 <= y < height:
                            for k in range(3):
                                x = coarse_x + dx + k - 1 - x_origin
                                if 0 <= x < width:
                                    weight[:, iy, ix, :, y, x] += block[:, :, j, k]
    return weight, bias


def compose_tail_weights_numpy(checkpoint_path: Path = DEFAULT_CHECKPOINT) -> dict[str, np.ndarray]:
    """Compose exact FP64 tail kernels and pack into SM89 HMMA + edge tensor layouts."""
    sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"Expected state_dict mapping in {checkpoint_path}, got {type(sd).__name__}")
    expected_shapes = {
        "residual_model_tail.upsample.0.weight": (256, 64, 3, 3),
        "residual_model_tail.upsample.0.bias": (256,),
        "residual_model_tail.conv_last.weight": (3, 64, 3, 3),
        "residual_model_tail.conv_last.bias": (3,),
    }
    for key, exp_shape in expected_shapes.items():
        if key not in sd:
            raise ValueError(f"Missing required tail checkpoint key: {key}")
        t = sd[key]
        if not isinstance(t, torch.Tensor) or tuple(t.shape) != exp_shape:
            raise ValueError(
                f"Malformed tail checkpoint tensor {key}: expected shape {exp_shape}, "
                f"got {tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__}"
            )
    ew = sd["residual_model_tail.upsample.0.weight"].double().numpy().reshape(64, 2, 2, 64, 3, 3)
    eb = sd["residual_model_tail.upsample.0.bias"].double().numpy().reshape(64, 2, 2)
    lw = sd["residual_model_tail.conv_last.weight"].double().numpy()
    lb = sd["residual_model_tail.conv_last.bias"].double().numpy()
    for name, arr in (
        ("upsample.0.weight", ew),
        ("upsample.0.bias", eb),
        ("conv_last.weight", lw),
        ("conv_last.bias", lb),
    ):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite value in tail checkpoint tensor {name}")

    regions = {
        (v, h): _compose_region_fp64(ew, eb, lw, lb, v, h)
        for v in ("lo", "mid", "hi")
        for h in ("lo", "mid", "hi")
    }

    # 1) Interior 4x4 kernel: [3, 2, 2, 64, 4, 4] -> padded N=16 [iy*8 + ix*4 + rgb, ky, kx, c]
    w_mm, b_mm = regions[("mid", "mid")]
    w16_full = np.zeros((16, 4, 4, 64), dtype=np.float16)
    b32_full = np.zeros((16,), dtype=np.float32)
    for iy in range(2):
        for ix in range(2):
            for rgb in range(3):
                n = iy * 8 + ix * 4 + rgb
                # w_mm[rgb, iy, ix, c, ky, kx] -> [ky, kx, c]
                w16_full[n] = np.transpose(w_mm[rgb, iy, ix], (1, 2, 0)).astype(np.float16)
                b32_full[n] = float(b_mm[rgb, iy, ix])

    # Pack into exact mma.sync.aligned.m16n8k16.row.col B-fragment lane order:
    # shape [4(ky), 4(kx), 4(ck), 32(lane), 8(halfs = uint4)]
    w_mm_packed = np.empty((4, 4, 4, 32, 8), dtype=np.float16)
    for ky in range(4):
        for kx in range(4):
            for ck in range(4):
                for lane in range(32):
                    grp = lane >> 2       # 0..7
                    tig = lane & 3        # 0..3
                    n0 = grp
                    n1 = 8 + grp
                    k0 = ck * 16 + tig * 2
                    k1 = k0 + 8
                    w_mm_packed[ky, kx, ck, lane, 0] = w16_full[n0, ky, kx, k0 + 0]
                    w_mm_packed[ky, kx, ck, lane, 1] = w16_full[n0, ky, kx, k0 + 1]
                    w_mm_packed[ky, kx, ck, lane, 2] = w16_full[n0, ky, kx, k1 + 0]
                    w_mm_packed[ky, kx, ck, lane, 3] = w16_full[n0, ky, kx, k1 + 1]
                    w_mm_packed[ky, kx, ck, lane, 4] = w16_full[n1, ky, kx, k0 + 0]
                    w_mm_packed[ky, kx, ck, lane, 5] = w16_full[n1, ky, kx, k0 + 1]
                    w_mm_packed[ky, kx, ck, lane, 6] = w16_full[n1, ky, kx, k1 + 0]
                    w_mm_packed[ky, kx, ck, lane, 7] = w16_full[n1, ky, kx, k1 + 1]

    # 2) Top & bottom edges: [3, 1, 2, 64, 2, 4] -> [ix*3 + rgb, ky, kx, c] (FP32)
    def pack_horiz_edge(v: str) -> tuple[np.ndarray, np.ndarray]:
        w, b = regions[(v, "mid")]
        wo = np.empty((6, 2, 4, 64), dtype=np.float32)
        bo = np.empty((6,), dtype=np.float32)
        for ix in range(2):
            for rgb in range(3):
                o = ix * 3 + rgb
                wo[o] = np.transpose(w[rgb, 0, ix], (1, 2, 0)).astype(np.float32)
                bo[o] = float(b[rgb, 0, ix])
        return wo, bo

    w_lo_mid, b_lo_mid = pack_horiz_edge("lo")
    w_hi_mid, b_hi_mid = pack_horiz_edge("hi")

    # 3) Left & right edges: [3, 2, 1, 64, 4, 2] -> [iy*3 + rgb, ky, kx, c] (FP32)
    def pack_vert_edge(h: str) -> tuple[np.ndarray, np.ndarray]:
        w, b = regions[("mid", h)]
        wo = np.empty((6, 4, 2, 64), dtype=np.float32)
        bo = np.empty((6,), dtype=np.float32)
        for iy in range(2):
            for rgb in range(3):
                o = iy * 3 + rgb
                wo[o] = np.transpose(w[rgb, iy, 0], (1, 2, 0)).astype(np.float32)
                bo[o] = float(b[rgb, iy, 0])
        return wo, bo

    w_mid_lo, b_mid_lo = pack_vert_edge("lo")
    w_mid_hi, b_mid_hi = pack_vert_edge("hi")

    # 4) 4 Corners: [corner(0=lo_lo, 1=lo_hi, 2=hi_lo, 3=hi_hi), rgb, ky, kx, c] (FP32)
    w_corners = np.empty((4, 3, 2, 2, 64), dtype=np.float32)
    b_corners = np.empty((4, 3), dtype=np.float32)
    for cid, (v, h) in enumerate((("lo", "lo"), ("lo", "hi"), ("hi", "lo"), ("hi", "hi"))):
        w, b = regions[(v, h)]
        for rgb in range(3):
            w_corners[cid, rgb] = np.transpose(w[rgb, 0, 0], (1, 2, 0)).astype(np.float32)
            b_corners[cid, rgb] = float(b[rgb, 0, 0])

    packed = {
        "w_mid_mid": np.ascontiguousarray(w_mm_packed),
        "b_mid_mid": np.ascontiguousarray(b32_full),
        "w_lo_mid": np.ascontiguousarray(w_lo_mid),
        "b_lo_mid": np.ascontiguousarray(b_lo_mid),
        "w_hi_mid": np.ascontiguousarray(w_hi_mid),
        "b_hi_mid": np.ascontiguousarray(b_hi_mid),
        "w_mid_lo": np.ascontiguousarray(w_mid_lo),
        "b_mid_lo": np.ascontiguousarray(b_mid_lo),
        "w_mid_hi": np.ascontiguousarray(w_mid_hi),
        "b_mid_hi": np.ascontiguousarray(b_mid_hi),
        "w_corners": np.ascontiguousarray(w_corners),
        "b_corners": np.ascontiguousarray(b_corners),
    }
    for pname, parr in packed.items():
        if not np.isfinite(parr).all():
            raise ValueError(f"Non-finite value after packing composed tail {pname}")
    return packed


@dataclass(frozen=True)
class TailWeightsGPU:
    w_mid_mid: torch.Tensor
    b_mid_mid: torch.Tensor
    w_lo_mid: torch.Tensor
    b_lo_mid: torch.Tensor
    w_hi_mid: torch.Tensor
    b_hi_mid: torch.Tensor
    w_mid_lo: torch.Tensor
    b_mid_lo: torch.Tensor
    w_mid_hi: torch.Tensor
    b_mid_hi: torch.Tensor
    w_corners: torch.Tensor
    b_corners: torch.Tensor

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        self.w_mid_mid.record_stream(stream)
        self.b_mid_mid.record_stream(stream)
        self.w_lo_mid.record_stream(stream)
        self.b_lo_mid.record_stream(stream)
        self.w_hi_mid.record_stream(stream)
        self.b_hi_mid.record_stream(stream)
        self.w_mid_lo.record_stream(stream)
        self.b_mid_lo.record_stream(stream)
        self.w_mid_hi.record_stream(stream)
        self.b_mid_hi.record_stream(stream)
        self.w_corners.record_stream(stream)
        self.b_corners.record_stream(stream)


@lru_cache(maxsize=4)
def load_tail_weights(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    device: str | torch.device = "cuda",
) -> TailWeightsGPU:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("TailWeightsGPU requires a CUDA device")
    packed = compose_tail_weights_numpy(Path(checkpoint_path))
    with torch.cuda.device(dev):
        return TailWeightsGPU(
            **{k: torch.from_numpy(v).to(device=dev, non_blocking=False) for k, v in packed.items()}
        )


@lru_cache(maxsize=4)
def _filter_ctypes(kernel: str) -> tuple[ctypes.Array, ctypes.Array]:
    if kernel not in FILTERS:
        raise ValueError(f"Unsupported chroma resampling kernel: {kernel}")
    dx, dy = FILTERS[kernel][-2:]
    arr_t = ctypes.c_float * 12
    return arr_t(*dx), arr_t(*dy)


def pack_tail_yuv(
    tail_feat: torch.Tensor,
    bits: int,
    kernel: str = "lanczos",
    *,
    dest: Optional[torch.Tensor] = None,
    workspace: Optional[torch.Tensor] = None,
    weights: Optional[TailWeightsGPU] = None,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    b_row_mode: int = 0,
    out_height: Optional[int] = None,
    out_width: Optional[int] = None,
) -> torch.Tensor:
    """Drop-in replacement for pack_native_yuv consuming pre-tail HWC8 features.

    Supports arbitrary even output `(out_height, out_width) >= (128, 128)` with
    `(fine_h, fine_w) = (2 * H1, 2 * W1)` and exact 2D `align_corners=False` bilinear.
    Preserves the specialized 1080p (`1080x1920`, `W_OUT=120`) fast path bit-for-bit.
    """
    if (
        not isinstance(tail_feat, torch.Tensor)
        or tail_feat.ndim != 4
        or tail_feat.shape[0] != 1
        or tail_feat.shape[1] != 64
        or tail_feat.dtype != torch.float16
        or not tail_feat.is_cuda
        or not tail_feat.is_contiguous(memory_format=torch.channels_last)
    ):
        raise ValueError(
            "Expected contiguous channels_last (HWC8) CUDA FP16 tensor of shape (1, 64, H1, W1)"
        )
    h1, w1 = int(tail_feat.shape[2]), int(tail_feat.shape[3])
    if h1 < 64 or w1 < 64 or (h1 & 1) != 0 or (w1 & 1) != 0:
        raise ValueError(f"Expected even H1, W1 >= 64 for tail_feat, got ({h1}, {w1})")
    fine_h, fine_w = h1 * 2, w1 * 2
    if out_height is None and out_width is None:
        if (h1, w1) == (544, 960):
            out_h, out_w = 1080, 1920
        else:
            out_h, out_w = fine_h, fine_w
    elif out_height is None or out_width is None:
        raise ValueError("Specify both out_height and out_width, or omit both")
    else:
        out_h, out_w = int(out_height), int(out_width)
    if (
        out_h < 128
        or out_w < 128
        or (out_h & 1) != 0
        or (out_w & 1) != 0
        or fine_h < out_h
        or fine_w < out_w
        or fine_w * 2 > out_w * 3
    ):
        raise ValueError(
            f"Invalid output/fine geometry: out=({out_h}, {out_w}), fine=({fine_h}, {fine_w})"
        )
    if bits not in (8, 10):
        raise ValueError("Expected 8- or 10-bit output")
    if b_row_mode not in (0, 1, 2, 3):
        raise ValueError(f"Expected b_row_mode in (0, 1, 2, 3), got {b_row_mode}")

    length = out_h * out_w * 3 // 2
    dtype = torch.uint8 if bits == 8 else torch.uint16
    dev = tail_feat.device

    if tail_feat.data_ptr() % 16 != 0:
        with torch.cuda.device(dev):
            tail_feat = tail_feat.clone(memory_format=torch.channels_last)
        if tail_feat.data_ptr() % 16 != 0:
            raise ValueError(
                f"Expected 16-byte aligned tail_feat buffer for uint4 loads, got 0x{tail_feat.data_ptr():x}"
            )

    if dest is None:
        dest = torch.empty(length, device=dev, dtype=dtype)
        dest_is_host_pinned = 0
    else:
        if (
            not isinstance(dest, torch.Tensor)
            or dest.shape != (length,)
            or dest.dtype != dtype
            or not dest.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous 1D YUV buffer of length {length}")
        if dest.data_ptr() % 16 != 0:
            raise ValueError(
                f"Expected 16-byte aligned YUV destination buffer for uint4 stores, got 0x{dest.data_ptr():x}"
            )
        if dest.device == dev:
            dest_is_host_pinned = 0
        elif dest.device.type == "cpu" and dest.is_pinned():
            dest_is_host_pinned = 1
        else:
            raise ValueError(
                "Expected destination buffer on matching CUDA device or in pinned host memory"
            )

    if workspace is None:
        chroma = torch.empty((2, out_h, out_w), device=dev, dtype=torch.float16)
    else:
        if (
            not isinstance(workspace, torch.Tensor)
            or workspace.shape != (2, out_h, out_w)
            or workspace.dtype != torch.float16
            or workspace.device != dev
            or not workspace.is_contiguous()
        ):
            raise ValueError(f"Expected contiguous CUDA FP16 workspace of shape (2, {out_h}, {out_w})")
        if workspace.data_ptr() % 16 != 0:
            raise ValueError(
                f"Expected 16-byte aligned CUDA FP16 workspace for uint4 stores, got 0x{workspace.data_ptr():x}"
            )
        chroma = workspace

    w = load_tail_weights(str(checkpoint_path), dev) if weights is None else weights
    dx_c, dy_c = _filter_ctypes(kernel)
    _ensure_configured(dev)

    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev)
        capturing = torch.cuda.is_current_stream_capturing()
        tail_feat.record_stream(stream)
        chroma.record_stream(stream)
        if dest_is_host_pinned == 0:
            dest.record_stream(stream)
        w.record_stream(stream)

        if (out_h, out_w, fine_h, fine_w) == (1080, 1920, 1088, 1920):
            code = _library().tail_yuv_fused_run(
                tail_feat.data_ptr(),
                w.w_mid_mid.data_ptr(),
                w.b_mid_mid.data_ptr(),
                w.w_lo_mid.data_ptr(),
                w.b_lo_mid.data_ptr(),
                w.w_hi_mid.data_ptr(),
                w.b_hi_mid.data_ptr(),
                w.w_mid_lo.data_ptr(),
                w.b_mid_lo.data_ptr(),
                w.w_mid_hi.data_ptr(),
                w.b_mid_hi.data_ptr(),
                w.w_corners.data_ptr(),
                w.b_corners.data_ptr(),
                chroma.data_ptr(),
                dest.data_ptr(),
                dest_is_host_pinned,
                bits,
                dx_c,
                dy_c,
                b_row_mode,
                stream.cuda_stream,
            )
        else:
            code = _library().tail_yuv_fused_run_hw(
                tail_feat.data_ptr(),
                w.w_mid_mid.data_ptr(),
                w.b_mid_mid.data_ptr(),
                w.w_lo_mid.data_ptr(),
                w.b_lo_mid.data_ptr(),
                w.w_hi_mid.data_ptr(),
                w.b_hi_mid.data_ptr(),
                w.w_mid_lo.data_ptr(),
                w.b_mid_lo.data_ptr(),
                w.w_mid_hi.data_ptr(),
                w.b_mid_hi.data_ptr(),
                w.w_corners.data_ptr(),
                w.b_corners.data_ptr(),
                chroma.data_ptr(),
                dest.data_ptr(),
                dest_is_host_pinned,
                bits,
                dx_c,
                dy_c,
                b_row_mode,
                out_h,
                out_w,
                fine_h,
                fine_w,
                stream.cuda_stream,
            )
        if code != 0:
            raise RuntimeError(f"tail_yuv_fused_run failed with CUDA error {code}")
        if dest_is_host_pinned == 1 and not capturing:
            _retain_mapped_dest(dest, stream)
    return dest


class FusedTailYUV:
    """Stateful callable matching pack_native_yuv(tail_feat, dest=...) with preloaded weights."""

    def __init__(
        self,
        bits: int,
        kernel: str = "lanczos",
        *,
        device: str | torch.device = "cuda",
        checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
        b_row_mode: int = 0,
        height: int = 1080,
        width: int = 1920,
    ):
        self.height = int(height)
        self.width = int(width)
        if self.height < 128 or self.width < 128 or (self.height & 1) != 0 or (self.width & 1) != 0:
            raise ValueError(
                f"FusedTailYUV requires even output dims >= 128x128, got ({self.height}, {self.width})"
            )
        self.bits = bits
        self.kernel = kernel
        self.device = torch.device(device)
        self.b_row_mode = b_row_mode
        self.weights = load_tail_weights(str(checkpoint_path), self.device)
        self.workspace = torch.empty((2, self.height, self.width), device=self.device, dtype=torch.float16)
        self._ws_lock = threading.Lock()
        self._ws_done_event = torch.cuda.Event(enable_timing=False)
        self._ws_event_recorded = False
        _ensure_configured(self.device)

    def __call__(self, tail_feat: torch.Tensor, *, dest: Optional[torch.Tensor] = None) -> torch.Tensor:
        with self._ws_lock, torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            if not capturing and self._ws_event_recorded:
                stream.wait_event(self._ws_done_event)
            try:
                return pack_tail_yuv(
                    tail_feat,
                    self.bits,
                    self.kernel,
                    dest=dest,
                    workspace=self.workspace,
                    weights=self.weights,
                    b_row_mode=self.b_row_mode,
                    out_height=self.height,
                    out_width=self.width,
                )
            finally:
                if not capturing:
                    self._ws_done_event.record(stream)
                    self._ws_event_recorded = True


def strip_tail_from_onnx(model):
    """Strip the 34-node GridNet tail subgraph after prefix.1/LeakyRelu from an ONNX ModelProto.

    Exposes output 'tail_feat' [1, 64, 544, 960] FP16 (for HWC8 TRT binding), completely
    disjoint from S2's upXX/Add_17 surgery.
    """
    import onnx
    from onnx import TensorProto, helper

    g = model.graph
    cut_idx = next(
        (i for i, n in enumerate(g.node) if n.name == TAIL_CUTOFF_NODE),
        None,
    )
    if cut_idx is None:
        raise ValueError(f"Could not find cutoff node {TAIL_CUTOFF_NODE} in ONNX graph")

    # Verify every node after cut_idx belongs to the tail subgraph.
    for n in g.node[cut_idx + 1 :]:
        if not (n.name.startswith("tail_") or n.name == "image"):
            raise ValueError(f"Unexpected non-tail node after cutoff: {n.name} ({n.op_type})")

    old_out = g.node[cut_idx].output[0]
    g.node[cut_idx].output[0] = TAIL_FEAT_OUTPUT_NAME
    del g.node[cut_idx + 1 :]

    # Prune unused tail initializers.
    used = {inp for n in g.node for inp in n.input}
    kept_inits = [v for v in g.initializer if v.name in used]
    del g.initializer[:]
    g.initializer.extend(kept_inits)

    # Replace graph output with tail_feat [1, 64, 544, 960] FP16.
    del g.output[:]
    g.output.append(
        helper.make_tensor_value_info(
            TAIL_FEAT_OUTPUT_NAME, TensorProto.FLOAT16, [1, 64, 544, 960]
        )
    )
    del g.value_info[:]
    onnx.checker.check_model(model)
    return model, old_out


def build_notail_trt_plan(
    joinedtail_onnx: Path = DEFAULT_JOINEDTAIL_ONNX,
    output_plan: Optional[Path] = None,
    *,
    save_timing_cache: Optional[Path] = None,
    load_timing_cache: Optional[Path] = None,
    workspace_mb: int = 2500,
    avg_timing_iterations: int = 4,
) -> bytes:
    """Build fusion_phaseB_s5_notail_1920x1088.plan using exact opt3tile builder settings."""
    import onnx
    import tensorrt as trt

    model = onnx.load(str(joinedtail_onnx))
    model, _ = strip_tail_from_onnx(model)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.SerializeToString()):
        raise RuntimeError(
            "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        )

    for i in range(network.num_inputs):
        t = network.get_input(i)
        if t.name != "input0":
            t.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    for i in range(network.num_outputs):
        t = network.get_output(i)
        t.allowed_formats = 1 << int(trt.TensorFormat.HWC8)

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.max_aux_streams = 0
    config.builder_optimization_level = 3
    config.tiling_optimization_level = trt.TilingOptimizationLevel.FAST
    config.avg_timing_iterations = avg_timing_iterations
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)

    if load_timing_cache is not None and Path(load_timing_cache).is_file():
        cache = config.create_timing_cache(Path(load_timing_cache).read_bytes())
        if not config.set_timing_cache(cache, False):
            raise RuntimeError(f"Timing cache rejected: {load_timing_cache}")
    elif save_timing_cache is not None:
        cache = config.create_timing_cache(b"")
        config.set_timing_cache(cache, False)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build fusion_phaseB_s5_notail plan")
    plan_bytes = bytes(plan)

    if output_plan is not None:
        out = Path(output_plan)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(plan_bytes)
    if save_timing_cache is not None:
        tc = config.get_timing_cache()
        if tc is not None:
            tc_out = Path(save_timing_cache)
            tc_out.parent.mkdir(parents=True, exist_ok=True)
            tc_out.write_bytes(bytes(tc.serialize()))
    return plan_bytes
