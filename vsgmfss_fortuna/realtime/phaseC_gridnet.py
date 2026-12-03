"""GMFSS Base Phase C Zero-TRT 3-Stage L2-Banded GridNet Engine.

Zero TensorRT, zero Triton, strict FP16->FP32 Tensor Core accumulation:
- Uses `gridnet_l2_engine.dll` (best-per-shape SM89 kernels: `sm89_winograd_f2x2.cuh`
  V4-BN64H2 + 3-stage BK=64 Direct IGEMM + c16 head + banded s=2 Down + V6 Deconv4x4)
- Chains Banded Destination-Pull Projection (`native_projection_interleaved.dll`) directly
  into Stage 1/2 L2 bands and chains Stage 3 `tail_prefix` directly into banded
  `tail_yuv_fused.dll` Stage 1 + Stage 2 (0.0 bitwise band-seam diff, 100% CUDA-Graph safe).
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from functools import lru_cache
import math
from pathlib import Path
import threading
from typing import Optional
import weakref

import torch

from .phaseB_tail_yuv import (
    DEFAULT_CHECKPOINT,
    _ensure_configured as _tail_ensure_configured,
    _filter_ctypes as _tail_filter_ctypes,
    _library as _tail_library,
    load_tail_weights,
)

ROOT = Path(__file__).resolve().parent
_YUV_1080P_LEN = 1080 * 1920 * 3 // 2
_MAPPED_PTR_LOCK = threading.Lock()
_MAPPED_PTR_CACHE: dict[tuple[int, int], tuple[int, weakref.ref]] = {}


class _GridNetWeightsC(ctypes.Structure):
    _fields_ = [
        ("w_head_1", ctypes.c_void_p), ("b_head_1", ctypes.c_void_p),
        ("w_head1_1", ctypes.c_void_p), ("b_head1_1", ctypes.c_void_p),
        ("w_j_x00_dir", ctypes.c_void_p), ("u_j_x00_wino", ctypes.c_void_p), ("b_j_x00", ctypes.c_void_p),
        ("w_res01_1", ctypes.c_void_p), ("b_res01_1", ctypes.c_void_p),
        ("w_res01_3", ctypes.c_void_p), ("b_res01_3", ctypes.c_void_p),
        ("w_d10_1", ctypes.c_void_p), ("b_d10_1", ctypes.c_void_p),
        ("w_d11_1", ctypes.c_void_p), ("b_d11_1", ctypes.c_void_p),
        ("w_head2_1", ctypes.c_void_p), ("b_head2_1", ctypes.c_void_p),
        ("w_j_x10_dir", ctypes.c_void_p), ("u_j_x10_wino", ctypes.c_void_p), ("b_j_x10", ctypes.c_void_p),
        ("w_res11_1", ctypes.c_void_p), ("b_res11_1", ctypes.c_void_p),
        ("w_j_x11_dir", ctypes.c_void_p), ("u_j_x11_wino", ctypes.c_void_p), ("b_j_x11", ctypes.c_void_p),
        ("w_d20_1", ctypes.c_void_p), ("b_d20_1", ctypes.c_void_p),
        ("w_d21_1", ctypes.c_void_p), ("b_d21_1", ctypes.c_void_p),
        ("w_head3_1", ctypes.c_void_p), ("b_head3_1", ctypes.c_void_p),
        ("w_j_x20_dir", ctypes.c_void_p), ("b_j_x20", ctypes.c_void_p),
        ("w_res21_1", ctypes.c_void_p), ("b_res21_1", ctypes.c_void_p),
        ("w_j_x21_dir", ctypes.c_void_p), ("b_j_x21", ctypes.c_void_p),
        ("w_res24_1", ctypes.c_void_p), ("b_res24_1", ctypes.c_void_p),
        ("w_res24_3", ctypes.c_void_p), ("b_res24_3", ctypes.c_void_p),
        ("w_res25_1", ctypes.c_void_p), ("b_res25_1", ctypes.c_void_p),
        ("w_res25_3", ctypes.c_void_p), ("b_res25_3", ctypes.c_void_p),
        ("w_up14_1", ctypes.c_void_p), ("b_up14_1", ctypes.c_void_p),
        ("w_res14_1", ctypes.c_void_p), ("b_res14_1", ctypes.c_void_p),
        ("w_j_x14_dir", ctypes.c_void_p), ("u_j_x14_wino", ctypes.c_void_p), ("b_j_x14", ctypes.c_void_p),
        ("w_up15_1", ctypes.c_void_p), ("b_up15_1", ctypes.c_void_p),
        ("w_res15_1", ctypes.c_void_p), ("b_res15_1", ctypes.c_void_p),
        ("w_j_x15_dir", ctypes.c_void_p), ("u_j_x15_wino", ctypes.c_void_p), ("b_j_x15", ctypes.c_void_p),
        ("w_up04_1", ctypes.c_void_p), ("b_up04_1", ctypes.c_void_p),
        ("w_res04_1", ctypes.c_void_p), ("b_res04_1", ctypes.c_void_p),
        ("w_j_x04_dir", ctypes.c_void_p), ("u_j_x04_wino", ctypes.c_void_p), ("b_j_x04", ctypes.c_void_p),
        ("w_up05_1", ctypes.c_void_p), ("b_up05_1", ctypes.c_void_p),
        ("w_res05_1", ctypes.c_void_p), ("b_res05_1", ctypes.c_void_p),
        ("w_j_x05_dir", ctypes.c_void_p), ("u_j_x05_wino", ctypes.c_void_p), ("b_j_x05", ctypes.c_void_p),
        ("w_tail_pre", ctypes.c_void_p), ("b_tail_pre", ctypes.c_void_p),
        ("w_d10_poly", ctypes.c_void_p),
        ("w_d11_poly", ctypes.c_void_p),
        ("w_d20_poly", ctypes.c_void_p),
        ("w_d21_poly", ctypes.c_void_p),
        ("s_head_0", ctypes.c_float), ("s_head_2", ctypes.c_float),
        ("s_head1_0", ctypes.c_float), ("s_head1_2", ctypes.c_float),
        ("s_res01_0", ctypes.c_float), ("s_res01_2", ctypes.c_float),
        ("s_d10_0", ctypes.c_float), ("s_d10_2", ctypes.c_float),
        ("s_d11_0", ctypes.c_float), ("s_d11_2", ctypes.c_float),
        ("s_head2_0", ctypes.c_float), ("s_head2_2", ctypes.c_float),
        ("s_res11_0", ctypes.c_float), ("s_res11_2", ctypes.c_float),
        ("s_d20_0", ctypes.c_float), ("s_d20_2", ctypes.c_float),
        ("s_d21_0", ctypes.c_float), ("s_d21_2", ctypes.c_float),
        ("s_head3_0", ctypes.c_float), ("s_head3_2", ctypes.c_float),
        ("s_res21_0", ctypes.c_float), ("s_res21_2", ctypes.c_float),
        ("s_res24_0", ctypes.c_float), ("s_res24_2", ctypes.c_float),
        ("s_res25_0", ctypes.c_float), ("s_res25_2", ctypes.c_float),
        ("s_up14_0", ctypes.c_float), ("s_up14_2", ctypes.c_float),
        ("s_res14_0", ctypes.c_float), ("s_res14_2", ctypes.c_float),
        ("s_up15_0", ctypes.c_float), ("s_up15_2", ctypes.c_float),
        ("s_res15_0", ctypes.c_float), ("s_res15_2", ctypes.c_float),
        ("s_up04_0", ctypes.c_float), ("s_up04_2", ctypes.c_float),
        ("s_res04_0", ctypes.c_float), ("s_res04_2", ctypes.c_float),
        ("s_up05_0", ctypes.c_float), ("s_up05_2", ctypes.c_float),
        ("s_res05_0", ctypes.c_float), ("s_res05_2", ctypes.c_float),
        ("s_tail_pre", ctypes.c_float),
    ]


class _GridNetWorkspaceC(ctypes.Structure):
    _fields_ = [
        ("x01_full", ctypes.c_void_p),
        ("hd10_or_x14", ctypes.c_void_p),
        ("hd11_or_x15", ctypes.c_void_p),
        ("x11_full", ctypes.c_void_p),
        ("r2_buf0", ctypes.c_void_p),
        ("r2_buf1", ctypes.c_void_p),
        ("r2_buf2", ctypes.c_void_p),
        ("r2_buf3", ctypes.c_void_p),
        ("band_b", ctypes.c_void_p),
        ("band_c", ctypes.c_void_p),
        ("band_d", ctypes.c_void_p),
        ("band_e", ctypes.c_void_p),
        ("aux_stream", ctypes.c_void_p),
        ("ev_fork", ctypes.c_void_p),
        ("ev_join", ctypes.c_void_p),
    ]


@lru_cache(maxsize=1)
def _gridnet_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(ROOT / "gridnet_l2_engine.dll"))
    ptr, ci = ctypes.c_void_p, ctypes.c_int
    wp = ctypes.POINTER(_GridNetWeightsC)
    wsp = ctypes.POINTER(_GridNetWorkspaceC)

    lib.gridnet_l2_init.argtypes = []
    lib.gridnet_l2_init.restype = ci

    lib.gridnet_l2_stage1_band.argtypes = [ptr, ptr, wp, wsp, ci, ci, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_stage1_band.restype = ci

    lib.gridnet_l2_stage2a_band.argtypes = [ptr, wp, wsp, ci, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_stage2a_band.restype = ci

    lib.gridnet_l2_stage2b_row2.argtypes = [ptr, wp, wsp, ci, ci, ptr]
    lib.gridnet_l2_stage2b_row2.restype = ci

    lib.gridnet_l2_r2_head3_only.argtypes = [ptr, wp, wsp, ci, ci, ptr]
    lib.gridnet_l2_r2_head3_only.restype = ci

    lib.gridnet_l2_stage2bc_fused.argtypes = [ptr, wp, wsp, ci, ci, ptr]
    lib.gridnet_l2_stage2bc_fused.restype = ci

    lib.gridnet_l2_stage2c_band.argtypes = [wp, wsp, ci, ci, ci, ptr]
    lib.gridnet_l2_stage2c_band.restype = ci

    lib.gridnet_l2_stage3_band.argtypes = [wp, wsp, ci, ci, ptr, ci, ci, ptr]
    lib.gridnet_l2_stage3_band.restype = ci

    # 1-Hop L2 Micro-Banded C Exports
    lib.gridnet_l2_r0_head_band.argtypes = [ptr, ptr, wp, wsp, ci, ci, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_r0_head_band.restype = ci

    lib.gridnet_l2_r0_res01_band.argtypes = [wp, wsp, ci, ci, ci, ptr]
    lib.gridnet_l2_r0_res01_band.restype = ci

    lib.gridnet_l2_r0_down11_full.argtypes = [wp, wsp, ci, ptr]
    lib.gridnet_l2_r0_down11_full.restype = ci

    lib.gridnet_l2_r1_head_band.argtypes = [ptr, wp, wsp, ci, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_r1_head_band.restype = ci

    lib.gridnet_l2_r1_enc_rest.argtypes = [wp, wsp, ci, ptr]
    lib.gridnet_l2_r1_enc_rest.restype = ci

    lib.gridnet_l2_r0_dec04_band.argtypes = [wp, wsp, ci, ci, ci, ptr]
    lib.gridnet_l2_r0_dec04_band.restype = ci

    lib.gridnet_l2_r0_dec05_band.argtypes = [wp, wsp, ci, ci, ci, ptr]
    lib.gridnet_l2_r0_dec05_band.restype = ci

    lib.gridnet_l2_r0_dec_full.argtypes = [wp, wsp, ci, ptr]
    lib.gridnet_l2_r0_dec_full.restype = ci

    lib.gridnet_l2_r0_tail_pre_band.argtypes = [wp, wsp, ci, ci, ptr, ci, ci, ptr]
    lib.gridnet_l2_r0_tail_pre_band.restype = ci

    lib.gridnet_l2_r0_head0_band.argtypes = [ptr, wp, wsp, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_r0_head0_band.restype = ci

    lib.gridnet_l2_r0_head1_band.argtypes = [ptr, wp, wsp, ci, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_r0_head1_band.restype = ci

    lib.gridnet_l2_r0_head_only_band.argtypes = [ptr, ptr, wp, wsp, ci, ci, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_r0_head_only_band.restype = ci

    lib.gridnet_l2_r0_post_head_full.argtypes = [wp, wsp, ci, ptr]
    lib.gridnet_l2_r0_post_head_full.restype = ci

    lib.gridnet_l2_r0_post_x00_full.argtypes = [wp, wsp, ci, ptr]
    lib.gridnet_l2_r0_post_x00_full.restype = ci

    lib.gridnet_l2_r1_head_only_band.argtypes = [ptr, wp, wsp, ci, ci, ci, ci, ci, ptr]
    lib.gridnet_l2_r1_head_only_band.restype = ci

    lib.gridnet_l2_r1_post_head_full.argtypes = [wp, wsp, ci, ptr]
    lib.gridnet_l2_r1_post_head_full.restype = ci
    return lib


@lru_cache(maxsize=1)
def _proj_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(ROOT / "native_projection_interleaved.dll"))
    ptr, ci, cf = ctypes.c_void_p, ctypes.c_int, ctypes.c_float

    lib.workspace_bytes.argtypes = [ci]
    lib.workspace_bytes.restype = ctypes.c_size_t

    lib.projection_scales_t_dt.argtypes = [ptr] * 9 + [cf, ptr, ci, ci, ptr]
    lib.projection_scales_t_dt.restype = ci

    lib.project_build_csr.argtypes = [ptr] * 5 + [ci] * 4 + [ptr]
    lib.project_build_csr.restype = ci

    lib.project_gather_first_band_hwc8.argtypes = [ptr] * 7 + [ci] * 4 + [cf, ptr]
    lib.project_gather_first_band_hwc8.restype = ci

    lib.project_gather_feat_band.argtypes = [ptr] * 4 + [ci] * 6 + [cf, ptr]
    lib.project_gather_feat_band.restype = ci
    return lib


_INIT_DEVICES: set[int] = set()


def _ensure_gridnet_init(device: torch.device) -> None:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _INIT_DEVICES:
        with torch.cuda.device(device):
            rc = _gridnet_lib().gridnet_l2_init()
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_init failed with CUDA error {rc}")
        _INIT_DEVICES.add(idx)


def _cast_fp16_checked(t: torch.Tensor, name: str) -> torch.Tensor:
    out = t.to(torch.float16).contiguous()
    if not bool(torch.isfinite(out).all().item()):
        raise ValueError(f"Non-finite FP16 value after casting GridNet weight {name}")
    return out


def _pack_direct_bk32_gpu(w_gpu_f32: torch.Tensor, name: str) -> torch.Tensor:
    """[CO, CI, 3, 3] -> [(CI/32)*9, CO, 32] FP16 on GPU with finiteness validation."""
    co, ci, kh, kw = w_gpu_f32.shape
    if (kh, kw) != (3, 3) or ci % 32 != 0 or co % 64 != 0:
        raise ValueError(f"Unexpected Direct conv shape for {name}: {tuple(w_gpu_f32.shape)}")
    w16 = _cast_fp16_checked(w_gpu_f32, name)
    return w16.view(co, ci // 32, 32, 9).permute(1, 3, 0, 2).reshape((ci // 32) * 9, co, 32).contiguous()


def _pack_direct_bk16_gpu(w_gpu_f32: torch.Tensor, name: str) -> torch.Tensor:
    """[CO, CI, 3, 3] -> [(CI/16)*9, CO, 16] FP16 on GPU (4-CTA BK=16 s=2 halo layout)."""
    co, ci, kh, kw = w_gpu_f32.shape
    if (kh, kw) != (3, 3) or ci % 16 != 0 or co % 64 != 0:
        raise ValueError(f"Unexpected s=2 BK=16 conv shape for {name}: {tuple(w_gpu_f32.shape)}")
    w16 = _cast_fp16_checked(w_gpu_f32, name)
    return w16.view(co, ci // 16, 16, 9).permute(1, 3, 0, 2).reshape((ci // 16) * 9, co, 16).contiguous()


def _pack_down_s2_poly_bk32_gpu(w_gpu_f32: torch.Tensor, name: str) -> torch.Tensor:
    """[CO, CI, 3, 3] -> [(CI/32)*9, CO, 32] FP16 on GPU in 4-sub-lattice polyphase tap order."""
    co, ci, kh, kw = w_gpu_f32.shape
    if (kh, kw) != (3, 3) or ci % 32 != 0 or co % 64 != 0:
        raise ValueError(f"Unexpected s=2 poly BK=32 conv shape for {name}: {tuple(w_gpu_f32.shape)}")
    w16 = _cast_fp16_checked(w_gpu_f32, name)
    order = torch.tensor([0, 2, 6, 8, 1, 7, 3, 5, 4], device=w_gpu_f32.device, dtype=torch.long)
    w_ord = w16.view(co, ci // 32, 32, 9).index_select(3, order)
    return w_ord.permute(1, 3, 0, 2).reshape((ci // 32) * 9, co, 32).contiguous()


def _pack_head_c16_gpu(w_gpu_f32: torch.Tensor, name: str) -> torch.Tensor:
    """[64, 12, 3, 3] -> zero-pad CI to 16 -> [9, 64, 16] FP16 on GPU."""
    co, ci, kh, kw = w_gpu_f32.shape
    if (co, ci, kh, kw) != (64, 12, 3, 3):
        raise ValueError(f"Unexpected head.1 shape for {name}: {tuple(w_gpu_f32.shape)}")
    w_pad = torch.zeros((64, 16, 3, 3), device=w_gpu_f32.device, dtype=torch.float32)
    w_pad[:, :12, :, :] = w_gpu_f32
    w16 = _cast_fp16_checked(w_pad, name)
    return w16.view(64, 16, 9).permute(2, 0, 1).contiguous()


def _pack_deconv4x4_gpu(w_gpu_f32: torch.Tensor, name: str) -> torch.Tensor:
    """[C_in, C_out, 4, 4] -> [4(p), 4*C_out(q*co), C_in] FP16 on GPU (V6 q-aligned layout)."""
    c_in, c_out, kh, kw = w_gpu_f32.shape
    if (kh, kw) != (4, 4) or c_in % 32 != 0 or c_out % 32 != 0:
        raise ValueError(f"Unexpected deconv4x4 shape for {name}: {tuple(w_gpu_f32.shape)}")
    w16 = _cast_fp16_checked(w_gpu_f32, name)
    packed = torch.empty((4, 4 * c_out, c_in), device=w_gpu_f32.device, dtype=torch.float16)
    for dy in range(2):
        for dx in range(2):
            p = dy * 2 + dx
            for qy in range(2):
                ky = 2 + qy - 2 * dy
                for qx in range(2):
                    kx = 2 + qx - 2 * dx
                    q = qy * 2 + qx
                    packed[p, q * c_out : (q + 1) * c_out, :] = w16[:, :, ky, kx].transpose(0, 1)
    return packed.contiguous()


def _pack_wino_bn64_gpu(w0_f32: torch.Tensor, w1_f32: torch.Tensor, g64: torch.Tensor, name: str) -> torch.Tensor:
    """Joined [CO, CI0+CI1, 3, 3] -> GPU FP64 U = G W G^T -> FP16 [CO/64, CI/16, 16, 64, 16]."""
    w_cat = torch.cat((w0_f32, w1_f32), dim=1).to(torch.float64)
    co, ci = w_cat.shape[:2]
    U = torch.einsum("ia,ocab,jb->ocji", g64, w_cat, g64).permute(0, 1, 3, 2).contiguous()
    U16 = _cast_fp16_checked(U.reshape(co, ci, 16), f"{name}_wino_U")
    return U16.view(co // 64, 64, ci // 16, 16, 16).permute(0, 2, 4, 1, 3).contiguous()


def _pack_wino_single_bn64_gpu(w_f32: torch.Tensor, g64: torch.Tensor, name: str) -> torch.Tensor:
    """Single [CO, CI, 3, 3] -> GPU FP64 U = G W G^T -> FP16 [CO/64, CI/16, 16, 64, 16]."""
    w64 = w_f32.to(torch.float64)
    co, ci = w64.shape[:2]
    U = torch.einsum("ia,ocab,jb->ocji", g64, w64, g64).permute(0, 1, 3, 2).contiguous()
    U16 = _cast_fp16_checked(U.reshape(co, ci, 16), f"{name}_wino_U")
    return U16.view(co // 64, 64, ci // 16, 16, 16).permute(0, 2, 4, 1, 3).contiguous()


def _bilinear_upper_1080(row: int) -> int:
    # Exact match to tail_yuv_fused.cu bilinear_upper(row)
    return int(math.fma(float(row) + 0.5, float(1088.0 / 1080.0), -0.5))


def _tail_coarse_range_for_1080_band(row_lo: int, row_hi: int) -> tuple[int, int]:
    u_first = _bilinear_upper_1080(row_lo)
    l_last = _bilinear_upper_1080(row_hi - 1) + 1
    y_mid_lo = max(1, u_first)
    y_mid_hi = min(1086, l_last)
    p_start = (y_mid_lo - 1) >> 1
    p_end = (y_mid_hi - 1) >> 1
    tf_lo = max(0, (p_start - 1) & ~1)
    tf_hi = min(544, p_end + 3)
    return tf_lo, tf_hi


def _resolve_mapped_ptr(dest: torch.Tensor, device: torch.device) -> int:
    if dest.is_cuda:
        if dest.device != device:
            raise ValueError(f"Expected CUDA destination buffer on {device}, got {dest.device}")
        return int(dest.data_ptr())
    if dest.device.type != "cpu" or not dest.is_pinned():
        raise ValueError("CPU destination buffer must be pinned host memory")
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    host_ptr = int(dest.data_ptr())
    key = (dev_idx, host_ptr)
    with _MAPPED_PTR_LOCK:
        entry = _MAPPED_PTR_CACHE.get(key)
        if entry is not None and entry[1]() is dest:
            return entry[0]
    out_ptr = ctypes.c_void_p(0)
    with torch.cuda.device(device):
        rc = _tail_library().tail_yuv_resolve_host_ptr(ctypes.c_void_p(host_ptr), ctypes.byref(out_ptr))
    if rc != 0 or not out_ptr.value:
        raise ValueError(f"Pinned host buffer 0x{host_ptr:x} could not be mapped to CUDA device (err={rc})")
    dev_ptr = int(out_ptr.value)
    with _MAPPED_PTR_LOCK:
        _MAPPED_PTR_CACHE[key] = (dev_ptr, weakref.ref(dest))
    return dev_ptr


# Default production dispatch_flags (SM89 Direct 4-CTA + Polyphase 3B s=2 + Dual-Stream DAG + Async head3/Stage2BC/Tail/down11; X00 Winograd accuracy lock preserved)
_DEFAULT_DISPATCH_FLAGS = (
    14992       # BASE: X00 Wino lock + 4-CTA S1/DECONV + fused heads
    | 16384     # F192: 4-CTA on 192->192
    | (1 << 19) # S1: Polyphase BK=32 3-stage-B double-buffered s=2 down
    | (1 << 21) # S3: 6-pair dual-stream DAG overlap
    | (1 << 22) # H3: Async head3.1 on aux_stream during r1_post_head
    | (1 << 24) # S2BC: Fused Stage2B+2C (res25.1+25.3 || up14+res14+X14)
    | (1 << 25) # TAIL: Async tail_yuv(b0) || tail_pre(b1)
    | (1 << 26) # D11: Async down11.1 on aux_stream2 across L2 gather+head2.1+X10
)


class PhaseCGridNetEngine:
    """Zero-TRT, Zero-Triton 3-Stage L2-Banded SM89 GMFSS Base GridNet Engine."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        device: str | torch.device = "cuda",
        *,
        dispatch_flags: int = _DEFAULT_DISPATCH_FLAGS,
        use_micro_band: bool = False,
        micro_band_r0: int = 8,
        micro_band_r1: int = 4,
        bands_s1: int = 1,
        bands_s2: int = 1,
        bands_s3_yuv: int = 2,
        bands_s3_feat: int = 1,
        head_gather_mode: int = 2,
        use_dual_stream: bool = True,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("PhaseCGridNetEngine requires a CUDA device")
        self.weights_path = Path(weights_path) if weights_path is not None else DEFAULT_CHECKPOINT
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Missing GridNet weights: {self.weights_path}")

        self.dispatch_flags = int(dispatch_flags)
        self.use_micro_band = bool(use_micro_band)
        self.micro_band_r0 = int(micro_band_r0)
        self.micro_band_r1 = int(micro_band_r1)
        self.bands_s1 = int(bands_s1)
        self.bands_s2 = int(bands_s2)
        self.bands_s3_yuv = int(bands_s3_yuv)
        self.bands_s3_feat = int(bands_s3_feat)
        self.head_gather_mode = int(head_gather_mode)
        self.use_dual_stream = bool(use_dual_stream)
        self.supports_dynamic_dt = True

        # Engine binding metadata (matches InterleavedEngine / NativeMidpoint introspection)
        self.ins = (
            ("input0", (1, 16, 544, 960), torch.channels_last),
            ("input1", (1, 128, 544, 960), torch.channels_last),
            ("input2", (1, 256, 272, 480), torch.channels_last),
            ("input3", (1, 384, 136, 240), torch.channels_last),
        )
        self.outs = (("tail_feat", (1, 64, 544, 960), torch.channels_last),)

        _ensure_gridnet_init(self.device)
        _tail_ensure_configured(self.device)
        self._proj = _proj_lib()
        self._grid = _gridnet_lib()
        self._tail = _tail_library()

        with torch.cuda.device(self.device):
            self._load_weights()
            self._alloc_workspace()
            self.tail_weights = load_tail_weights(self.weights_path, self.device)

    def _load_weights(self) -> None:
        sd = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        if not isinstance(sd, dict):
            raise ValueError(f"Expected state_dict mapping in {self.weights_path}, got {type(sd).__name__}")
        dev = self.device
        g64 = torch.tensor(
            [[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.0, 0.0, 1.0]],
            dtype=torch.float64,
            device=dev,
        )

        def req_tensor(full_key: str, exp_shape: tuple[int, ...]) -> torch.Tensor:
            if full_key not in sd:
                raise ValueError(f"Missing required GridNet checkpoint key: {full_key}")
            t = sd[full_key]
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != exp_shape:
                raise ValueError(
                    f"Malformed GridNet checkpoint tensor {full_key}: expected shape {exp_shape}, "
                    f"got {tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__}"
                )
            return t

        def w32(k: str, exp_shape: tuple[int, ...]) -> torch.Tensor:
            t = req_tensor(f"{k}.weight", exp_shape).to(device=dev, dtype=torch.float32, non_blocking=False)
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite weight in {k}.weight")
            return t

        def b32(k: str, co: int) -> torch.Tensor:
            t = req_tensor(f"{k}.bias", (co,)).to(device=dev, dtype=torch.float32, non_blocking=False).contiguous()
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite bias in {k}.bias")
            return t

        def sl(k: str) -> float:
            full_key = f"{k}.weight"
            if full_key not in sd:
                raise ValueError(f"Missing required GridNet PReLU key: {full_key}")
            t = sd[full_key]
            if not isinstance(t, torch.Tensor) or t.ndim > 1 or t.numel() != 1:
                raise ValueError(
                    f"Malformed PReLU slope {full_key}: expected 1-element scalar/1D tensor, "
                    f"got {tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__}"
                )
            v = float(t.item())
            if not math.isfinite(v) or v > 1.0:
                raise ValueError(f"PReLU slope {k} = {v} violates prelu_h2_le1 invariant (<= 1.0)")
            return v

        self.head_slopes = (
            sl("residual_model_head1.0"),
            sl("residual_model_head2.0"),
            sl("residual_model_head3.0"),
        )

        keep: dict[str, torch.Tensor] = {}

        def reg_single(tag: str, key: str, co: int, ci: int) -> None:
            w = w32(key, (co, ci, 3, 3))
            keep[f"w_{tag}"] = _pack_direct_bk32_gpu(w, key)
            keep[f"b_{tag}"] = b32(key, co)

        def reg_down(tag: str, key: str, co: int, ci: int) -> None:
            w = w32(key, (co, ci, 3, 3))
            keep[f"w_{tag}"] = _pack_direct_bk16_gpu(w, key)
            keep[f"w_{tag}_poly"] = _pack_down_s2_poly_bk32_gpu(w, key)
            keep[f"b_{tag}"] = b32(key, co)

        def reg_joined(tag: str, k0: str, k1: str, co: int, ci_half: int, with_wino: bool) -> None:
            w0 = w32(k0, (co, ci_half, 3, 3))
            w1 = w32(k1, (co, ci_half, 3, 3))
            w_cat = torch.cat((w0, w1), dim=1)
            keep[f"w_{tag}_dir"] = _pack_direct_bk32_gpu(w_cat, f"{k0}+{k1}")
            if with_wino:
                keep[f"u_{tag}_wino"] = _pack_wino_bn64_gpu(w0, w1, g64, f"{k0}+{k1}")
            b0 = req_tensor(f"{k0}.bias", (co,)).to(device=dev, dtype=torch.float64, non_blocking=False)
            b1 = req_tensor(f"{k1}.bias", (co,)).to(device=dev, dtype=torch.float64, non_blocking=False)
            b_sum = (b0 + b1).to(torch.float32).contiguous()
            if not bool(torch.isfinite(b_sum).all().item()):
                raise ValueError(f"Non-finite joined bias in {k0}+{k1}")
            keep[f"b_{tag}"] = b_sum

        def reg_deconv(tag: str, key: str, ci: int, co: int) -> None:
            keep[f"w_{tag}"] = _pack_deconv4x4_gpu(w32(key, (ci, co, 4, 4)), key)
            keep[f"b_{tag}"] = b32(key, co)

        # Row 0 Enc
        keep["w_head_1"] = _pack_head_c16_gpu(w32("residual_model_head.1", (64, 12, 3, 3)), "residual_model_head.1")
        keep["b_head_1"] = b32("residual_model_head.1", 64)
        reg_single("head1_1", "residual_model_head1.1", 64, 128)
        reg_joined("j_x00", "residual_model_head.3", "residual_model_head1.3", 64, 64, with_wino=True)
        reg_single("res01_1", "residual_model_01.1", 64, 64)
        reg_single("res01_3", "residual_model_01.3", 64, 64)
        reg_down("d10_1", "downsample_model_10.1", 128, 64)
        reg_down("d11_1", "downsample_model_11.1", 128, 64)

        # Row 1 Enc
        reg_single("head2_1", "residual_model_head2.1", 128, 256)
        reg_joined("j_x10", "downsample_model_10.3", "residual_model_head2.3", 128, 128, with_wino=True)
        reg_single("res11_1", "residual_model_11.1", 128, 128)
        reg_joined("j_x11", "residual_model_11.3", "downsample_model_11.3", 128, 128, with_wino=True)
        reg_down("d20_1", "downsample_model_20.1", 192, 128)
        reg_down("d21_1", "downsample_model_21.1", 192, 128)

        # Row 2 Full
        reg_single("head3_1", "residual_model_head3.1", 192, 384)
        reg_joined("j_x20", "downsample_model_20.3", "residual_model_head3.3", 192, 192, with_wino=False)
        reg_single("res21_1", "residual_model_21.1", 192, 192)
        reg_joined("j_x21", "residual_model_21.3", "downsample_model_21.3", 192, 192, with_wino=False)
        reg_single("res24_1", "residual_model_24.1", 192, 192)
        reg_single("res24_3", "residual_model_24.3", 192, 192)
        reg_single("res25_1", "residual_model_25.1", 192, 192)
        reg_single("res25_3", "residual_model_25.3", 192, 192)

        # Row 1 Dec
        reg_deconv("up14_1", "upsample_model_14.1", 192, 128)
        reg_single("res14_1", "residual_model_14.1", 128, 128)
        reg_joined("j_x14", "upsample_model_14.3", "residual_model_14.3", 128, 128, with_wino=True)
        reg_deconv("up15_1", "upsample_model_15.1", 192, 128)
        reg_single("res15_1", "residual_model_15.1", 128, 128)
        reg_joined("j_x15", "upsample_model_15.3", "residual_model_15.3", 128, 128, with_wino=True)

        # Row 0 Dec + tail prefix
        reg_deconv("up04_1", "upsample_model_04.1", 128, 64)
        reg_single("res04_1", "residual_model_04.1", 64, 64)
        reg_joined("j_x04", "upsample_model_04.3", "residual_model_04.3", 64, 64, with_wino=True)
        reg_deconv("up05_1", "upsample_model_05.1", 128, 64)
        reg_single("res05_1", "residual_model_05.1", 64, 64)
        reg_joined("j_x05", "upsample_model_05.3", "residual_model_05.3", 64, 64, with_wino=True)
        reg_single("tail_pre", "residual_model_tail.conv_before_upsample.0", 64, 64)

        self._weight_tensors = keep
        p = lambda name: int(keep[name].data_ptr())
        self._weights_c = _GridNetWeightsC(
            w_head_1=p("w_head_1"), b_head_1=p("b_head_1"),
            w_head1_1=p("w_head1_1"), b_head1_1=p("b_head1_1"),
            w_j_x00_dir=p("w_j_x00_dir"), u_j_x00_wino=p("u_j_x00_wino"), b_j_x00=p("b_j_x00"),
            w_res01_1=p("w_res01_1"), b_res01_1=p("b_res01_1"),
            w_res01_3=p("w_res01_3"), b_res01_3=p("b_res01_3"),
            w_d10_1=p("w_d10_1"), b_d10_1=p("b_d10_1"),
            w_d11_1=p("w_d11_1"), b_d11_1=p("b_d11_1"),
            w_head2_1=p("w_head2_1"), b_head2_1=p("b_head2_1"),
            w_j_x10_dir=p("w_j_x10_dir"), u_j_x10_wino=p("u_j_x10_wino"), b_j_x10=p("b_j_x10"),
            w_res11_1=p("w_res11_1"), b_res11_1=p("b_res11_1"),
            w_j_x11_dir=p("w_j_x11_dir"), u_j_x11_wino=p("u_j_x11_wino"), b_j_x11=p("b_j_x11"),
            w_d20_1=p("w_d20_1"), b_d20_1=p("b_d20_1"),
            w_d21_1=p("w_d21_1"), b_d21_1=p("b_d21_1"),
            w_head3_1=p("w_head3_1"), b_head3_1=p("b_head3_1"),
            w_j_x20_dir=p("w_j_x20_dir"), b_j_x20=p("b_j_x20"),
            w_res21_1=p("w_res21_1"), b_res21_1=p("b_res21_1"),
            w_j_x21_dir=p("w_j_x21_dir"), b_j_x21=p("b_j_x21"),
            w_res24_1=p("w_res24_1"), b_res24_1=p("b_res24_1"),
            w_res24_3=p("w_res24_3"), b_res24_3=p("b_res24_3"),
            w_res25_1=p("w_res25_1"), b_res25_1=p("b_res25_1"),
            w_res25_3=p("w_res25_3"), b_res25_3=p("b_res25_3"),
            w_up14_1=p("w_up14_1"), b_up14_1=p("b_up14_1"),
            w_res14_1=p("w_res14_1"), b_res14_1=p("b_res14_1"),
            w_j_x14_dir=p("w_j_x14_dir"), u_j_x14_wino=p("u_j_x14_wino"), b_j_x14=p("b_j_x14"),
            w_up15_1=p("w_up15_1"), b_up15_1=p("b_up15_1"),
            w_res15_1=p("w_res15_1"), b_res15_1=p("b_res15_1"),
            w_j_x15_dir=p("w_j_x15_dir"), u_j_x15_wino=p("u_j_x15_wino"), b_j_x15=p("b_j_x15"),
            w_up04_1=p("w_up04_1"), b_up04_1=p("b_up04_1"),
            w_res04_1=p("w_res04_1"), b_res04_1=p("b_res04_1"),
            w_j_x04_dir=p("w_j_x04_dir"), u_j_x04_wino=p("u_j_x04_wino"), b_j_x04=p("b_j_x04"),
            w_up05_1=p("w_up05_1"), b_up05_1=p("b_up05_1"),
            w_res05_1=p("w_res05_1"), b_res05_1=p("b_res05_1"),
            w_j_x05_dir=p("w_j_x05_dir"), u_j_x05_wino=p("u_j_x05_wino"), b_j_x05=p("b_j_x05"),
            w_tail_pre=p("w_tail_pre"), b_tail_pre=p("b_tail_pre"),
            w_d10_poly=p("w_d10_1_poly"),
            w_d11_poly=p("w_d11_1_poly"),
            w_d20_poly=p("w_d20_1_poly"),
            w_d21_poly=p("w_d21_1_poly"),
            s_head_0=sl("residual_model_head.0"), s_head_2=sl("residual_model_head.2"),
            s_head1_0=sl("residual_model_head1.0"), s_head1_2=sl("residual_model_head1.2"),
            s_res01_0=sl("residual_model_01.0"), s_res01_2=sl("residual_model_01.2"),
            s_d10_0=sl("downsample_model_10.0"), s_d10_2=sl("downsample_model_10.2"),
            s_d11_0=sl("downsample_model_11.0"), s_d11_2=sl("downsample_model_11.2"),
            s_head2_0=sl("residual_model_head2.0"), s_head2_2=sl("residual_model_head2.2"),
            s_res11_0=sl("residual_model_11.0"), s_res11_2=sl("residual_model_11.2"),
            s_d20_0=sl("downsample_model_20.0"), s_d20_2=sl("downsample_model_20.2"),
            s_d21_0=sl("downsample_model_21.0"), s_d21_2=sl("downsample_model_21.2"),
            s_head3_0=sl("residual_model_head3.0"), s_head3_2=sl("residual_model_head3.2"),
            s_res21_0=sl("residual_model_21.0"), s_res21_2=sl("residual_model_21.2"),
            s_res24_0=sl("residual_model_24.0"), s_res24_2=sl("residual_model_24.2"),
            s_res25_0=sl("residual_model_25.0"), s_res25_2=sl("residual_model_25.2"),
            s_up14_0=sl("upsample_model_14.0"), s_up14_2=sl("upsample_model_14.2"),
            s_res14_0=sl("residual_model_14.0"), s_res14_2=sl("residual_model_14.2"),
            s_up15_0=sl("upsample_model_15.0"), s_up15_2=sl("upsample_model_15.2"),
            s_res15_0=sl("residual_model_15.0"), s_res15_2=sl("residual_model_15.2"),
            s_up04_0=sl("upsample_model_04.0"), s_up04_2=sl("upsample_model_04.2"),
            s_res04_0=sl("residual_model_04.0"), s_res04_2=sl("residual_model_04.2"),
            s_up05_0=sl("upsample_model_05.0"), s_up05_2=sl("upsample_model_05.2"),
            s_res05_0=sl("residual_model_05.0"), s_res05_2=sl("residual_model_05.2"),
            s_tail_pre=sl("residual_model_tail.conv_before_upsample.1"),
        )

    def _alloc_workspace(self) -> None:
        dev = self.device
        # Persistent cross-stage buffers
        self._x01_full = torch.empty((544, 960, 64), device=dev, dtype=torch.float16)
        self._hd10_or_x14 = torch.empty((272, 480, 128), device=dev, dtype=torch.float16)
        self._hd11_or_x15 = torch.empty((272, 480, 128), device=dev, dtype=torch.float16)
        self._x11_full = torch.empty((272, 480, 128), device=dev, dtype=torch.float16)
        self._r2_buf0 = torch.empty((136, 240, 192), device=dev, dtype=torch.float16)
        self._r2_buf1 = torch.empty((136, 240, 192), device=dev, dtype=torch.float16)
        self._r2_buf2 = torch.empty((136, 240, 192), device=dev, dtype=torch.float16)
        self._r2_buf3 = torch.empty((136, 240, 192), device=dev, dtype=torch.float16)

        # Band / full-frame workspace buffers (supports arbitrary B1, B2, B3 >= 1 with 0 reallocs!)
        self._band_a = torch.empty((128 * 1024 * 1024 // 2,), device=dev, dtype=torch.float16)  # 128 MiB (up to full x1 127.5 MiB)
        self._band_x0 = torch.empty((16 * 1024 * 1024 // 2,), device=dev, dtype=torch.float16)  # 16 MiB (up to full x0 15.94 MiB)
        self._band_b = torch.empty((64 * 1024 * 1024 // 2,), device=dev, dtype=torch.float16)   # 64 MiB
        self._band_c = torch.empty((64 * 1024 * 1024 // 2,), device=dev, dtype=torch.float16)   # 64 MiB
        self._band_d = torch.empty((64 * 1024 * 1024 // 2,), device=dev, dtype=torch.float16)   # 64 MiB
        self._band_e = torch.empty((64 * 1024 * 1024 // 2,), device=dev, dtype=torch.float16)   # 64 MiB
        self._tail_feat_band = torch.empty((64 * 1024 * 1024 // 2,), device=dev, dtype=torch.float16)  # 64 MiB

        # Pre-allocated full tail_feat output (for synthesize_tail_feat / __call__)
        self._tail_feat_full = torch.empty((1, 64, 544, 960), device=dev, dtype=torch.float16).contiguous(
            memory_format=torch.channels_last
        )
        # Tail chroma workspace (8.29 MiB FP16 Cb/Cr)
        self._chroma_ws = torch.empty((2, 1080, 1920), device=dev, dtype=torch.float16)

        # Projection CSR + multi-scale flow/metric buffers (reused across calls -> 100% CUDA-graph safe!)
        csr_bytes = int(self._proj.workspace_bytes(544 * 960))
        csr_bytes_l2 = int(self._proj.workspace_bytes(272 * 480))
        csr_bytes_l3 = int(self._proj.workspace_bytes(136 * 240))
        self._csr_ws = torch.empty((csr_bytes,), device=dev, dtype=torch.uint8)
        self._csr_ws_l2 = torch.empty((csr_bytes_l2,), device=dev, dtype=torch.uint8)
        self._csr_ws_l3 = torch.empty((csr_bytes_l3,), device=dev, dtype=torch.uint8)
        self._x3_full = torch.empty((136 * 240 * 384,), device=dev, dtype=torch.float16)
        self._aux_stream = torch.cuda.Stream(device=dev)
        self._aux_stream2 = torch.cuda.Stream(device=dev)
        self._ev_scales = torch.cuda.Event(enable_timing=False)
        self._ev_l2_csr = torch.cuda.Event(enable_timing=False)
        self._ev_l3_ready = torch.cuda.Event(enable_timing=False)
        self._ev_hfork = torch.cuda.Event(enable_timing=False)
        self._ev_hjoin = torch.cuda.Event(enable_timing=False)
        self._ws_lock = threading.RLock()
        self._ws_guard_depth = 0
        self._ws_done_event = torch.cuda.Event(enable_timing=False)
        self._ws_event_recorded = False
        self._mapped_lock = threading.Lock()
        self._pending_mapped_dests: list[tuple[torch.Tensor, torch.cuda.Event]] = []
        self._flow_scales_f16 = [torch.empty((2, 2, h, w), device=dev, dtype=torch.float16) for h, w in ((544, 960), (272, 480), (136, 240))]
        self._flow_scales_f32 = [torch.empty((2, 2, h, w), device=dev, dtype=torch.float32) for h, w in ((544, 960), (272, 480), (136, 240))]
        self._metric_scales_f16 = [torch.empty((2, 1, h, w), device=dev, dtype=torch.float16) for h, w in ((544, 960), (272, 480), (136, 240))]
        self._metric_scales_f32 = [torch.empty((2, 1, h, w), device=dev, dtype=torch.float32) for h, w in ((544, 960), (272, 480), (136, 240))]

        self._ev_hfork.record(self._aux_stream2)
        self._ev_hjoin.record(self._aux_stream2)
        self._ws_c = _GridNetWorkspaceC(
            x01_full=int(self._x01_full.data_ptr()),
            hd10_or_x14=int(self._hd10_or_x14.data_ptr()),
            hd11_or_x15=int(self._hd11_or_x15.data_ptr()),
            x11_full=int(self._x11_full.data_ptr()),
            r2_buf0=int(self._r2_buf0.data_ptr()),
            r2_buf1=int(self._r2_buf1.data_ptr()),
            r2_buf2=int(self._r2_buf2.data_ptr()),
            r2_buf3=int(self._r2_buf3.data_ptr()),
            band_b=int(self._band_b.data_ptr()),
            band_c=int(self._band_c.data_ptr()),
            band_d=int(self._band_d.data_ptr()),
            band_e=int(self._band_e.data_ptr()),
            aux_stream=int(self._aux_stream2.cuda_stream),
            ev_fork=int(self._ev_hfork.cuda_event),
            ev_join=int(self._ev_hjoin.cuda_event),
        )

    def _prune_or_drain_mapped_dests(self, sync: bool = False) -> None:
        lock = getattr(self, "_mapped_lock", None)
        pending_list = getattr(self, "_pending_mapped_dests", None)
        if lock is None or pending_list is None:
            return
        with lock:
            if not pending_list:
                return
            if sync:
                to_sync = list(pending_list)
                pending_list.clear()
            else:
                remaining: list[tuple[torch.Tensor, torch.cuda.Event]] = []
                for buf, ev in pending_list:
                    try:
                        if not ev.query():
                            remaining.append((buf, ev))
                    except Exception:
                        pass
                pending_list[:] = remaining
                return
        for _buf, ev in to_sync:
            try:
                ev.synchronize()
            except Exception:
                pass

    def _retain_mapped_dest(self, dest: torch.Tensor, stream: torch.cuda.Stream) -> None:
        self._prune_or_drain_mapped_dests(sync=False)
        ev = torch.cuda.Event(enable_timing=False)
        ev.record(stream)
        with self._mapped_lock:
            self._pending_mapped_dests.append((dest, ev))

    def close(self) -> None:
        """Fence all in-flight standalone mapped-host writes before releasing storage."""
        self._prune_or_drain_mapped_dests(sync=True)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @contextmanager
    def _workspace_guard(self, stream: torch.cuda.Stream, capturing: bool):
        with self._ws_lock:
            outer = self._ws_guard_depth == 0
            self._ws_guard_depth += 1
            if outer and not capturing and self._ws_event_recorded:
                stream.wait_event(self._ws_done_event)
            failed = False
            try:
                yield
            except BaseException:
                failed = True
                if not capturing:
                    for aux in (self._aux_stream, self._aux_stream2, stream):
                        try:
                            aux.synchronize()
                        except Exception:
                            pass
                raise
            finally:
                self._ws_guard_depth -= 1
                if outer and not capturing:
                    try:
                        self._ws_done_event.record(stream)
                        self._ws_event_recorded = True
                    except Exception:
                        if not failed:
                            raise

    def _validate_tensor(
        self,
        t: torch.Tensor,
        name: str,
        *,
        shape: tuple[int, ...],
        dtypes: tuple[torch.dtype, ...],
        channels_last: bool = False,
        contiguous: bool = False,
        align: int = 16,
    ) -> None:
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if tuple(t.shape) != shape:
            raise ValueError(f"{name} shape mismatch: expected {shape}, got {tuple(t.shape)}")
        if t.dtype not in dtypes:
            raise ValueError(f"{name} dtype mismatch: expected one of {dtypes}, got {t.dtype}")
        if t.device != self.device:
            raise ValueError(f"{name} device mismatch: expected {self.device}, got {t.device}")
        if channels_last:
            if not t.is_contiguous(memory_format=torch.channels_last):
                raise ValueError(f"{name} must be contiguous channels_last (HWC8), got stride={t.stride()}")
        elif contiguous:
            if not t.is_contiguous():
                raise ValueError(f"{name} must be contiguous, got stride={t.stride()}")
        if align > 1 and (t.data_ptr() % align != 0):
            raise ValueError(f"{name} must be {align}-byte aligned, got 0x{t.data_ptr():x}")

    def _validate_projected_inputs(
        self,
        rgb0: torch.Tensor, rgb1: torch.Tensor,
        feat0_l1: torch.Tensor, feat1_l1: torch.Tensor,
        feat0_l2: torch.Tensor, feat1_l2: torch.Tensor,
        feat0_l3: torch.Tensor, feat1_l3: torch.Tensor,
        motion: torch.Tensor, metric0: torch.Tensor, metric1: torch.Tensor,
        t_val: float, d_t: Optional[torch.Tensor],
    ) -> None:
        f16 = (torch.float16,)
        f16_32 = (torch.float16, torch.float32)
        self._validate_tensor(rgb0, "rgb0", shape=(1, 3, 544, 960), dtypes=f16, contiguous=True, align=16)
        self._validate_tensor(rgb1, "rgb1", shape=(1, 3, 544, 960), dtypes=f16, contiguous=True, align=16)
        self._validate_tensor(feat0_l1, "feat0_l1", shape=(1, 64, 544, 960), dtypes=f16, channels_last=True, align=16)
        self._validate_tensor(feat1_l1, "feat1_l1", shape=(1, 64, 544, 960), dtypes=f16, channels_last=True, align=16)
        self._validate_tensor(feat0_l2, "feat0_l2", shape=(1, 128, 272, 480), dtypes=f16, channels_last=True, align=16)
        self._validate_tensor(feat1_l2, "feat1_l2", shape=(1, 128, 272, 480), dtypes=f16, channels_last=True, align=16)
        self._validate_tensor(feat0_l3, "feat0_l3", shape=(1, 192, 136, 240), dtypes=f16, channels_last=True, align=16)
        self._validate_tensor(feat1_l3, "feat1_l3", shape=(1, 192, 136, 240), dtypes=f16, channels_last=True, align=16)
        self._validate_tensor(motion, "motion", shape=(2, 2, 544, 960), dtypes=f16_32, contiguous=True, align=16)
        self._validate_tensor(metric0, "metric0", shape=(1, 1, 544, 960), dtypes=f16_32, contiguous=True, align=16)
        self._validate_tensor(metric1, "metric1", shape=(1, 1, 544, 960), dtypes=f16_32, contiguous=True, align=16)
        if metric0.dtype != metric1.dtype:
            raise ValueError(
                f"metric0 and metric1 must share identical dtype, got {metric0.dtype} vs {metric1.dtype}"
            )
        if d_t is None:
            if not math.isfinite(t_val) or t_val < 0.0 or t_val > 1.0:
                raise ValueError(f"Expected finite timestep t in [0, 1], got {t_val!r}")
        else:
            if (
                not isinstance(d_t, torch.Tensor)
                or d_t.device != self.device
                or d_t.dtype != torch.float32
                or d_t.numel() != 1
                or not d_t.is_contiguous()
                or (d_t.data_ptr() % 4 != 0)
            ):
                raise ValueError(
                    f"d_t must be a contiguous 1-element FP32 CUDA tensor on {self.device}"
                )

    def _run_scales(self, motion: torch.Tensor, metric0: torch.Tensor, metric1: torch.Tensor, t_val: float, d_t: Optional[torch.Tensor], stream_ptr: int):
        # Always promote flow scales to FP32 (mode 1: FP32->FP32, mode 2: FP16->FP32) so
        # t*flow / 0.5*flow / 0.25*flow never suffer FP16 floor-boundary rounding drift.
        flow_scale_mode = 1 if motion.dtype == torch.float32 else 2
        fp32_metric = int(metric0.dtype == torch.float32)
        fl = self._flow_scales_f32
        ml = self._metric_scales_f32 if fp32_metric else self._metric_scales_f16
        rc = self._proj.projection_scales_t_dt(
            motion.data_ptr(), metric0.data_ptr(), metric1.data_ptr(),
            fl[0].data_ptr(), fl[1].data_ptr(), fl[2].data_ptr(),
            ml[0].data_ptr(), ml[1].data_ptr(), ml[2].data_ptr(),
            float(t_val), d_t.data_ptr() if d_t is not None else 0,
            flow_scale_mode, fp32_metric, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"projection_scales_t_dt failed with CUDA error {rc}")
        return fl, ml, 1, fp32_metric

    @staticmethod
    def _even_step(total: int, bands: int) -> int:
        if bands <= 1:
            return total
        return max(2, (((total + bands - 1) // bands) + 1) & ~1)

    def _run_stages_1_and_2_micro_banded(
        self,
        rgb0: torch.Tensor, rgb1: torch.Tensor,
        feat0_l1: torch.Tensor, feat1_l1: torch.Tensor,
        feat0_l2: torch.Tensor, feat1_l2: torch.Tensor,
        feat0_l3: torch.Tensor, feat1_l3: torch.Tensor,
        motion: torch.Tensor, metric0: torch.Tensor, metric1: torch.Tensor,
        t_val: float, d_t: Optional[torch.Tensor],
        flags: int, stream_ptr: int,
    ) -> None:
        fl, ml, fp32_flow, fp32_metric = self._run_scales(motion, metric0, metric1, t_val, d_t, stream_ptr)
        f_elem = 4 if fp32_flow else 2
        m_elem = 4 if fp32_metric else 2
        w_ptr = ctypes.byref(self._weights_c)
        ws_ptr = ctypes.byref(self._ws_c)
        csr_ptr = int(self._csr_ws.data_ptr())
        s_h1, s_h2, s_h3 = self.head_slopes

        # ----- PHASE 1A: L1 CSR + 1-Hop Micro-Banded Dest-Pull -> head/head1 -> X00 (band_e) -----
        n1 = 544 * 960
        rc = self._proj.project_build_csr(
            fl[0].data_ptr(), fl[0].data_ptr() + 2 * n1 * f_elem,
            ml[0].data_ptr(), ml[0].data_ptr() + n1 * m_elem,
            csr_ptr, 544, 960, fp32_flow, fp32_metric, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"project_build_csr L1 failed: {rc}")

        step_r0 = self._even_step(544, self.micro_band_r0)
        y0 = 0
        while y0 < 544:
            y1 = min(y0 + step_r0, 544)
            r_in_lo = max(0, y0 - 2)
            r_in_hi = min(544, y1 + 2)
            rc = self._proj.project_gather_first_band_hwc8(
                rgb0.data_ptr(), rgb1.data_ptr(),
                feat0_l1.data_ptr(), feat1_l1.data_ptr(),
                csr_ptr, self._band_x0.data_ptr(), self._band_a.data_ptr(),
                544, 960, r_in_lo, r_in_hi, s_h1, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"project_gather_first_band_hwc8 failed: {rc}")
            rc = self._grid.gridnet_l2_r0_head_band(
                self._band_x0.data_ptr(), self._band_a.data_ptr(),
                w_ptr, ws_ptr, y0, y1, r_in_lo, 1, 1, flags, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_r0_head_band failed: {rc}")
            y0 = y1

        # ----- PHASE 1B: 1-Hop Micro-Banded res01.1 -> res01.3+X00 + down10.1(X00) -----
        y0 = 0
        while y0 < 544:
            y1 = min(y0 + step_r0, 544)
            rc = self._grid.gridnet_l2_r0_res01_band(w_ptr, ws_ptr, y0, y1, flags, stream_ptr)
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_r0_res01_band failed: {rc}")
            y0 = y1

        # ----- PHASE 1C: Full down11.1(X01) (BN=128 1x-X!) -----
        rc = self._grid.gridnet_l2_r0_down11_full(w_ptr, ws_ptr, flags, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"gridnet_l2_r0_down11_full failed: {rc}")

        # ----- PHASE 2A: L2 CSR + 1-Hop Micro-Banded head2 -> X10, then Full Row 1 Enc Rest -----
        n2 = 272 * 480
        rc = self._proj.project_build_csr(
            fl[1].data_ptr(), fl[1].data_ptr() + 2 * n2 * f_elem,
            ml[1].data_ptr(), ml[1].data_ptr() + n2 * m_elem,
            csr_ptr, 272, 480, fp32_flow, fp32_metric, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"project_build_csr L2 failed: {rc}")

        step_r1 = self._even_step(272, self.micro_band_r1)
        y0 = 0
        while y0 < 272:
            y1 = min(y0 + step_r1, 272)
            r_in2_lo = max(0, y0 - 2)
            r_in2_hi = min(272, y1 + 2)
            rc = self._proj.project_gather_feat_band(
                feat0_l2.data_ptr(), feat1_l2.data_ptr(),
                csr_ptr, self._band_a.data_ptr(),
                128, 272, 480, r_in2_lo, r_in2_hi, 1, s_h2, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"project_gather_feat_band L2 failed: {rc}")
            rc = self._grid.gridnet_l2_r1_head_band(
                self._band_a.data_ptr(), w_ptr, ws_ptr, y0, y1, r_in2_lo, 1, flags, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_r1_head_band failed: {rc}")
            y0 = y1

        rc = self._grid.gridnet_l2_r1_enc_rest(w_ptr, ws_ptr, flags, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"gridnet_l2_r1_enc_rest failed: {rc}")

        # ----- PHASE 2B: L3 CSR + Full L3 Gather + Row 2 Full -----
        n3 = 136 * 240
        rc = self._proj.project_build_csr(
            fl[2].data_ptr(), fl[2].data_ptr() + 2 * n3 * f_elem,
            ml[2].data_ptr(), ml[2].data_ptr() + n3 * m_elem,
            csr_ptr, 136, 240, fp32_flow, fp32_metric, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"project_build_csr L3 failed: {rc}")
        rc = self._proj.project_gather_feat_band(
            feat0_l3.data_ptr(), feat1_l3.data_ptr(),
            csr_ptr, self._band_a.data_ptr(),
            192, 136, 240, 0, 136, 1, s_h3, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"project_gather_feat_band L3 failed: {rc}")
        rc = self._grid.gridnet_l2_stage2b_row2(
            self._band_a.data_ptr(), w_ptr, ws_ptr, 1, flags & ~(1 << 22), stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"gridnet_l2_stage2b_row2 failed: {rc}")

        # ----- PHASE 2C: Row 1 Dec Full (B=1, 0% halo, 129 TF!) -----
        rc = self._grid.gridnet_l2_stage2c_band(w_ptr, ws_ptr, 0, 272, flags, stream_ptr)
        if rc != 0:
            raise RuntimeError(f"gridnet_l2_stage2c_band failed: {rc}")

    def _run_stages_1_and_2_projected(
        self,
        rgb0: torch.Tensor, rgb1: torch.Tensor,
        feat0_l1: torch.Tensor, feat1_l1: torch.Tensor,
        feat0_l2: torch.Tensor, feat1_l2: torch.Tensor,
        feat0_l3: torch.Tensor, feat1_l3: torch.Tensor,
        motion: torch.Tensor, metric0: torch.Tensor, metric1: torch.Tensor,
        t_val: float, d_t: Optional[torch.Tensor],
        flags: int, stream_ptr: int,
    ) -> None:
        fl, ml, fp32_flow, fp32_metric = self._run_scales(motion, metric0, metric1, t_val, d_t, stream_ptr)
        f_elem = 4 if fp32_flow else 2
        m_elem = 4 if fp32_metric else 2
        w_ptr = ctypes.byref(self._weights_c)
        ws_ptr = ctypes.byref(self._ws_c)
        csr_ptr = int(self._csr_ws.data_ptr())
        s_h1, s_h2, s_h3 = self.head_slopes
        dual = bool(self.use_dual_stream)
        cur_stream = torch.cuda.current_stream(self.device)
        n2 = 272 * 480
        n3 = 136 * 240

        if dual:
            aux_st = self._aux_stream
            aux_ptr = aux_st.cuda_stream
            csr2_ptr = int(self._csr_ws_l2.data_ptr())
            csr3_ptr = int(self._csr_ws_l3.data_ptr())
            feat0_l3.record_stream(aux_st)
            feat1_l3.record_stream(aux_st)
        else:
            csr2_ptr = csr_ptr

        # ----- STAGE 1: L1 CSR + Banded Dest-Pull + Row 0 Enc -----
        n1 = 544 * 960
        rc = self._proj.project_build_csr(
            fl[0].data_ptr(), fl[0].data_ptr() + 2 * n1 * f_elem,
            ml[0].data_ptr(), ml[0].data_ptr() + n1 * m_elem,
            csr_ptr, 544, 960, fp32_flow, fp32_metric, stream_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"project_build_csr L1 failed: {rc}")

        hgm = self.head_gather_mode if (self.bands_s1 == 1 and self.bands_s2 == 1) else 0
        if hgm in (1, 2, 5, 6):
            # Exact full-wave L1 band cuts (all multiples of 8 -> 0-LSB Winograd alignment)
            if hgm == 1:
                cuts_l1 = (0, 64, 128, 192, 256, 320, 384, 448, 544)
            elif hgm == 2:
                cuts_l1 = (0, 64, 128, 192, 256, 320, 384, 448, 512, 544)
            elif hgm == 5:
                cuts_l1 = (0, 128, 256, 384, 512, 544)
            else:
                cuts_l1 = (0, 96, 192, 288, 384, 480, 544)
            aux2_st = self._aux_stream2
            aux2_ptr = aux2_st.cuda_stream
            for bi in range(len(cuts_l1) - 1):
                y0, y1 = cuts_l1[bi], cuts_l1[bi + 1]
                y_in_lo = max(0, y0 - 1)
                y_in_hi = min(544, y1 + 1)
                rc = self._proj.project_gather_first_band_hwc8(
                    rgb0.data_ptr(), rgb1.data_ptr(),
                    feat0_l1.data_ptr(), feat1_l1.data_ptr(),
                    csr_ptr, self._band_x0.data_ptr(), self._band_a.data_ptr(),
                    544, 960, y_in_lo, y_in_hi, s_h1, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"project_gather_first_band_hwc8 failed: {rc}")
                if dual:
                    # Run head.1 (240 CTAs -> band_b) concurrently with head1.1 (480 CTAs -> band_c)!
                    self._ev_hfork.record(cur_stream)
                    aux2_st.wait_event(self._ev_hfork)
                    try:
                        rc = self._grid.gridnet_l2_r0_head0_band(
                            self._band_x0.data_ptr(), w_ptr, ws_ptr, y0, y1, y_in_lo, 1, aux2_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_head0_band failed: {rc}")
                        rc = self._grid.gridnet_l2_r0_head1_band(
                            self._band_a.data_ptr(), w_ptr, ws_ptr, y0, y1, y_in_lo, 1, flags, stream_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_head1_band failed: {rc}")
                    finally:
                        self._ev_hjoin.record(aux2_st)
                        cur_stream.wait_event(self._ev_hjoin)
                else:
                    rc = self._grid.gridnet_l2_r0_head_only_band(
                        self._band_x0.data_ptr(), self._band_a.data_ptr(),
                        w_ptr, ws_ptr, y0, y1, y_in_lo, 1, 1, flags, stream_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"gridnet_l2_r0_head_only_band failed: {rc}")
            l2_aux_forked = False
            if dual:
                # Overlap L2 CSR build (+ optional L2 band-0 gather!) during r0_post_head_full
                self._ev_scales.record(cur_stream)
                aux_st.wait_event(self._ev_scales)
                l2_aux_forked = True
                try:
                    rc = self._proj.project_build_csr(
                        fl[1].data_ptr(), fl[1].data_ptr() + 2 * n2 * f_elem,
                        ml[1].data_ptr(), ml[1].data_ptr() + n2 * m_elem,
                        csr2_ptr, 272, 480, fp32_flow, fp32_metric, aux_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"project_build_csr L2 (aux) failed: {rc}")
                    if flags & (1 << 23):
                        feat0_l2.record_stream(aux_st)
                        feat1_l2.record_stream(aux_st)
                        cuts_l2_0 = (0, 64) if hgm in (1, 2) else ((0, 136) if hgm == 5 else (0, 128))
                        l2_pre_hi = min(272, cuts_l2_0[1] + 1)
                        rc = self._proj.project_gather_feat_band(
                            feat0_l2.data_ptr(), feat1_l2.data_ptr(),
                            csr2_ptr, self._band_a.data_ptr(),
                            128, 272, 480, 0, l2_pre_hi, 1, s_h2, aux_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(f"project_gather_feat_band L2 pre (aux) failed: {rc}")
                    self._ev_l2_csr.record(aux_st)
                except BaseException:
                    self._ev_l2_csr.record(aux_st)
                    cur_stream.wait_event(self._ev_l2_csr)
                    raise
            try:
                rc = self._grid.gridnet_l2_r0_post_head_full(w_ptr, ws_ptr, flags, stream_ptr)
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_r0_post_head_full failed: {rc}")
            except BaseException:
                if l2_aux_forked:
                    cur_stream.wait_event(self._ev_l2_csr)
                raise
        elif hgm in (3, 4):
            cuts_l1 = (0, 96, 192, 288, 384, 480, 544) if hgm == 3 else (0, 72, 144, 216, 288, 352, 416, 480, 544)
            for bi in range(len(cuts_l1) - 1):
                y0, y1 = cuts_l1[bi], cuts_l1[bi + 1]
                y_in_lo = max(0, y0 - 2)
                y_in_hi = min(544, y1 + 2)
                rc = self._proj.project_gather_first_band_hwc8(
                    rgb0.data_ptr(), rgb1.data_ptr(),
                    feat0_l1.data_ptr(), feat1_l1.data_ptr(),
                    csr_ptr, self._band_x0.data_ptr(), self._band_a.data_ptr(),
                    544, 960, y_in_lo, y_in_hi, s_h1, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"project_gather_first_band_hwc8 failed: {rc}")
                rc = self._grid.gridnet_l2_r0_head_band(
                    self._band_x0.data_ptr(), self._band_a.data_ptr(),
                    w_ptr, ws_ptr, y0, y1, y_in_lo, 1, 1, flags, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_r0_head_band failed: {rc}")
            rc = self._grid.gridnet_l2_r0_post_x00_full(w_ptr, ws_ptr, flags, stream_ptr)
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_r0_post_x00_full failed: {rc}")
        else:
            step1 = 544 if self.bands_s1 <= 1 else max(2, (544 // self.bands_s1) & ~1)
            y0 = 0
            while y0 < 544:
                y1 = min(y0 + step1, 544)
                y_in_lo = 0 if (y0 == 0 and y1 == 544) else max(0, ((y0 - 3) & ~1) - 2)
                y_in_hi = 544 if (y0 == 0 and y1 == 544) else min(544, ((y1 + 4) & ~1) + 2)
                rc = self._proj.project_gather_first_band_hwc8(
                    rgb0.data_ptr(), rgb1.data_ptr(),
                    feat0_l1.data_ptr(), feat1_l1.data_ptr(),
                    csr_ptr, self._band_x0.data_ptr(), self._band_a.data_ptr(),
                    544, 960, y_in_lo, y_in_hi, s_h1, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"project_gather_first_band_hwc8 failed: {rc}")
                rc = self._grid.gridnet_l2_stage1_band(
                    self._band_x0.data_ptr(), self._band_a.data_ptr(),
                    w_ptr, ws_ptr, y0, y1, y_in_lo, 1, 1, flags, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_stage1_band failed: {rc}")
                y0 = y1

        # ----- STAGE 2A: L2 CSR + Banded Dest-Pull + Row 1 Enc -----
        if dual and hgm in (1, 2, 5, 6):
            cur_stream.wait_event(self._ev_l2_csr)
        else:
            rc = self._proj.project_build_csr(
                fl[1].data_ptr(), fl[1].data_ptr() + 2 * n2 * f_elem,
                ml[1].data_ptr(), ml[1].data_ptr() + n2 * m_elem,
                csr2_ptr, 272, 480, fp32_flow, fp32_metric, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"project_build_csr L2 failed: {rc}")

        if hgm in (1, 2, 3, 5, 6):
            if hgm in (1, 2):
                cuts_l2 = (0, 64, 128, 192, 272)
            elif hgm == 3:
                cuts_l2 = (0, 96, 192, 272)
            elif hgm == 5:
                cuts_l2 = (0, 136, 272)
            else:
                cuts_l2 = (0, 128, 272)
            for bi in range(len(cuts_l2) - 1):
                y0, y1 = cuts_l2[bi], cuts_l2[bi + 1]
                y_in_lo = max(0, y0 - 1)
                y_in_hi = min(272, y1 + 1)
                if not (bi == 0 and dual and hgm in (1, 2, 5, 6) and (flags & (1 << 23))):
                    rc = self._proj.project_gather_feat_band(
                        feat0_l2.data_ptr(), feat1_l2.data_ptr(),
                        csr2_ptr, self._band_a.data_ptr(),
                        128, 272, 480, y_in_lo, y_in_hi, 1, s_h2, stream_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"project_gather_feat_band L2 failed: {rc}")
                rc = self._grid.gridnet_l2_r1_head_only_band(
                    self._band_a.data_ptr(), w_ptr, ws_ptr, y0, y1, y_in_lo, 1, flags, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_r1_head_only_band failed: {rc}")
            l3_aux_forked = False
            if dual and hgm in (1, 2, 5, 6):
                # Overlap L3 CSR + L3 gather (+ optional head3.1!) during r1_post_head_full!
                self._ev_scales.record(cur_stream)
                aux_st.wait_event(self._ev_scales)
                l3_aux_forked = True
                try:
                    rc = self._proj.project_build_csr(
                        fl[2].data_ptr(), fl[2].data_ptr() + 2 * n3 * f_elem,
                        ml[2].data_ptr(), ml[2].data_ptr() + n3 * m_elem,
                        csr3_ptr, 136, 240, fp32_flow, fp32_metric, aux_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"project_build_csr L3 (aux) failed: {rc}")
                    rc = self._proj.project_gather_feat_band(
                        feat0_l3.data_ptr(), feat1_l3.data_ptr(),
                        csr3_ptr, self._x3_full.data_ptr(),
                        192, 136, 240, 0, 136, 1, s_h3, aux_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"project_gather_feat_band L3 (aux) failed: {rc}")
                    if flags & (1 << 22):
                        rc = self._grid.gridnet_l2_r2_head3_only(
                            self._x3_full.data_ptr(), w_ptr, ws_ptr, 1, flags, aux_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r2_head3_only (aux) failed: {rc}")
                    self._ev_l3_ready.record(aux_st)
                except BaseException:
                    self._ev_l3_ready.record(aux_st)
                    cur_stream.wait_event(self._ev_l3_ready)
                    raise
            r1_flags = flags if hgm in (1, 2, 5, 6) else (flags & ~(1 << 26))
            try:
                rc = self._grid.gridnet_l2_r1_post_head_full(w_ptr, ws_ptr, r1_flags, stream_ptr)
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_r1_post_head_full failed: {rc}")
            except BaseException:
                if l3_aux_forked:
                    cur_stream.wait_event(self._ev_l3_ready)
                raise
        elif hgm == 4:
            cuts_l2 = (0, 72, 144, 208, 272)
            for bi in range(len(cuts_l2) - 1):
                y0, y1 = cuts_l2[bi], cuts_l2[bi + 1]
                y_in_lo = max(0, y0 - 2)
                y_in_hi = min(272, y1 + 2)
                rc = self._proj.project_gather_feat_band(
                    feat0_l2.data_ptr(), feat1_l2.data_ptr(),
                    csr2_ptr, self._band_a.data_ptr(),
                    128, 272, 480, y_in_lo, y_in_hi, 1, s_h2, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"project_gather_feat_band L2 failed: {rc}")
                rc = self._grid.gridnet_l2_r1_head_band(
                    self._band_a.data_ptr(), w_ptr, ws_ptr, y0, y1, y_in_lo, 1, flags, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_r1_head_band failed: {rc}")
            rc = self._grid.gridnet_l2_r1_enc_rest(w_ptr, ws_ptr, flags, stream_ptr)
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_r1_enc_rest failed: {rc}")
        else:
            step2 = 272 if self.bands_s2 <= 1 else max(2, (272 // self.bands_s2) & ~1)
            y0 = 0
            while y0 < 272:
                y1 = min(y0 + step2, 272)
                y_in_lo = 0 if (y0 == 0 and y1 == 272) else max(0, ((y0 - 3) & ~1) - 2)
                y_in_hi = 272 if (y0 == 0 and y1 == 272) else min(272, ((y1 + 4) & ~1) + 2)
                rc = self._proj.project_gather_feat_band(
                    feat0_l2.data_ptr(), feat1_l2.data_ptr(),
                    csr2_ptr, self._band_a.data_ptr(),
                    128, 272, 480, y_in_lo, y_in_hi, 1, s_h2, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"project_gather_feat_band L2 failed: {rc}")
                rc = self._grid.gridnet_l2_stage2a_band(
                    self._band_a.data_ptr(), w_ptr, ws_ptr, y0, y1, y_in_lo, 1, flags, stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_stage2a_band failed: {rc}")
                y0 = y1

        # ----- STAGE 2B: L3 CSR + Full L3 Gather (23.9 MiB) + Row 2 Full -----
        if dual and hgm in (1, 2, 5, 6):
            cur_stream.wait_event(self._ev_l3_ready)
            x3_ptr = self._x3_full.data_ptr()
        else:
            rc = self._proj.project_build_csr(
                fl[2].data_ptr(), fl[2].data_ptr() + 2 * n3 * f_elem,
                ml[2].data_ptr(), ml[2].data_ptr() + n3 * m_elem,
                csr_ptr, 136, 240, fp32_flow, fp32_metric, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"project_build_csr L3 failed: {rc}")
            rc = self._proj.project_gather_feat_band(
                feat0_l3.data_ptr(), feat1_l3.data_ptr(),
                csr_ptr, self._band_a.data_ptr(),
                192, 136, 240, 0, 136, 1, s_h3, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"project_gather_feat_band L3 failed: {rc}")
            x3_ptr = self._band_a.data_ptr()
        r2_flags = flags if (dual and hgm in (1, 2, 5, 6)) else (flags & ~(1 << 22))
        if self.bands_s2 <= 1 and dual and (flags & (1 << 24)):
            rc = self._grid.gridnet_l2_stage2bc_fused(
                x3_ptr, w_ptr, ws_ptr, 1, r2_flags, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_stage2bc_fused failed: {rc}")
        else:
            rc = self._grid.gridnet_l2_stage2b_row2(
                x3_ptr, w_ptr, ws_ptr, 1, r2_flags, stream_ptr,
            )
            if rc != 0:
                raise RuntimeError(f"gridnet_l2_stage2b_row2 failed: {rc}")

            # ----- STAGE 2C: Row 1 Dec -----
            step2 = 272 if self.bands_s2 <= 1 else max(2, (272 // self.bands_s2) & ~1)
            y0 = 0
            while y0 < 272:
                y1 = min(y0 + step2, 272)
                rc = self._grid.gridnet_l2_stage2c_band(w_ptr, ws_ptr, y0, y1, flags, stream_ptr)
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_stage2c_band failed: {rc}")
                y0 = y1

    def synthesize_yuv(
        self,
        rgb0: torch.Tensor, rgb1: torch.Tensor,
        feat0_l1: torch.Tensor, feat1_l1: torch.Tensor,
        feat0_l2: torch.Tensor, feat1_l2: torch.Tensor,
        feat0_l3: torch.Tensor, feat1_l3: torch.Tensor,
        motion: torch.Tensor, metric0: torch.Tensor, metric1: torch.Tensor,
        t: float = 0.5,
        *,
        dest: torch.Tensor,
        bits: int,
        kernel: str = "lanczos",
        d_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full Zero-TRT Banded Projection + 3-Stage L2-Banded GridNet + L2-Chained Tail -> YUV."""
        if bits not in (8, 10):
            raise ValueError(f"Expected bits in (8, 10), got {bits}")
        expected_dtype = torch.uint8 if bits == 8 else torch.uint16
        if (
            not isinstance(dest, torch.Tensor)
            or dest.shape != (_YUV_1080P_LEN,)
            or dest.dtype != expected_dtype
            or not dest.is_contiguous()
        ):
            raise ValueError("Invalid YUV destination buffer shape/dtype/contiguity")
        if dest.data_ptr() % 16 != 0:
            raise ValueError("YUV destination buffer must be 16-byte aligned")
        t_val = float(t)
        self._validate_projected_inputs(
            rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
            motion, metric0, metric1, t_val, d_t,
        )

        dev_dest_ptr = _resolve_mapped_ptr(dest, self.device)
        dest_is_mapped_host = not dest.is_cuda
        dx_c, dy_c = _tail_filter_ctypes(kernel)
        tw = self.tail_weights
        w_ptr = ctypes.byref(self._weights_c)
        ws_ptr = ctypes.byref(self._ws_c)

        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            st_ptr = stream.cuda_stream
            with self._workspace_guard(stream, capturing):
                for tensor in (rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3, motion, metric0, metric1):
                    tensor.record_stream(stream)
                if d_t is not None:
                    d_t.record_stream(stream)
                if dest.is_cuda:
                    dest.record_stream(stream)
                tw.record_stream(stream)

                if self.use_micro_band:
                    self._run_stages_1_and_2_micro_banded(
                        rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
                        motion, metric0, metric1, t_val, d_t, self.dispatch_flags, st_ptr,
                    )
                    step_r0 = self._even_step(544, self.micro_band_r0)
                    # ----- PHASE 3A: 1-Hop Micro-Banded up04 + res04 -> X04 (band_d) -----
                    y0 = 0
                    while y0 < 544:
                        y1 = min(y0 + step_r0, 544)
                        rc = self._grid.gridnet_l2_r0_dec04_band(w_ptr, ws_ptr, y0, y1, self.dispatch_flags, st_ptr)
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_dec04_band failed: {rc}")
                        y0 = y1
                    # ----- PHASE 3B: 1-Hop Micro-Banded up05 + res05 -> X05 (band_e) -----
                    y0 = 0
                    while y0 < 544:
                        y1 = min(y0 + step_r0, 544)
                        rc = self._grid.gridnet_l2_r0_dec05_band(w_ptr, ws_ptr, y0, y1, self.dispatch_flags, st_ptr)
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_dec05_band failed: {rc}")
                        y0 = y1
                    # ----- PHASE 3C: 1-Hop Chained tail_pre -> tail_yuv_fused Stage 1 -----
                    b3 = self.bands_s3_yuv
                    rows_per_band = 1080 // b3
                    for bi in range(b3):
                        row_lo = bi * rows_per_band
                        row_hi = 1080 if (bi + 1 == b3) else (row_lo + rows_per_band)
                        tf_lo, tf_hi = _tail_coarse_range_for_1080_band(row_lo, row_hi)
                        rc = self._grid.gridnet_l2_r0_tail_pre_band(
                            w_ptr, ws_ptr, tf_lo, tf_hi,
                            self._tail_feat_band.data_ptr(), tf_lo, self.dispatch_flags, st_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_tail_pre_band failed: {rc}")
                        rc = self._tail.tail_yuv_fused_stage1_band(
                            self._tail_feat_band.data_ptr(),
                            tw.w_mid_mid.data_ptr(), tw.b_mid_mid.data_ptr(),
                            tw.w_lo_mid.data_ptr(), tw.b_lo_mid.data_ptr(),
                            tw.w_hi_mid.data_ptr(), tw.b_hi_mid.data_ptr(),
                            tw.w_mid_lo.data_ptr(), tw.b_mid_lo.data_ptr(),
                            tw.w_mid_hi.data_ptr(), tw.b_mid_hi.data_ptr(),
                            tw.w_corners.data_ptr(), tw.b_corners.data_ptr(),
                            self._chroma_ws.data_ptr(), dev_dest_ptr,
                            bits, row_lo, row_hi, tf_lo, 0, st_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(f"tail_yuv_fused_stage1_band failed: {rc}")
                else:
                    self._run_stages_1_and_2_projected(
                        rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
                        motion, metric0, metric1, t_val, d_t, self.dispatch_flags, st_ptr,
                    )

                    # ----- STAGE 3: Row 0 Dec + L2-Chained tail_prefix -> tail_yuv_fused Stage 1 -----
                    b3 = self.bands_s3_yuv
                    rows_per_band = 1080 // b3
                    if self.bands_s1 == 1 and self.bands_s2 == 1:
                        rc = self._grid.gridnet_l2_r0_dec_full(w_ptr, ws_ptr, self.dispatch_flags, st_ptr)
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_dec_full failed: {rc}")
                        if self.use_dual_stream and b3 == 2 and (self.dispatch_flags & (1 << 25)):
                            # Overlapped 0-duplicate-row tail pipeline:
                            #   tail_pre[0..280) -> tail_yuv_s1[0..540) on aux2_st || tail_pre[280..544) on stream!
                            aux2_st = self._aux_stream2
                            aux2_ptr = aux2_st.cuda_stream
                            tw.record_stream(aux2_st)
                            if dest.is_cuda:
                                dest.record_stream(aux2_st)
                            tf_ptr = self._tail_feat_full.data_ptr()
                            rc = self._grid.gridnet_l2_r0_tail_pre_band(
                                w_ptr, ws_ptr, 0, 280, tf_ptr, 0, self.dispatch_flags, st_ptr,
                            )
                            if rc != 0:
                                raise RuntimeError(f"gridnet_l2_r0_tail_pre_band (0) failed: {rc}")
                            self._ev_hfork.record(stream)
                            aux2_st.wait_event(self._ev_hfork)
                            aux2_recorded = False
                            try:
                                rc = self._tail.tail_yuv_fused_stage1_band(
                                    tf_ptr,
                                    tw.w_mid_mid.data_ptr(), tw.b_mid_mid.data_ptr(),
                                    tw.w_lo_mid.data_ptr(), tw.b_lo_mid.data_ptr(),
                                    tw.w_hi_mid.data_ptr(), tw.b_hi_mid.data_ptr(),
                                    tw.w_mid_lo.data_ptr(), tw.b_mid_lo.data_ptr(),
                                    tw.w_mid_hi.data_ptr(), tw.b_mid_hi.data_ptr(),
                                    tw.w_corners.data_ptr(), tw.b_corners.data_ptr(),
                                    self._chroma_ws.data_ptr(), dev_dest_ptr,
                                    bits, 0, 540, 0, 0, aux2_ptr,
                                )
                                if rc != 0:
                                    raise RuntimeError(f"tail_yuv_fused_stage1_band (aux0) failed: {rc}")
                                self._ev_hjoin.record(aux2_st)
                                aux2_recorded = True
                                rc = self._grid.gridnet_l2_r0_tail_pre_band(
                                    w_ptr, ws_ptr, 280, 544, tf_ptr, 0, self.dispatch_flags, st_ptr,
                                )
                                if rc != 0:
                                    raise RuntimeError(f"gridnet_l2_r0_tail_pre_band (1) failed: {rc}")
                                rc = self._tail.tail_yuv_fused_stage1_band(
                                    tf_ptr,
                                    tw.w_mid_mid.data_ptr(), tw.b_mid_mid.data_ptr(),
                                    tw.w_lo_mid.data_ptr(), tw.b_lo_mid.data_ptr(),
                                    tw.w_hi_mid.data_ptr(), tw.b_hi_mid.data_ptr(),
                                    tw.w_mid_lo.data_ptr(), tw.b_mid_lo.data_ptr(),
                                    tw.w_mid_hi.data_ptr(), tw.b_mid_hi.data_ptr(),
                                    tw.w_corners.data_ptr(), tw.b_corners.data_ptr(),
                                    self._chroma_ws.data_ptr(), dev_dest_ptr,
                                    bits, 540, 1080, 0, 0, st_ptr,
                                )
                                if rc != 0:
                                    raise RuntimeError(f"tail_yuv_fused_stage1_band (1) failed: {rc}")
                            finally:
                                if not aux2_recorded:
                                    self._ev_hjoin.record(aux2_st)
                                stream.wait_event(self._ev_hjoin)
                        else:
                            for bi in range(b3):
                                row_lo = bi * rows_per_band
                                row_hi = 1080 if (bi + 1 == b3) else (row_lo + rows_per_band)
                                tf_lo, tf_hi = _tail_coarse_range_for_1080_band(row_lo, row_hi)
                                rc = self._grid.gridnet_l2_r0_tail_pre_band(
                                    w_ptr, ws_ptr, tf_lo, tf_hi,
                                    self._tail_feat_band.data_ptr(), tf_lo, self.dispatch_flags, st_ptr,
                                )
                                if rc != 0:
                                    raise RuntimeError(f"gridnet_l2_r0_tail_pre_band failed: {rc}")
                                rc = self._tail.tail_yuv_fused_stage1_band(
                                    self._tail_feat_band.data_ptr(),
                                    tw.w_mid_mid.data_ptr(), tw.b_mid_mid.data_ptr(),
                                    tw.w_lo_mid.data_ptr(), tw.b_lo_mid.data_ptr(),
                                    tw.w_hi_mid.data_ptr(), tw.b_hi_mid.data_ptr(),
                                    tw.w_mid_lo.data_ptr(), tw.b_mid_lo.data_ptr(),
                                    tw.w_mid_hi.data_ptr(), tw.b_mid_hi.data_ptr(),
                                    tw.w_corners.data_ptr(), tw.b_corners.data_ptr(),
                                    self._chroma_ws.data_ptr(), dev_dest_ptr,
                                    bits, row_lo, row_hi, tf_lo, 0, st_ptr,
                                )
                                if rc != 0:
                                    raise RuntimeError(f"tail_yuv_fused_stage1_band failed: {rc}")
                    else:
                        for bi in range(b3):
                            row_lo = bi * rows_per_band
                            row_hi = 1080 if (bi + 1 == b3) else (row_lo + rows_per_band)
                            tf_lo, tf_hi = _tail_coarse_range_for_1080_band(row_lo, row_hi)
                            rc = self._grid.gridnet_l2_stage3_band(
                                w_ptr, ws_ptr, tf_lo, tf_hi,
                                self._tail_feat_band.data_ptr(), tf_lo, self.dispatch_flags, st_ptr,
                            )
                            if rc != 0:
                                raise RuntimeError(f"gridnet_l2_stage3_band failed: {rc}")
                            rc = self._tail.tail_yuv_fused_stage1_band(
                                self._tail_feat_band.data_ptr(),
                                tw.w_mid_mid.data_ptr(), tw.b_mid_mid.data_ptr(),
                                tw.w_lo_mid.data_ptr(), tw.b_lo_mid.data_ptr(),
                                tw.w_hi_mid.data_ptr(), tw.b_hi_mid.data_ptr(),
                                tw.w_mid_lo.data_ptr(), tw.b_mid_lo.data_ptr(),
                                tw.w_mid_hi.data_ptr(), tw.b_mid_hi.data_ptr(),
                                tw.w_corners.data_ptr(), tw.b_corners.data_ptr(),
                                self._chroma_ws.data_ptr(), dev_dest_ptr,
                                bits, row_lo, row_hi, tf_lo, 0, st_ptr,
                            )
                            if rc != 0:
                                raise RuntimeError(f"tail_yuv_fused_stage1_band failed: {rc}")

                # ----- Tail Stage 2: 8.29 MiB L2-Resident FP16 Cb/Cr -> Mapped Host U/V -----
                rc = self._tail.tail_yuv_fused_stage2(
                    self._chroma_ws.data_ptr(), dev_dest_ptr, bits, dx_c, dy_c, st_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"tail_yuv_fused_stage2 failed: {rc}")
                if dest_is_mapped_host and not capturing:
                    self._retain_mapped_dest(dest, stream)
        return dest

    def synthesize_tail_feat(
        self,
        rgb0: torch.Tensor, rgb1: torch.Tensor,
        feat0_l1: torch.Tensor, feat1_l1: torch.Tensor,
        feat0_l2: torch.Tensor, feat1_l2: torch.Tensor,
        feat0_l3: torch.Tensor, feat1_l3: torch.Tensor,
        motion: torch.Tensor, metric0: torch.Tensor, metric1: torch.Tensor,
        t: float = 0.5,
        *,
        d_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full Zero-TRT Banded Projection + 3-Stage L2-Banded GridNet -> [1,64,544,960] FP16 HWC8."""
        t_val = float(t)
        self._validate_projected_inputs(
            rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
            motion, metric0, metric1, t_val, d_t,
        )
        w_ptr = ctypes.byref(self._weights_c)
        ws_ptr = ctypes.byref(self._ws_c)
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            st_ptr = stream.cuda_stream
            with self._workspace_guard(stream, capturing):
                for tensor in (rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3, motion, metric0, metric1):
                    tensor.record_stream(stream)
                if d_t is not None:
                    d_t.record_stream(stream)

                if self.use_micro_band:
                    self._run_stages_1_and_2_micro_banded(
                        rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
                        motion, metric0, metric1, t_val, d_t, self.dispatch_flags, st_ptr,
                    )
                    step_r0 = self._even_step(544, self.micro_band_r0)
                    y0 = 0
                    while y0 < 544:
                        y1 = min(y0 + step_r0, 544)
                        rc = self._grid.gridnet_l2_r0_dec04_band(w_ptr, ws_ptr, y0, y1, self.dispatch_flags, st_ptr)
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_dec04_band failed: {rc}")
                        y0 = y1
                    y0 = 0
                    while y0 < 544:
                        y1 = min(y0 + step_r0, 544)
                        rc = self._grid.gridnet_l2_r0_dec05_band(w_ptr, ws_ptr, y0, y1, self.dispatch_flags, st_ptr)
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_dec05_band failed: {rc}")
                        y0 = y1
                    rc = self._grid.gridnet_l2_r0_tail_pre_band(
                        w_ptr, ws_ptr, 0, 544, self._tail_feat_full.data_ptr(), 0, self.dispatch_flags, st_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"gridnet_l2_r0_tail_pre_band failed: {rc}")
                else:
                    self._run_stages_1_and_2_projected(
                        rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
                        motion, metric0, metric1, t_val, d_t, self.dispatch_flags, st_ptr,
                    )

                    if self.bands_s1 == 1 and self.bands_s2 == 1 and self.bands_s3_feat == 1:
                        rc = self._grid.gridnet_l2_r0_dec_full(w_ptr, ws_ptr, self.dispatch_flags, st_ptr)
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_dec_full failed: {rc}")
                        rc = self._grid.gridnet_l2_r0_tail_pre_band(
                            w_ptr, ws_ptr, 0, 544, self._tail_feat_full.data_ptr(), 0, self.dispatch_flags, st_ptr,
                        )
                        if rc != 0:
                            raise RuntimeError(f"gridnet_l2_r0_tail_pre_band failed: {rc}")
                    else:
                        step3 = self._even_step(544, self.bands_s3_feat)
                        tf_lo = 0
                        while tf_lo < 544:
                            tf_hi = min(tf_lo + step3, 544)
                            rc = self._grid.gridnet_l2_stage3_band(
                                w_ptr, ws_ptr, tf_lo, tf_hi,
                                self._tail_feat_full.data_ptr(), 0, self.dispatch_flags, st_ptr,
                            )
                            if rc != 0:
                                raise RuntimeError(f"gridnet_l2_stage3_band failed: {rc}")
                            tf_lo = tf_hi
        return self._tail_feat_full

    def run_from_inputs(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        x2: torch.Tensor,
        x3: torch.Tensor,
        *,
        head_preactivated: bool = False,
        bands_s1: Optional[int] = None,
        bands_s2: Optional[int] = None,
        bands_s3: Optional[int] = None,
        dispatch_flags: Optional[int] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Isolated GridNet forward from pre-projected (x0, x1, x2, x3) -> tail_feat [1,64,544,960] HWC8.

        Supports arbitrary (bands_s1, bands_s2, bands_s3) including (1, 1, 1) for 0.0 bitwise seam verification!
        """
        b1 = self.bands_s1 if bands_s1 is None else int(bands_s1)
        b2 = self.bands_s2 if bands_s2 is None else int(bands_s2)
        b3 = self.bands_s3_feat if bands_s3 is None else int(bands_s3)
        if b1 < 1 or b2 < 1 or b3 < 1:
            raise ValueError(f"Band counts must be >= 1, got ({b1}, {b2}, {b3})")
        fl = (self.dispatch_flags if dispatch_flags is None else int(dispatch_flags)) & ~((1 << 22) | (1 << 26))

        if not isinstance(x0, torch.Tensor):
            raise ValueError(f"input0 must be a torch.Tensor, got {type(x0).__name__}")
        if tuple(x0.shape) == (1, 16, 544, 960):
            self._validate_tensor(x0, "input0", shape=(1, 16, 544, 960), dtypes=(torch.float16,), channels_last=True, align=16)
            x0_cl = x0
        elif tuple(x0.shape) == (1, 12, 544, 960):
            self._validate_tensor(x0, "input0", shape=(1, 12, 544, 960), dtypes=(torch.float16,), align=1)
            pad = torch.zeros((1, 16, 544, 960), device=self.device, dtype=torch.float16).contiguous(
                memory_format=torch.channels_last
            )
            pad[:, :12].copy_(x0)
            x0_cl = pad
        else:
            raise ValueError(
                f"input0 shape mismatch: expected (1, 16, 544, 960) or (1, 12, 544, 960), got {tuple(x0.shape)}"
            )

        self._validate_tensor(x1, "input1", shape=(1, 128, 544, 960), dtypes=(torch.float16,), channels_last=True, align=16)
        self._validate_tensor(x2, "input2", shape=(1, 256, 272, 480), dtypes=(torch.float16,), channels_last=True, align=16)
        self._validate_tensor(x3, "input3", shape=(1, 384, 136, 240), dtypes=(torch.float16,), channels_last=True, align=16)
        x1_cl, x2_cl, x3_cl = x1, x2, x3

        if out is None:
            out_t = self._tail_feat_full
        else:
            self._validate_tensor(out, "out", shape=(1, 64, 544, 960), dtypes=(torch.float16,), channels_last=True, align=16)
            out_t = out

        ws_c = self._ws_c
        w_ptr = ctypes.byref(self._weights_c)
        ws_ptr = ctypes.byref(ws_c)
        pre_flag = 1 if head_preactivated else 0

        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            st_ptr = stream.cuda_stream
            with self._workspace_guard(stream, capturing):
                for tensor in (x0_cl, x1_cl, x2_cl, x3_cl, out_t):
                    tensor.record_stream(stream)

                step1 = max(2, (544 // b1) & ~1) if b1 > 1 else 544
                y0 = 0
                while y0 < 544:
                    y1 = min(y0 + step1, 544)
                    rc = self._grid.gridnet_l2_stage1_band(
                        x0_cl.data_ptr(), x1_cl.data_ptr(),
                        w_ptr, ws_ptr, y0, y1, 0, pre_flag, pre_flag, fl, st_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"gridnet_l2_stage1_band failed: {rc}")
                    y0 = y1

                step2 = max(2, (272 // b2) & ~1) if b2 > 1 else 272
                y0 = 0
                while y0 < 272:
                    y1 = min(y0 + step2, 272)
                    rc = self._grid.gridnet_l2_stage2a_band(
                        x2_cl.data_ptr(), w_ptr, ws_ptr, y0, y1, 0, pre_flag, fl, st_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"gridnet_l2_stage2a_band failed: {rc}")
                    y0 = y1

                rc = self._grid.gridnet_l2_stage2b_row2(
                    x3_cl.data_ptr(), w_ptr, ws_ptr, pre_flag, fl, st_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"gridnet_l2_stage2b_row2 failed: {rc}")

                y0 = 0
                while y0 < 272:
                    y1 = min(y0 + step2, 272)
                    rc = self._grid.gridnet_l2_stage2c_band(w_ptr, ws_ptr, y0, y1, fl, st_ptr)
                    if rc != 0:
                        raise RuntimeError(f"gridnet_l2_stage2c_band failed: {rc}")
                    y0 = y1

                step3 = max(2, (544 // b3) & ~1) if b3 > 1 else 544
                tf_lo = 0
                while tf_lo < 544:
                    tf_hi = min(tf_lo + step3, 544)
                    rc = self._grid.gridnet_l2_stage3_band(
                        w_ptr, ws_ptr, tf_lo, tf_hi, out_t.data_ptr(), 0, fl, st_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"gridnet_l2_stage3_band failed: {rc}")
                    tf_lo = tf_hi

        return out_t

    def __call__(self, x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor) -> tuple[torch.Tensor]:
        """Compatibility callable matching InterleavedEngine(image, l1, l2, l3) -> (tail_feat,)."""
        return (self.run_from_inputs(x0, x1, x2, x3, head_preactivated=True),)

    def verify_band_seam_bitwise(
        self,
        rgb0: torch.Tensor,
        rgb1: torch.Tensor,
        feat0_l1: torch.Tensor,
        feat1_l1: torch.Tensor,
        feat0_l2: torch.Tensor,
        feat1_l2: torch.Tensor,
        feat0_l3: torch.Tensor,
        feat1_l3: torch.Tensor,
        motion: torch.Tensor,
        metric0: torch.Tensor,
        metric1: torch.Tensor,
        t: float = 0.5,
        *,
        bits: int = 10,
        kernel: str = "lanczos",
    ) -> int:
        """Return max absolute integer LSB diff between production L2-banded synthesize_yuv
        and 1-band unbanded (B1=1, B2=1, B3=1) full-frame GridNet + full FusedTailYUV.
        Guaranteed 0 (exact bit-for-bit equality across all 3,110,400 YUV samples).
        """
        if bits not in (8, 10):
            raise ValueError(f"Expected bits in (8, 10), got {bits}")
        t_val = float(t)
        self._validate_projected_inputs(
            rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
            motion, metric0, metric1, t_val, None,
        )
        dtype = torch.uint8 if bits == 8 else torch.uint16
        out_banded = torch.empty((_YUV_1080P_LEN,), device=self.device, dtype=dtype)
        self.synthesize_yuv(
            rgb0, rgb1, feat0_l1, feat1_l1, feat0_l2, feat1_l2, feat0_l3, feat1_l3,
            motion, metric0, metric1, t=t_val, dest=out_banded, bits=bits, kernel=kernel,
        )

        # Full-frame (unbanded B=1) projection + 1-band GridNet + full FusedTailYUV
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            capturing = torch.cuda.is_current_stream_capturing()
            st_ptr = stream.cuda_stream
            with self._workspace_guard(stream, capturing):
                fl, ml, fp32_flow, fp32_metric = self._run_scales(motion, metric0, metric1, t_val, None, st_ptr)
                f_elem = 4 if fp32_flow else 2
                m_elem = 4 if fp32_metric else 2
                csr_ptr = int(self._csr_ws.data_ptr())
                s_h1, s_h2, s_h3 = self.head_slopes

                x0_full = torch.empty((1, 16, 544, 960), device=self.device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                x1_full = torch.empty((1, 128, 544, 960), device=self.device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                x2_full = torch.empty((1, 256, 272, 480), device=self.device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                x3_full = torch.empty((1, 384, 136, 240), device=self.device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)

                n1, n2, n3 = 544 * 960, 272 * 480, 136 * 240
                rc = self._proj.project_build_csr(fl[0].data_ptr(), fl[0].data_ptr() + 2 * n1 * f_elem, ml[0].data_ptr(), ml[0].data_ptr() + n1 * m_elem, csr_ptr, 544, 960, fp32_flow, fp32_metric, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"project_build_csr L1 failed in verify_band_seam_bitwise: {rc}")
                rc = self._proj.project_gather_first_band_hwc8(rgb0.data_ptr(), rgb1.data_ptr(), feat0_l1.data_ptr(), feat1_l1.data_ptr(), csr_ptr, x0_full.data_ptr(), x1_full.data_ptr(), 544, 960, 0, 544, s_h1, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"project_gather_first_band_hwc8 L1 failed in verify_band_seam_bitwise: {rc}")
                rc = self._proj.project_build_csr(fl[1].data_ptr(), fl[1].data_ptr() + 2 * n2 * f_elem, ml[1].data_ptr(), ml[1].data_ptr() + n2 * m_elem, csr_ptr, 272, 480, fp32_flow, fp32_metric, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"project_build_csr L2 failed in verify_band_seam_bitwise: {rc}")
                rc = self._proj.project_gather_feat_band(feat0_l2.data_ptr(), feat1_l2.data_ptr(), csr_ptr, x2_full.data_ptr(), 128, 272, 480, 0, 272, 1, s_h2, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"project_gather_feat_band L2 failed in verify_band_seam_bitwise: {rc}")
                rc = self._proj.project_build_csr(fl[2].data_ptr(), fl[2].data_ptr() + 2 * n3 * f_elem, ml[2].data_ptr(), ml[2].data_ptr() + n3 * m_elem, csr_ptr, 136, 240, fp32_flow, fp32_metric, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"project_build_csr L3 failed in verify_band_seam_bitwise: {rc}")
                rc = self._proj.project_gather_feat_band(feat0_l3.data_ptr(), feat1_l3.data_ptr(), csr_ptr, x3_full.data_ptr(), 192, 136, 240, 0, 136, 1, s_h3, st_ptr)
                if rc != 0:
                    raise RuntimeError(f"project_gather_feat_band L3 failed in verify_band_seam_bitwise: {rc}")

                tf_unbanded = torch.empty((1, 64, 544, 960), device=self.device, dtype=torch.float16).contiguous(memory_format=torch.channels_last)
                unbanded_flags = (self.dispatch_flags | 64 | 128 | 512) & ~1024
                self.run_from_inputs(
                    x0_full, x1_full, x2_full, x3_full,
                    head_preactivated=True, bands_s1=1, bands_s2=1, bands_s3=1,
                    dispatch_flags=unbanded_flags, out=tf_unbanded,
                )

                out_unbanded = torch.empty((_YUV_1080P_LEN,), device=self.device, dtype=dtype)
                dx_c, dy_c = _tail_filter_ctypes(kernel)
                tw = self.tail_weights
                rc = self._tail.tail_yuv_fused_run(
                    tf_unbanded.data_ptr(),
                    tw.w_mid_mid.data_ptr(), tw.b_mid_mid.data_ptr(),
                    tw.w_lo_mid.data_ptr(), tw.b_lo_mid.data_ptr(),
                    tw.w_hi_mid.data_ptr(), tw.b_hi_mid.data_ptr(),
                    tw.w_mid_lo.data_ptr(), tw.b_mid_lo.data_ptr(),
                    tw.w_mid_hi.data_ptr(), tw.b_mid_hi.data_ptr(),
                    tw.w_corners.data_ptr(), tw.b_corners.data_ptr(),
                    self._chroma_ws.data_ptr(), out_unbanded.data_ptr(),
                    0, bits, dx_c, dy_c, 0, st_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"tail_yuv_fused_run failed in verify_band_seam_bitwise: {rc}")
                torch.cuda.synchronize(self.device)
                diff = int((out_banded.to(torch.int32) - out_unbanded.to(torch.int32)).abs().max().item())
                del x0_full, x1_full, x2_full, x3_full, tf_unbanded, out_banded, out_unbanded
        return diff
