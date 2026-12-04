"""SM89 CUDA Motion Engine loader and Zero-TRT Mask+Convex upsampler (Phase C Track 2).

Loads realtime/motion_sm89.dll via ctypes for zero-overhead, CUDA-graph-safe dispatch.
Strict Track A invariants:
  - 0 B stack/local spill, 0 LDL/STL, 0 HMMA16, 0 QMMA, 0 hot-loop CALL
  - Zero TensorRT, Zero Triton/Gluon in steady-state GMFlow Motion
  - weights_only=True + post-cast FP16 finiteness validation everywhere
"""

from __future__ import annotations

import ctypes
import os
import warnings
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

_DLL_PATH = Path(__file__).with_name("motion_sm89.dll")
_PROBE_OK: bool | None = None


def motion_sm89_enabled() -> bool:
    global _PROBE_OK
    if os.environ.get("GMFSS_DISABLE_MOTION_SM89", "").strip().lower() in ("1", "true", "yes"):
        return False
    if _PROBE_OK is not None:
        return _PROBE_OK
    if not _DLL_PATH.is_file():
        _PROBE_OK = False
        return False
    try:
        _library()
    except (OSError, RuntimeError, AttributeError) as exc:
        warnings.warn(
            f"GMFSS SM89 Motion DLL unavailable ({_DLL_PATH.name}), falling back: {exc}"
        )
        _PROBE_OK = False
        return False
    _PROBE_OK = True
    return True


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(_DLL_PATH))
    p = ctypes.c_void_p
    i32 = ctypes.c_int
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    lib.motion_sm89_init.argtypes = []
    lib.motion_sm89_init.restype = i32

    lib.motion_fused_ffn.argtypes = [
        p, p, p, p,          # X0..X3
        p, p, p,             # A, W_merge, W_ffn_pack
        p, p, p, p,          # N1, B1, N2, B2
        p, p,                # Order (int32), Y
        i32, i32, f32, f32,  # streams, length, eps1, eps2
        i32, i32, p,         # endpoints, mode, stream
    ]
    lib.motion_fused_ffn.restype = i32

    lib.motion_global_corr_sym.argtypes = [p, p, p, i32, i32, p]
    lib.motion_global_corr_sym.restype = i32

    lib.motion_coarse_prop_qk.argtypes = [p, p, p, p, p, p, p, i32, i32, p]
    lib.motion_coarse_prop_qk.restype = i32

    lib.motion_global_prop.argtypes = [p, p, p, p, p, i32, i32, i32, i32, p]
    lib.motion_global_prop.restype = i32

    lib.motion_upsample2x_mul2.argtypes = [p, p, i32, i32, i32, p]
    lib.motion_upsample2x_mul2.restype = i32

    lib.motion_pack_windows.argtypes = [
        p, p, p, p,
        i32, i32, i32, i32,
        i64, i64, i64, i64, p,
    ]
    lib.motion_pack_windows.restype = i32

    lib.motion_warped_sample.argtypes = [
        p, p, p, p, p, p,
        i32, i32, i32,
        i64, i64, i64, p,
    ]
    lib.motion_warped_sample.restype = i32

    lib.motion_local_corr_r4.argtypes = [p, p, p, i32, i32, i32, p]
    lib.motion_local_corr_r4.restype = i32

    lib.motion_local_prop_r1.argtypes = [
        p, p, p, p, p, p, p, p, p,
        i32, i32, i32, i32, p,
    ]
    lib.motion_local_prop_r1.restype = i32

    lib.motion_mask_conv3x3_direct.argtypes = [
        p, p, p, p, p, p, p,
        i32, i32, i32, i32, p,
    ]
    lib.motion_mask_conv3x3_direct.restype = i32

    lib.motion_mask_conv1x1_convex4x.argtypes = [
        p, p, p, p, p, i32, i32, i32, p,
    ]
    lib.motion_mask_conv1x1_convex4x.restype = i32

    lib.motion_mask_conv1x1_only.argtypes = [
        p, p, p, p, i32, i32, i32, p,
    ]
    lib.motion_mask_conv1x1_only.restype = i32

    lib.motion_convex4x.argtypes = [
        p, p, p, i32, i32, i32, i64, i64, i64, i64, p,
    ]
    lib.motion_convex4x.restype = i32

    status = lib.motion_sm89_init()
    if status:
        raise RuntimeError(f"GMFSS SM89 Motion init failed with CUDA error {status}")
    return lib


def _checked(status: int, name: str) -> None:
    if status:
        raise RuntimeError(f"GMFSS SM89 Motion {name} launch error {status}")


def _check_finite_fp16(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(tensor).all():
        raise ValueError(f"Non-finite value detected in FP16 weight buffer {name}")
    return tensor


def _pack_mma_b_u4(w: torch.Tensor) -> torch.Tensor:
    """Pack FP16 weight [..., N, K] into exact mma.sync.m16n8k16 B-fragment uint4 lane order.

    Output shape: [..., K // 16, N // 16, 32 (lane), 8 (half)] contiguous FP16.
    Each lane's 8 halfs (16 B = uint4) supply two adjacent m16n8k16 B tiles (b0,b1 and b2,b3).
    """
    *lead, n, k = w.shape
    if (n & 15) != 0 or (k & 15) != 0:
        raise ValueError(f"_pack_mma_b_u4 requires N,K multiples of 16, got {tuple(w.shape)}")
    nd = len(lead)
    v = w.reshape(*lead, n // 16, 2, 8, k // 16, 2, 4, 2)
    perm = list(range(nd)) + [nd + 3, nd + 0, nd + 2, nd + 5, nd + 1, nd + 4, nd + 6]
    return v.permute(*perm).contiguous().reshape(*lead, k // 16, n // 16, 32, 8)


# ----------------------------------------------------------------------------
# M1: Zero-Spill SM89 Fused FFN (SMEM & Zero-Barrier Direct-LDG.E.128.CONSTANT)
# ----------------------------------------------------------------------------
@torch.no_grad()
def pack_ffn_weights_sm89(layer) -> torch.Tensor:
    """Prepack merge [128,128], mlp[0] [1024,256], mlp[2] [128,1024] for SM89 FFN."""
    if hasattr(layer, "sm89_ffn_ldg64") and hasattr(layer, "sm89_ffn_ldg32"):
        return layer.sm89_ffn_ldg64
    w_merge = layer.merge.weight.detach().to(dtype=torch.float16).contiguous()  # [128, 128]
    w_up = layer.mlp[0].weight.detach().to(dtype=torch.float16).contiguous()    # [1024, 256]
    w_dn = layer.mlp[2].weight.detach().to(dtype=torch.float16).contiguous()    # [128, 1024]
    if w_merge.shape != (128, 128) or w_up.shape != (1024, 256) or w_dn.shape != (128, 1024):
        raise ValueError(f"Unexpected FFN shapes: {tuple(w_merge.shape)}, {tuple(w_up.shape)}, {tuple(w_dn.shape)}")

    # SMEM tile pack [16, 3, 8192] (mode 0: opt-in via GMFSS_FFN_MODE=0)
    up_src = w_up[:, :128].reshape(16, 64, 128).reshape(16, 8192)
    up_msg = w_up[:, 128:].reshape(16, 64, 128).reshape(16, 8192)
    dn = w_dn.reshape(128, 16, 64).permute(1, 0, 2).reshape(16, 8192)
    packed = torch.stack((up_src, up_msg, dn), dim=1).contiguous()
    _check_finite_fp16(packed, "sm89_ffn_pack")
    layer.register_buffer("sm89_ffn_pack", packed, persistent=False)

    # Zero-barrier Direct-LDG.E.128 BN=64 pack (mode 4: BM=64, 16 KB SMEM / 50% carveout;
    # default across all resolutions — avoids SM89/CUDA 13 WDDM multi-queue warp faults seen
    # with 48 KB x 2 = 96 KB SMEM mode=6/0 under concurrent GPU queues like RTX Video HDR).
    wm_ldg = _pack_mma_b_u4(w_merge).reshape(-1)  # 16,384 halfs = 2,048 uint4
    us64 = _pack_mma_b_u4(w_up[:, :128].reshape(16, 64, 128)).reshape(16, -1)
    um64 = _pack_mma_b_u4(w_up[:, 128:].reshape(16, 64, 128)).reshape(16, -1)
    wd64 = _pack_mma_b_u4(w_dn.reshape(128, 16, 64).permute(1, 0, 2)).reshape(16, -1)
    ldg64 = _check_finite_fp16(
        torch.cat((wm_ldg, torch.cat((us64, um64, wd64), dim=1).reshape(-1)), dim=0).contiguous(),
        "sm89_ffn_ldg64",
    )
    layer.register_buffer("sm89_ffn_ldg64", ldg64, persistent=False)

    # Zero-barrier Direct-LDG.E.128 BN=32 pack (mode 6: opt-in via GMFSS_FFN_MODE=6)
    us = _pack_mma_b_u4(w_up[:, :128].reshape(32, 32, 128)).reshape(32, -1)
    um = _pack_mma_b_u4(w_up[:, 128:].reshape(32, 32, 128)).reshape(32, -1)
    wd = _pack_mma_b_u4(w_dn.reshape(128, 32, 32).permute(1, 0, 2)).reshape(32, -1)
    ldg32 = _check_finite_fp16(
        torch.cat((wm_ldg, torch.cat((us, um, wd), dim=1).reshape(-1)), dim=0).contiguous(),
        "sm89_ffn_ldg32",
    )
    layer.register_buffer("sm89_ffn_ldg32", ldg32, persistent=False)
    return ldg64


def _ensure_aligned_contig(t: torch.Tensor) -> torch.Tensor:
    if not t.is_contiguous():
        t = t.contiguous()
    if (t.data_ptr() & 15) != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def _validate_index_map(
    idx: torch.Tensor, length: int, device: torch.device, name: str
) -> torch.Tensor:
    if not isinstance(idx, torch.Tensor):
        raise ValueError(f"{name} must be a CUDA int32/int64 tensor")
    if not idx.is_cuda or idx.device != device:
        raise ValueError(f"{name} must reside on {device}, got {idx.device}")
    if idx.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32/int64, got {idx.dtype}")
    if idx.ndim != 1 or idx.shape[0] != length:
        raise ValueError(f"{name} must have shape ({length},), got {tuple(idx.shape)}")
    idx32 = idx if (idx.dtype == torch.int32 and idx.is_contiguous()) else idx.to(dtype=torch.int32).contiguous()
    if (
        getattr(idx32, "_sm89_bounds_len", None) != length
        and length > 0
        and not torch.cuda.is_current_stream_capturing()
    ):
        lo = int(idx32.min().item())
        hi = int(idx32.max().item())
        if lo < 0 or hi >= length:
            raise ValueError(f"{name} index out of range [0, {length}): min={lo}, max={hi}")
        if idx32 is idx:
            idx32._sm89_bounds_len = length
    return idx32


def _order_i32(order: torch.Tensor) -> torch.Tensor:
    if order.dtype == torch.int32 and order.is_contiguous():
        return order
    return order.to(dtype=torch.int32).contiguous()


def prepare_layout_i32(layout) -> None:
    """Precompute and bounds-validate int32 index maps on _Windows layout before CUDA Graph capture."""
    expected_len = int(layout.h * layout.w)
    for name in (
        "pack",
        "to_shifted",
        "from_shifted",
        "final_scatter",
        "subwin_from_unshf",
        "subwin_to_unshf",
        "subwin_final_scatter",
    ):
        buf = getattr(layout, name, None)
        if buf is not None and not hasattr(layout, f"{name}_i32"):
            buf32 = buf.to(dtype=torch.int32).contiguous()
            if buf32.ndim != 1 or buf32.shape[0] != expected_len:
                raise ValueError(
                    f"Layout {name} expected shape ({expected_len},), got {tuple(buf32.shape)}"
                )
            if expected_len > 0 and not torch.cuda.is_current_stream_capturing():
                lo = int(buf32.min().item())
                hi = int(buf32.max().item())
                if lo < 0 or hi >= expected_len:
                    raise ValueError(
                        f"Layout {name} index out of range [0, {expected_len}): min={lo}, max={hi}"
                    )
                buf32._sm89_bounds_len = expected_len
            layout.register_buffer(
                f"{name}_i32",
                buf32,
                persistent=False,
            )


def can_run_ffn_sm89(source, attention, layer, order) -> bool:
    if not motion_sm89_enabled():
        return False
    if not (attention.is_cuda and attention.dtype == torch.float16 and attention.is_contiguous()):
        return False
    if attention.ndim != 3 or attention.shape[2] != 128 or attention.shape[1] <= 0:
        return False
    if attention.shape[0] not in (1, 2, 4):
        return False
    if (attention.data_ptr() & 15) != 0:
        return False
    if (
        not isinstance(order, torch.Tensor)
        or not order.is_cuda
        or order.device != attention.device
        or order.dtype not in (torch.int32, torch.int64)
        or order.ndim != 1
        or order.shape[0] != attention.shape[1]
    ):
        return False
    if isinstance(source, tuple):
        if len(source) != attention.shape[0]:
            return False
        for s in source:
            if not (
                s.is_cuda
                and s.device == attention.device
                and s.dtype == torch.float16
                and s.is_contiguous()
                and (s.data_ptr() & 15) == 0
            ):
                return False
            if s.shape != (1, attention.shape[1], 128):
                return False
    else:
        if not (
            source.is_cuda
            and source.device == attention.device
            and source.dtype == torch.float16
            and source.is_contiguous()
            and (source.data_ptr() & 15) == 0
        ):
            return False
        if source.shape != attention.shape:
            return False
    if not hasattr(layer, "sm89_ffn_pack"):
        if not (hasattr(layer, "mlp") and hasattr(layer.mlp, "__getitem__")):
            return False
        if layer.mlp[0].weight.shape != (1024, 256) or layer.mlp[2].weight.shape != (128, 1024):
            return False
    return True


def fused_ffn_cuda(source, attention, layer, order, *, mode: int = -1) -> torch.Tensor:
    if not (
        isinstance(attention, torch.Tensor)
        and attention.is_cuda
        and attention.dtype == torch.float16
        and attention.ndim == 3
        and attention.shape[2] == 128
        and attention.shape[0] in (1, 2, 4)
        and attention.shape[1] > 0
    ):
        raise ValueError("fused_ffn_cuda requires CUDA FP16 attention of shape [1|2|4, L>0, 128]")
    endpoints = isinstance(source, tuple)
    streams, length, _ = attention.shape
    order32 = _validate_index_map(order, length, attention.device, "order")
    attention = _ensure_aligned_contig(attention)
    if endpoints:
        if len(source) != streams:
            raise ValueError(f"Expected {streams} endpoint sources, got {len(source)}")
        norm_sources = []
        for s in source:
            if not (
                isinstance(s, torch.Tensor)
                and s.is_cuda
                and s.device == attention.device
                and s.dtype == torch.float16
                and s.shape == (1, length, 128)
            ):
                raise ValueError(f"Invalid endpoint source tensor for fused_ffn_cuda")
            norm_sources.append(_ensure_aligned_contig(s))
        source = tuple(norm_sources)
    else:
        if not (
            isinstance(source, torch.Tensor)
            and source.is_cuda
            and source.device == attention.device
            and source.dtype == torch.float16
            and source.shape == attention.shape
        ):
            raise ValueError("Invalid source tensor for fused_ffn_cuda")
        source = _ensure_aligned_contig(source)
    if not hasattr(layer, "sm89_ffn_ldg64"):
        pack_ffn_weights_sm89(layer)

    env_mode = os.environ.get("GMFSS_FFN_MODE", "").strip()
    if mode < 0 and env_mode in ("0", "4", "6"):
        mode = int(env_mode)
    if mode < 0:
        eff_mode = 4
    else:
        eff_mode = mode

    if eff_mode == 6:
        w_pack = layer.sm89_ffn_ldg32
    elif eff_mode == 4:
        if not hasattr(layer, "sm89_ffn_ldg64"):
            w_merge_fp16 = layer.merge.weight.detach().to(dtype=torch.float16).contiguous()
            w_up = layer.mlp[0].weight.detach().to(dtype=torch.float16).contiguous()
            w_dn = layer.mlp[2].weight.detach().to(dtype=torch.float16).contiguous()
            wm_ldg = _pack_mma_b_u4(w_merge_fp16).reshape(-1)
            us = _pack_mma_b_u4(w_up[:, :128].reshape(16, 64, 128)).reshape(16, -1)
            um = _pack_mma_b_u4(w_up[:, 128:].reshape(16, 64, 128)).reshape(16, -1)
            wd = _pack_mma_b_u4(w_dn.reshape(128, 16, 64).permute(1, 0, 2)).reshape(16, -1)
            ldg64 = _check_finite_fp16(
                torch.cat((wm_ldg, torch.cat((us, um, wd), dim=1).reshape(-1)), dim=0).contiguous(),
                "sm89_ffn_ldg64",
            )
            layer.register_buffer("sm89_ffn_ldg64", ldg64, persistent=False)
        w_pack = layer.sm89_ffn_ldg64
    else:
        w_pack = layer.sm89_ffn_pack

    w_merge = _ensure_aligned_contig(layer.merge.weight)
    out = torch.empty_like(attention, memory_format=torch.contiguous_format)

    if endpoints:
        ptrs = [s.data_ptr() for s in source]
        while len(ptrs) < 4:
            ptrs.append(ptrs[0])
    else:
        p0 = source.data_ptr()
        ptrs = [p0, p0, p0, p0]

    lib = _library()
    stream = torch.cuda.current_stream(attention.device)
    _checked(
        lib.motion_fused_ffn(
            ptrs[0], ptrs[1], ptrs[2], ptrs[3],
            attention.data_ptr(),
            w_merge.data_ptr(),
            w_pack.data_ptr(),
            layer.norm1.weight.data_ptr(),
            layer.norm1.bias.data_ptr(),
            layer.norm2.weight.data_ptr(),
            layer.norm2.bias.data_ptr(),
            order32.data_ptr(),
            out.data_ptr(),
            streams,
            length,
            float(layer.norm1.eps),
            float(layer.norm2.eps),
            int(endpoints),
            eff_mode,
            stream.cuda_stream,
        ),
        "motion_fused_ffn",
    )
    return out


# ----------------------------------------------------------------------------
# M2 & M3: SM89 Coarse Global Correlation & Flow Propagation
# ----------------------------------------------------------------------------
def global_corr_sym_cuda(q: torch.Tensor) -> torch.Tensor:
    if q.ndim != 4 or not q.is_cuda:
        raise ValueError(f"Expected 4D CUDA FP16 [2, H, W, 128], got {tuple(q.shape)}")
    b, h, w, c = q.shape
    if b != 2 or h <= 0 or w <= 0 or c != 128 or q.dtype != torch.float16 or not q.is_contiguous():
        raise ValueError(f"Expected contiguous [2, H>0, W>0, 128] FP16, got {tuple(q.shape)}/{q.dtype}")
    q = _ensure_aligned_contig(q)
    length = h * w
    parts = 2 * ((length + 127) // 128)
    stats = torch.empty((parts, length, 4), device=q.device, dtype=torch.float32)
    out = torch.empty((2, 2, h, w), device=q.device, dtype=torch.float32)
    lib = _library()
    stream = torch.cuda.current_stream(q.device)
    _checked(
        lib.motion_global_corr_sym(
            q.data_ptr(), stats.data_ptr(), out.data_ptr(), h, w, stream.cuda_stream
        ),
        "motion_global_corr_sym",
    )
    return out


def coarse_prop_qk_cuda(x: torch.Tensor, prop_layer) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 4 or not x.is_cuda:
        raise ValueError(f"Expected 4D CUDA FP16 [B, H, W, 128], got {tuple(x.shape)}")
    b, h, w, c = x.shape
    if b <= 0 or h <= 0 or w <= 0 or c != 128 or x.dtype != torch.float16 or not x.is_contiguous():
        raise ValueError(f"Expected contiguous [B>0, H>0, W>0, 128] FP16, got {tuple(x.shape)}/{x.dtype}")
    x = _ensure_aligned_contig(x)
    length = h * w
    q_out = torch.empty_like(x)
    k_out = torch.empty_like(x)
    lib = _library()
    stream = torch.cuda.current_stream(x.device)
    _checked(
        lib.motion_coarse_prop_qk(
            x.data_ptr(),
            prop_layer.q_proj.weight.data_ptr(),
            prop_layer.q_proj.bias.data_ptr(),
            prop_layer.k_proj.weight.data_ptr(),
            prop_layer.k_proj.bias.data_ptr(),
            q_out.data_ptr(),
            k_out.data_ptr(),
            b,
            length,
            stream.cuda_stream,
        ),
        "motion_coarse_prop_qk",
    )
    return q_out, k_out


def global_prop_cuda(
    q: torch.Tensor, k: torch.Tensor, flow: torch.Tensor, *, split_k: int = 8
) -> torch.Tensor:
    if not (isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor) and isinstance(flow, torch.Tensor)):
        raise ValueError("global_prop_cuda requires CUDA tensors q, k, flow")
    if q.ndim != 4 or k.ndim != 4 or flow.ndim != 4:
        raise ValueError(
            f"global_prop_cuda requires 4D tensors, got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(flow.shape)}"
        )
    if not (q.is_cuda and k.is_cuda and flow.is_cuda):
        raise ValueError("global_prop_cuda requires CUDA tensors")
    if q.device != k.device or q.device != flow.device:
        raise ValueError(f"Mismatched devices in global_prop_cuda: {q.device}, {k.device}, {flow.device}")
    b, h, w, c = q.shape
    if (
        b <= 0
        or h <= 0
        or w <= 0
        or c != 128
        or k.shape != q.shape
        or flow.shape != (b, 2, h, w)
        or q.dtype != torch.float16
        or k.dtype != torch.float16
        or flow.dtype != torch.float32
    ):
        raise ValueError(
            f"Invalid dtypes/shapes for global_prop_cuda: q={tuple(q.shape)}/{q.dtype}, "
            f"k={tuple(k.shape)}/{k.dtype}, flow={tuple(flow.shape)}/{flow.dtype}"
        )
    if not isinstance(split_k, int) or isinstance(split_k, bool) or split_k not in (1, 2, 4, 8):
        raise ValueError(f"global_prop_cuda requires split_k in (1, 2, 4, 8), got {split_k!r}")
    env_sk = os.environ.get("GMFSS_PROP_SPLIT_K", "").strip()
    if env_sk:
        if env_sk not in ("1", "2", "4", "8"):
            raise ValueError(f"Invalid GMFSS_PROP_SPLIT_K={env_sk!r}; expected one of 1, 2, 4, 8")
        split_k = int(env_sk)
    q = _ensure_aligned_contig(q)
    k = _ensure_aligned_contig(k)
    flow = _ensure_aligned_contig(flow)
    length = h * w
    n_tiles = (length + 63) // 64
    eff_sk = split_k
    while eff_sk > 1 and eff_sk > n_tiles:
        eff_sk >>= 1
    out = torch.empty((b, 2, h, w), device=q.device, dtype=torch.float32)
    stats = (
        torch.empty((b, eff_sk, length, 4), device=q.device, dtype=torch.float32)
        if eff_sk > 1
        else None
    )
    lib = _library()
    stream = torch.cuda.current_stream(q.device)
    _checked(
        lib.motion_global_prop(
            q.data_ptr(),
            k.data_ptr(),
            flow.data_ptr(),
            0 if stats is None else stats.data_ptr(),
            out.data_ptr(),
            b,
            h,
            w,
            eff_sk,
            stream.cuda_stream,
        ),
        "motion_global_prop",
    )
    return out


def upsample2x_mul2_cuda(flow: torch.Tensor) -> torch.Tensor:
    b, c, h, w = flow.shape
    if c != 2 or flow.dtype != torch.float32 or not flow.is_contiguous():
        raise ValueError(f"Expected contiguous [B, 2, H, W] FP32, got {tuple(flow.shape)}")
    out = torch.empty((b, 2, h * 2, w * 2), device=flow.device, dtype=torch.float32)
    lib = _library()
    stream = torch.cuda.current_stream(flow.device)
    _checked(
        lib.motion_upsample2x_mul2(
            flow.data_ptr(), out.data_ptr(), b, h, w, stream.cuda_stream
        ),
        "motion_upsample2x_mul2",
    )
    return out


# ----------------------------------------------------------------------------
# M5: CUDA pack_windows, warped_sample, SM89 local_corr_r4, local_prop_r1
# ----------------------------------------------------------------------------
def pack_windows_cuda(features: torch.Tensor, layout) -> torch.Tensor:
    if features.ndim != 4 or not features.is_cuda or features.dtype != torch.float16:
        raise ValueError("pack_windows_cuda requires 4D [B, 128, H, W] FP16 CUDA tensor")
    b, c, h, w = features.shape
    if b <= 0 or c != 128 or h <= 0 or w <= 0:
        raise ValueError(f"pack_windows_cuda requires [B>0, 128, H>0, W>0], got {tuple(features.shape)}")
    length = h * w
    win_len = int(layout.wh * layout.ww)
    if win_len <= 0 or int(layout.h) != h or int(layout.w) != w:
        raise ValueError(
            f"Layout geometry ({layout.h}x{layout.w}, win_len={win_len}) mismatches features {tuple(features.shape)}"
        )
    win_pos = layout.window_position
    if (
        not win_pos.is_cuda
        or win_pos.device != features.device
        or win_pos.dtype != torch.float16
        or win_pos.shape != (win_len, 128)
    ):
        raise ValueError("Invalid layout.window_position for pack_windows_cuda")
    win_pos = _ensure_aligned_contig(win_pos)
    map_src = getattr(layout, "pack_i32", None)
    if map_src is None:
        map_src = layout.pack
    map32 = _validate_index_map(map_src, length, features.device, "layout.pack")
    out = features.new_empty((b, length, 128))
    s0, s1, s2, s3 = features.stride()
    lib = _library()
    stream = torch.cuda.current_stream(features.device)
    _checked(
        lib.motion_pack_windows(
            features.data_ptr(),
            win_pos.data_ptr(),
            map32.data_ptr(),
            out.data_ptr(),
            b,
            h,
            w,
            win_len,
            s0,
            s1,
            s2,
            s3,
            stream.cuda_stream,
        ),
        "motion_pack_windows",
    )
    return out


def warped_sample_cuda(fines, flow: torch.Tensor, layout) -> torch.Tensor:
    f0, f1 = fines
    if f0.ndim != 4 or f1.ndim != 4 or not f0.is_cuda or not f1.is_cuda or f0.device != f1.device:
        raise ValueError("warped_sample_cuda requires matching CUDA 4D endpoints")
    if f0.dtype != torch.float16 or f1.dtype != torch.float16:
        raise ValueError("warped_sample_cuda requires FP16 endpoints")
    b0, c, h, w = f0.shape
    if b0 != 1 or c != 128 or h <= 0 or w <= 0 or f0.shape != f1.shape or f0.stride() != f1.stride():
        raise ValueError("warped_sample_cuda requires matching [1, 128, H, W] FP16 endpoints")
    if (
        not flow.is_cuda
        or flow.device != f0.device
        or flow.shape != (2, 2, h, w)
        or flow.dtype != torch.float32
        or not flow.is_contiguous()
    ):
        raise ValueError("warped_sample_cuda requires contiguous [2, 2, H, W] FP32 CUDA flow")
    win_len = int(layout.wh * layout.ww)
    if win_len <= 0 or int(layout.h) != h or int(layout.w) != w:
        raise ValueError("Layout geometry mismatches endpoints in warped_sample_cuda")
    win_pos = _ensure_aligned_contig(layout.window_position)
    if not win_pos.is_cuda or win_pos.device != f0.device or win_pos.dtype != torch.float16 or win_pos.shape != (win_len, 128):
        raise ValueError("Invalid layout.window_position for warped_sample_cuda")
    map_src = getattr(layout, "pack_i32", None)
    if map_src is None:
        map_src = layout.pack
    map32 = _validate_index_map(map_src, h * w, f0.device, "layout.pack")
    out = f0.new_empty((2, h * w, 128))
    _, s1, s2, s3 = f0.stride()
    lib = _library()
    stream = torch.cuda.current_stream(f0.device)
    _checked(
        lib.motion_warped_sample(
            f0.data_ptr(),
            f1.data_ptr(),
            flow.data_ptr(),
            win_pos.data_ptr(),
            map32.data_ptr(),
            out.data_ptr(),
            h,
            w,
            win_len,
            s1,
            s2,
            s3,
            stream.cuda_stream,
        ),
        "motion_warped_sample",
    )
    return out


def local_corr_r4_cuda(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4 or not q.is_cuda or not k.is_cuda or q.device != k.device:
        raise ValueError("local_corr_r4_cuda requires matching 4D CUDA tensors")
    b, h, w, c = q.shape
    if b <= 0 or h <= 0 or w <= 0 or c != 128 or q.shape != k.shape or q.dtype != torch.float16 or k.dtype != torch.float16:
        raise ValueError("local_corr_r4_cuda requires matching [B, H, W, 128] FP16 tensors")
    q = _ensure_aligned_contig(q)
    k = _ensure_aligned_contig(k)
    out = torch.empty((b, 2, h, w), device=q.device, dtype=torch.float32)
    lib = _library()
    stream = torch.cuda.current_stream(q.device)
    _checked(
        lib.motion_local_corr_r4(
            q.data_ptr(), k.data_ptr(), out.data_ptr(), b, h, w, stream.cuda_stream
        ),
        "motion_local_corr_r4",
    )
    return out


def local_prop_r1_cuda(
    source: torch.Tensor,
    fine: torch.Tensor,
    coarse: torch.Tensor,
    w_qkt_t: torch.Tensor,
    bqk: torch.Tensor,
    wbk: torch.Tensor,
    cbk: torch.Tensor,
    *,
    pad_channels: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if not isinstance(source, torch.Tensor) or source.ndim != 4 or not source.is_cuda:
        raise ValueError("local_prop_r1_cuda requires a 4D CUDA FP16 source tensor")
    b, h, w, c = source.shape
    dev = source.device
    if b <= 0 or h <= 0 or w <= 0 or c != 128 or source.dtype != torch.float16:
        raise ValueError(
            f"local_prop_r1_cuda requires [B>0, H>0, W>0, 128] FP16 source, got {tuple(source.shape)}/{source.dtype}"
        )
    for name, ten in (("fine", fine), ("coarse", coarse)):
        if (
            not isinstance(ten, torch.Tensor)
            or not ten.is_cuda
            or ten.device != dev
            or ten.dtype != torch.float32
            or ten.shape != (b, 2, h, w)
        ):
            raise ValueError(
                f"local_prop_r1_cuda requires {name} of shape {(b, 2, h, w)} FP32 on {dev}, "
                f"got {tuple(ten.shape) if isinstance(ten, torch.Tensor) else type(ten)}"
            )
    if (
        not w_qkt_t.is_cuda
        or w_qkt_t.device != dev
        or w_qkt_t.dtype != torch.float16
        or w_qkt_t.shape != (128, 128)
    ):
        raise ValueError(f"Invalid w_qkt_t for local_prop_r1_cuda: {tuple(w_qkt_t.shape)}/{w_qkt_t.dtype}")
    if (
        not bqk.is_cuda
        or bqk.device != dev
        or bqk.dtype != torch.float16
        or bqk.shape != (128,)
    ):
        raise ValueError(f"Invalid bqk for local_prop_r1_cuda: {tuple(bqk.shape)}/{bqk.dtype}")
    if (
        not wbk.is_cuda
        or wbk.device != dev
        or wbk.dtype != torch.float32
        or wbk.shape != (128,)
    ):
        raise ValueError(f"Invalid wbk for local_prop_r1_cuda: {tuple(wbk.shape)}/{wbk.dtype}")
    if (
        not cbk.is_cuda
        or cbk.device != dev
        or cbk.dtype != torch.float32
        or cbk.numel() != 1
    ):
        raise ValueError(f"Invalid cbk for local_prop_r1_cuda: {tuple(cbk.shape)}/{cbk.dtype}")
    if pad_channels is not None:
        if not isinstance(pad_channels, int) or isinstance(pad_channels, bool) or pad_channels < 130:
            raise ValueError(f"local_prop_r1_cuda requires pad_channels >= 130 or None, got {pad_channels!r}")
    source = _ensure_aligned_contig(source)
    fine = _ensure_aligned_contig(fine)
    coarse = _ensure_aligned_contig(coarse)
    w_qkt_t = _ensure_aligned_contig(w_qkt_t)
    bqk = _ensure_aligned_contig(bqk)
    wbk = _ensure_aligned_contig(wbk)
    cbk = _ensure_aligned_contig(cbk)
    out = torch.empty((b, 2, h, w), device=dev, dtype=torch.float32)
    packed = (
        source.new_empty((b, h, w, pad_channels))
        if pad_channels is not None
        else None
    )
    lib = _library()
    stream = torch.cuda.current_stream(dev)
    _checked(
        lib.motion_local_prop_r1(
            source.data_ptr(),
            fine.data_ptr(),
            coarse.data_ptr(),
            w_qkt_t.data_ptr(),
            bqk.data_ptr(),
            wbk.data_ptr(),
            cbk.data_ptr(),
            out.data_ptr(),
            0 if packed is None else packed.data_ptr(),
            b,
            h,
            w,
            0 if pad_channels is None else pad_channels,
            stream.cuda_stream,
        ),
        "motion_local_prop_r1",
    )
    return out, packed


# ----------------------------------------------------------------------------
# M4: Zero-TRT SM89 Mask + Fused 4x Convex Upsampler
# ----------------------------------------------------------------------------
def convex4x_cuda(mask: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    b, _, h, w = flow.shape
    out = mask.new_empty((b, 2, 4 * h, 4 * w))
    lib = _library()
    stream = torch.cuda.current_stream(flow.device)
    _checked(
        lib.motion_convex4x(
            mask.data_ptr(),
            flow.data_ptr(),
            out.data_ptr(),
            b,
            h,
            w,
            mask.stride(0),
            mask.stride(1),
            mask.stride(2),
            mask.stride(3),
            stream.cuda_stream,
        ),
        "motion_convex4x",
    )
    return out


class PhaseCMaskUpsampler(nn.Module):
    """Zero-TRT, Zero-Triton SM89 GMFlow mask + fused 4x convex flow upsampler.

    Replaces mask_native_hwc8_1920x1088.plan (and its Turing sm75_xmma fallbacks)
    plus Triton _convex with strict FP16->FP32 HMMA.16816.F32 SM89 CUDA kernels.
    Supports both 2-pointer zero-concat (flow, source) -> full-res flow AND
    legacy forward(packed) -> mask logits [2, 144, 136, 240].
    """

    in_channels = 130
    hwc8_io = False
    zero_trt = True

    @torch.no_grad()
    def __init__(self, *, weights_path: str | Path | None = None, weights: dict | None = None, device="cuda"):
        super().__init__()
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("PhaseCMaskUpsampler requires a CUDA device")
        _library()
        if weights is None:
            if weights_path is None:
                from .. import model_dir
                weights_path = Path(model_dir) / "flownet.pkl"
            weights = torch.load(Path(weights_path), map_location="cpu", weights_only=True)

        w0 = weights["upsampler.0.weight"].detach().float()  # [256, 130, 3, 3]
        b0 = weights["upsampler.0.bias"].detach().float()    # [256]
        w2 = weights["upsampler.2.weight"].detach().float()  # [144, 256, 1, 1]
        b2 = weights["upsampler.2.bias"].detach().float()    # [144]
        if w0.shape != (256, 130, 3, 3) or w2.shape != (144, 256, 1, 1):
            raise ValueError(f"Unexpected upsampler shapes: {tuple(w0.shape)}, {tuple(w2.shape)}")

        # Pack feature weights [256, 128, 3, 3] -> [2 (ci64), 4 (co64), 9 (tap), 4 (k16), 4 (n16), 32 (lane), 8 (half)]
        # Direct-LDG.E.128.CONSTANT MMA-B order (zero weight SMEM, zero tap barriers!)
        w_feat_raw = (
            w0[:, 2:130, :, :]
            .reshape(4, 64, 2, 64, 9)
            .permute(2, 0, 4, 1, 3)
            .contiguous()
            .to(device=self.device, dtype=torch.float16)
        )
        w_feat = _pack_mma_b_u4(w_feat_raw).contiguous()
        # Pack flow weights [256, 2, 3, 3] -> [4 (co64), 9 (tap), 64 (co), 2 (ci)]
        w_flow = (
            w0[:, 0:2, :, :]
            .reshape(4, 64, 2, 9)
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(device=self.device, dtype=torch.float16)
        )
        # Pack 1x1 weights [144, 256] -> [8 (k32), 144 (co), 32 (ci)]
        w_1x1 = (
            w2[:, :, 0, 0]
            .reshape(144, 8, 32)
            .permute(1, 0, 2)
            .contiguous()
            .to(device=self.device, dtype=torch.float16)
        )
        b0_dev = b0.to(device=self.device, dtype=torch.float32).contiguous()
        b2_dev = b2.to(device=self.device, dtype=torch.float32).contiguous()

        _check_finite_fp16(w_feat, "upsampler.w_feat")
        _check_finite_fp16(w_flow, "upsampler.w_flow")
        _check_finite_fp16(w_1x1, "upsampler.w_1x1")
        if not (torch.isfinite(b0_dev).all() and torch.isfinite(b2_dev).all()):
            raise ValueError("Non-finite bias in PhaseCMaskUpsampler")

        self.register_buffer("w_feat", w_feat, persistent=False)
        self.register_buffer("w_flow", w_flow, persistent=False)
        self.register_buffer("b0", b0_dev, persistent=False)
        self.register_buffer("w_1x1", w_1x1, persistent=False)
        self.register_buffer("b2", b2_dev, persistent=False)

    @torch.inference_mode()
    def upsample_direct(self, flow: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """2-pointer zero-concat Conv3x3(130->256)+ReLU -> Fused Conv1x1(256->144)+Convex4x."""
        b, h, w, c = source.shape
        if c != 128 or flow.shape != (b, 2, h, w):
            raise ValueError(f"Expected flow [{b},2,{h},{w}] & source [{b},{h},{w},128]")
        if not source.is_contiguous():
            source = source.contiguous()
        if not flow.is_contiguous():
            flow = flow.contiguous()
        mid = torch.empty((b, h, w, 256), device=source.device, dtype=torch.float16)
        out = torch.empty((b, 2, h * 4, w * 4), device=source.device, dtype=torch.float16)
        lib = _library()
        stream = torch.cuda.current_stream(source.device)
        _checked(
            lib.motion_mask_conv3x3_direct(
                flow.data_ptr(),
                source.data_ptr(),
                0,
                self.w_feat.data_ptr(),
                self.w_flow.data_ptr(),
                self.b0.data_ptr(),
                mid.data_ptr(),
                b,
                h,
                w,
                130,
                stream.cuda_stream,
            ),
            "motion_mask_conv3x3_direct",
        )
        _checked(
            lib.motion_mask_conv1x1_convex4x(
                mid.data_ptr(),
                self.w_1x1.data_ptr(),
                self.b2.data_ptr(),
                flow.data_ptr(),
                out.data_ptr(),
                b,
                h,
                w,
                stream.cuda_stream,
            ),
            "motion_mask_conv1x1_convex4x",
        )
        return out

    @torch.inference_mode()
    def upsample(self, flow: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        """Drop-in replacement for NativeUpsampler.upsample(flow, feature)."""
        if flow.ndim != 4 or flow.shape[1] != 2 or flow.dtype != torch.float32:
            raise ValueError("Expected FP32 CUDA flow [B,2,H,W]")
        if feature.ndim == 4 and feature.shape[1] == 128:
            feature = feature.permute(0, 2, 3, 1)
        return self.upsample_direct(flow, feature)

    @torch.inference_mode()
    def forward(self, packed: torch.Tensor) -> torch.Tensor:
        """Drop-in replacement for NativeUpsampler.forward(packed) -> [B, 144, H, W] FP16."""
        if packed.ndim != 4:
            raise ValueError(f"Expected 4D packed tensor, got {tuple(packed.shape)}")
        if packed.shape[-1] in (130, 136):
            nhwc = packed.contiguous()
        elif packed.shape[1] in (130, 136):
            # NCHW or channels_last -> convert to contiguous NHWC [B, H, W, in_c]
            nhwc = packed.permute(0, 2, 3, 1).contiguous()
        else:
            raise ValueError(f"Expected 130/136 channels, got {tuple(packed.shape)}")
        b, h, w, in_c = nhwc.shape
        mid = torch.empty((b, h, w, 256), device=nhwc.device, dtype=torch.float16)
        mask_nhwc = torch.empty((b, h, w, 144), device=nhwc.device, dtype=torch.float16)
        lib = _library()
        stream = torch.cuda.current_stream(nhwc.device)
        _checked(
            lib.motion_mask_conv3x3_direct(
                0,
                0,
                nhwc.data_ptr(),
                self.w_feat.data_ptr(),
                self.w_flow.data_ptr(),
                self.b0.data_ptr(),
                mid.data_ptr(),
                b,
                h,
                w,
                in_c,
                stream.cuda_stream,
            ),
            "motion_mask_conv3x3_direct",
        )
        _checked(
            lib.motion_mask_conv1x1_only(
                mid.data_ptr(),
                self.w_1x1.data_ptr(),
                self.b2.data_ptr(),
                mask_nhwc.data_ptr(),
                b,
                h,
                w,
                stream.cuda_stream,
            ),
            "motion_mask_conv1x1_only",
        )
        return mask_nhwc.permute(0, 3, 1, 2)
