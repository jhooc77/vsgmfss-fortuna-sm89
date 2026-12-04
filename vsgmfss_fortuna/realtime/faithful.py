"""GMFSS Base inference retaining its two learned flow scales, feature warps and GridNet fusion.

Phase C Zero-TRT readiness:
- No top-level TensorRT import; legacy TRT engines are lazy-imported only on non-SM89
  or incomplete-DLL fallback paths.
- `make_learned_model("native-kernel")` on SM89 launches directly from the Phase C SM89
  DLL stack + `.pkl` checkpoints (`weights_only=True`) without requiring any `.plan`
  files or `tensorrt`/`triton` at runtime.
- Multi-factor `run_shared()` + `synthesize_at(t)` supported on `LearnedMidpoint`,
  `PyTorchGMFSSBase` (fixing >1920x1080 without broken CuPy `compile_with_cache`),
  and `NativeMidpoint`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional
import warnings

import torch
import torch.nn.functional as F

from .projection import project_pair

_PHASEC_REQUIRED_DLLS: tuple[str, ...] = (
    "encoder_l2_engine.dll",
    "motion_sm89.dll",
    "cuda_fa2.dll",
    "feature_l2_engine.dll",
    "metric_l2_engine.dll",
    "native_projection_interleaved.dll",
    "gridnet_l2_engine.dll",
    "tail_yuv_fused.dll",
)

_REQUIRED_CHECKPOINTS: tuple[str, ...] = (
    "flownet.pkl",
    "feat_base.pkl",
    "metric_base.pkl",
    "fusionnet_base.pkl",
)


def linear(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size, mode="bilinear", align_corners=False)


def resolve_checkpoint(filename: str) -> Path:
    """Locate a GMFSS model `.pkl` file in package `model_dir` or its `train_log_base` subfolder."""
    from .. import model_dir

    local = Path(model_dir) / filename
    if local.is_file():
        return local
    nested = Path(model_dir) / "train_log_base" / filename
    if nested.is_file():
        return nested
    raise FileNotFoundError(f"Could not locate GMFSS checkpoint {filename!r} in {local} or {nested}")


def cast_fp16_checked(
    tensor: torch.Tensor,
    name: str,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Cast a weight tensor to FP16 on target device and reject overflow/NaN/Inf."""
    out = (
        tensor.to(device=device, dtype=torch.float16)
        if device is not None
        else tensor.to(dtype=torch.float16)
    )
    if not bool(torch.isfinite(out).all().item()):
        ref = tensor.to(device=out.device, dtype=torch.float32) if out.is_cuda else tensor.float()
        max_abs = float(ref.abs().max().item()) if ref.numel() else 0.0
        raise ValueError(f"FP16 weight overflow or non-finite value in {name}: max|w|={max_abs:g}")
    return out


def validate_module_fp16_weights(module: torch.nn.Module, prefix: str = "") -> None:
    """Validate that every FP16 parameter/buffer in `module` is finite (post-cast guard)."""
    for name, param in module.named_parameters():
        if param.dtype == torch.float16 and not bool(torch.isfinite(param).all().item()):
            raise ValueError(f"Non-finite FP16 parameter in {prefix}{name}")
    for name, buf in module.named_buffers():
        if buf.dtype == torch.float16 and not bool(torch.isfinite(buf).all().item()):
            raise ValueError(f"Non-finite FP16 buffer in {prefix}{name}")


def resolve_phaseC_artifacts() -> dict[str, Path]:
    """Verify all SM89 Phase C DLLs, GridNet v2 ABI, and required checkpoints once."""
    root = Path(__file__).resolve().parent
    missing = [dll for dll in _PHASEC_REQUIRED_DLLS if not (root / dll).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required SM89 Phase C DLL(s) in {root}: {', '.join(missing)}"
        )
    try:
        from .phaseC_gridnet import gridnet_abi_ready
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"Failed to import GridNet v2 ABI probe from phaseC_gridnet: {exc}"
        ) from exc
    if not gridnet_abi_ready():
        raise RuntimeError(
            "gridnet_l2_engine.dll failed Phase C GridNet v2 ABI handshake "
            "(requires gridnet_l2_abi_version() == 2, matching GridNetWorkspaceV2 size, "
            "and all required _v2 exports)"
        )
    return {ckpt: resolve_checkpoint(ckpt) for ckpt in _REQUIRED_CHECKPOINTS}


def phaseC_zero_trt_ready(device: Optional[torch.device | int] = None) -> bool:
    """Return True iff SM89 Phase C Zero-TRT DLLs (valid v2 ABI) and `.pkl` checkpoints are ready."""
    if not torch.cuda.is_available():
        return False
    dev = torch.cuda.current_device() if device is None else device
    if torch.cuda.get_device_capability(dev) != (8, 9):
        return False
    try:
        resolve_phaseC_artifacts()
    except (FileNotFoundError, RuntimeError, OSError):
        return False
    return True


class LearnedMidpoint:
    supports_dynamic_dt: bool = False
    def __init__(
        self,
        size,
        motion_size,
        motion_engine,
        *,
        antialias=False,
        sharpen=False,
        fusion_stage="fusion",
        metric_engine=None,
        feature_engine=None,
        fusion_engine=None,
        output_size=(1080, 1920),
    ):
        self.size = size
        self.motion_size = motion_size
        self.output_size = output_size
        self.flow = motion_engine
        self.cache_motion = hasattr(motion_engine, "from_features")
        if feature_engine is None or metric_engine is None or fusion_engine is None:
            from .model import Engine

            self.feature = Engine("feature", size) if feature_engine is None else feature_engine
            self.metric = Engine("metric", size) if metric_engine is None else metric_engine
            self.fusion = Engine(fusion_stage, size) if fusion_engine is None else fusion_engine
        else:
            self.feature = feature_engine
            self.metric = metric_engine
            self.fusion = fusion_engine
        self.antialias = antialias
        self.sharpen = sharpen

    def prepare(self, source):
        # The stock player resamples to a multiple of 64 before feature extraction.
        pad_h = ((self.output_size[0] + 63) // 64) * 64
        pad_w = ((self.output_size[1] + 63) // 64) * 64
        full = linear(source.clamp(0, 1), (pad_h, pad_w))
        if self.antialias:
            image = (
                F.interpolate(
                    full.float(), size=self.size, mode="bicubic", align_corners=False, antialias=True
                )
                .clamp_(0, 1)
                .half()
            )
            motion = linear(linear(full, (pad_h // 2, pad_w // 2)), self.motion_size)
        else:
            image = full if self.size == (pad_h, pad_w) else linear(full, self.size)
            motion = None
        rgb = linear(image, (self.size[0] // 2, self.size[1] // 2))
        if motion is None:
            motion = rgb if self.motion_size == rgb.shape[-2:] else linear(full, self.motion_size)
        encoded = self.flow.encode(motion) if self.cache_motion else (motion,)
        return (rgb, *self.feature(image), *encoded)

    def run_shared(self, a, b):
        """Compute t-independent bidirectional flow and MetricNet weights once per source pair."""
        if self.cache_motion:
            motion = self.flow.from_features((a[4], b[4]), (a[5], b[5]))
        else:
            motion = self.flow(a[4], b[4])
        if isinstance(motion, (list, tuple)):
            motion = motion[0]
        h, w = a[0].shape[-2:]
        if (h, w) != self.motion_size:
            motion = linear(motion, (h, w))
            motion[:, 0].mul_(w / self.motion_size[1])
            motion[:, 1].mul_(h / self.motion_size[0])
        forward, backward = motion.chunk(2)
        m0, m1 = self.metric(a[0], b[0], forward, backward)
        return (motion, m0, m1)

    def synthesize_at(self, a, b, shared, t=0.5, *, dest=None, bits=None, kernel="lanczos", d_t=None):
        """Synthesize an arbitrary intermediate frame at timestep `t` from `run_shared()` state."""
        t_val = float(t)
        if not math.isfinite(t_val) or t_val < 0.0 or t_val > 1.0:
            raise ValueError(f"Expected finite timestep t in [0, 1], got {t!r}")
        ot_val = 1.0 - t_val
        motion, m0, m1 = shared
        forward, backward = motion.chunk(2)
        levels = []
        for level, (f0, f1) in enumerate(zip(a[1:4], b[1:4])):
            if level == 0:
                # Image and first-level features use the same splat denominator.
                f0 = torch.cat((a[0], f0), 1)
                f1 = torch.cat((b[0], f1), 1)
                flow0, flow1 = forward * t_val, backward * ot_val
                weight0, weight1 = m0 * t_val, m1 * ot_val
            else:
                scale = 0.5**level
                dims = f0.shape[-2:]
                flow0 = linear(forward * t_val, dims) * scale
                flow1 = linear(backward * ot_val, dims) * scale
                weight0 = linear(m0 * t_val, dims)
                weight1 = linear(m1 * ot_val, dims)
            projected = project_pair(f0, f1, flow0, flow1, weight0, weight1)
            if level == 0:
                past, future = projected.chunk(2, dim=1)
                image = torch.cat((a[0], past[:, :3], future[:, :3], b[0]), dim=1)
                projected = torch.cat((past[:, 3:], future[:, 3:]), dim=1)
            levels.append(projected)
        (result,) = self.fusion(image, *levels)
        result = result.clamp(0, 1)
        if self.sharpen:
            return F.interpolate(
                result, size=self.output_size, mode="bicubic", align_corners=False
            ).clamp_(0, 1)
        return linear(result, self.output_size)

    def __call__(self, a, b, *, t=0.5):
        shared = self.run_shared(a, b)
        return self.synthesize_at(a, b, shared, t=t)


class PyTorchGMFSSBase:
    """Zero-TRT, Zero-CuPy, Zero-Triton PyTorch + compiled CUDA `projection.dll` GMFSS Base.

    Replaces legacy `gmfss_fortuna(..., trt=True)` on clips larger than 1920x1080 so
    4K/1440p clips never fall into the removed `cupy.cuda.compile_with_cache` path or
    Triton, load every checkpoint with `weights_only=True`, and reuse `run_shared()`
    across multi-factor timesteps `t`.
    """

    supports_dynamic_dt: bool = False

    def __init__(self, height: int, width: int, *, device: torch.device | str | int = "cuda"):
        from ..FeatureNet import FeatureNet
        from ..FusionNet_b import GridNet
        from ..MetricNet import MetricNet
        from .full_flow import FullFlow

        self.height = int(height)
        self.width = int(width)
        self.device = torch.device(device) if not isinstance(device, int) else torch.device("cuda", device)
        self.pad_h = math.ceil(self.height / 64) * 64
        self.pad_w = math.ceil(self.width / 64) * 64
        # Bound GMFlow motion resolution to <= 544x960 (multiple of 32) to stay well under VRAM limits.
        half_h, half_w = self.pad_h // 2, self.pad_w // 2
        if half_h > 544 or half_w > 960:
            scale = min(544 / half_h, 960 / half_w)
            mh = max(64, (int(round(half_h * scale)) // 32) * 32)
            mw = max(64, (int(round(half_w * scale)) // 32) * 32)
        else:
            mh, mw = half_h, half_w
        self.motion_size = (mh, mw)

        with torch.cuda.device(self.device):
            self.flow = FullFlow(
                weights=resolve_checkpoint("flownet.pkl"),
                device=self.device,
                size=self.motion_size,
                use_triton=False,
            )
            validate_module_fp16_weights(self.flow, prefix="flownet.")

            self.feature = FeatureNet()
            self.feature.load_state_dict(
                torch.load(resolve_checkpoint("feat_base.pkl"), map_location="cpu", weights_only=True)
            )
            self.feature.eval().requires_grad_(False).to(device=self.device, dtype=torch.float16)
            validate_module_fp16_weights(self.feature, prefix="feat_base.")

            self.metric = MetricNet()
            self.metric.load_state_dict(
                torch.load(resolve_checkpoint("metric_base.pkl"), map_location="cpu", weights_only=True)
            )
            self.metric.eval().requires_grad_(False).to(device=self.device, dtype=torch.float16)
            validate_module_fp16_weights(self.metric, prefix="metric_base.")

            self.fusion = GridNet()
            self.fusion.load_state_dict(
                torch.load(resolve_checkpoint("fusionnet_base.pkl"), map_location="cpu", weights_only=True)
            )
            self.fusion.eval().requires_grad_(False).to(device=self.device, dtype=torch.float16)
            validate_module_fp16_weights(self.fusion, prefix="fusionnet_base.")

    @torch.inference_mode()
    def prepare(self, source: torch.Tensor):
        full = linear(source.float().clamp(0.0, 1.0), (self.pad_h, self.pad_w)).half()
        rgb = linear(full, (self.pad_h // 2, self.pad_w // 2))
        motion_in = rgb if rgb.shape[-2:] == self.motion_size else linear(rgb, self.motion_size)
        f1, f2, f3 = self.feature(full)
        return (rgb.contiguous(), f1.contiguous(), f2.contiguous(), f3.contiguous(), motion_in.contiguous())

    @torch.inference_mode()
    def run_shared(self, a, b):
        motion = self.flow(a[4], b[4])
        if isinstance(motion, (list, tuple)):
            motion = motion[0]
        h, w = a[0].shape[-2:]
        if (h, w) != self.motion_size:
            motion = linear(motion.float(), (h, w))
            motion[:, 0].mul_(w / self.motion_size[1])
            motion[:, 1].mul_(h / self.motion_size[0])
            motion = motion.half()
        forward, backward = motion.chunk(2)
        m0, m1 = self.metric(a[0], b[0], forward, backward)
        return (motion.contiguous(), m0.contiguous(), m1.contiguous())

    @torch.inference_mode()
    def synthesize_at(self, a, b, shared, t: float = 0.5):
        t_val = float(t)
        if not math.isfinite(t_val) or t_val < 0.0 or t_val > 1.0:
            raise ValueError(f"Expected finite timestep t in [0, 1], got {t!r}")
        ot_val = 1.0 - t_val
        motion, m0, m1 = shared
        forward, backward = motion.chunk(2)
        levels = []
        for level, (f0, f1) in enumerate(zip(a[1:4], b[1:4])):
            if level == 0:
                p0 = torch.cat((a[0], f0), dim=1).contiguous()
                p1 = torch.cat((b[0], f1), dim=1).contiguous()
                fl0 = (forward * t_val).contiguous()
                fl1 = (backward * ot_val).contiguous()
                w0 = (m0 * t_val).contiguous()
                w1 = (m1 * ot_val).contiguous()
                projected = project_pair(p0, p1, fl0, fl1, w0, w1)
                past, future = projected.chunk(2, dim=1)
                image = torch.cat((a[0], past[:, :3], future[:, :3], b[0]), dim=1).contiguous()
                projected = torch.cat((past[:, 3:], future[:, 3:]), dim=1).contiguous()
            else:
                scale = 0.5**level
                dims = f0.shape[-2:]
                fl0 = (linear(forward * t_val, dims) * scale).contiguous()
                fl1 = (linear(backward * ot_val, dims) * scale).contiguous()
                w0 = linear(m0 * t_val, dims).contiguous()
                w1 = linear(m1 * ot_val, dims).contiguous()
                projected = project_pair(f0, f1, fl0, fl1, w0, w1)
            levels.append(projected)
        out = self.fusion(image, *levels).clamp(0.0, 1.0)
        return linear(out, (self.height, self.width))

    @torch.inference_mode()
    def __call__(self, a, b, *, t: float = 0.5):
        shared = self.run_shared(a, b)
        return self.synthesize_at(a, b, shared, t=t)


class LearnedGraph:
    """Capture the original neural path and reuse the preceding endpoint's features."""

    def __init__(self, model, decode, encode):
        self.model = model
        self.decode = decode
        self.encode = encode
        self.ready = False
        self.eager = False
        self.last = None
        self._last_shared_key = None
        self._last_shared = None

    def reset_state(self):
        self.last = None
        self._last_shared_key = None
        self._last_shared = None

    def _capture(self, first, second):
        stream = torch.cuda.current_stream()
        # Isolated scratch warmup (non-destructive)
        warm_in = first.to(stream.device, non_blocking=True)
        left = self.model.prepare(self.decode(warm_in))
        warm_in.copy_(second, non_blocking=True)
        right = self.model.prepare(self.decode(warm_in))
        self.encode(self.model(left, right))
        stream.synchronize()
        del left, right, warm_in

        self.input = torch.zeros_like(first, device=stream.device)
        self.prepare = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.prepare, stream=stream, capture_error_mode="thread_local"):
            self.b = self.model.prepare(self.decode(self.input))
        self.a = tuple(torch.empty_like(buf) for buf in self.b)
        self.advance = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.advance, stream=stream, capture_error_mode="thread_local"):
            for dst, src in zip(self.a, self.b):
                dst.copy_(src)
        self.finish = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.finish, stream=stream, capture_error_mode="thread_local"):
            self.output = self.encode(self.model(self.a, self.b))
        self.ready = True

    def infer_batch(self, first, second, ts):
        """Prepare `(first, second)` and `run_shared()` ONCE, then synthesize every `t` in `ts`."""
        if first is None or second is None:
            raise ValueError("LearnedGraph.infer_batch requires both first and second frames")
        device = torch.cuda.current_device()
        a = self.model.prepare(self.decode(first.to(device, non_blocking=True)))
        b = self.model.prepare(self.decode(second.to(device, non_blocking=True)))
        self.last = b
        use_split = hasattr(self.model, "run_shared") and hasattr(self.model, "synthesize_at")
        shared = self.model.run_shared(a, b) if use_split else None
        outputs = []
        for t in ts:
            t_val = float(t)
            if use_split:
                outputs.append(self.encode(self.model.synthesize_at(a, b, shared, t=t_val)))
            else:
                outputs.append(self.encode(self.model(a, b, t=t_val)))
        return outputs

    def __call__(self, first, second, *, t: float = 0.5):
        t_val = float(t)
        if t_val != 0.5:
            device = torch.cuda.current_device()
            if first is None:
                if self.last is None:
                    raise ValueError("LearnedGraph requires 'first' frame before reusing cached endpoint")
                a = self.last
            else:
                a = self.model.prepare(self.decode(first.to(device, non_blocking=True)))
            b = self.model.prepare(self.decode(second.to(device, non_blocking=True)))
            self.last = b
            if hasattr(self.model, "run_shared") and hasattr(self.model, "synthesize_at"):
                shared = self.model.run_shared(a, b)
                return self.encode(self.model.synthesize_at(a, b, shared, t=t_val))
            return self.encode(self.model(a, b, t=t_val))

        if not (self.ready or self.eager):
            if first is None:
                if self.last is None:
                    raise ValueError("LearnedGraph requires 'first' frame before reusing cached endpoint")
                self.eager = True
            else:
                try:
                    self._capture(first, second)
                except RuntimeError as exc:
                    warnings.warn(
                        f"GMFSS learned CUDA graph unavailable, using eager inference: {exc}"
                    )
                    self.eager = True
                    for name in ("input", "a", "b", "prepare", "advance", "finish", "output"):
                        self.__dict__.pop(name, None)
        if self.eager:
            device = torch.cuda.current_device()
            if first is None:
                if self.last is None:
                    raise ValueError("LearnedGraph requires 'first' frame before reusing cached endpoint")
                a = self.last
            else:
                a = self.model.prepare(self.decode(first.to(device, non_blocking=True)))
            b = self.model.prepare(self.decode(second.to(device, non_blocking=True)))
            self.last = b
            return self.encode(self.model(a, b))
        if first is not None:
            self.input.copy_(first, non_blocking=True)
            self.prepare.replay()
        self.advance.replay()
        self.input.copy_(second, non_blocking=True)
        self.prepare.replay()
        self.finish.replay()
        return self.output


def make_learned_model(profile, *, height: int = 1080, width: int = 1920):
    if (
        isinstance(height, bool)
        or isinstance(width, bool)
        or not isinstance(height, int)
        or not isinstance(width, int)
        or height <= 0
        or width <= 0
    ):
        raise ValueError(
            f"Expected positive integer (height, width), got ({height!r}, {width!r})"
        )
    if profile not in ("native", "native-kernel", "playback"):
        raise ValueError(f"Unknown GMFSS Base playback profile {profile!r}")

    device = torch.cuda.current_device()
    dynamic_even_ok = (
        height >= 128 and width >= 128 and (height % 2) == 0 and (width % 2) == 0
    )
    if profile == "native-kernel":
        if dynamic_even_ok and phaseC_zero_trt_ready(device):
            from .folded_flow import FoldedFlow
            from .native_synthesis import NativeMidpoint

            h_pad = ((height + 63) // 64) * 64
            w_pad = ((width + 63) // 64) * 64
            l1_size = (h_pad // 2, w_pad // 2)
            # Resolve all required DLLs, GridNet v2 ABI, & checkpoints ONCE.
            artifacts = resolve_phaseC_artifacts()
            flow_dir = artifacts["flownet.pkl"].parent
            return NativeMidpoint(
                FoldedFlow(flow_dir, device, size=l1_size),
                tuned=True,
                checkpoints=artifacts,
                strict_phaseC=True,
                height=height,
                width=width,
            )
        # Consistent Zero-TRT fallback when SM89 Phase C readiness fails (both 1080p
        # and non-1080p, as well as odd/sub-128 dimensions).
        return PyTorchGMFSSBase(height, width, device=device)

    if (height, width) != (1080, 1920):
        return PyTorchGMFSSBase(height, width, device=device)

    if profile == "native":
        # Legacy TRT fallback for profile="native" on 1080p.
        cache = None
        try:
            from .build import cache_dir

            cache = cache_dir()
        except (ImportError, RuntimeError):
            cache = None

        if cache is not None:
            has_mask = any(
                (cache / name).is_file()
                for name in ("mask_native_hwc8_1920x1088.plan", "mask.plan")
            ) or Path(__file__).with_name("motion_sm89.dll").is_file()
            has_phasec_enc = Path(__file__).with_name("encoder_l2_engine.dll").is_file()
            has_phaseb_enc = (
                (cache / "encoder1_phaseB_nhwc.plan").is_file()
                and Path(__file__).with_name("encoder_in_plugin.dll").is_file()
            )
            has_encoder = has_phasec_enc or has_phaseb_enc or any(
                (cache / name).is_file()
                for name in ("encoder1_kernel.plan", "encoder1.plan")
            )
            has_fusion = (
                Path(__file__).with_name("gridnet_l2_engine.dll").is_file()
                or (cache / "fusion_native_fold_1920x1088.plan").is_file()
            )
            has_metric = (
                Path(__file__).with_name("metric_l2_engine.dll").is_file()
                or (cache / "metric_native_cnn_1920x1088.plan").is_file()
            )
            if has_mask and has_encoder and has_fusion and has_metric:
                from .native_flow import NativeFlow
                from .native_synthesis import NativeMidpoint

                return NativeMidpoint(
                    NativeFlow(cache, device), height=1080, width=1920
                )

        from .full_flow import FullFlow

        return LearnedMidpoint((1088, 1920), (544, 960), FullFlow(device=device))

    from .full_flow import FullFlow

    motion_size = (320, 576)
    motion = FullFlow(device=device, size=motion_size)
    return LearnedMidpoint(
        (648, 1152), motion_size, motion, antialias=True, sharpen=True
    )
