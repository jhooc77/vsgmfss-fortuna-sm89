"""Native 544x960 GMFlow stage backends for the RTX 4070 Ti.

NativeUpsampler defaults to the Phase C Zero-TRT, Zero-Triton SM89 CUDA mask +
fused 4x convex upsampler (PhaseCMaskUpsampler via motion_sm89.dll) and requires
no TensorRT .plan files. Legacy TensorRT stages remain available via lazy imports
when GMFSS_DISABLE_MOTION_SM89=1 or when NativeBackbone is explicitly instantiated.
"""

from functools import lru_cache
from pathlib import Path
import warnings

import torch
from torch import nn

from .phaseC_motion import PhaseCMaskUpsampler, motion_sm89_enabled

ROOT = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _load_triton_normalize():
    import triton
    import triton.language as tl

    @triton.jit
    def _normalize_rgb(
        X,
        Y,
        SB: tl.constexpr,
        SC: tl.constexpr,
        SH: tl.constexpr,
        SW: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        b = tl.program_id(1)
        h, w = i // 960, i % 960
        for ch in tl.static_range(3):
            x = tl.load(X + b * SB + ch * SC + h * SH + w * SW, h < 544, 0).to(tl.float32)
            mean = 0.485 if ch == 0 else (0.456 if ch == 1 else 0.406)
            std = 0.229 if ch == 0 else (0.224 if ch == 1 else 0.225)
            y = tl.div_rn(x - mean, std)
            tl.store(Y + (b * 544 * 960 + i) * 3 + ch, y, h < 544)

    return triton, _normalize_rgb


class _Plan:
    def __init__(self, path, device):
        import tensorrt as trt

        self.device = torch.empty(0, device=device).device
        if self.device.type != "cuda":
            raise ValueError("TensorRT stages require a CUDA device")
        with torch.cuda.device(self.device):
            self.logger = trt.Logger(trt.Logger.ERROR)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
            if self.engine is None:
                raise RuntimeError(f"Could not deserialize {path}")
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f"Could not create execution context for {path}")
        inputs, self.outputs = [], []
        for name in self.engine:
            shape = tuple(self.engine.get_tensor_shape(name))
            trt_fmt = self.engine.get_tensor_format(name)
            if self.engine.get_tensor_dtype(name) != trt.float16 or trt_fmt not in (
                trt.TensorFormat.LINEAR,
                trt.TensorFormat.HWC8,
            ):
                raise ValueError(f"Expected linear or HWC8 FP16 binding for {name}")
            if trt_fmt == trt.TensorFormat.HWC8 and shape[1] % 8 != 0:
                raise ValueError(f"HWC8 binding {name} requires channel % 8 == 0")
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

    def __call__(self, x):
        input_name, shape, in_fmt = self.input
        if x.shape != shape or x.dtype != torch.float16 or x.device != self.device:
            raise ValueError(f"Expected FP16 input of shape {shape} on {self.device}")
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
                raise RuntimeError("GMFlow TensorRT stage execution failed")
        return outputs


class NativeBackbone(nn.Module):
    def __init__(self, batch=2, *, directory=ROOT, device="cuda", plan_name=None):
        super().__init__()
        if batch not in (1, 2):
            raise ValueError("Native GMFlow encoder plans support batch 1 or 2")
        self.batch = batch
        root = Path(directory)
        default_name = f"encoder{batch}.plan"
        if plan_name and plan_name != default_name and (root / plan_name).is_file():
            try:
                self.plan = _Plan(root / plan_name, device)
                return
            except (RuntimeError, ValueError, OSError) as exc:
                if not (root / default_name).is_file():
                    raise
                warnings.warn(
                    f"GMFSS failed to load {plan_name}, falling back to {default_name}: {exc}"
                )
        self.plan = _Plan(root / default_name, device)

    def _run(self, nhwc):
        outputs = self.plan(nhwc)
        return tuple(outputs[name].permute(0, 3, 1, 2) for name in ("fine", "coarse"))

    @torch.inference_mode()
    def forward(self, normalized):
        return self._run(normalized.permute(0, 2, 3, 1))

    @torch.inference_mode()
    def encode_normalized(self, nhwc):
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
    def encode(self, rgb):
        if (
            rgb.shape != (self.batch, 3, 544, 960)
            or rgb.dtype != torch.float16
            or rgb.device != self.plan.device
        ):
            raise ValueError(
                f"Expected FP16 RGB [{self.batch},3,544,960] on {self.plan.device}"
            )
        triton, _normalize_rgb = _load_triton_normalize()
        normalized = rgb.new_empty((self.batch, 544, 960, 3))
        with torch.cuda.device(rgb.device):
            _normalize_rgb[(triton.cdiv(544 * 960, 256), self.batch)](
                rgb, normalized, *rgb.stride(), 256
            )
        return self._run(normalized)


class NativeUpsampler(nn.Module):
    def __init__(self, *, directory=ROOT, device="cuda", weights=None):
        super().__init__()
        if motion_sm89_enabled():
            try:
                self._sm89 = PhaseCMaskUpsampler(weights=weights, device=device)
                self.device = self._sm89.device
                self.plan = None
                self.in_channels = 130
                self.hwc8_io = False
                self.zero_trt = True
                return
            except (RuntimeError, ValueError, OSError) as exc:
                if directory is None:
                    raise
                warnings.warn(
                    f"GMFSS SM89 PhaseCMaskUpsampler unavailable, falling back to TRT plan: {exc}"
                )
        self._sm89 = None
        self.zero_trt = False
        root = Path(directory)
        hwc8_plan = root / "mask_native_hwc8_1920x1088.plan"
        legacy_plan = root / "mask.plan"
        if hwc8_plan.is_file():
            try:
                self.plan = _Plan(hwc8_plan, device)
                self.device = self.plan.device
                self.in_channels = 136
                self.hwc8_io = True
                return
            except (RuntimeError, ValueError, OSError) as exc:
                if not legacy_plan.is_file():
                    raise
                warnings.warn(
                    f"GMFSS failed to load {hwc8_plan.name}, falling back to {legacy_plan.name}: {exc}"
                )
        self.plan = _Plan(legacy_plan, device)
        self.device = self.plan.device
        self.in_channels = 130
        self.hwc8_io = False

    @torch.inference_mode()
    def forward(self, packed):
        """Return the learned mask logits [2,144,136,240]."""
        if self._sm89 is not None:
            return self._sm89.forward(packed)
        if self.hwc8_io:
            if packed.shape == (2, 136, 136, 240):
                return self.plan(packed)["mask"]
            if packed.shape == (2, 130, 136, 240):
                padded = torch.empty(
                    (2, 136, 136, 240),
                    device=packed.device,
                    dtype=torch.float16,
                    memory_format=torch.channels_last,
                )
                padded[:, :130].copy_(packed)
                padded[:, 130:].zero_()
                return self.plan(padded)["mask"]
            raise ValueError(
                f"Expected 136- or 130-channel FP16 mask input, got {tuple(packed.shape)}"
            )
        return self.plan(packed.permute(0, 2, 3, 1))["mask"].permute(0, 3, 1, 2)

    @torch.inference_mode()
    def upsample_direct(self, flow, source):
        """Zero-concat quarter-scale flow + BHWC feature -> full-resolution FP16 flow."""
        if self._sm89 is not None:
            return self._sm89.upsample_direct(flow, source)
        return self.upsample(flow, source)

    @torch.inference_mode()
    def upsample(self, flow, feature):
        """Convert FP32 quarter-scale flow and 128-D FP16 features to full-resolution flow."""
        if self._sm89 is not None:
            return self._sm89.upsample(flow, feature)
        if (
            flow.shape != (2, 2, 136, 240)
            or flow.dtype != torch.float32
            or flow.device != self.plan.device
        ):
            raise ValueError("Expected FP32 CUDA flow [2,2,136,240] on the plan device")
        if feature.shape == (2, 128, 136, 240):
            feature = feature.permute(0, 2, 3, 1)
        if (
            feature.shape != (2, 136, 240, 128)
            or feature.dtype != torch.float16
            or feature.device != flow.device
        ):
            raise ValueError("Expected 128-channel FP16 CUDA features at 136x240")
        from .flow_kernels import convex

        if self.hwc8_io:
            packed_nhwc = torch.zeros(
                (2, 136, 240, 136), device=flow.device, dtype=torch.float16
            )
            packed_nhwc[..., :2] = flow.permute(0, 2, 3, 1).half()
            packed_nhwc[..., 2:130] = feature
            mask = self.plan(packed_nhwc.permute(0, 3, 1, 2))["mask"]
        else:
            packed = torch.cat((flow.permute(0, 2, 3, 1).half(), feature), -1)
            mask = self.plan(packed)["mask"].permute(0, 3, 1, 2)
        with torch.cuda.device(flow.device):
            return convex(mask, flow.contiguous())
