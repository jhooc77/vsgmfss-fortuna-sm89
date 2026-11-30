"""Full-size GMFSS Base metric: FP32 geometry, original learned FP16 CNN."""

from pathlib import Path
from .build import cache_dir
from .native_geometry import pack_metric
import torch
import torch.nn.functional as F
import tensorrt as trt
from vsgmfss_fortuna.realtime.model import Engine

NATIVE = (1088, 1920)
H, W = 544, 960
PLAN = "metric_native_cnn_1920x1088.plan"


class _Convolutions(Engine):
    def __init__(self, path):
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Cannot load native metric CNN {path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Cannot create native metric CNN context")
        for name, channels, mode in (
            ("input0", 14, trt.TensorIOMode.INPUT),
            ("logits", 2, trt.TensorIOMode.OUTPUT),
        ):
            if (
                self.engine.get_tensor_mode(name) != mode
                or tuple(self.engine.get_tensor_shape(name)) != (1, channels, H, W)
                or self.engine.get_tensor_dtype(name) != trt.float16
                or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
            ):
                raise ValueError(f"Incompatible native metric CNN tensor {name}")
        self.inputs = ["input0"]
        self.outputs = [("logits", (1, 2, H, W))]


class NativeMetric:
    def __init__(self, path=PLAN, *, packer=pack_metric):
        self.packer = packer
        device = torch.device("cuda", torch.cuda.current_device())
        self.use_fused_geometry = torch.cuda.get_device_capability(device) == (8, 9)
        self.cnn = _Convolutions(cache_dir() / path)
        y, x = torch.meshgrid(
            torch.arange(H, device=device, dtype=torch.float32),
            torch.arange(W, device=device, dtype=torch.float32),
            indexing="ij",
        )
        self.pixels = torch.stack((x, y), dim=0).unsqueeze(0)
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=device, dtype=torch.float32),
            torch.linspace(-1, 1, W, device=device, dtype=torch.float32),
            indexing="ij",
        )
        self.image_grid = torch.stack((x, y), dim=0).unsqueeze(0)

    def prepare(self, im0, im1, fwd, bwd):
        for t, c in zip((im0, im1, fwd, bwd), (3, 3, 2, 2), strict=True):
            if (
                t.shape != (1, c, H, W)
                or t.device != self.pixels.device
                or t.dtype not in (torch.float16, torch.float32)
            ):
                raise ValueError(
                    "Expected native 1xCx544x960 FP16/FP32 tensors on the metric device"
                )
        if self.use_fused_geometry and all(t.is_contiguous() for t in (im0, im1, fwd, bwd)):
            return self.packer(self.image_grid, im0, im1, fwd, bwd)
        rgb = torch.cat((im0.float(), im1.float()))
        flow = torch.cat((fwd.float(), bwd.float()))
        normalized = torch.cat(
            (flow[:, 0:1] / ((W - 1) * 0.5), flow[:, 1:2] / ((H - 1) * 0.5)), dim=1
        )
        # Stock RGB backwarp adds flow to a linspace(-1,1) grid. Stock flow
        # consistency sampling normalizes pixel coordinates after adding flow.
        rgb_grid = (self.image_grid + normalized).permute(0, 2, 3, 1)
        warped_rgb = F.grid_sample(
            rgb.flip((0,)), rgb_grid, align_corners=True, padding_mode="zeros"
        )
        error = -(rgb - warped_rgb).abs().mean(dim=1, keepdim=True)
        points = self.pixels + flow
        flow_grid = torch.stack(
            (2 * points[:, 0] / (W - 1) - 1, 2 * points[:, 1] / (H - 1) - 1), dim=-1
        )
        warped_flow = F.grid_sample(
            flow.flip((0,)), flow_grid, align_corners=True, padding_mode="zeros"
        )
        length = torch.linalg.vector_norm(flow, dim=1)
        threshold = 0.01 * (length[0] + length[1]) + 0.5
        occluded = (
            torch.linalg.vector_norm(flow + warped_flow, dim=1) > threshold
        ).float()
        return torch.cat(
            (
                rgb.reshape(1, 6, H, W),
                error.reshape(1, 2, H, W),
                normalized.reshape(1, 4, H, W),
                occluded.reshape(1, 2, H, W),
            ),
            dim=1,
        ).half()

    def __call__(self, im0, im1, fwd, bwd):
        packed = self.prepare(im0, im1, fwd, bwd)
        (logits,) = self.cnn(packed)
        metric = torch.tanh(logits.float()) * 10
        return metric.split(1, dim=1)
