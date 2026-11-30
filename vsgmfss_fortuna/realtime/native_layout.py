"""TensorRT bindings for the native interleaved feature pyramid."""

import torch
import tensorrt as trt
from .build import engine_file


class InterleavedEngine:
    def __init__(self, stage, size, *, path=None):
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        plan_path = engine_file(stage, size) if path is None else path
        self.engine = self.runtime.deserialize_cuda_engine(plan_path.read_bytes())
        e = self.engine
        if e is None:
            raise RuntimeError(f"Could not load the {stage} TensorRT engine")
        self.context = e.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Could not create the {stage} TensorRT context")

        def desc(n):
            fmt = e.get_tensor_format(n)
            if fmt not in (trt.TensorFormat.HWC8, trt.TensorFormat.LINEAR):
                raise ValueError(f"Unexpected {stage} binding format for {n}")
            return (
                n,
                tuple(e.get_tensor_shape(n)),
                torch.channels_last
                if fmt == trt.TensorFormat.HWC8
                else torch.contiguous_format,
            )

        self.ins = sorted(
            [desc(n) for n in e if e.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        )
        self.outs = sorted(
            [desc(n) for n in e if e.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
        )
        for n, shape, fmt in self.ins + self.outs:
            if e.get_tensor_dtype(n) != trt.float16 or (
                fmt == torch.channels_last and shape[1] % 8
            ):
                raise ValueError(f"Unsupported {stage} binding shape or dtype for {n}")

    def __call__(self, *values):
        st = torch.cuda.current_stream()
        outs = []
        for (n, shape, fmt), v in zip(self.ins, values, strict=True):
            if (
                tuple(v.shape) != shape
                or v.dtype != torch.float16
                or not v.is_cuda
                or not v.is_contiguous(memory_format=fmt)
            ):
                raise ValueError(f"Invalid input layout for {n}")
            self.context.set_tensor_address(n, v.data_ptr())
            v.record_stream(st)
        for n, shape, fmt in self.outs:
            v = torch.empty(
                shape, device=values[0].device, dtype=torch.float16, memory_format=fmt
            )
            outs.append(v)
            self.context.set_tensor_address(n, v.data_ptr())
        if not self.context.execute_async_v3(st.cuda_stream):
            raise RuntimeError("Interleaved TensorRT inference failed")
        return outs
