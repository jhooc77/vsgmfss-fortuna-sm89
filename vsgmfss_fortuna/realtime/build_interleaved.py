"""Build the HWC8 pair from the native scalar FeatureNet and folded GridNet ONNX exports."""

import argparse
from tempfile import NamedTemporaryFile
from pathlib import Path

import onnx
import tensorrt as trt

from .build import engine_file
from .native_grid import optimize_native_grid


def build(stage, source, timing_cache):
    model = onnx.load(source)
    if stage == "fusion":
        # The CUDA projection already applies the learned slopes to the packed features.
        heads = [
            node
            for node in model.graph.node
            if node.input and node.input[0] in ("input1", "input2", "input3")
        ]
        if len(heads) != 3 or any(node.op_type != "LeakyRelu" for node in heads):
            raise ValueError(
                "Expected the three scalar activation heads from the folded GridNet export"
            )
        replacements = {node.output[0]: node.input[0] for node in heads}
        for node in model.graph.node:
            for index, name in enumerate(node.input):
                node.input[index] = replacements.get(name, name)
        for node in heads:
            model.graph.node.remove(node)
        optimize_native_grid(model)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(model.SerializeToString()):
        raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    if stage == "feature":
        tensors = [network.get_output(i) for i in range(network.num_outputs)]
    else:
        tensors = [
            network.get_input(i)
            for i in range(network.num_inputs)
            if network.get_input(i).name != "input0"
        ]
    for tensor in tensors:
        tensor.allowed_formats = 1 << int(trt.TensorFormat.HWC8)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    if stage == "fusion":
        config.avg_timing_iterations = 2
    config.max_aux_streams = 0
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1536 << 20)
    config.tiling_optimization_level = trt.TilingOptimizationLevel.FAST
    if timing_cache:
        cache = config.create_timing_cache(timing_cache.read_bytes())
        if not config.set_timing_cache(cache, False):
            raise ValueError(
                "The native timing cache is incompatible with this builder"
            )
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the {stage} engine")
    return bytes(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature",
        type=Path,
        required=True,
        help="Native 1920x1088 scalar FeatureNet export",
    )
    parser.add_argument(
        "--fusion",
        type=Path,
        required=True,
        help="Native 1920x1088 scalar folded GridNet export",
    )
    parser.add_argument("--timing-cache", type=Path)
    args = parser.parse_args()
    plans = [
        (
            engine_file(stage + "_native_interleaved", (1088, 1920)),
            build(stage, source, args.timing_cache),
        )
        for stage, source in (("feature", args.feature), ("fusion", args.fusion))
    ]
    for path, contents in plans:
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            stream.write(contents)
        Path(stream.name).replace(path)


if __name__ == "__main__":
    main()
