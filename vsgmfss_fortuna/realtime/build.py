"""Build the fixed-shape GMFSS Base playback engines for the current GPU."""
import argparse
import os
import tempfile
from pathlib import Path

import torch
import tensorrt as trt
from torch import nn

from .. import model_dir
from .coarse_flow import CoarseFlow
from ..FeatureNet import FeatureNet
from ..FusionNet_b import GridNet
from ..MetricNet import MetricNet
from ..gmflow.gmflow import GMFlow
from ..util import MyPReLU, MyPixelShuffle


def cache_dir():
    name = torch.cuda.get_device_name().replace(' ', '_')
    return Path(model_dir) / 'realtime_v1' / f'{name}_trt{trt.__version__}'


def engine_file(stage, size):
    height, width = size
    return cache_dir() / f'{stage}_{width}x{height}.plan'


class BidirectionalFlow(GMFlow):
    def forward(self, first, second):
        return super().forward(first, second, pred_bidir_flow=True)


def native_activations(module):
    for name, child in module.named_children():
        if isinstance(child, MyPReLU):
            activation = nn.PReLU(child.weight.numel())
            activation.weight = child.weight
            setattr(module, name, activation)
        elif isinstance(child, MyPixelShuffle):
            setattr(module, name, nn.PixelShuffle(child.upscale_factor))
        else:
            native_activations(child)


def build(stage, size):
    dest = engine_file(stage, size)
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    h, w = size
    if stage in ('flow', 'flow_coarse'):
        module = CoarseFlow() if stage == 'flow_coarse' else BidirectionalFlow()
        weights = 'flownet.pkl'
        shapes = [(1,3,h,w)] * 2
        outputs = ['flow']
    elif stage == 'feature':
        module, weights = FeatureNet(), 'feat_base.pkl'
        shapes = [(1,3,h,w)]
        outputs = ['level1','level2','level3']
    elif stage == 'metric':
        module, weights = MetricNet(), 'metric_base.pkl'
        shapes = [(1,c,h//2,w//2) for c in (3,3,2,2)]
        outputs = ['weight0','weight1']
    else:
        module, weights = GridNet(), 'fusionnet_base.pkl'
        shapes = [(1,c,h//s,w//s) for c,s in ((12,2),(128,2),(256,4),(384,8))]
        outputs = ['image']
    module.load_state_dict(torch.load(Path(model_dir)/weights,map_location='cpu',weights_only=True))
    native_activations(module)
    module.eval().cuda().half()
    inputs = tuple(torch.zeros(s,device='cuda',dtype=torch.float16) for s in shapes)
    names = [f'input{i}' for i in range(len(inputs))]
    logger = trt.Logger(trt.Logger.WARNING)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        onnx_path = Path(tmp)/'network.onnx'
        print('Exporting',dest.name,flush=True)
        if stage == 'metric':
            # MetricNet uses only the unreduced, elementwise L1 distance.
            torch.onnx.register_custom_op_symbolic('aten::l1_loss',
                lambda g, a, b, reduction: g.op('Abs', g.op('Sub', a, b)), 18)
        try:
            with torch.no_grad():
                torch.onnx.export(module,inputs,str(onnx_path),input_names=names,output_names=outputs,
                                  opset_version=18,dynamo=False)
        finally:
            if stage == 'metric':
                torch.onnx.unregister_custom_op_symbolic('aten::l1_loss',18)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network,logger)
        if not parser.parse_from_file(str(onnx_path)):
            raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        # Search additional TensorRT tactics for the two dominant 1080p stages.
        tuned_stage = (stage, (h, w)) in {('flow', (224, 384)), ('flow_coarse', (224, 384)), ('fusion', (544, 960))}
        config.builder_optimization_level = 3 if tuned_stage else 1
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        print('Building',dest.name,flush=True)
        plan = builder.build_serialized_network(network,config)
        if plan is None:
            raise RuntimeError(f'Failed to build {dest.name}')
        staged = Path(tmp)/'network.plan'
        staged.write_bytes(bytes(plan))
        os.replace(staged,dest)
        print('Saved',dest,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--size',type=int,nargs=2,metavar=('WIDTH','HEIGHT'),default=(960,544))
    cli.add_argument('--flow',type=int,nargs=2,metavar=('WIDTH','HEIGHT'),default=(384,224))
    cli.add_argument('--stages',nargs='+',choices=['flow','flow_coarse','feature','metric','fusion'],default=['flow','flow_coarse','feature','metric','fusion'])
    args=cli.parse_args()
    for stage in args.stages:
        size=args.flow if stage in ('flow','flow_coarse') else args.size
        build(stage,tuple(reversed(size)))
