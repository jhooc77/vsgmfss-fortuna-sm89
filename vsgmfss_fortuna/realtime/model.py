"""GMFSS Base with independent motion and synthesis resolutions."""
from dataclasses import dataclass

import tensorrt as trt
import torch
import torch.nn.functional as F

from .build import engine_file
from .motion import rgb_luma
from .warp import restore, splat


class Engine:
    def __init__(self, stage, size):
        path = engine_file(stage,size)
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f'Could not load {path}')
        self.context = self.engine.create_execution_context()
        self.inputs, self.outputs = [], []
        for name in self.engine:
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append((name,tuple(self.engine.get_tensor_shape(name))))
        self.inputs.sort(key=lambda name:int(name[5:]))
        self.outputs.sort()

    def __call__(self,*values):
        values=[x.contiguous() for x in values]
        stream=torch.cuda.current_stream()
        for name,x in zip(self.inputs,values,strict=True):
            self.context.set_tensor_address(name,x.data_ptr())
            x.record_stream(stream)
        outputs=[]
        for name,shape in self.outputs:
            y=values[0].new_empty(shape)
            self.context.set_tensor_address(name,y.data_ptr())
            outputs.append(y)
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError('GMFSS TensorRT inference failed')
        return outputs


def linear(x,size):
    return F.interpolate(x,size,mode='bilinear',align_corners=False)


def down(x,size):
    # Area filtering prevents fine lines from disappearing between samples.
    return F.interpolate(x,size,mode='area')


def cubic(x,size):
    return F.interpolate(x,size,mode='bicubic',align_corners=False)


@dataclass
class Frame:
    source: torch.Tensor
    luma: torch.Tensor
    spectrum: torch.Tensor
    detail: torch.Tensor
    motion_input: torch.Tensor
    rgb: torch.Tensor
    features: list


class Midpoint:
    def __init__(self,size=(544,960),motion_size=(224,384)):
        self.size=size
        self.motion_size=motion_size
        stage = 'flow'
        if motion_size == (224,384) and engine_file('flow_coarse',motion_size).is_file():
            stage = 'flow_coarse'
        self.flow = Engine(stage,motion_size)
        self.feature=Engine('feature',size)
        self.metric=Engine('metric',size)
        self.fusion=Engine('fusion',size)
        from .optical import OpticalFlow
        self.optical=OpticalFlow(1920,1080)
        from .motion import PatchMotion
        self.patch_motion=PatchMotion(torch.cuda.current_device())

    def prepare(self,source):
        source=source.contiguous()
        rgb=down(source,self.size)
        detail=source-cubic(rgb,source.shape[-2:])
        half=linear(rgb,(self.size[0]//2,self.size[1]//2))
        luma=rgb_luma(source)
        return Frame(source,luma,self.patch_motion.spectrum(luma),detail,down(half,self.motion_size),half,self.feature(rgb))

    def __call__(self,a,b):
        motion,=self.flow(a.motion_input,b.motion_input)
        refined=self.optical(a.luma,b.luma,motion)
        return self.synthesize(a,b,refined)

    def synthesize(self,a,b,refined):
        size=a.rgb.shape[-2:]
        from .motion import resolve
        candidates=self.patch_motion.candidates(a.spectrum,b.spectrum)
        refined=resolve(a.luma,b.luma,refined,candidates)
        refined=linear(refined,size)
        refined[:,0].mul_(size[1]/a.source.shape[-1])
        refined[:,1].mul_(size[0]/a.source.shape[-2])
        forward,backward=refined.chunk(2)
        m0,m1=self.metric(a.rgb,b.rgb,forward,backward)
        def project(frame,flow,metric):
            flow=flow*.5
            metric=metric*.5
            # The first projection shares one scatter and normalization across RGB,
            # level-one features and the inverse displacements for detail recovery.
            packed=torch.cat((frame.rgb,frame.features[0],-flow,torch.ones_like(metric)),dim=1)
            layer=splat(packed,flow,metric)
            levels=[layer[:,3:-3]]
            for factor,feat in zip((.5,.25),frame.features[1:]):
                dims=feat.shape[-2:]
                levels.append(splat(feat,linear(flow,dims)*factor,linear(metric,dims)))
            return layer[:,:3],levels,layer[:,-3:-1],layer[:,-1:]
        rgb0,feat0,inv0,vis0=project(a,forward,m0)
        rgb1,feat1,inv1,vis1=project(b,backward,m1)
        rgb=torch.cat((a.rgb,rgb0,rgb1,b.rgb),dim=1)
        out,=self.fusion(rgb,*(torch.cat(pair,dim=1) for pair in zip(feat0,feat1)))
        guide_rgb=linear(out,size)
        # Prefer the visible source whose projected colors agree with learned fusion.
        score0=vis0*torch.exp(-12*(guide_rgb-rgb0).abs().mean(1,keepdim=True))
        score1=vis1*torch.exp(-12*(guide_rgb-rgb1).abs().mean(1,keepdim=True))
        total=(score0+score1).clamp_min(1.e-4)
        guide=torch.cat((inv0,inv1,score0/total,score1/total),dim=1)
        return restore(cubic(out,a.source.shape[-2:]),guide,a.source,b.source,a.detail,b.detail)
