"""Real-time 2x interpolation using GMFSS Fortuna Base."""
from threading import Lock

import numpy as np
import torch
import vapoursynth as vs


def interpolate(clip: vs.VideoNode, *, device_index: int = 0, sc_threshold: float | None = None, profile: str = "fast") -> vs.VideoNode:
    """Interleave original frames with GMFSS midpoints. Accepts planar RGBH or RGBS.

    This playback profile targets 1920x1080. Scene changes marked with
    _SceneChangeNext and the final source frame are held for their second time slot.
    """
    if clip.format is None or clip.format.id not in (vs.RGBH,vs.RGBS):
        raise vs.Error('GMFSS realtime expects a constant-format RGBH or RGBS clip')
    if (clip.width,clip.height)!=(1920,1080):
        raise vs.Error('This GMFSS playback profile requires 1920x1080 input')
    if not clip.num_frames:
        raise vs.Error('GMFSS realtime needs a nonempty clip')
    if clip.num_frames==1:
        return vs.core.std.Interleave([clip,clip])
    from .model import Midpoint
    from .. import sc_detect
    measured=sc_detect(clip,sc_threshold) if sc_threshold is not None else clip
    right=measured[1:]+measured[-1]
    device=torch.device('cuda',device_index)
    dtype=torch.float16 if clip.format.id==vs.RGBH else torch.float32
    shape=(1,3,clip.height,clip.width)
    with torch.cuda.device(device):
        stream=torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            if profile == "fast":
                model = Midpoint()
            else:
                from .faithful import make_learned_model
                model = make_learned_model(profile)
    staging=[torch.empty(shape,dtype=dtype,pin_memory=True) for _ in range(2)]
    result=torch.empty(shape,dtype=dtype,pin_memory=True)
    lock=Lock()
    last_index=-1
    last=None
    finished=torch.cuda.Event(blocking=True)

    def upload(frame,slot):
        planes=staging[slot][0].numpy()
        for c in range(3):
            np.copyto(planes[c],np.asarray(frame[c]))
        gpu=staging[slot].to(device=device,dtype=torch.float16,non_blocking=True)
        return model.prepare(gpu.clamp_(0,1))

    @torch.inference_mode()
    def midpoint(n, f):
        nonlocal last_index,last
        if n==clip.num_frames-1 or f[0].props.get('_SceneChangeNext'):
            return f[0]
        with lock, torch.cuda.device(device), torch.cuda.stream(stream):
            first=last if last_index==n else upload(f[0],0)
            second=upload(f[1],1)
            output=model(first,second)
            result.copy_(output,non_blocking=True)
            finished.record(stream)
            finished.synchronize()
            last_index,last=n+1,second
            frame=f[0].copy()
            for c,plane in enumerate(result[0].numpy()):
                np.copyto(np.asarray(frame[c]),plane)
            return frame

    middle=measured.std.ModifyFrame(clips=[measured,right],selector=midpoint)
    return vs.core.std.Interleave([clip,middle])
