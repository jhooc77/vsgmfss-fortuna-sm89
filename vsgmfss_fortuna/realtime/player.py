"""Player entry points sharing the native YUV interpolation adapter."""
import gc
import torch
import vapoursynth as vs

from .. import gmfss_fortuna, sc_detect
from . import interpolate
from .yuv import interpolate_yuv


def desktop_clip(source, profile="playback"):
    if torch.cuda.is_initialized():
        gc.collect()
        torch.cuda.empty_cache()

    def rgb_path():
        is_yuv = source.format.color_family == vs.YUV
        rgb = source.resize.Lanczos(format=vs.RGBH, **({"matrix_in_s": "709"} if is_yuv else {}))
        rgb = sc_detect(rgb, 0.2)
        if rgb.width <= 1920 and rgb.height <= 1080:
            dx, dy = 1920 - rgb.width, 1080 - rgb.height
            borders = dict(left=dx // 2, right=dx-dx//2, top=dy//2, bottom=dy-dy//2)
            canvas = rgb.std.AddBorders(**borders) if dx or dy else rgb
            doubled = interpolate(canvas, profile=profile)
            if dx or dy:
                doubled = doubled.std.Crop(**borders)
        else:
            doubled = gmfss_fortuna(rgb, model=0, trt=True, factor_num=2)
        middle = doubled.std.SelectEvery(2, 1).resize.Lanczos(
            format=source.format.id, **({"matrix_s": "709"} if is_yuv else {})
        )
        return vs.core.std.Interleave([source, middle])

    return interpolate_yuv(source, rgb_path, profile=profile)


def mpv_clip(source, profile="playback"):
    def rgb_path():
        if source.format.color_family == vs.YUV:
            rgb = source.resize.Bicubic(format=vs.RGBH, matrix_in_s="709")
            doubled = interpolate(rgb, sc_threshold=0.2, profile=profile)
            middle = doubled.std.SelectEvery(2, 1).resize.Bicubic(
                format=source.format.id, matrix_s="709"
            )
            return vs.core.std.Interleave([source, middle])
        rgb = source.resize.Bicubic(format=vs.RGBH)
        return interpolate(rgb, sc_threshold=0.2, profile=profile).resize.Bicubic(
            format=source.format.id
        )

    return interpolate_yuv(source, rgb_path, kernel="bicubic", profile=profile)
