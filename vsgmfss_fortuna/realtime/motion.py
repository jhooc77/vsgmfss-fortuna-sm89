"""Resolve repeated textures using translations that recur across image patches."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .warp import _sample


@triton.jit
def _rgb_luma(rgb, output, N: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    batch = tl.program_id(1)
    step = rgb.dtype.element_ty
    base = rgb + batch * 3 * N + p
    r = tl.load(base, p < N, 0.0).to(tl.float32)
    g = tl.load(base + N, p < N, 0.0).to(tl.float32)
    b = tl.load(base + 2 * N, p < N, 0.0).to(tl.float32)
    # The original Tensor operations round each product and sum to the RGB dtype.
    r = (r * 0.2126).to(step).to(tl.float32)
    g = (g * 0.7152).to(step).to(tl.float32)
    b = (b * 0.0722).to(step).to(tl.float32)
    rg = (r + g).to(step).to(tl.float32)
    y = (rg + b).to(step).to(tl.float32)
    value = (y * 255.0).to(step).to(tl.float32)
    tl.store(
        output + batch * N + p, libdevice.rint(value).to(tl.int32).to(tl.uint8), p < N
    )


def rgb_luma(source):
    batch, _, height, width = source.shape
    out = torch.empty((batch, height, width), device=source.device, dtype=torch.uint8)
    n = height * width
    _rgb_luma[(triton.cdiv(n, 256), batch)](
        source.contiguous(), out, n, 256, enable_fp_fusion=False
    )
    return out


@triton.jit
def _window_tiles(
    luma, window, dest, WIDTH: tl.constexpr, TILES_X: tl.constexpr, K: tl.constexpr
):
    tile = tl.program_id(0)
    p = tl.arange(0, K * K)
    x = 2 * ((tile % TILES_X) * K + p % K)
    y = 2 * ((tile // TILES_X) * K + p // K)
    src = luma + y * WIDTH + x
    v = (
        tl.load(src).to(tl.int32)
        + tl.load(src + 1).to(tl.int32)
        + tl.load(src + WIDTH).to(tl.int32)
        + tl.load(src + WIDTH + 1).to(tl.int32)
    )
    # 4096 sums of four bytes fit exactly in FP32. Both means use powers of two.
    mean = tl.sum(v, 0).to(tl.float32) / (4 * K * K)
    centered = v.to(tl.float32) * 0.25 - mean
    tl.store(dest + tile * K * K + p, centered * tl.load(window + p))


def _windowed_tiles(luma, window):
    height, width = luma.shape[-2:]
    tiles_x = width // 128
    count = tiles_x * (height // 128)
    dtype = torch.promote_types(torch.float32, window.dtype)
    out = torch.empty((count, 64, 64), device=luma.device, dtype=dtype)
    _window_tiles[(count,)](
        luma.contiguous(),
        window,
        out,
        width,
        tiles_x,
        64,
        num_warps=8,
        enable_fp_fusion=False,
    )
    return out


class PatchMotion:
    def __init__(self,device):
        hann=torch.hann_window(64,periodic=False,device=device)
        self.window=hann[:,None]*hann[None,:]

    def spectrum(self,luma):
        if luma.is_cuda and luma.dtype == torch.uint8 and min(luma.shape[-2:]) >= 128:
            return torch.fft.rfft2(_windowed_tiles(luma, self.window))
        # Nonoverlapping windows keep the cost independent of scene complexity.
        level=F.avg_pool2d(luma.float().unsqueeze(1),2)[0,0]
        tiles=level.unfold(0,64,64).unfold(1,64,64).reshape(-1,64,64)
        return torch.fft.rfft2((tiles-tiles.mean((-1,-2),keepdim=True))*self.window)

    def candidates(self,first,second):
        cross=second*first.conj()
        corr=torch.fft.irfft2(cross/cross.abs().clamp_min(1.e-5),s=(64,64))
        # Local positive peaks vote more strongly than repeated sidelobes.
        votes=corr.clamp_min(0).square().mean(0)
        local=F.max_pool2d(F.pad(votes[None,None],(2,2,2,2),mode='circular'),5,stride=1)[0,0]
        indices=torch.where(votes==local,votes,-1.).flatten().topk(4).indices
        x,y=indices%64,indices//64
        def subpixel(left,center,right):
            curvature=(2*center-left-right).clamp_min(1.e-8)
            return ((right-left)*.5/curvature).clamp(-.5,.5)
        center=votes[y,x]
        dx=subpixel(votes[y,(x-1)%64],center,votes[y,(x+1)%64])
        dy=subpixel(votes[(y-1)%64,x],center,votes[(y+1)%64,x])
        vx=((x+32)%64-32)+dx
        vy=((y+32)%64-32)+dy
        return torch.stack((vx,vy),1).contiguous()*2


@triton.jit
def _cost(first,second,base,global_xy,out,H:tl.constexpr,W:tl.constexpr,
          SH:tl.constexpr,SW:tl.constexpr,B:tl.constexpr):
    p=tl.program_id(0)*B+tl.arange(0,B)
    k=tl.program_id(1)
    direction=tl.program_id(2)
    x=(p%W+.5)*(SW/W)-.5
    y=(p//W+.5)*(SH/H)-.5
    if k==0:
        vx=tl.load(base+(direction*2)*H*W+p,p<H*W,0.).to(tl.float32)
        vy=tl.load(base+(direction*2+1)*H*W+p,p<H*W,0.).to(tl.float32)
    else:
        sign=1.-2.*direction
        vx=tl.full((B,),0.,tl.float32)+tl.load(global_xy+(k-1)*2)*sign
        vy=tl.full((B,),0.,tl.float32)+tl.load(global_xy+(k-1)*2+1)*sign
    if direction==0:
        a,b=first,second
    else:
        a,b=second,first
    cost=tl.full((B,),0.,tl.float32)
    for i in tl.static_range(2):
        xx=x+i*2-1
        yy=y+i*2-1
        src=_sample(a,xx,yy,SW,SH)
        dst=_sample(b,xx+vx,yy+vy,SW,SH)
        cost+=tl.minimum(tl.abs(src-dst),48.)
    # Outside the source use the original per-pixel predictor.
    inside=(x+vx>=0)&(x+vx<SW)&(y+vy>=0)&(y+vy<SH)
    cost=tl.where(inside,cost*.5,30.)
    tl.store(out+(direction*5+k)*H*W+p,cost,p<H*W)


@triton.jit
def _refinement(first,second,candidates,stats,H:tl.constexpr,W:tl.constexpr,B:tl.constexpr):
    # Fit a small correction on matching, textured pixels. x and y use source pixels.
    block=tl.program_id(0)
    k=tl.program_id(1)
    p=block*B+tl.arange(0,B)
    cols:tl.constexpr=W//8
    x=(p%cols)*8+3
    y=(p//cols)*8+3
    dx=tl.load(candidates+k*2)
    dy=tl.load(candidates+k*2+1)
    xx=x+dx
    yy=y+dy
    center=_sample(second,xx,yy,W,H)
    err=_sample(first,x,y,W,H)-center
    gx=.5*(_sample(second,xx+1.,yy,W,H)-_sample(second,xx-1.,yy,W,H))
    gy=.5*(_sample(second,xx,yy+1.,W,H)-_sample(second,xx,yy-1.,W,H))
    ok=(y<H)&(xx>2)&(xx<W-2)&(yy>2)&(yy<H-2)
    weight=tl.where(ok,1./(1.+(err/10.)*(err/10.)),0.)
    idx=(k*tl.num_programs(0)+block)*5
    tl.store(stats+idx,tl.sum(weight*gx*gx,0))
    tl.store(stats+idx+1,tl.sum(weight*gy*gy,0))
    tl.store(stats+idx+2,tl.sum(weight*gx*gy,0))
    tl.store(stats+idx+3,tl.sum(weight*gx*err,0))
    tl.store(stats+idx+4,tl.sum(weight*gy*err,0))


def refine_translations(first,second,candidates):
    h,w=first.shape[-2:]
    blocks=triton.cdiv((h//8)*(w//8),256)
    stats=torch.empty(4,blocks,5,dtype=torch.float32,device=first.device)
    for _ in range(2):
        _refinement[(blocks,4)](first,second,candidates,stats,h,w,256)
        xx,yy,xy,ex,ey=stats.sum(1).unbind(1)
        det=(xx*yy-xy.square()).clamp_min(1.)
        step=torch.stack(((yy*ex-xy*ey)/det,(xx*ey-xy*ex)/det),1)
        candidates=candidates+step.clamp(-1.,1.)
    return candidates


@triton.jit
def _pool_pass(
    src,
    dst,
    H: tl.constexpr,
    W: tl.constexpr,
    K: tl.constexpr,
    VERTICAL: tl.constexpr,
    B: tl.constexpr,
):
    # Match avg_pool2d: sum in FP32 in window order and exclude padding from the divisor.
    p = tl.program_id(0) * B + tl.arange(0, B)
    plane = tl.program_id(1) * H * W
    if VERTICAL:
        coord = p // W
        stride: tl.constexpr = W
        length: tl.constexpr = H
    else:
        coord = p % W
        stride: tl.constexpr = 1
        length: tl.constexpr = W
    total = tl.full((B,), 0.0, tl.float32)
    for i in tl.static_range(K):
        offset = i - K // 2
        inside = (p < H * W) & (coord + offset >= 0) & (coord + offset < length)
        total += tl.load(src + plane + p + offset * stride, inside, 0.0).to(tl.float32)
    count = tl.minimum(length, coord + K // 2 + 1) - tl.maximum(0, coord - K // 2)
    tl.store(dst + plane + p, tl.div_rn(total, count.to(tl.float32)), p < H * W)


def _box(src, k):
    h, w = src.shape[-2:]
    tmp = torch.empty_like(src)
    out = torch.empty_like(src)
    grid = (triton.cdiv(h * w, 256), src.numel() // (h * w))
    _pool_pass[grid](src, tmp, h, w, k, False, 256)
    _pool_pass[grid](tmp, out, h, w, k, True, 256)
    return out


@triton.jit
def _pick(close, broad, bias, candidates, flow, out, N: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    direction = tl.program_id(1)
    valid = p < N
    base = direction * 5 * N + p
    best = tl.full((B,), 0.0, tl.float32)
    index = tl.full((B,), 0, tl.int32)
    for k in tl.static_range(5):
        a = tl.load(close + base + k * N, valid, 0.0).to(tl.float32)
        b = tl.load(broad + base + k * N, valid, 0.0).to(tl.float32)
        # The three FP16 roundings are observable when two candidates nearly tie.
        weighted = (0.9 * b).to(tl.float16).to(tl.float32)
        score = (a + weighted).to(tl.float16).to(tl.float32)
        if k > 0:
            penalty = tl.load(bias + k - 1).to(tl.float32)
            score = (score - penalty).to(tl.float16).to(tl.float32)
            # argmin chooses the first minimum, including the first NaN.
            choose = (score < best) | ((score != score) & (best == best))
            best = tl.where(choose, score, best)
            index = tl.where(choose, k, index)
        else:
            best = score
    for axis in tl.static_range(2):
        dst = (direction * 2 + axis) * N + p
        previous = tl.load(flow + dst, valid, 0.0)
        delta = tl.load(candidates + 2 * tl.maximum(index - 1, 0) + axis).to(
            flow.dtype.element_ty
        )
        delta = tl.where(direction == 0, delta, -delta)
        tl.store(out + dst, tl.where(index == 0, previous, delta), valid)


def _select_flow(close, broad, bias, candidates, flow):
    flow = flow.contiguous()
    out = torch.empty_like(flow)
    n = flow.shape[2] * flow.shape[3]
    _pick[(triton.cdiv(n, 256), 2)](
        close, broad, bias, candidates, flow, out, n, 256, enable_fp_fusion=False
    )
    return out


def resolve(first,second,flow,candidates):
    _,_,h,w=flow.shape
    sh,sw=first.shape[-2:]
    candidates=refine_translations(first,second,candidates)
    costs=torch.empty(2,5,h,w,device=flow.device,dtype=torch.float16)
    _cost[(triton.cdiv(h*w,256),5,2)](first,second,flow.contiguous(),candidates,costs,h,w,sh,sw,256)
    close = _box(costs, 5)
    broad = _box(close, 25)
    # A camera pan can produce the same stripe one period away. Break local
    # ties with the motion supported by the most well-matched image patches.
    supported=(1.-broad[:,1:]/10.).clamp(0,1).mean((0,2,3))
    support_bias=6.*((supported-supported.min())/(supported.max()-supported.min()).clamp_min(.15))
    return _select_flow(close, broad, support_bias, candidates, flow)
