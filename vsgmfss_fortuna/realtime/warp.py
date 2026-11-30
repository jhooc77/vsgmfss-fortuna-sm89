"""FP32 forward accumulation and source-resolution detail reconstruction."""
import torch
import triton
import triton.language as tl


@triton.jit
def _splat(src, flow, metric, sums, H:tl.constexpr, W:tl.constexpr, C:tl.constexpr,
           B:tl.constexpr):
    i = tl.program_id(0)*B + tl.arange(0,B)
    pixel = i//(C+1)
    channel = i%(C+1)
    valid = pixel < H*W
    x = pixel%W + tl.load(flow+pixel,valid,0.).to(tl.float32)
    y = pixel//W + tl.load(flow+H*W+pixel,valid,0.).to(tl.float32)
    ix, iy = tl.floor(x).to(tl.int32), tl.floor(y).to(tl.int32)
    dx, dy = x-ix, y-iy
    color = tl.load(src+channel*H*W+pixel,valid & (channel<C),1.).to(tl.float32)
    color *= tl.exp(tl.load(metric+pixel,valid,0.).to(tl.float32))
    for row in tl.static_range(2):
        for col in tl.static_range(2):
            xx, yy = ix+col, iy+row
            weight = tl.where(col==0,1.-dx,dx) * tl.where(row==0,1.-dy,dy)
            inside = valid & (xx>=0) & (xx<W) & (yy>=0) & (yy<H)
            tl.atomic_add(sums+(yy*W+xx)*(C+1)+channel,color*weight,inside,sem='relaxed')


@triton.jit
def _normalize_tile(
    sums, out, N: tl.constexpr, C: tl.constexpr, P: tl.constexpr, K: tl.constexpr
):
    # Accumulation is pixel-major. Transpose a tile in registers for the planar output.
    pixel = tl.program_id(0) * P + tl.arange(0, P)
    channel = tl.program_id(1) * K + tl.arange(0, K)
    valid = pixel < N
    values = tl.load(
        sums + pixel[:, None] * (C + 1) + channel[None, :],
        valid[:, None] & (channel[None, :] < C),
        0.0,
    )
    den = tl.load(sums + pixel * (C + 1) + C, valid, 0.0)
    normalized = values / (den[:, None] + 1.0e-7)
    tl.store(
        out + channel[:, None] * N + pixel[None, :],
        tl.trans(normalized),
        (channel[:, None] < C) & valid[None, :],
    )


def splat(src, flow, metric):
    _,c,h,w=src.shape
    sums=torch.zeros((h,w,c+1),device=src.device,dtype=torch.float32)
    out=src.new_empty(1,c,h,w)
    _splat[(triton.cdiv(h*w*(c+1),256),)](src.contiguous(),flow.contiguous(),metric.contiguous(),sums,h,w,c,256)
    _normalize_tile[(triton.cdiv(h*w,32),triton.cdiv(c,16))](sums,out,h*w,c,32,16)
    return out


@triton.jit
def _sample(ptr,x,y,W:tl.constexpr,H:tl.constexpr):
    x=tl.minimum(tl.maximum(x,0.),W-1.)
    y=tl.minimum(tl.maximum(y,0.),H-1.)
    x0=tl.floor(x).to(tl.int32)
    y0=tl.floor(y).to(tl.int32)
    x1=tl.minimum(x0+1,W-1)
    y1=tl.minimum(y0+1,H-1)
    dx=x-x0
    dy=y-y0
    top=tl.load(ptr+y0*W+x0).to(tl.float32)*(1.-dx)+tl.load(ptr+y0*W+x1).to(tl.float32)*dx
    bottom=tl.load(ptr+y1*W+x0).to(tl.float32)*(1.-dx)+tl.load(ptr+y1*W+x1).to(tl.float32)*dx
    return top*(1.-dy)+bottom*dy


@triton.jit
def _restore(base,guide,first,second,detail0,detail1,out,H:tl.constexpr,W:tl.constexpr,
             GH:tl.constexpr,GW:tl.constexpr,B:tl.constexpr):
    p=tl.program_id(0)*B+tl.arange(0,B)
    c=tl.program_id(1)
    x=(p%W).to(tl.float32)
    y=(p//W).to(tl.float32)
    gx=(x+0.5)*(GW/W)-0.5
    gy=(y+0.5)*(GH/H)-0.5
    plane=GH*GW
    ax=x+_sample(guide,gx,gy,GW,GH)*(W/GW)
    ay=y+_sample(guide+plane,gx,gy,GW,GH)*(H/GH)
    bx=x+_sample(guide+2*plane,gx,gy,GW,GH)*(W/GW)
    by=y+_sample(guide+3*plane,gx,gy,GW,GH)*(H/GH)
    w0=_sample(guide+4*plane,gx,gy,GW,GH)
    w1=_sample(guide+5*plane,gx,gy,GW,GH)
    channel=c*H*W
    a=_sample(first+channel,ax,ay,W,H)
    b=_sample(second+channel,bx,by,W,H)
    hi0=_sample(detail0+channel,ax,ay,W,H)
    hi1=_sample(detail1+channel,bx,by,W,H)
    mid=tl.load(base+channel+p,p<H*W,0.).to(tl.float32)
    prediction=mid+w0*hi0+w1*hi1
    # Where both warped endpoints agree, the full-resolution samples carry the line detail.
    agreement=tl.maximum(0.,1.-12.*tl.abs(a-b))
    source=w0*a+w1*b
    trust=agreement*tl.maximum(0.,1.-5.*tl.abs(source-mid))*(w0+w1)
    value=prediction+(source-prediction)*trust
    tl.store(out+channel+p,tl.minimum(tl.maximum(value,0.),1.),p<H*W)


def restore(base,guide,first,second,detail0,detail1):
    h,w=base.shape[-2:]
    gh,gw=guide.shape[-2:]
    out=torch.empty_like(base,memory_format=torch.contiguous_format)
    _restore[(triton.cdiv(h*w,256),3)](base.contiguous(),guide.contiguous(),first,second,
                                        detail0,detail1,out,h,w,gh,gw,256)
    return out
