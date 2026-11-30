"""Fixed-size GMFSS endpoint resizing and bidirectional metric input preparation."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _resize_row(source, column, row, width: tl.constexpr):
    y = tl.maximum(tl.fma(row.to(tl.float32) + 0.5, 1080.0 / 1088.0, -0.5), 0.0)
    upper = y.to(tl.int32)
    lower = tl.minimum(upper + 1, 1079)
    fraction = y - upper
    a = tl.load(source + upper * width + column).to(tl.float32)
    b = tl.load(source + lower * width + column).to(tl.float32)
    a = tl.minimum(1.0, tl.maximum(0.0, a))
    b = tl.minimum(1.0, tl.maximum(0.0, b))
    return tl.fma(1.0 - fraction, a, fraction * b)


@triton.jit
def _resize_endpoints(source, full, half, block: tl.constexpr):
    width: tl.constexpr = 1920
    pixel = tl.program_id(0) * block + tl.arange(0, block)
    channel = tl.program_id(1)
    row = 2 * (pixel // 960)
    column = 2 * (pixel % 960)
    source += channel * 1080 * width
    a = _resize_row(source, column, row, width)
    b = _resize_row(source, column + 1, row, width)
    c = _resize_row(source, column, row + 1, width)
    d = _resize_row(source, column + 1, row + 1, width)
    dest = full + (channel * 1088 + row) * width + column
    tl.store(dest, a)
    tl.store(dest + 1, b)
    tl.store(dest + width, c)
    tl.store(dest + width + 1, d)
    top = tl.fma(0.5, a, 0.5 * b)
    bottom = tl.fma(0.5, c, 0.5 * d)
    tl.store(half + channel * 544 * 960 + pixel, tl.fma(0.5, top, 0.5 * bottom))


def resize_endpoints(source):
    full = source.new_empty((1, 3, 1088, 1920), dtype=torch.float16)
    half = source.new_empty((1, 3, 544, 960), dtype=torch.float16)
    with torch.cuda.device(source.device):
        _resize_endpoints[(544 * 960 // 128, 3)](
            source, full, half, 128, enable_fp_fusion=False
        )
    return full, half


@triton.jit
def _resize_endpoints_phase16(source, full, half, norm, BX: tl.constexpr):
    width: tl.constexpr = 1920
    plane: tl.constexpr = 1080 * width
    py = tl.program_id(1)
    px = tl.program_id(0) * BX + tl.arange(0, BX)
    mask_px = px < 960
    x = px[:, None] * 2 + tl.arange(0, 2)[None, :]
    mask_x = x < width

    r0 = 2 * py
    r1 = r0 + 1
    y0 = tl.maximum(tl.fma(r0.to(tl.float32) + 0.5, 1080.0 / 1088.0, -0.5), 0.0)
    u0 = y0.to(tl.int32)
    l0 = tl.minimum(u0 + 1, 1079)
    f0 = y0 - u0

    y1 = tl.maximum(tl.fma(r1.to(tl.float32) + 0.5, 1080.0 / 1088.0, -0.5), 0.0)
    u1 = y1.to(tl.int32)
    l1 = tl.minimum(u1 + 1, 1079)
    f1 = y1 - u1

    ru0 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + u0 * width + x, mask_x, 0.0).to(tl.float32)))
    rl0 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + l0 * width + x, mask_x, 0.0).to(tl.float32)))
    gu0 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + plane + u0 * width + x, mask_x, 0.0).to(tl.float32)))
    gl0 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + plane + l0 * width + x, mask_x, 0.0).to(tl.float32)))
    bu0 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + 2 * plane + u0 * width + x, mask_x, 0.0).to(tl.float32)))
    bl0 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + 2 * plane + l0 * width + x, mask_x, 0.0).to(tl.float32)))

    r_top = tl.fma(1.0 - f0, ru0, f0 * rl0)
    g_top = tl.fma(1.0 - f0, gu0, f0 * gl0)
    b_top = tl.fma(1.0 - f0, bu0, f0 * bl0)

    if u1 == u0:
        ru1, gu1, bu1 = ru0, gu0, bu0
    else:
        ru1, gu1, bu1 = rl0, gl0, bl0

    if l1 == l0:
        rl1, gl1, bl1 = rl0, gl0, bl0
    else:
        rl1 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + l1 * width + x, mask_x, 0.0).to(tl.float32)))
        gl1 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + plane + l1 * width + x, mask_x, 0.0).to(tl.float32)))
        bl1 = tl.minimum(1.0, tl.maximum(0.0, tl.load(source + 2 * plane + l1 * width + x, mask_x, 0.0).to(tl.float32)))

    r_bot = tl.fma(1.0 - f1, ru1, f1 * rl1)
    g_bot = tl.fma(1.0 - f1, gu1, f1 * gl1)
    b_bot = tl.fma(1.0 - f1, bu1, f1 * bl1)

    ra, rb = tl.split(r_top)
    ga, gb = tl.split(g_top)
    ba, bb = tl.split(b_top)
    rc, rd = tl.split(r_bot)
    gc, gd = tl.split(g_bot)
    bc, bd = tl.split(b_bot)

    R = tl.join(tl.join(ra, rc), tl.join(rb, rd))  # (BX, fy, fx)
    G = tl.join(tl.join(ga, gc), tl.join(gb, gd))
    B = tl.join(tl.join(ba, bc), tl.join(bb, bd))
    Z = tl.zeros((BX, 2, 2), dtype=tl.float32)
    packed = tl.reshape(tl.join(tl.join(R, B), tl.join(G, Z)), (BX, 16))
    tl.store(
        full + (py * 960 + px[:, None]) * 16 + tl.arange(0, 16)[None, :],
        packed.to(tl.float16),
        mask_px[:, None],
    )

    rm = tl.fma(0.5, tl.fma(0.5, ra, 0.5 * rb), 0.5 * tl.fma(0.5, rc, 0.5 * rd)).to(tl.float16)
    gm = tl.fma(0.5, tl.fma(0.5, ga, 0.5 * gb), 0.5 * tl.fma(0.5, gc, 0.5 * gd)).to(tl.float16)
    bm = tl.fma(0.5, tl.fma(0.5, ba, 0.5 * bb), 0.5 * tl.fma(0.5, bc, 0.5 * bd)).to(tl.float16)
    pix = py * 960 + px
    tl.store(half + pix, rm, mask_px)
    tl.store(half + 544 * 960 + pix, gm, mask_px)
    tl.store(half + 2 * 544 * 960 + pix, bm, mask_px)

    rn = tl.div_rn(rm.to(tl.float32) - 0.485, 0.229).to(tl.float16)
    gn = tl.div_rn(gm.to(tl.float32) - 0.456, 0.224).to(tl.float16)
    bn = tl.div_rn(bm.to(tl.float32) - 0.406, 0.225).to(tl.float16)
    tl.store(norm + pix * 3 + 0, rn, mask_px)
    tl.store(norm + pix * 3 + 1, gn, mask_px)
    tl.store(norm + pix * 3 + 2, bn, mask_px)


def resize_endpoints_phase16(source):
    full = torch.empty(
        (1, 16, 544, 960),
        device=source.device,
        dtype=torch.float16,
        memory_format=torch.channels_last,
    )
    half = source.new_empty((1, 3, 544, 960), dtype=torch.float16)
    norm = source.new_empty((1, 544, 960, 3), dtype=torch.float16)
    with torch.cuda.device(source.device):
        _resize_endpoints_phase16[(triton.cdiv(960, 64), 544)](
            source, full, half, norm, 64, num_warps=4, enable_fp_fusion=False
        )
    return full, half, norm


@triton.jit
def _warp_inputs(
    a, b, fwd, bwd, image_grid, planes, grids, output, block: tl.constexpr
):
    width: tl.constexpr = 960
    height: tl.constexpr = 544
    size: tl.constexpr = width * height
    p = tl.program_id(0) * block + tl.arange(0, block)
    direction = tl.program_id(1)
    rgb = a if direction == 0 else b
    flow = fwd if direction == 0 else bwd
    dest = planes + (1 - direction) * 3 * size + p
    for c in tl.static_range(3):
        value = tl.load(rgb + c * size + p).to(tl.float32)
        tl.store(dest + c * size, value)
        tl.store(output + (direction * 3 + c) * size + p, value)
    for axis in tl.static_range(2):
        motion = tl.load(flow + axis * size + p).to(tl.float32)
        extent = width - 1 if axis == 0 else height - 1
        position = (p % width if axis == 0 else p // width).to(tl.float32)
        normalized = motion * (2.0 / extent)
        tl.store(output + (8 + direction * 2 + axis) * size + p, normalized)
        tl.store(dest + (6 + axis) * size, motion)
        grid = grids + 2 * (direction * size + p) + axis
        tl.store(grid, tl.load(image_grid + axis * size + p) + normalized)
        tl.store(grid + 4 * size, (2.0 * (position + motion)) * (1.0 / extent) - 1.0)
    tl.store(dest + 8 * size, 0.0)


@triton.jit
def _warp_errors(planes, warped, output, block: tl.constexpr):
    size: tl.constexpr = 544 * 960
    p = tl.program_id(0) * block + tl.arange(0, block)
    direction = tl.program_id(1)
    src = planes + (1 - direction) * 3 * size + p
    sampled = warped + direction * 3 * size + p
    error = tl.full((block,), 0.0, tl.float32)
    for c in tl.static_range(3):
        error += tl.abs(tl.load(src + c * size) - tl.load(sampled + c * size))
    # Preserve negative zero when the reconstruction error vanishes.
    mean = (error * (1.0 / 3.0)).to(tl.float16).to(tl.uint16, bitcast=True)
    tl.store(
        output + (6 + direction) * size + p,
        (mean | 0x8000).to(tl.uint16).to(tl.float16, bitcast=True),
    )
    src += 6 * size
    dx = tl.load(src)
    dy = tl.load(src + size)
    opposite = planes + (2 + direction) * 3 * size + p
    ex = tl.load(opposite)
    ey = tl.load(opposite + size)
    threshold = 0.5 + 0.01 * (
        tl.sqrt_rn(dx * dx + dy * dy) + tl.sqrt_rn(ex * ex + ey * ey)
    )
    dx += tl.load(sampled + 6 * size)
    dy += tl.load(sampled + 7 * size)
    tl.store(
        output + (12 + direction) * size + p,
        (tl.sqrt_rn(dx * dx + dy * dy) > threshold).to(tl.float32),
    )


def pack_metric(image_grid, a, b, fwd, bwd):
    # RGB and flow have different coordinate conventions. Give each its own
    # sampling grid while retaining the same library interpolation arithmetic.
    planes = a.new_empty((4, 3, 544, 960), dtype=torch.float32)
    grids = a.new_empty((4, 544, 960, 2), dtype=torch.float32)
    output = a.new_empty((1, 14, 544, 960), dtype=torch.float16)
    launch = (544 * 960 // 128, 2)
    with torch.cuda.device(a.device):
        _warp_inputs[launch](
            a,
            b,
            fwd,
            bwd,
            image_grid,
            planes,
            grids,
            output,
            128,
            enable_fp_fusion=False,
        )
        warped = F.grid_sample(planes, grids, align_corners=True, padding_mode="zeros")
        _warp_errors[launch](planes, warped, output, 128, enable_fp_fusion=False)
    return output


@triton.jit
def _projection_scales(
    src, other, full, half, quarter, block: tl.constexpr, metric: tl.constexpr
):
    # All planes have an integral number of blocks for the native size.
    group = tl.program_id(0)
    plane = tl.program_id(1)
    first: tl.constexpr = 544 * 960 // block
    second: tl.constexpr = 272 * 480 // block
    if metric:
        source = tl.where(plane == 0, src, other)
    else:
        source = src + plane * 544 * 960
    lane = tl.arange(0, block)
    if group < first:
        p = group * block + lane
        tl.store(full + plane * 544 * 960 + p, tl.load(source + p) * 0.5)
    else:
        small = group >= first + second
        p = (group - first - tl.where(small, second, 0)) * block + lane
        w = tl.where(small, 240, 480)
        factor = tl.where(small, 4, 2)
        x = (p % w) * factor + tl.where(small, 1, 0)
        y = (p // w) * factor + tl.where(small, 1, 0)
        sample = source + y * 960 + x
        a = tl.load(sample).to(tl.float32)
        b = tl.load(sample + 1).to(tl.float32)
        c = tl.load(sample + 960).to(tl.float32)
        d = tl.load(sample + 961).to(tl.float32)
        top = tl.fma(0.5, a, 0.5 * b)
        bottom = tl.fma(0.5, c, 0.5 * d)
        # Preserve interpolate() rounding before the separate scale operation.
        value = tl.fma(0.5, top, 0.5 * bottom)
        scale = 0.5 if metric else tl.where(small, 0.125, 0.25)
        value = value.to(src.dtype.element_ty).to(tl.float32)
        dest = tl.where(small, quarter + plane * 136 * 240, half + plane * 272 * 480)
        tl.store(dest + p, value * scale)


def projection_levels(flow, metric0, metric1):
    block = 128
    dims = ((544, 960), (272, 480), (136, 240))
    flows = [flow.new_empty((2, 2, h, w)) for h, w in dims]
    metrics = [metric0.new_empty((2, 1, h, w)) for h, w in dims]
    groups = sum(h * w for h, w in dims) // block
    _projection_scales[(groups, 4)](
        flow, flow, *flows, block, False, num_warps=4, enable_fp_fusion=False
    )
    _projection_scales[(groups, 2)](
        metric0, metric1, *metrics, block, True, num_warps=4, enable_fp_fusion=False
    )
    return [(*f.chunk(2), *m.chunk(2)) for f, m in zip(flows, metrics)]
