"""Dense, single-head GMFlow attention after folding the two linear projections."""

from functools import lru_cache

import torch

if __package__:
    from .phaseB_fa2 import (
        can_run_folded,
        can_run_ragged_layout,
        folded_ragged_layout,
        folded_uniform,
    )
else:
    from phaseB_fa2 import (
        can_run_folded,
        can_run_ragged_layout,
        folded_ragged_layout,
        folded_uniform,
    )


@lru_cache(maxsize=1)
def _load_triton_folded():
    import triton
    import triton.language as tl

    @triton.jit
    def _accumulate(
        q,
        keys,
        maximum,
        denominator,
        acc,
        rows,
        cols,
        channels,
        stride: tl.constexpr,
        h: tl.constexpr,
        w: tl.constexpr,
        shift: tl.constexpr,
        last_y,
        last_x,
        tail: tl.constexpr,
        first: tl.constexpr,
    ):
        ptr = keys + cols[:, None] * stride + channels[None, :]
        if tail:
            k = tl.load(ptr, cols[:, None] < h * w, 0)
        else:
            k = tl.load(ptr)
        scores = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        if shift:
            iy = last_y & (rows // w >= h - h // 2)
            ix = last_x & (rows % w >= w - w // 2)
            jy = last_y & (cols // w >= h - h // 2)
            jx = last_x & (cols % w >= w - w // 2)
            different = (iy[:, None] != jy[None, :]) | (ix[:, None] != jx[None, :])
            scores += tl.where(different, -144.26950408889634, 0.0)
        if tail:
            scores = tl.where(cols[None, :] < h * w, scores, -float("inf"))
        if first:
            maximum2 = tl.max(scores, 1)
            p = tl.exp2(scores - maximum2[:, None])
            return maximum2, tl.sum(p, 1), tl.dot(p.to(tl.float16), k)
        maximum2 = tl.maximum(maximum, tl.max(scores, 1))
        p = tl.exp2(scores - maximum2[:, None])
        alpha = tl.exp2(maximum - maximum2)
        return (
            maximum2,
            denominator * alpha + tl.sum(p, 1),
            tl.dot(p.to(tl.float16), k, acc * alpha[:, None]),
        )

    @triton.jit
    def _attend(
        q,
        keys,
        i,
        c,
        sk: tl.constexpr,
        splits: tl.constexpr,
        window_idx,
        length: tl.constexpr,
        h: tl.constexpr,
        w: tl.constexpr,
        shift: tl.constexpr,
        m: tl.constexpr,
        n: tl.constexpr,
        paired_shift: tl.constexpr,
    ):
        maximum = tl.full((m,), -float("inf"), tl.float32)
        denominator = tl.full((m,), 0.0, tl.float32)
        acc = tl.full((m, 128), 0.0, tl.float32)
        last_y = window_idx // splits == splits - 1
        last_x = window_idx % splits == splits - 1
        j = tl.arange(0, n)
        initialize_first: tl.constexpr = paired_shift and length >= n
        if initialize_first:
            # Initialize from the first tile without rescaling an empty accumulator.
            maximum, denominator, acc = _accumulate(
                q,
                keys,
                maximum,
                denominator,
                acc,
                i,
                j,
                c,
                sk,
                h,
                w,
                shift,
                last_y,
                last_x,
                False,
                True,
            )
        for tile in range(1 if initialize_first else 0, length // n):
            maximum, denominator, acc = _accumulate(
                q,
                keys,
                maximum,
                denominator,
                acc,
                i,
                tile * n + j,
                c,
                sk,
                h,
                w,
                shift,
                last_y,
                last_x,
                False,
                False,
            )
        if length % n:
            maximum, denominator, acc = _accumulate(
                q,
                keys,
                maximum,
                denominator,
                acc,
                i,
                (length // n) * n + j,
                c,
                sk,
                h,
                w,
                shift,
                last_y,
                last_x,
                True,
                False,
            )
        value = (acc / denominator[:, None]).to(tl.float16)
        return value

    @triton.jit
    def _project_tokens(x, weights, channels, packed: tl.constexpr):
        w = tl.load(weights + channels[:, None] * 128 + channels[None, :])
        if packed:
            return tl.dot(x, w).to(tl.float16)
        return tl.dot(x, tl.trans(w)).to(tl.float16)

    @triton.jit
    def _window(
        Q,
        K,
        Out,
        Updated,
        QWeight,
        Merge,
        Scale,
        Bias,
        Cross,
        packed: tl.constexpr,
        bq: tl.constexpr,
        bk: tl.constexpr,
        sq: tl.constexpr,
        sk: tl.constexpr,
        splits: tl.constexpr,
        h: tl.constexpr,
        w: tl.constexpr,
        shift: tl.constexpr,
        cross: tl.constexpr,
        eps: tl.constexpr,
        m: tl.constexpr,
        n: tl.constexpr,
        paired: tl.constexpr,
    ):
        wi = tl.program_id(1)
        if paired and shift:
            # Adjacent work groups reuse the same window from opposite streams.
            streams_per_window = tl.num_programs(1) // (splits * splits)
            wi = wi // streams_per_window + (wi % streams_per_window) * splits * splits
        stream = wi // (splits * splits)
        window_idx = wi % (splits * splits)
        streams = tl.num_programs(1) // (splits * splits)
        target = (stream + streams // 2) % streams if cross else stream
        length: tl.constexpr = h * w
        i = tl.program_id(0) * m + tl.arange(0, m)
        c = tl.arange(0, 128)
        valid = i[:, None] < length
        src = tl.load(
            Q + stream * bq + (window_idx * length + i[:, None]) * sq + c[None, :],
            valid,
            0,
        )
        if cross:
            q = src
        else:
            q = _project_tokens(src, QWeight, c, packed)
        keys = K + target * bk + window_idx * length * sk
        value = _attend(
            q,
            keys,
            i,
            c,
            sk,
            splits,
            window_idx,
            length,
            h,
            w,
            shift,
            m,
            n,
            paired and shift,
        )
        addr = (wi * length + i[:, None]) * 128 + c[None, :]
        if not cross:
            merged = _project_tokens(value, Merge, c, packed).to(tl.float32)
            centered = merged - tl.sum(merged, 1)[:, None] * (1.0 / 128.0)
            variance = tl.sum(centered * centered, 1) * (1.0 / 128.0)
            norm = (
                centered * tl.rsqrt(variance[:, None] + eps) * tl.load(Scale + c)[None, :]
                + tl.load(Bias + c)[None, :]
            ).to(tl.float16)
            updated = (norm + src).to(tl.float16)
            tl.store(Updated + addr, updated, valid)
            value = _project_tokens(updated, Cross, c, packed)
        if paired:
            other = (stream + streams // 2) % streams
            keys = K + other * bk + window_idx * length * sk
            value = _attend(
                value,
                keys,
                i,
                c,
                sk,
                splits,
                window_idx,
                length,
                h,
                w,
                shift,
                m,
                n,
                paired and shift,
            )
        tl.store(Out + addr, value, valid)

    @triton.jit
    def _accumulate_unmasked(
        q,
        keys,
        maximum,
        denominator,
        acc,
        cols,
        channels,
        stride: tl.constexpr,
        length,
        tail: tl.constexpr,
        first: tl.constexpr,
    ):
        ptr = keys + cols[:, None] * stride + channels[None, :]
        if tail:
            k = tl.load(ptr, cols[:, None] < length, 0)
        else:
            k = tl.load(ptr)
        scores = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        if tail:
            scores = tl.where(cols[None, :] < length, scores, -float("inf"))
        if first:
            maximum2 = tl.max(scores, 1)
            p = tl.exp2(scores - maximum2[:, None])
            return maximum2, tl.sum(p, 1), tl.dot(p.to(tl.float16), k)
        maximum2 = tl.maximum(maximum, tl.max(scores, 1))
        p = tl.exp2(scores - maximum2[:, None])
        alpha = tl.exp2(maximum - maximum2)
        return (
            maximum2,
            denominator * alpha + tl.sum(p, 1),
            tl.dot(p.to(tl.float16), k, acc * alpha[:, None]),
        )

    @triton.jit
    def _attend_ragged(
        q,
        keys,
        c,
        sk: tl.constexpr,
        length,
        m: tl.constexpr,
        n: tl.constexpr,
        split_tail: tl.constexpr,
    ):
        j = tl.arange(0, n)
        maximum = tl.full((m,), -float("inf"), tl.float32)
        denominator = tl.full((m,), 0.0, tl.float32)
        acc = tl.full((m, 128), 0.0, tl.float32)
        if split_tail:
            full_tiles = length // n
            for tile in range(0, full_tiles):
                maximum, denominator, acc = _accumulate_unmasked(
                    q, keys, maximum, denominator, acc, tile * n + j, c, sk, length, False, False
                )
            if length > full_tiles * n:
                maximum, denominator, acc = _accumulate_unmasked(
                    q, keys, maximum, denominator, acc, full_tiles * n + j, c, sk, length, True, False
                )
        else:
            for tile in range(0, tl.cdiv(length, n)):
                maximum, denominator, acc = _accumulate_unmasked(
                    q, keys, maximum, denominator, acc, tile * n + j, c, sk, length, True, False
                )
        return (acc / denominator[:, None]).to(tl.float16)

    @triton.jit
    def _window_ragged(
        Q,
        K,
        Out,
        Updated,
        Meta,
        QWeight,
        Merge,
        Scale,
        Bias,
        Cross,
        packed: tl.constexpr,
        bq: tl.constexpr,
        bk: tl.constexpr,
        bo: tl.constexpr,
        sq: tl.constexpr,
        sk: tl.constexpr,
        streams: tl.constexpr,
        num_tiles: tl.constexpr,
        cross: tl.constexpr,
        eps: tl.constexpr,
        m: tl.constexpr,
        n: tl.constexpr,
        paired: tl.constexpr,
        split_tail: tl.constexpr,
    ):
        tid = tl.program_id(0)
        tile_idx = tid // streams
        s_idx = tid % streams
        if streams == 4:
            # Pair opposite cross-attending streams (0,2) and (1,3) on adjacent CTAs.
            stream = (s_idx & 1) * 2 + (s_idx >> 1)
        else:
            stream = s_idx
        target = (stream + streams // 2) % streams if cross else stream
        off = tl.load(Meta + tile_idx)
        length = tl.load(Meta + num_tiles + tile_idx)
        row0 = tl.load(Meta + 2 * num_tiles + tile_idx)
        i = row0 + tl.arange(0, m)
        c = tl.arange(0, 128)
        valid = i[:, None] < length
        src = tl.load(
            Q + stream * bq + (off + i[:, None]) * sq + c[None, :], valid, 0
        )
        if cross:
            q = src
        else:
            q = _project_tokens(src, QWeight, c, packed)
        keys = K + target * bk + off * sk
        value = _attend_ragged(q, keys, c, sk, length, m, n, split_tail)
        addr = stream * bo + (off + i[:, None]) * 128 + c[None, :]
        if not cross:
            merged = _project_tokens(value, Merge, c, packed).to(tl.float32)
            centered = merged - tl.sum(merged, 1)[:, None] * (1.0 / 128.0)
            variance = tl.sum(centered * centered, 1) * (1.0 / 128.0)
            norm = (
                centered * tl.rsqrt(variance[:, None] + eps) * tl.load(Scale + c)[None, :]
                + tl.load(Bias + c)[None, :]
            ).to(tl.float16)
            updated = (norm + src).to(tl.float16)
            tl.store(Updated + addr, updated, valid)
            value = _project_tokens(updated, Cross, c, packed)
        if paired:
            other = (stream + streams // 2) % streams
            keys = K + other * bk + off * sk
            value = _attend_ragged(value, keys, c, sk, length, m, n, split_tail)
        tl.store(Out + addr, value, valid)

    return triton, _window, _window_ragged


def window(query, target, layout, block, *, cross, paired=False):
    sa, ca = block.self_attn, block.cross_attn_ffn
    shift = ca.with_shift if cross else sa.with_shift
    if (
        not shift
        and can_run_folded(query, target, block, cross=cross)
        and layout.splits * layout.splits * layout.wh * layout.ww == query.shape[1]
    ):
        return folded_uniform(query, target, layout, block, cross=cross, paired=paired)
    triton, _window, _ = _load_triton_folded()
    s, h, w = layout.splits, layout.wh, layout.ww
    m = 128
    n = 128 if s == 8 and not shift else 64
    warps = 4 if cross and shift and s == 8 and query.shape[0] == 4 else 8
    packed = hasattr(block, "self_query_t") and not cross
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    u = out if cross else torch.empty_like(out)
    _window[(triton.cdiv(h * w, m), query.shape[0] * s * s)](
        query,
        target,
        out,
        u,
        block.self_query_t if packed else sa.q_proj.weight,
        block.self_merge_t if packed else sa.merge.weight,
        sa.norm1.weight,
        sa.norm1.bias,
        block.cross_query_t if packed else ca.q_proj.weight,
        packed,
        query.stride(0),
        target.stride(0),
        query.stride(1),
        target.stride(1),
        s,
        h,
        w,
        shift,
        cross,
        sa.norm1.eps,
        m,
        n,
        paired,
        num_warps=warps,
        num_stages=2,
    )
    return out if cross else (u, out)


def _launch_ragged(
    query, target, out, u, meta, block, *, cross, paired, m, n, warps, stages, split_tail
):
    _, _, _window_ragged = _load_triton_folded()
    sa, ca = block.self_attn, block.cross_attn_ffn
    packed = hasattr(block, "self_query_t") and not cross
    streams = query.shape[0]
    num_tiles = meta.shape[1]
    _window_ragged[(num_tiles * streams,)](
        query,
        target,
        out,
        u,
        meta,
        block.self_query_t if packed else sa.q_proj.weight,
        block.self_merge_t if packed else sa.merge.weight,
        sa.norm1.weight,
        sa.norm1.bias,
        block.cross_query_t if packed else ca.q_proj.weight,
        packed,
        query.stride(0),
        target.stride(0),
        out.stride(0),
        query.stride(1),
        target.stride(1),
        streams,
        num_tiles,
        cross,
        sa.norm1.eps,
        m,
        n,
        paired,
        split_tail,
        num_warps=warps,
        num_stages=stages,
    )


def window_shifted(
    query, target, layout, block, *, cross, paired=False, split_small=False, split_tail=True
):
    """Unmasked contiguous sub-window attention for shifted Swin blocks."""
    if can_run_ragged_layout(query, target, layout, block, cross=cross):
        return folded_ragged_layout(query, target, layout, block, cross=cross, paired=paired)
    out = torch.empty_like(query, memory_format=torch.contiguous_format)
    u = out if cross else torch.empty_like(out)
    s = layout.splits
    if split_small and layout.subwin_large_128 is not None:
        large_n = 128 if s == 8 else 64
        _launch_ragged(
            query,
            target,
            out,
            u,
            layout.subwin_large_128,
            block,
            cross=cross,
            paired=paired,
            m=128,
            n=large_n,
            warps=8,
            stages=2,
            split_tail=split_tail,
        )
        _launch_ragged(
            query,
            target,
            out,
            u,
            layout.subwin_small_64,
            block,
            cross=cross,
            paired=paired,
            m=64,
            n=64,
            warps=8,
            stages=2,
            split_tail=False,
        )
    else:
        n = 128 if s == 8 else 64
        _launch_ragged(
            query,
            target,
            out,
            u,
            layout.subwin_tiles_128,
            block,
            cross=cross,
            paired=paired,
            m=128,
            n=n,
            warps=8,
            stages=2,
            split_tail=split_tail,
        )
    return out if cross else (u, out)
