"""Build the native GridNet graph at 1920 x 1088 from its folded FP16 export."""

from collections import Counter
from copy import deepcopy

import numpy as np
import onnx
from onnx import helper, numpy_helper


def _region(side, size):
    # Each entry gives (subpixel phase, coarse offset), slice, kernel origin, padding.
    if side == "mid":
        return [(1, 0), (0, 1)], (0, size), -1, 1
    if side == "lo":
        return [(0, 0)], (0, 2), 0, 0
    return [(1, 0)], (size - 2, size), -1, 0


def _edge_kernel(expand, expand_bias, last, last_bias, vertical, horizontal):
    # Compose the low-resolution expand -> shuffle -> RGB convolution. The RGB
    # convolution sees zero outside the image, including zero expansion bias.
    y_phases, _, y_origin, _ = _region(vertical, 544)
    x_phases, _, x_origin, _ = _region(horizontal, 960)
    height = 2 * len(y_phases)
    width = 2 * len(x_phases)
    weight = np.zeros((3, len(y_phases), len(x_phases), 64, height, width))
    bias = np.broadcast_to(last_bias[:, None, None], weight.shape[:3]).copy()
    for iy, (py, coarse_y) in enumerate(y_phases):
        for ix, (px, coarse_x) in enumerate(x_phases):
            for ky in range(3):
                if (vertical, ky) in (("lo", 0), ("hi", 2)):
                    continue
                dy, fy = divmod(py + ky - 1, 2)
                for kx in range(3):
                    if (horizontal, kx) in (("lo", 0), ("hi", 2)):
                        continue
                    dx, fx = divmod(px + kx - 1, 2)
                    rgb = last[:, :, ky, kx]
                    block = np.einsum(
                        "of,fcij->ocij", rgb, expand[:, fy, fx], optimize=True
                    )
                    bias[:, iy, ix] += rgb @ expand_bias[:, fy, fx]
                    for j in range(3):
                        y = coarse_y + dy + j - 1 - y_origin
                        if 0 <= y < height:
                            for k in range(3):
                                x = coarse_x + dx + k - 1 - x_origin
                                if 0 <= x < width:
                                    weight[:, iy, ix, :, y, x] += block[:, :, j, k]
    return weight.reshape(-1, 64, height, width).astype(
        np.float16
    ), bias.ravel().astype(np.float16)


def _interior_kernel(weight, bias):
    # Pixels 2*p+1 and 2*p+2 use the same four coarse positions. Keep the
    # original already-rounded weights and change only their phase and placement.
    full = weight.reshape(3, 2, 2, 64, 5, 5)
    compact = np.empty((3, 2, 2, 64, 4, 4), dtype=np.float16)
    for y in range(2):
        for x in range(2):
            phase = full[:, y, x]
            active = phase[:, :, y : y + 4, x : x + 4]
            if np.count_nonzero(phase) != np.count_nonzero(active):
                raise ValueError(
                    "The folded tail has nonzero taps outside its expected support"
                )
            compact[:, 1 - y, 1 - x] = active
    return compact.reshape(12, 64, 4, 4), bias.reshape(3, 2, 2)[:, ::-1, ::-1].reshape(
        -1
    )


def _replace_tail(graph):
    shapes = [
        tuple(d.dim_value for d in item.type.tensor_type.shape.dim)
        for item in graph.input
    ]
    if shapes != [
        (1, 12, 544, 960),
        (1, 128, 544, 960),
        (1, 256, 272, 480),
        (1, 384, 136, 240),
    ]:
        raise ValueError("Expected the 1920 x 1088 native GridNet export")
    weights = {value.name: numpy_helper.to_array(value) for value in graph.initializer}

    def weight(name):
        return weights["residual_model_tail." + name]

    expand = weight("expand.0.weight").astype(np.float64).reshape(64, 2, 2, 64, 3, 3)
    expand_bias = weight("expand.0.bias").astype(np.float64).reshape(64, 2, 2)
    last = weight("last.weight").astype(np.float64)
    last_bias = weight("last.bias").astype(np.float64)
    interior = _interior_kernel(weight("composed.weight"), weight("composed.bias"))
    begin = next(
        i
        for i, n in enumerate(graph.node)
        if n.name == "/residual_model_tail/composed/Conv"
    )
    if any(
        not node.name.startswith("/residual_model_tail/") for node in graph.node[begin:]
    ):
        raise ValueError("The folded RGB tail must be the final subgraph")
    source = graph.node[begin].input[0]
    del graph.node[begin:]

    def node(kind, inputs, name, **attributes):
        graph.node.append(
            helper.make_node(kind, inputs, [name], name=name, **attributes)
        )
        return name

    def initializer(name, data):
        graph.initializer.append(numpy_helper.from_array(np.asarray(data), name))
        return name

    rows = []
    for vertical in ("lo", "mid", "hi"):
        row = []
        for horizontal in ("lo", "mid", "hi"):
            key = f"tail_{vertical}_{horizontal}"
            yp, (y0, y1), _, py = _region(vertical, 544)
            xp, (x0, x1), _, px = _region(horizontal, 960)
            src = source
            if vertical == horizontal == "mid":
                kernel, bias = interior
            else:
                src = node(
                    "Slice",
                    [
                        src,
                        initializer(key + "_start", [y0, x0]),
                        initializer(key + "_end", [y1, x1]),
                        initializer(key + "_axes", [2, 3]),
                    ],
                    key + "_slice",
                )
                kernel, bias = _edge_kernel(
                    expand, expand_bias, last, last_bias, vertical, horizontal
                )
            value = node(
                "Conv",
                [
                    src,
                    initializer(key + "_weight", kernel),
                    initializer(key + "_bias", bias),
                ],
                key + "_conv",
                pads=[py, px, py, px],
                kernel_shape=list(kernel.shape[-2:]),
            )
            if len(yp) == len(xp) == 2:
                value = node(
                    "DepthToSpace", [value], key + "_rgb", blocksize=2, mode="CRD"
                )
            elif len(yp) * len(xp) == 2:
                h, w = (
                    (543 if vertical == "mid" else 1),
                    (959 if horizontal == "mid" else 1),
                )
                value = node(
                    "Reshape",
                    [value, initializer(key + "_six", [1, 3, len(yp), len(xp), h, w])],
                    key + "_sixd",
                )
                value = node(
                    "Transpose", [value], key + "_transpose", perm=[0, 1, 4, 2, 5, 3]
                )
                value = node(
                    "Reshape",
                    [
                        value,
                        initializer(key + "_four", [1, 3, h * len(yp), w * len(xp)]),
                    ],
                    key + "_rgb",
                )
            row.append(value)
        rows.append(node("Concat", row, "tail_row_" + vertical, axis=3))
    node("Concat", rows, graph.output[0].name, axis=2)
    used = {name for op in graph.node for name in op.input}
    retained = [v for v in graph.initializer if v.name in used]
    del graph.initializer[:]
    graph.initializer.extend(retained)
    del graph.value_info[:]


def _join_branches(graph):
    # Conv(a, W1) + Conv(b, W2) = Conv(concat(a,b), concat(W1,W2)).
    # A third summand, when present, is the unmodified residual connection.
    weights = {v.name: numpy_helper.to_array(v) for v in graph.initializer}
    parent = {name: n for n in graph.node for name in n.output}
    uses = Counter(name for n in graph.node for name in n.input)
    replacements, removed = {}, set()

    def single_conv(name):
        op = parent.get(name)
        return (
            op is not None
            and op.op_type == "Conv"
            and uses[name] == 1
            and len(op.input) == 3
            and weights[op.input[1]].shape[-2:] == (3, 3)
            and all(a.name != "group" or a.i == 1 for a in op.attribute)
        )

    for add in reversed(graph.node):
        if add.op_type != "Add" or add.name in removed:
            continue
        leaves, inner = [], []
        for name in add.input:
            op = parent.get(name)
            if op is not None and op.op_type == "Add" and uses[name] == 1:
                inner.append(op)
                leaves.extend(op.input)
            else:
                leaves.append(name)
        convs = [parent[name] for name in leaves if single_conv(name)]
        if len(convs) != 2:
            continue
        left, right = convs
        if sorted(a.SerializeToString() for a in left.attribute) != sorted(
            a.SerializeToString() for a in right.attribute
        ):
            continue
        kernels = [weights[c.input[1]] for c in convs]
        if kernels[0].shape[0] != kernels[1].shape[0]:
            continue
        key = add.name + "/joined"
        bias = sum(weights[c.input[2]].astype(np.float64) for c in convs).astype(
            kernels[0].dtype
        )
        graph.initializer.extend(
            [
                numpy_helper.from_array(np.concatenate(kernels, axis=1), key + "w"),
                numpy_helper.from_array(bias, key + "b"),
            ]
        )
        skip = [v for v in leaves if v not in (left.output[0], right.output[0])]
        if len(skip) > 1:
            raise ValueError("Unexpected residual branch count")
        conv = deepcopy(left)
        conv.name = key + "Conv"
        del conv.input[:]
        conv.input.extend([key + "input", key + "w", key + "b"])
        conv.output[0] = key + "sum" if skip else add.output[0]
        nodes = [
            helper.make_node(
                "Concat",
                [c.input[0] for c in convs],
                [key + "input"],
                axis=1,
                name=key + "Concat",
            ),
            conv,
        ]
        if skip:
            nodes.append(
                helper.make_node(
                    "Add", [key + "sum", skip[0]], list(add.output), name=key + "Skip"
                )
            )
        replacements[add.name] = nodes
        removed.update(n.name for n in [*convs, *inner])
    result = [
        new
        for op in graph.node
        if op.name not in removed
        for new in replacements.get(op.name, [op])
    ]
    del graph.node[:]
    graph.node.extend(result)


def optimize_native_grid(model):
    """Apply the native GridNet rewrites before TensorRT tactic selection."""
    _replace_tail(model.graph)
    _join_branches(model.graph)
    onnx.checker.check_model(model)
    return model
