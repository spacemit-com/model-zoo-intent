#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline INT64 shape folding; emit the CPU placement required for exactness."""

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path
import shlex
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


LIMIT = 64
INTEGER_OPS = {"Shape", "Gather", "Add", "Sub", "Mul", "Div", "Unsqueeze", "Concat"}
MOVEMENT_OPS = {"Shape", "Gather", "GatherElements", "Slice", "Concat", "Split",
                "Reshape", "Squeeze", "Unsqueeze", "Transpose", "Identity", "Expand"}


def attributes(node):
    return {a.name: helper.get_attribute_value(a) for a in node.attribute}


def shape_dimensions(node, info):
    if node is None or node.domain or node.op_type != "Shape" or node.input[0] not in info:
        return None
    tensor_type = info[node.input[0]].type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    attr = attributes(node)
    return list(tensor_type.shape.dim)[slice(attr.get("start"), attr.get("end"))]


def shape_gather(node, constants, producers, info, symbolic=False):
    if node is None or node.domain or node.op_type != "Gather" or len(node.input) != 2:
        return None
    indices = constants.get(node.input[1])
    dims = shape_dimensions(producers.get(node.input[0]), info)
    if indices is None or dims is None or attributes(node).get("axis", 0) not in (0, -1):
        return None
    values = [d.dim_value if d.HasField("dim_value") else (d.dim_param or None) if symbolic else None for d in dims]
    try:
        selected = np.asarray(np.take(np.asarray(values, dtype=object), indices))
        return None if any(x is None for x in selected.flat) else selected
    except (ValueError, IndexError):
        return None


def small_integers(graph):
    overridable = {v.name for v in graph.input}
    return {t.name: numpy_helper.to_array(t) for t in graph.initializer
            if t.data_type == TensorProto.INT64 and t.data_location != TensorProto.EXTERNAL
            and t.name not in overridable and all(0 <= d <= LIMIT for d in t.dims)
            and np.prod(t.dims, dtype=np.int64) <= LIMIT}


def evaluate_integer(node, args):
    attr = attributes(node)
    try:
        if node.op_type in ("Add", "Sub", "Mul", "Div") and len(args) == 2:
            a, b = np.broadcast_arrays(*[x.astype(object) for x in args])
            if a.size > LIMIT:
                return None
            if node.op_type == "Add":
                return a + b
            if node.op_type == "Sub":
                return a - b
            if node.op_type == "Mul":
                return a * b
            if all(x >= 0 for x in a.flat) and all(y > 0 for y in b.flat):
                # Shape extents are nonnegative. Leave signed division to the
                # runtime, and never round large integers through float64.
                return np.asarray([x // y for x, y in zip(a.flat, b.flat)], dtype=object).reshape(a.shape)
        elif node.op_type == "Unsqueeze":
            axes = args[1].tolist() if len(args) > 1 else attr["axes"]
            return np.expand_dims(args[0], tuple(axes))
        elif node.op_type == "Concat":
            return np.concatenate(args, axis=attr["axis"])
        elif node.op_type == "Gather" and len(args) == 2:
            return np.take(args[0], args[1], axis=attr.get("axis", 0))
    except (ValueError, IndexError, TypeError, KeyError):
        pass
    return None


def fold_reshape_parameters(graph, constants, info):
    producers = {v: n for n in graph.node for v in n.output}
    consumers = Counter(x for n in graph.node for x in n.input)
    outputs = {v.name for v in graph.output}

    def vector(name):
        if name in constants and constants[name].ndim == 1:
            return constants[name].tolist()
        node = producers.get(name)
        if node is not None and not node.domain and node.op_type == "Unsqueeze":
            axes = constants.get(node.input[1]) if len(node.input) > 1 else np.asarray(attributes(node).get("axes", []))
            if axes is None or axes.tolist() not in ([0], [-1]):
                return None
            node = producers.get(node.input[0])
            value = shape_gather(node, constants, producers, info, symbolic=True)
            return value.reshape(-1).tolist() if value is not None and value.ndim == 0 else None
        value = shape_gather(node, constants, producers, info, symbolic=True)
        return value.tolist() if value is not None and value.ndim == 1 else None

    replacements = []
    for node in graph.node:
        if node.domain or node.op_type != "Reshape" or attributes(node).get("allowzero", 0) != 0:
            continue
        concat = producers.get(node.input[1])
        if (concat is None or concat.domain or concat.op_type != "Concat"
                or consumers[node.input[1]] != 1 or node.input[1] in outputs
                or attributes(concat).get("axis") != 0 or node.input[0] not in info):
            continue
        pieces = [vector(x) for x in concat.input]
        if any(x is None for x in pieces):
            continue
        target = [x for piece in pieces for x in piece]
        dims = info[node.input[0]].type.tensor_type.shape.dim
        valid = len(target) <= LIMIT
        for index, dim in enumerate(target):
            if isinstance(dim, str):
                if index >= len(dims) or dims[index].dim_param != dim:
                    valid = False
                    break
                target[index] = 0
        if not valid or target.count(-1) > 1 or any(x < -1 for x in target):
            continue
        graph.initializer.append(numpy_helper.from_array(np.asarray(target, dtype=np.int64), node.input[1]))
        replacements.append({"node": node.name, "output": node.input[1], "shape": target})
    removed = {r["output"] for r in replacements}
    keep = [n for n in graph.node if not any(x in removed for x in n.output)]
    del graph.node[:]
    graph.node.extend(keep)
    return replacements


def fold_shapes(model):
    """Return a new model. Never specialize symbolic dimensions to request values."""
    if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
           for n in model.graph.node for a in n.attribute):
        raise ValueError("control-flow subgraphs and implicit outer-scope captures are not supported")
    model = copy.deepcopy(model)
    folded = []
    for iteration in range(32):
        model = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True, data_prop=True)
        graph = model.graph
        info = {v.name: v for v in list(graph.input) + list(graph.value_info) + list(graph.output)}
        producers = {v: n for n in graph.node for v in n.output}
        constants = small_integers(graph)
        derived = {row["output"] for row in folded}
        keep, new = [], []
        for node in graph.node:
            value = shape_gather(node, constants, producers, info)
            if (value is None and not node.domain and any(x in derived for x in node.input)
                    and all(x in constants for x in node.input)):
                value = evaluate_integer(node, [constants[x] for x in node.input])
            if value is not None:
                value = np.asarray(value)
                if value.size > LIMIT or any(x < -(1 << 63) or x >= (1 << 63) for x in value.flat):
                    value = None
            if value is None or len(node.output) != 1:
                keep.append(node)
                continue
            value = value.astype(np.int64)
            new.append(numpy_helper.from_array(value, node.output[0]))
            constants[node.output[0]] = value
            derived.add(node.output[0])
            folded.append({"node": node.name, "op": node.op_type, "output": node.output[0],
                           "value": value.tolist(), "shape": list(value.shape)})
        del graph.node[:]
        graph.node.extend(keep)
        graph.initializer.extend(new)
        if not new:
            break
    else:
        raise ValueError("shape folding did not converge")
    reshapes = fold_reshape_parameters(graph, constants, info)
    removed = []
    while True:
        used = {x for n in graph.node for x in n.input} | {o.name for o in graph.output}
        keep = []
        for node in graph.node:
            dead = (not node.domain and node.op_type in INTEGER_OPS and node.output
                    and all(x not in used and x in info and info[x].type.tensor_type.elem_type == TensorProto.INT64
                            for x in node.output))
            if dead:
                removed.append(node.name)
            else:
                keep.append(node)
        if len(keep) == len(graph.node):
            break
        del graph.node[:]
        graph.node.extend(keep)
    return model, {"folded": folded, "reshapes": reshapes, "removed_dead_nodes": removed,
                   "remaining_nodes": len(graph.node), "counts": dict(Counter(r["op"] for r in folded))}


def cpu_boundaries(model, events):
    """Keep CPU arithmetic/reductions on CPU; graph rewrites can change partition scores."""
    nodes = {n.name: n for n in model.graph.node if n.name}
    if len(nodes) != sum(bool(n.name) for n in model.graph.node):
        raise ValueError("duplicate node names make the baseline provider mapping ambiguous")
    names = set()
    for event in events:
        args = event.get("args", {})
        if (event.get("cat") != "Node" or args.get("provider") != "CPUExecutionProvider"
                or not event.get("name", "").endswith("_kernel_time")):
            continue
        name = event["name"][:-len("_kernel_time")]
        if name in nodes and args.get("op_name") == nodes[name].op_type and nodes[name].op_type not in MOVEMENT_OPS:
            if any(c.isspace() or c == ";" for c in name):
                raise ValueError("CPU node name cannot be represented by the EP filter: " + name)
            names.add(name)
    if not names:
        raise ValueError("profile contains no matching CPU numerical nodes; verify model/profile provenance")
    return sorted(names)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-profile", type=Path, required=True,
                        help="ORT JSON profile of the accepted model/runtime")
    parser.add_argument("--symbolic", action="store_true",
                        help="Use ORT symbolic inference without auto-merge or rank guessing")
    args = parser.parse_args()
    source, output = args.model.resolve(), args.output.absolute()
    if output.parent.resolve() != source.parent:
        raise ValueError("write the derived model beside the source so external weight paths remain unchanged")
    report_path = output.with_suffix(".shape.json")
    env_path = output.with_suffix(".shape.env")
    if any(p.exists() for p in (output, report_path, env_path)):
        raise FileExistsError("refusing to overwrite model, report, or environment file")
    original = onnx.load(str(source), load_external_data=False)
    model = original
    if args.symbolic:
        from onnxruntime.tools.symbolic_shape_infer import SymbolicShapeInference
        materialized = onnx.load(str(source))
        # ORT writes a diagnostic model in cwd on incomplete inference. Keep it
        # in an owned temporary directory; all external data is already loaded.
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory(prefix=".shape-inference-", dir=output.parent) as temporary:
            try:
                os.chdir(temporary)
                model = SymbolicShapeInference.infer_shapes(materialized, auto_merge=False, guess_output_rank=False)
            finally:
                os.chdir(cwd)
        if ([n.SerializeToString() for n in model.graph.node] != [n.SerializeToString() for n in original.graph.node]
                or [t.name for t in model.graph.initializer] != [t.name for t in original.graph.initializer]):
            raise ValueError("symbolic inference changed nodes or initializer identities")
        del model.graph.initializer[:]
        model.graph.initializer.extend(original.graph.initializer)
        del materialized
    model, report = fold_shapes(model)
    originals = {t.name: t.SerializeToString() for t in original.graph.initializer}
    if any(t.name in originals and t.SerializeToString() != originals[t.name] for t in model.graph.initializer):
        raise ValueError("an original initializer changed")
    names = cpu_boundaries(model, json.loads(args.baseline_profile.read_text()))
    required_env = {"SPACEMIT_EP_DISABLE_OP_NAME_FILTER": ";".join(names)}
    onnx.save(model, str(output))
    report.update(source_sha256=sha256(source), model_sha256=sha256(output),
                  baseline_profile_sha256=sha256(args.baseline_profile), original_initializers_byte_identical=True,
                  required_environment=required_env, cpu_nodes=names,
                  acceptance="Unvalidated candidate: compare raw outputs before benchmarking or deployment")
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    env_path.write_text("# Required CPU placement; preserve existing filters and other runtime options.\n" +
                        "\n".join("export " + k + '=\"${' + k + ':+$' + k + ';}\"' + shlex.quote(v)
                                  for k, v in required_env.items()) + "\n")
    print(json.dumps({"model": str(output), "report": str(report_path), "environment": str(env_path),
                      "folded": len(report["folded"]), "reshapes": len(report["reshapes"]), "cpu_nodes": len(names)}))


if __name__ == "__main__":
    main()
