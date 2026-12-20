#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 SpacemiT. All rights reserved.
# SPDX-License-Identifier: MIT
"""Semantic regressions for offline shape folding, independent of EP arithmetic."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from onnx.reference import ReferenceEvaluator

SPEC = importlib.util.spec_from_file_location(
    "fold_shapes", Path(__file__).resolve().parents[1] / "tools/fold_shape_dependencies.py"
)
FOLD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(FOLD)


def tensor(name, values):
    return nh.from_array(np.asarray(values, dtype=np.int64), name)


def model(nodes, inputs, outputs, initializers):
    result = h.make_model(h.make_graph(nodes, "shape_test", inputs, outputs, initializers),
                          opset_imports=[h.make_opsetid("", 15)])
    result.ir_version = 9
    return result


def reshape_model(allowzero=0, expose_shape=False):
    x = h.make_tensor_value_info("x", T.FLOAT, ["batch", 6])
    y = h.make_tensor_value_info("y", T.FLOAT, ["batch", 2, 3])
    nodes = [h.make_node("Shape", ["x"], ["s"], name="shape"),
             h.make_node("Gather", ["s", "index"], ["batch"], name="batch"),
             h.make_node("Unsqueeze", ["batch", "axes"], ["b"], name="unsqueeze"),
             h.make_node("Concat", ["b", "tail"], ["target"], axis=0, name="concat"),
             h.make_node("Reshape", ["x", "target"], ["y"], allowzero=allowzero, name="reshape")]
    outputs = [y] + ([h.make_tensor_value_info("target", T.INT64, [3])] if expose_shape else [])
    return model(nodes, [x], outputs, [tensor("index", 0), tensor("axes", [0]), tensor("tail", [2, 3])])


class ShapeFoldingTest(unittest.TestCase):
    def test_dynamic_reshape_preserves_bits_and_batch_history(self):
        original = reshape_model()
        folded, report = FOLD.fold_shapes(original)
        self.assertEqual(len(report["reshapes"]), 1)
        self.assertEqual(report["reshapes"][0]["shape"], [0, 2, 3])
        self.assertEqual([n.op_type for n in folded.graph.node], ["Reshape"])
        for batch in (1, 5, 2, 1):
            x = np.arange(batch * 6, dtype=np.float32).reshape(batch, 6)
            x.flat[0] = -0.0
            expected = ReferenceEvaluator(original).run(None, {"x": x})[0]
            actual = ReferenceEvaluator(folded).run(None, {"x": x})[0]
            self.assertEqual(actual.shape, (batch, 2, 3))
            self.assertEqual(expected.tobytes(), actual.tobytes())
        self.assertEqual(len(original.graph.node), 5, "caller model must remain unchanged")

    def test_shape_outputs_and_allowzero_are_not_rewritten(self):
        for original in (reshape_model(allowzero=1), reshape_model(expose_shape=True)):
            folded, report = FOLD.fold_shapes(original)
            self.assertFalse(report["reshapes"])
            for batch in (1, 3):
                feed = {"x": np.ones((batch, 6), dtype=np.float32)}
                before = ReferenceEvaluator(original).run(None, feed)
                after = ReferenceEvaluator(folded).run(None, feed)
                self.assertEqual([v.tobytes() for v in before], [v.tobytes() for v in after])

    def test_static_tail_folds_but_dynamic_dimension_and_override_do_not(self):
        x = h.make_tensor_value_info("x", T.FLOAT, ["batch", 64])
        nodes = [h.make_node("Shape", ["x"], ["s"], name="shape", start=-1),
                 h.make_node("Gather", ["s", "index"], ["width"], name="gather"),
                 h.make_node("Div", ["width", "divisor"], ["q"], name="divide"),
                 h.make_node("Unsqueeze", ["q", "axes"], ["out"], name="unsqueeze")]
        original = model(nodes, [x], [h.make_tensor_value_info("out", T.INT64, [1])],
                         [tensor("index", -1), tensor("divisor", 3), tensor("axes", [0])])
        folded, report = FOLD.fold_shapes(original)
        self.assertEqual(report["counts"], {"Gather": 1, "Div": 1, "Unsqueeze": 1})
        self.assertFalse(folded.graph.node)
        for batch in (1, 7):
            feed = {"x": np.ones((batch, 64), dtype=np.float32)}
            self.assertEqual(ReferenceEvaluator(original).run(None, feed)[0].tobytes(),
                             ReferenceEvaluator(folded).run(None, feed)[0].tobytes())
        del original.graph.node[0].attribute[:]
        original.graph.input.append(h.make_tensor_value_info("index", T.INT64, []))
        _, report = FOLD.fold_shapes(original)
        self.assertFalse(report["folded"], "an overridable initializer is not a constant")

    def test_integer_division_does_not_use_float_rounding(self):
        node = h.make_node("Div", ["a", "b"], ["y"])
        result = FOLD.evaluate_integer(node, [np.asarray((1 << 63) - 1, dtype=np.int64), np.asarray(3, dtype=np.int64)])
        self.assertEqual(int(result), 3074457345618258602)
        self.assertIsNone(FOLD.evaluate_integer(node, [np.asarray(4), np.asarray(0)]))
        self.assertIsNone(FOLD.evaluate_integer(node, [np.asarray(64), np.asarray(-3)]))

    def test_cpu_numerical_boundaries_survive_layout_rewrites(self):
        m = reshape_model()
        m.graph.node.append(h.make_node("Softmax", ["y"], ["prob"], name="softmax"))
        events = [{"cat": "Node", "name": name + "_kernel_time",
                   "args": {"provider": "CPUExecutionProvider", "op_name": op}}
                  for name, op in (("shape", "Shape"), ("reshape", "Reshape"), ("softmax", "Softmax"))]
        self.assertEqual(FOLD.cpu_boundaries(m, events), ["softmax"])
        with self.assertRaises(ValueError):
            FOLD.cpu_boundaries(m, [])

    def test_control_flow_captures_cannot_be_pruned_as_unused(self):
        m = reshape_model()
        branch = h.make_graph([h.make_node("Identity", ["target"], ["captured"])], "branch", [],
                              [h.make_tensor_value_info("captured", T.INT64, [3])])
        m.graph.node.append(h.make_node("If", ["condition"], ["branch_out"],
                                        then_branch=branch, else_branch=branch))
        with self.assertRaisesRegex(ValueError, "outer-scope"):
            FOLD.fold_shapes(m)


if __name__ == "__main__":
    unittest.main()
