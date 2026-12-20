#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Validate native model/output errors with tiny ONNX fixtures and a real tokenizer."""

import argparse
import json
from pathlib import Path
import tempfile

import onnx
from onnx import TensorProto as T, helper as h

from spacemit_intent import IntentConfig, IntentEngine


def model(variant):
    inputs = [h.make_tensor_value_info(name, dtype, shape) for name, dtype, shape in (
        ("input_ids", T.INT64, ["B", "S"]), ("attention_mask", T.INT64, ["B", "S"]),
        ("marker_pos", T.INT64, ["B", "O"]), ("marker_mask", T.BOOL, ["B", "O"]), ("qtype", T.INT64, ["B"]),
    )]
    nodes = [h.make_node("Shape", ["marker_pos"], ["option_shape"]), h.make_node("Shape", ["qtype"], ["batch_shape"]),
             h.make_node("Concat", ["batch_shape", "two"], ["act_shape"], axis=0)]
    logits_name = "wrong_name" if variant == "name" else "logits"
    dtype = T.INT64 if variant == "dtype" else T.FLOAT
    fill = float("nan") if variant == "nan" else 0
    nodes += [h.make_node("ConstantOfShape", ["act_shape" if variant == "shape" else "option_shape"], [logits_name],
                          value=h.make_tensor("fill", dtype, [1], [fill])),
              h.make_node("ConstantOfShape", ["act_shape"], ["act_logits"])]
    outputs = [h.make_tensor_value_info(logits_name, dtype, ["B", "O"]),
               h.make_tensor_value_info("act_logits", T.FLOAT, ["B", 2])]
    graph = h.make_graph(nodes, "intent-contract", inputs, outputs, [h.make_tensor("two", T.INT64, [1], [2])])
    result = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    request = {"state": "hello", "questions": {"q": {
        "type": "choice", "instructions": "choose", "criteria": ["first", "second", "third"],
    }}}
    with tempfile.TemporaryDirectory(prefix="intent-contract-") as temporary:
        directory = Path(temporary)
        for filename in ("tokenizer.json", "tokenizer-chars.bin", "tokenizer-merges.bin"):
            (directory / filename).symlink_to((args.model_dir / filename).resolve())
        (directory / "config.json").write_text("{}", encoding="utf-8")
        config = IntentConfig.preset("laya")
        config.model_dir, config.provider, config.num_threads = str(directory), "cpu", 1
        for variant in ("good", "name", "dtype", "shape", "nan"):
            onnx.save_model(model(variant), directory / "model.onnx")
            try:
                engine = IntentEngine(config)
                result = engine.call(request)
            except RuntimeError:
                if variant == "good":
                    raise
                continue
            if variant != "good":
                raise AssertionError(f"invalid {variant} model was accepted")
            if result["answers"]["q"]["choice"] != "first":
                raise AssertionError("uniform logits must preserve option order")
            del engine
    print(json.dumps({"status": "PASS", "fixtures": ["good", "name", "dtype", "shape", "nan"]}))


if __name__ == "__main__":
    main()
