#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in real-model backend acceptance; no Torch accuracy gate or model download."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import time



def require(ok, message):
    if not ok:
        raise AssertionError(message)


def rejects(operation, exceptions=(ValueError, RuntimeError, TypeError)):
    try:
        operation()
    except exceptions:
        return
    raise AssertionError("invalid input was accepted")


def check_response(request, result):
    require(list(result["answers"]) == list(request["questions"]), "answer order differs")
    require(result["usage"]["input_tokens"] > 0 and result["usage"]["output_tokens"] == 0, "invalid usage")
    for key, question in request["questions"].items():
        answer = result["answers"][key]
        require(answer["type"] == question["type"], "answer type differs")
        for value in (answer["confidence"], answer["action"]["act_probability"]):
            require(math.isfinite(value) and 0 <= value <= 1, "invalid probability")
        if question["type"] == "noul":
            require(0 <= answer["noul"] <= 1, "invalid noul probability")
        else:
            probs = answer["probabilities"]
            require(all(math.isfinite(p) and 0 <= p <= 1 for p in probs.values()), "invalid option probability")
            require(abs(sum(probs.values()) - 1) <= 0.0033, "option probabilities do not sum to one")
            if question["type"] == "choice":
                require(list(probs) == list(question["criteria"]), "option order differs")
                require(answer["choice"] in question["criteria"], "invalid choice")
            else:
                require(0 <= answer["score"] <= len(question["criteria"]) - 1, "invalid score")


def response_difference(actual, expected):
    numeric = []
    choices = []
    for key, answer in expected["answers"].items():
        current = actual["answers"][key]
        if answer.get("choice") != current.get("choice"):
            choices.append(key)
        for field in ("confidence", "score", "noul"):
            if field in answer:
                numeric.append(abs(current[field] - answer[field]))
        numeric.append(abs(current["action"]["act_probability"] - answer["action"]["act_probability"]))
        for label, value in answer.get("probabilities", {}).items():
            numeric.append(abs(current["probabilities"][label] - value))
    return {"exact": actual == expected, "max_abs_difference": max(numeric), "changed_choices": choices,
            "response": actual}


def main():
    from spacemit_intent import IntentConfig, IntentEngine
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--provider", choices=("spacemit", "cpu"), default="spacemit")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--pad-multiple", type=int, default=0)
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()
    require(args.runs >= 1, "runs must be positive")
    rejects(lambda: IntentConfig.preset("missing"))
    for field, value in (("engine", "missing"), ("provider", "missing"), ("num_threads", 0), ("num_threads", 9),
                         ("pad_multiple", -1), ("pad_multiple", 1025)):
        invalid = IntentConfig()
        setattr(invalid, field, value)
        rejects(lambda: IntentEngine(invalid))
    missing = IntentConfig()
    missing.model_dir = str(Path(args.model_dir) / "__missing_model__")
    rejects(lambda: IntentEngine(missing))
    config = IntentConfig.preset("laya")
    config.model_dir, config.provider = args.model_dir, args.provider
    config.num_threads = args.threads
    config.pad_multiple = args.pad_multiple
    engine = IntentEngine(config)
    request = json.loads(args.request.read_text(encoding="utf-8"))
    for _ in range(2):
        expected = engine.call(request)
        check_response(request, expected)
    times = []
    for _ in range(args.runs):
        start = time.perf_counter()
        result = engine.call(request)
        times.append((time.perf_counter() - start) * 1000)
        require(result == expected, "repeated request changed output")
    for bad in ({}, {"state": "s", "questions": {}}, "not json", " " * 65537, [1, 2], {"state": float("nan")}):
        rejects(lambda: engine.call(bad))
    # Recompile shapes within the same system EP session; test all three question types.
    single = {"state": "你好", "questions": {"n": {"type": "noul", "instructions": "用户在打招呼吗？"}}}
    mixed = {"state": {"battery": 20}, "questions": {
        "c": {"type": "choice", "instructions": "下一步？", "criteria": ["charge", "wait", "continue"]},
        "s": {"type": "score", "instructions": "紧急程度", "criteria": ["low", "medium", "high", "critical"]},
        "n": {"type": "noul", "instructions": "需要充电？"},
    }}
    shape_returns = []
    for changed in (single, mixed, request, single, request):
        result = engine.call(changed)
        check_response(changed, result)
        if changed == request:
            # Numerical history dependence belongs to the installed runtime;
            # preserve it explicitly instead of making Torch accuracy a backend gate.
            shape_returns.append(response_difference(result, expected))
    current = engine.call(request)
    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent = list(pool.map(engine.call, [request, request]))
    require(concurrent == [current, current], "serialized concurrent calls changed output")
    maps = Path("/proc/self/maps")
    libraries = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                        if "libonnxruntime.so" in line or "libspacemit_ep.so" in line}) if maps.exists() else []
    exact_shapes = all(x["exact"] for x in shape_returns)
    print(json.dumps({"backend_status": "PASS", "numerical_status": "UNCHANGED" if exact_shapes else "SHAPE_DEPENDENT",
                      "runtime": engine.get_runtime_version(), "libraries": libraries,
                      "provider": args.provider, "num_threads": config.num_threads,
                      "cpu_fallback_threads": 1 if args.provider == "spacemit" else None,
                      "input_tokens": expected["usage"]["input_tokens"], "questions": len(request["questions"]),
                      "warmups": 2, "runs": args.runs, "median_call_ms": statistics.median(times),
                      "samples_ms": times,
                      "min_call_ms": min(times), "max_call_ms": max(times), "exact_repeat": True,
                      "dynamic_shapes": "RUN_OK", "exact_after_shape_change": exact_shapes,
                      "shape_return_comparisons": shape_returns, "response": expected}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
