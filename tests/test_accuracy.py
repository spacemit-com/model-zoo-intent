#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Gate public Intent responses against native Torch and request-order invariance.

References use the Laya export format: a nonempty list of named request/result
pairs. Raw logits require a separate ORT comparison; this test covers the public
backend, including tokenization and response decoding.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from spacemit_intent import IntentConfig, IntentEngine


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compare(actual, expected, path="result"):
    errors, maximum = [], 0.0
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or list(actual) != list(expected):
            return [f"{path}: field names/order differ"], maximum
        for key, value in expected.items():
            child_errors, difference = compare(actual[key], value, f"{path}.{key}")
            errors.extend(child_errors)
            maximum = max(maximum, difference)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [f"{path}: list shape differs"], maximum
        for index, value in enumerate(expected):
            child_errors, difference = compare(actual[index], value, f"{path}[{index}]")
            errors.extend(child_errors)
            maximum = max(maximum, difference)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if (not isinstance(actual, (int, float)) or isinstance(actual, bool)
                or not math.isfinite(actual) or not math.isfinite(expected)):
            return [f"{path}: invalid number"], maximum
        maximum = abs(actual - expected)
        # Preserve the original response gate, including the four-decimal output.
        tolerance = 0 if path.startswith("result.usage.") else 0.00100001
        if maximum > tolerance:
            errors.append(f"{path}: absolute error {maximum:.9g} exceeds {tolerance}")
    elif actual != expected or type(actual) is not type(expected):
        errors.append(f"{path}: label/type differs ({actual!r} != {expected!r})")
    return errors, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--provider", choices=("spacemit", "cpu"), default="spacemit")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--pad-multiple", type=int, default=0)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise ValueError("report must be a new file")
    cases = json.loads(args.references.read_text(encoding="utf-8"))
    if (not isinstance(cases, list) or not cases
            or len({case["name"] for case in cases}) != len(cases)):
        raise ValueError("references must contain nonempty, uniquely named cases")
    config = IntentConfig.preset("laya")
    config.model_dir, config.provider, config.num_threads = str(args.model_dir), args.provider, args.threads
    config.pad_multiple = args.pad_multiple
    engine = IntentEngine(config)
    forward, comparisons = {}, []
    for case in cases:
        result = engine.call(case["request"])
        forward[case["name"]] = result
        errors, maximum = compare(result, case["result"])
        comparisons.append({"name": case["name"], "passed": not errors,
                            "max_abs_error": maximum, "errors": errors, "result": result})
    history_changes = []
    for case in reversed(cases):
        if engine.call(case["request"]) != forward[case["name"]]:
            history_changes.append(case["name"])
    maps = Path("/proc/self/maps")
    library_names = ("libonnxruntime.so", "libspacemit_ep.so", "libspert.so", "libspine_tcm.so")
    libraries = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                        if any(name in line for name in library_names)}) if maps.exists() else []
    model_files = sorted(file for file in args.model_dir.iterdir()
                         if file.is_file() and file.suffix in (".onnx", ".data", ".json", ".bin"))
    passed = sum(case["passed"] for case in comparisons)
    report = {"passed": passed == len(cases) and not history_changes, "cases": len(cases),
              "torch_response_passes": passed, "request_order_exact": not history_changes,
              "history_changes": history_changes, "runtime": engine.get_runtime_version(),
              "provider": args.provider, "threads": args.threads,
              "model_directory": str(args.model_dir.resolve()),
              "model_files": {file.name: sha256(file) for file in model_files},
              "references_sha256": sha256(args.references),
              "libraries": {library: sha256(Path(library)) for library in libraries},
              "response_sha256": hashlib.sha256(json.dumps(forward, sort_keys=True,
                                                          allow_nan=False).encode()).hexdigest(),
              "max_abs_error": max(case["max_abs_error"] for case in comparisons),
              "comparisons": comparisons}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "comparisons"}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
