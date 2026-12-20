#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Compare a benchmark run with repeat measurements: 0 pass, 1 regression, 2 invalid."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

from benchmark import EP_PREFIX, SCHEMA_VERSION, nearest_rank

KEYS = ("concurrency", "runs", "questions", "sequence_length", "warmup_requests")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, *, positive=False):
    return (type(value) in (float, int) and math.isfinite(value)
            and (value > 0 if positive else value >= 0))


def scenario_metrics(item):
    scenario, metrics = item["scenario"], item["metrics"]
    key = tuple(scenario[name] for name in KEYS)
    concurrency, runs, questions, length, warmup = key
    require(type(runs) is int and runs > 0 and type(concurrency) is int
            and 1 <= concurrency <= min(32, runs) and type(questions) is int
            and 1 <= questions <= 8 and length in ("short", "medium", "long")
            and type(warmup) is int and warmup >= 0, "invalid scenario configuration")
    require(len(item["warmup"]) == warmup and all(set(x) == {"ms"} and number(x["ms"], positive=True)
            for x in item["warmup"]), "incomplete or failed warm-up")
    outcomes = item["outcomes"]
    require(isinstance(outcomes, list) and len(outcomes) == runs, "incomplete timed requests")
    samples = []
    for outcome in outcomes:
        if set(outcome) == {"ms"} and number(outcome["ms"], positive=True):
            samples.append(outcome["ms"])
        else:
            require(set(outcome) == {"error"} and isinstance(outcome["error"], str)
                    and outcome["error"], "invalid request outcome")
    samples.sort()
    errors = runs - len(samples)
    wall = metrics["wall_s"]
    require(number(wall, positive=True), "missing or invalid wall time")
    expected = {"successful": len(samples), "errors": errors, "qps": len(samples) / wall,
                "error_rate": errors / runs, "p50_ms": median(samples) if samples else None,
                "p95_ms": nearest_rank(samples, 95) if samples else None,
                "p99_ms": nearest_rank(samples, 99) if samples else None}
    for field, value in expected.items():
        actual = metrics[field]
        valid = actual is None if value is None else number(actual) and math.isclose(actual, value)
        require(valid, f"missing or inconsistent metric: {field}")
    return key, expected


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def run_data(run):
    require(type(run["schema_version"]) is int and run["schema_version"] == SCHEMA_VERSION
            and run["kind"] == "intent-benchmark-run", "unsupported run format")
    require(isinstance(run.get("run_id"), str) and bool(run["run_id"].strip()), "missing run_id")
    require(run["status"] in ("ok", "failed"), "invalid run status")
    environment, config = run["environment"], run["config"]
    for field in ("machine", "host", "kernel", "python"):
        require(isinstance(environment[field], str) and environment[field], f"missing {field}")
    affinity = environment["cpu_affinity"]
    require(isinstance(affinity, list) and affinity and all(type(i) is int and i >= 0 for i in affinity),
            "missing CPU affinity")
    require(bool(config["runtime"]) and "unknown" not in config["runtime"], "missing runtime version")
    require(isinstance(config["runtime_libraries"], dict) and config["runtime_libraries"]
            and all(digest(value) for value in config["runtime_libraries"].values()),
            "missing runtime library identities")
    require(config["backend"] in ("laya", "kev") and config["provider"] in ("cpu", "spacemit"),
            "invalid backend/provider")
    if config["backend"] == "kev":
        require(config["provider"] == "cpu" and digest(config["server_sha256"])
                and config["server_threads"] == "runtime-default", "missing Kev server identity")
        argv = config.get("server_argv")
        require(isinstance(argv, list)
                and all(isinstance(arg, str) and arg and "\0" not in arg for arg in argv),
                "missing or invalid Kev server_argv")
        for flag in ("--model", "--port"):
            require(argv.count(flag) == 1, f"missing or repeated {flag} in Kev server_argv")
            argument_index = argv.index(flag) + 1
            require(argv[argument_index:argument_index + 1] == ["<dynamic>"],
                    f"invalid {flag} value in Kev server_argv")
        # Statically linked inference libraries produce an empty map, not a missing field.
        libraries = config.get("server_libraries")
        require(isinstance(libraries, dict)
                and all(isinstance(path, str) and Path(path).is_absolute() and digest(value)
                        for path, value in libraries.items()), "missing or invalid Kev server_libraries")
    else:
        require(type(config["sdk_threads"]) is int and 1 <= config["sdk_threads"] <= 8,
                "missing Laya thread configuration")
        if config["provider"] == "spacemit":
            ep = config.get("ep_environment")
            require(isinstance(ep, dict) and "SPACEMIT_EP_INTRA_THREAD_NUM" in ep
                    and all(isinstance(key, str) and key.startswith(EP_PREFIX) and isinstance(value, str)
                            for key, value in ep.items()), "missing or invalid Laya ep_environment; collect a new run")
    require(type(config["pad_multiple"]) is int and config["pad_multiple"] >= 0, "missing padding configuration")
    require(bool(run["models"]) and all(digest(value) for value in run["models"].values())
            and bool(run["workload_version"]) and digest(run["workload_sha256"]), "missing model or workload identity")
    require(number(run["load_ms"], positive=True) and number(run["first_call_ms"], positive=True),
            "missing load or first-call timing")
    entries = run["results"]
    require(isinstance(entries, list) and entries, "no scenarios to compare")
    results = dict(scenario_metrics(item) for item in entries)
    require(len(results) == len(entries), "duplicate scenarios")
    require((run["status"] == "ok") == (not any(m["errors"] for m in results.values())),
            "run status contradicts request outcomes")
    return results


def compare(baselines, current, qps_limit, p95_limit):
    require(bool(baselines), "provide at least one baseline run")
    for limit in (qps_limit, p95_limit):
        require(number(limit) and limit < 100, "threshold must be in [0, 100)")
    actual = run_data(current)
    run_ids = [run.get("run_id") for run in baselines] + [current.get("run_id")]
    require(all(isinstance(rid, str) and bool(rid.strip()) for rid in run_ids)
            and len(set(run_ids)) == len(run_ids),
            "baseline and current must have distinct run_id values")
    reference = []
    for run in baselines:
        data = run_data(run)
        require(run["status"] == "ok", "baseline must contain no request failures")
        for field in ("config", "models", "workload_version", "workload_sha256", "environment"):
            require(run[field] == current[field], f"incompatible {field}")
        require(data.keys() == actual.keys(), "scenario configurations differ")
        reference.append(data)
    lines = []
    regressed = False
    for scenario, metrics in sorted(actual.items()):
        label = ", ".join(f"{key}={value}" for key, value in zip(KEYS, scenario))
        qps = median(run[scenario]["qps"] for run in reference)
        p95 = median(run[scenario]["p95_ms"] for run in reference)
        checks = (("QPS", qps, metrics["qps"], metrics["qps"] < qps * (1 - qps_limit / 100)),
                  ("P95 ms", p95, metrics["p95_ms"], metrics["p95_ms"] is not None
                   and metrics["p95_ms"] > p95 * (1 + p95_limit / 100)),
                  ("Request error rate", 0, metrics["error_rate"], metrics["errors"] > 0))
        for metric, baseline, value, failed in checks:
            regressed |= failed
            shown = "n/a" if value is None else f"{value:.6g}"
            lines.append(f"{'REGRESSION' if failed else 'OK'}: {label}: {metric} {shown} (baseline {baseline:.6g})")
    return regressed, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, action="append", required=True, help="Repeat for each baseline run")
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--qps-threshold", type=float, default=10, help="Maximum QPS decrease, percent")
    parser.add_argument("--latency-threshold", type=float, default=15, help="Maximum P95 increase, percent")
    args = parser.parse_args(argv)
    try:
        baseline_paths = {path.resolve() for path in args.baseline}
        require(len(baseline_paths) == len(args.baseline) and args.current.resolve() not in baseline_paths,
                "baseline and current must be separate run files")
        baselines = [json.loads(path.read_text(encoding="utf-8")) for path in args.baseline]
        current = json.loads(args.current.read_text(encoding="utf-8"))
        regressed, lines = compare(baselines, current, args.qps_threshold, args.latency_threshold)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        print(f"Cannot compare: {exc}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    return int(regressed)


if __name__ == "__main__":
    sys.exit(main())
