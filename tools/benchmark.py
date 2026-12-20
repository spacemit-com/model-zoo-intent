#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Measure end-to-end SDK calls against one local Laya or Kev engine."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import sys
import time
import uuid

SCHEMA_VERSION = 1
WORKLOAD_VERSION = "intent-mixed-v1"
STATES = {
    "short": ("打开音乐", "关闭蓝牙", "调低音量", "设置闹钟", "查看天气"),
    "medium": ("请帮我打开手机上的音乐播放器", "能不能把蓝牙功能给关掉", "调低一点系统音量谢谢",
               "设置明天早上七点的闹钟", "查一下今天的天气情况怎么样"),
    "long": ("你好，我想让你帮我打开手机上安装的音乐播放器应用程序，我想听听歌放松一下",
             "麻烦你能不能帮我把手机的蓝牙功能给关闭掉，因为我现在不需要使用它了",
             "请你把手机的系统音量调低一些，现在声音有点太大了影响到别人了",
             "能否帮我设置一个明天早上七点整的闹钟提醒，我明天有重要的事情要做",
             "我想知道今天的天气情况怎么样，温度如何，需不需要带伞出门"),
}
QUESTIONS = (
    ("intent", {"type": "choice", "instructions": "用户想执行哪个操作？",
                "criteria": {"music": "播放音乐", "bluetooth": "蓝牙开关", "volume": "调节音量",
                             "alarm": "设置闹钟", "weather": "查询天气", "other": "其他"}}),
    ("urgency", {"type": "score", "instructions": "这个请求有多紧急？",
                 "criteria": ["不紧急", "一般", "比较紧急", "非常紧急"]}),
    ("needs_device", {"type": "noul", "instructions": "这个请求是否需要操作设备？",
                      "criteria": {"false": "只需回答信息", "true": "需要操作设备"}}),
    ("polarity", {"type": "choice", "instructions": "用户是要开启还是关闭某项功能？",
                  "criteria": {"on": "开启", "off": "关闭", "none": "都不是"}}),
    ("followup", {"type": "noul", "instructions": "完成这个请求是否还需要追问用户？"}),
)
LAYA_REQUIRED_FILES = ("base.data", "config.json", "model.onnx", "tokenizer-chars.bin",
                       "tokenizer-merges.bin", "tokenizer.json")
LAYA_EP_CONFIG = "spacemit_ep.json"
EP_PREFIX = "SPACEMIT_EP_"


def workload(length, count):
    questions = {f"{name}_{i}": spec for i, (name, spec) in
                 enumerate(QUESTIONS[i % len(QUESTIONS)] for i in range(count))}
    return [{"state": f"用户说：{state}", "questions": questions} for state in STATES[length]]


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_response(request, response):
    answers = response.get("answers") if isinstance(response, dict) else None
    questions = request["questions"]
    if not isinstance(answers, dict) or list(answers) != list(questions):
        raise ValueError("response answer IDs or order do not match the request")
    for key, question in questions.items():
        answer = answers[key]
        kind = question["type"]
        criteria = question.get("criteria")
        if not isinstance(answer, dict) or answer.get("type") != kind or kind not in answer:
            raise ValueError(f"invalid {kind} answer for {key}")
        value = answer[kind]
        if kind == "choice":
            valid_choices = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria)
            if value not in valid_choices:
                raise ValueError(f"invalid choice value for {key}: {value!r}")
            probs = answer.get("probabilities")
            if not isinstance(probs, dict) or list(probs) != valid_choices:
                raise ValueError(f"missing or invalid choice probabilities for {key}")
            if not all(_is_finite_number(p) and 0.0 <= p <= 1.0 for p in probs.values()):
                raise ValueError(f"invalid probability value for {key}")
            if not math.isclose(sum(probs.values()), 1.0, abs_tol=0.0033):
                raise ValueError(f"probabilities do not sum to 1.0 for {key}")
        elif kind == "score":
            if not _is_finite_number(value) or not 0 <= value <= len(criteria) - 1:
                raise ValueError(f"invalid score value for {key}: {value!r}")
            probs = answer.get("probabilities")
            if not isinstance(probs, dict) or len(probs) != len(criteria):
                raise ValueError(f"missing or invalid score probabilities for {key}")
            if not all(_is_finite_number(p) and 0.0 <= p <= 1.0 for p in probs.values()):
                raise ValueError(f"invalid score probability value for {key}")
            if not math.isclose(sum(probs.values()), 1.0, abs_tol=0.0033):
                raise ValueError(f"score probabilities do not sum to 1.0 for {key}")
        elif kind == "noul":
            if not _is_finite_number(value) or not (0.0 <= value <= 1.0):
                raise ValueError(f"invalid noul value for {key}: {value!r}")
        if "confidence" in answer and answer["confidence"] is not None:
            if not _is_finite_number(answer["confidence"]) or not (0.0 <= answer["confidence"] <= 1.0):
                raise ValueError(f"invalid confidence value for {key}")
        action = answer.get("action")
        if action is not None:
            if not isinstance(action, dict):
                raise ValueError(f"invalid action metadata for {key}")
            act_prob = action.get("act_probability")
            if act_prob is not None and (not _is_finite_number(act_prob) or not (0.0 <= act_prob <= 1.0)):
                raise ValueError(f"invalid action act_probability for {key}")
    usage = response.get("usage")
    if usage is not None:
        if (not isinstance(usage, dict)
                or type(usage.get("input_tokens")) is not int or usage["input_tokens"] <= 0
                or type(usage.get("output_tokens")) is not int or usage["output_tokens"] != 0):
            raise ValueError("invalid usage metadata")


def measure_call(engine, request):
    start = time.perf_counter_ns()
    response = engine.call(request)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    validate_response(request, response)
    return elapsed


def nearest_rank(sorted_values, percentile):
    return sorted_values[math.ceil(len(sorted_values) * percentile / 100) - 1]


def rss_mib():
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def run_scenario(engine, requests, scenario):
    def invoke(index):
        try:
            return {"ms": measure_call(engine, requests[index % len(requests)])}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    # Warm-up is not included in request counts, percentiles or throughput.
    warmup = [invoke(i) for i in range(scenario["warmup_requests"])]
    before = rss_mib()
    start = time.perf_counter_ns()
    if any("error" in sample for sample in warmup):
        outcomes = []
    elif scenario["concurrency"] == 1:
        outcomes = [invoke(i) for i in range(scenario["runs"])]
    else:
        with ThreadPoolExecutor(max_workers=scenario["concurrency"]) as pool:
            outcomes = list(pool.map(invoke, range(scenario["runs"])))
    wall_s = (time.perf_counter_ns() - start) / 1e9 if outcomes else None
    samples = sorted(item["ms"] for item in outcomes if "ms" in item)
    failed = len(outcomes) - len(samples)
    return {
        "scenario": scenario, "warmup": warmup, "outcomes": outcomes,
        "metrics": {
            "successful": len(samples), "errors": failed, "wall_s": wall_s,
            "qps": len(samples) / wall_s if wall_s else None,
            "error_rate": failed / len(outcomes) if outcomes else None,
            "p50_ms": statistics.median(samples) if samples else None,
            "p95_ms": nearest_rank(samples, 95) if samples else None,
            "p99_ms": nearest_rank(samples, 99) if samples else None,
        },
        "rss_mib": {"scope": "sdk_process_only", "before": before, "after": rss_mib(),
                    "server": None},
    }


def host_tag(hostname):
    # Keep same-host regression checks without publishing the original hostname.
    digest = hashlib.sha256(("intent-benchmark-v1:" + hostname).encode()).hexdigest()
    return "node-" + digest[:20]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mapped_libraries(pid, prefixes):
    paths = set()
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].startswith("/"):
            path = Path(parts[5])
            if path.name.startswith(prefixes):
                paths.add(path.resolve(strict=True))
    return {str(path): sha256(path) for path in sorted(paths)}


def kev_runtime(server):
    children = Path(f"/proc/self/task/{os.getpid()}/children").read_text().split()
    matches = []
    for pid in children:
        try:
            if Path(f"/proc/{pid}/exe").resolve(strict=True) == server:
                matches.append(pid)
        except FileNotFoundError:
            continue
    if len(matches) != 1:
        raise RuntimeError("expected one SDK-owned llama-server child")
    pid = matches[0]
    argv = [os.fsdecode(arg) for arg in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if arg]
    # Model identity is recorded separately; the loopback port varies each run.
    for flag in ("--model", "--port"):
        argv[argv.index(flag) + 1] = "<dynamic>"
    return {"argv": argv[1:], "sha256": sha256(server),
            "libraries": mapped_libraries(pid, ("libllama", "libggml", "libmtmd", "libspert", "libspine_tcm"))}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("laya", "kev"), default="laya")
    parser.add_argument("--provider", choices=("spacemit", "cpu"))
    parser.add_argument("--threads", type=int, help="Laya EP/ORT threads (default: SDK preset)")
    parser.add_argument("--server-path", type=Path, help="Explicit Kev llama-server binary")
    parser.add_argument("--scenarios", choices=("quick", "standard", "full", "custom"), default="quick")
    parser.add_argument("--concurrency", help="Comma-separated client counts for full/custom")
    parser.add_argument("--runs", type=int, default=50, help="Timed requests per scenario")
    parser.add_argument("--warmup", type=int, default=5, help="Untimed requests per scenario")
    parser.add_argument("--questions", type=int, default=5)
    parser.add_argument("--sequence-length", choices=tuple(STATES), default="medium")
    parser.add_argument("--output", type=Path, default=Path("benchmark_report.md"))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--source-ref", help="Source revision of the tested SDK and tool")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.warmup < 0 or not 1 <= args.questions <= 8:
        parser.error("require --runs >= 1, --warmup >= 0 and --questions in 1..8")
    if args.threads is not None and not 1 <= args.threads <= 8:
        parser.error("--threads must be in 1..8")
    if args.backend == "kev":
        if args.provider not in (None, "cpu") or args.threads is not None:
            parser.error("Kev requires provider cpu; SDK --threads does not configure llama-server")
        if not args.server_path or not args.server_path.is_file() or not os.access(args.server_path, os.X_OK):
            parser.error("Kev requires an executable --server-path")
    elif args.server_path:
        parser.error("--server-path is only applicable to Kev")
    if args.concurrency and args.scenarios not in ("full", "custom"):
        parser.error("--concurrency requires --scenarios full or custom")
    try:
        levels = ([int(value) for value in args.concurrency.split(",")] if args.concurrency else
                  {"quick": [1], "standard": [1, 2, 4], "full": [1, 2, 4, 8], "custom": [1]}[args.scenarios])
    except ValueError:
        parser.error("--concurrency must be comma-separated integers")
    if len(set(levels)) != len(levels) or any(not 1 <= level <= min(args.runs, 32) for level in levels):
        parser.error("concurrency levels must be unique and in 1..min(runs, 32)")
    if args.json and args.json.resolve() == args.output.resolve():
        parser.error("--json and --output must use different paths")
    args.levels = levels
    args.model_dir = args.model_dir.resolve()
    return args


def laya_ep_environment():
    # Python's os.environ does not see the SDK's native setenv() calls.
    entries = ctypes.POINTER(ctypes.c_char_p).in_dll(ctypes.CDLL(None), "environ")
    settings = {}
    for entry in entries:
        if entry is None:
            break
        key, separator, value = os.fsdecode(entry).partition("=")
        if separator and key.startswith(EP_PREFIX):
            settings.setdefault(key, value)
    return dict(sorted(settings.items()))


def collect(args, sdk, report):
    config = sdk.IntentConfig.preset(args.backend)
    config.model_dir = str(args.model_dir)
    if args.provider is not None:
        config.provider = args.provider
    if args.threads is not None:
        config.num_threads = args.threads
    if args.server_path:
        config.server_path = str(args.server_path.resolve(strict=True))
    # Never select an arbitrary GGUF when multiple model files are present.
    if args.backend == "kev":
        paths = sorted(args.model_dir.glob("*.gguf"))
        if len(paths) != 1:
            raise ValueError("Kev model directory must contain exactly one GGUF")
    else:
        paths = [args.model_dir / name for name in LAYA_REQUIRED_FILES]
        ep_config = args.model_dir / LAYA_EP_CONFIG
        if ep_config.is_file():
            paths.append(ep_config)
    report["models"] = {path.name: sha256(path) for path in paths}
    requests = workload(args.sequence_length, args.questions)
    report["workload_sha256"] = hashlib.sha256(json.dumps(requests, ensure_ascii=False).encode()).hexdigest()
    start = time.perf_counter_ns()
    engine = sdk.IntentEngine(config)
    report["load_ms"] = (time.perf_counter_ns() - start) / 1e6
    effective = engine.get_config()
    ext_mod = getattr(sdk, "_spacemit_intent", None)
    ext_file = getattr(ext_mod, "__file__", None)
    if ext_file:
        ext_path = Path(ext_file).resolve(strict=True)
        report["native_extension"] = {"path": ext_path.name, "sha256": sha256(ext_path)}
    else:
        report["native_extension"] = None
    server = kev_runtime(Path(config.server_path)) if args.backend == "kev" else None
    libraries = mapped_libraries("self", ("libonnxruntime.so", "libspacemit_ep.so", "libspert.so", "libspine_tcm.so"))
    report["config"] = {"backend": args.backend, "provider": effective.provider,
                        "sdk_threads": effective.num_threads if args.backend == "laya" else None,
                        "pad_multiple": effective.pad_multiple,
                        "server_threads": "runtime-default" if server else None,
                        "server_sha256": server["sha256"] if server else None,
                        "server_argv": server["argv"] if server else None,
                        "server_libraries": server["libraries"] if server else None,
                        "runtime": engine.get_runtime_version(), "runtime_libraries": libraries}
    if args.backend == "laya" and effective.provider == "spacemit":
        report["config"]["ep_environment"] = laya_ep_environment()
    report["first_call_ms"] = measure_call(engine, requests[0])
    for concurrency in args.levels:
        scenario = {"concurrency": concurrency, "runs": args.runs, "questions": args.questions,
                    "sequence_length": args.sequence_length, "warmup_requests": args.warmup}
        report["results"].append(run_scenario(engine, requests, scenario))


def markdown(report):
    lines = ["# Intent benchmark", "", f"Status: {report['status']}", "",
             "One engine instance; concurrent client calls serialize in the SDK.",
             "RSS snapshots cover only the SDK process; server RSS is not collected.", "",
             "| Clients | Successful / planned | QPS | P50 (ms) | P95 (ms) | P99 (ms) |",
             "| --- | --- | --- | --- | --- | --- |"]
    def cell(value):
        return "n/a" if value is None else f"{value:.3f}"
    for result in report["results"]:
        s, m = result["scenario"], result["metrics"]
        values = " | ".join(cell(m[key]) for key in ("qps", "p50_ms", "p95_ms", "p99_ms"))
        lines.append(f"| {s['concurrency']} | {m['successful']} / {s['runs']} | {values} |")
    if report.get("failure"):
        lines.extend(["", f"Failure: {report['failure']}"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    args = parse_args(argv)
    report = {"schema_version": SCHEMA_VERSION, "kind": "intent-benchmark-run",
              "run_id": uuid.uuid4().hex,
              "timestamp": datetime.now(timezone.utc).isoformat(), "source_ref": args.source_ref,
              "workload_version": WORKLOAD_VERSION,
              "environment": {"machine": platform.machine(), "host": host_tag(socket.gethostname()),
                              "kernel": platform.release(), "python": platform.python_version(),
                              "cpu_affinity": (sorted(os.sched_getaffinity(0))
                                               if hasattr(os, "sched_getaffinity") else None)},
              "results": [], "status": "failed"}
    try:
        import spacemit_intent

        collect(args, spacemit_intent, report)
        if any(r["metrics"]["successful"] != r["scenario"]["runs"] for r in report["results"]):
            report["failure"] = "one or more warm-up or timed requests failed"
        else:
            report["status"] = "ok"
    except Exception as exc:
        report["failure"] = f"{type(exc).__name__}: {exc}"
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    text = markdown(report)
    args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
