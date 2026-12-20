# SPDX-License-Identifier: Apache-2.0
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark
import check_regression


class StubEngine:
    def call(self, request):
        answers = {}
        for key, q in request["questions"].items():
            kind, criteria = q["type"], q.get("criteria")
            if kind == "choice":
                options = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria)
                answers[key] = {
                    "type": "choice",
                    "choice": options[0],
                    "probabilities": {opt: 1.0 if i == 0 else 0.0 for i, opt in enumerate(options)},
                    "confidence": 0.9,
                }
            elif kind == "score":
                answers[key] = {
                    "type": "score",
                    "score": 0.25,
                    "probabilities": {str(i): (0.75, 0.25, 0.0, 0.0)[i] for i in range(len(criteria))},
                    "confidence": 0.9,
                }
            else:
                answers[key] = {"type": "noul", "noul": 0.5}
        return {"answers": answers, "usage": {"input_tokens": 10, "output_tokens": 0}}


def report(ms=1.0, count=20):
    digest = "a" * 64
    scenario = {"concurrency": 1, "runs": count, "questions": 5,
                "sequence_length": "medium", "warmup_requests": 1}
    wall = count * ms / 1000
    return {"schema_version": benchmark.SCHEMA_VERSION, "kind": "intent-benchmark-run",
            "run_id": uuid.uuid4().hex, "status": "ok",
            "environment": {"machine": "riscv64", "host": "test", "kernel": "test",
                            "python": "3.14", "cpu_affinity": [0]},
            "config": {"backend": "laya", "provider": "spacemit", "runtime": "test",
                       "sdk_threads": 8, "pad_multiple": 0, "runtime_libraries": {"ort": digest},
                       "ep_environment": {"SPACEMIT_EP_INTRA_THREAD_NUM": "8"}},
            "models": {"model": digest}, "workload_version": "test", "workload_sha256": digest,
            "load_ms": 1, "first_call_ms": 1, "results": [{"scenario": scenario,
                "outcomes": [{"ms": ms}] * count, "warmup": [{"ms": ms}],
                "metrics": {"successful": count, "errors": 0, "wall_s": wall, "qps": count / wall,
                            "error_rate": 0, "p50_ms": ms, "p95_ms": ms, "p99_ms": ms}}]}


def kev_report(ms=1.0, count=20):
    result = report(ms, count)
    digest = "b" * 64
    result["config"].pop("ep_environment")
    result["config"].update({
        "backend": "kev", "provider": "cpu", "sdk_threads": None,
        "server_threads": "runtime-default", "server_sha256": digest,
        "server_argv": ["--model", "<dynamic>", "--port", "<dynamic>",
                        "--host", "127.0.0.1", "--ctx-size", "4096", "--log-disable"],
        "server_libraries": {"/usr/lib/libllama.so": digest, "/usr/lib/libggml.so": digest},
    })
    return result


class BenchmarkTest(unittest.TestCase):
    def test_run_count_all_presets(self):
        for mode in ("quick", "standard", "full", "custom"):
            args = benchmark.parse_args(["--model-dir", ".", "--scenarios", mode, "--runs", "13"])
            for level in args.levels:
                result = benchmark.run_scenario(StubEngine(), benchmark.workload("medium", 5),
                    {"concurrency": level, "runs": args.runs, "warmup_requests": 2})
                self.assertEqual(len(result["warmup"]), 2)
                self.assertEqual(result["metrics"]["successful"], 13)
                self.assertEqual(len(result["outcomes"]), 13)

    def test_percentiles(self):
        self.assertEqual(benchmark.nearest_rank(list(range(1, 21)), 95), 19)
        self.assertEqual(benchmark.nearest_rank([5], 99), 5)

    def test_invalid_response_is_not_timed_success(self):
        with patch.object(StubEngine, "call", return_value={"answers": {}}):
            result = benchmark.run_scenario(StubEngine(), benchmark.workload("short", 1),
                {"concurrency": 1, "runs": 1, "warmup_requests": 0})
        self.assertEqual(result["metrics"]["errors"], 1)
        self.assertIsNone(result["metrics"]["p95_ms"])

    def test_malformed_answer_values_are_rejected(self):
        requests = benchmark.workload("short", 3)
        changes = [
            ("intent_0", "choice", "not-an-option"),
            ("urgency_1", "score", 999),
            ("needs_device_2", "noul", -1),
            ("intent_0", "probabilities", {"music": 0.9, "bluetooth": 0.9, "volume": 0.0,
                                           "alarm": 0.0, "weather": 0.0, "other": 0.0}),
        ]
        for key, field, value in changes:
            payload = StubEngine().call(requests[0])
            payload["answers"][key][field] = value
            with self.subTest(key=key, field=field), patch.object(StubEngine, "call", return_value=payload):
                result = benchmark.run_scenario(
                    StubEngine(), requests,
                    {"concurrency": 1, "runs": 1, "warmup_requests": 0},
                )
                self.assertEqual(result["metrics"]["errors"], 1)
                self.assertEqual(result["metrics"]["successful"], 0)
                self.assertIsNone(result["metrics"]["p95_ms"])

    def test_choice_and_score_require_probabilities(self):
        requests = benchmark.workload("short", 3)
        scenario = {"concurrency": 1, "runs": 1, "warmup_requests": 0}
        for key in ("intent_0", "urgency_1"):
            for missing in (True, False):
                payload = StubEngine().call(requests[0])
                answer = payload["answers"][key]
                if missing:
                    del answer["probabilities"]
                else:
                    answer["probabilities"] = None
                with self.subTest(key=key, missing=missing), patch.object(StubEngine, "call", return_value=payload):
                    result = benchmark.run_scenario(StubEngine(), requests, scenario)
                    self.assertEqual(result["metrics"]["errors"], 1)
                    self.assertEqual(result["metrics"]["successful"], 0)
                    self.assertIn("probabilities", result["outcomes"][0]["error"])

    def test_collect_fingerprints_extension_and_optional_ep_config(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            model_dir = root / "model"
            model_dir.mkdir()
            for name in benchmark.LAYA_REQUIRED_FILES:
                (model_dir / name).write_bytes(name.encode("utf-8"))
            ext_file = root / "_spacemit_intent.so"
            ext_file.write_bytes(b"fake-so-content")
            sdk = SimpleNamespace(
                _spacemit_intent=SimpleNamespace(__file__=str(ext_file)),
                IntentConfig=SimpleNamespace(preset=lambda b: SimpleNamespace(
                    model_dir="", provider="spacemit", num_threads=8, pad_multiple=0, server_path=""
                )),
                IntentEngine=lambda cfg: SimpleNamespace(
                    get_config=lambda: cfg,
                    get_runtime_version=lambda: "1.24.2+spacemit.a1",
                    call=lambda req: StubEngine().call(req),
                ),
            )
            args = benchmark.parse_args([
                "--model-dir", str(model_dir), "--runs", "1", "--warmup", "0", "--questions", "3",
                "--json", str(root / "out.json"), "--output", str(root / "out.md"),
            ])
            ep_config = model_dir / benchmark.LAYA_EP_CONFIG
            env = {"SPACEMIT_EP_INTRA_THREAD_NUM": "8",
                   "SPACEMIT_EP_TEST_NATIVE": "enabled"}
            for with_config in (False, True):
                if with_config:
                    ep_config.write_text("{}", encoding="utf-8")
                with self.subTest(with_config=with_config), \
                        patch.object(benchmark, "mapped_libraries", return_value={"libort.so": "b" * 64}), \
                        patch.object(benchmark, "laya_ep_environment", return_value=env):
                    rep = {"results": [], "status": "failed"}
                    benchmark.collect(args, sdk, rep)
                    expected_models = set(benchmark.LAYA_REQUIRED_FILES)
                    if with_config:
                        expected_models.add(ep_config.name)
                        self.assertEqual(rep["models"][ep_config.name], benchmark.sha256(ep_config))
                    self.assertEqual(set(rep["models"]), expected_models)
                    self.assertEqual(rep["config"]["ep_environment"], env)
                    self.assertEqual(rep["native_extension"]["sha256"], benchmark.sha256(ext_file))
                    self.assertEqual(rep["native_extension"]["path"], ext_file.name)

    def test_ep_environment_reads_native_values_and_filters_other_keys(self):
        native_key = "SPACEMIT_EP_TEST_NATIVE"
        caller_key = "SPACEMIT_EP_TEST_CALLER"
        other_key = "INTENT_BENCHMARK_TEST_UNRELATED"
        with patch.dict(os.environ, {caller_key: "caller", other_key: "ignored"}):
            os.putenv(native_key, "native=value")
            try:
                self.assertNotIn(native_key, os.environ)
                env = benchmark.laya_ep_environment()
                self.assertEqual(env[native_key], "native=value")
                self.assertEqual(env[caller_key], "caller")
                self.assertNotIn(other_key, env)
            finally:
                os.unsetenv(native_key)

    def test_host_tag_is_stable_and_distinguishes_hosts(self):
        tag = benchmark.host_tag("fixture-node-a")
        self.assertRegex(tag, r"^node-[a-f0-9]{20}$")
        self.assertEqual(tag, benchmark.host_tag("fixture-node-a"))
        self.assertNotEqual(tag, benchmark.host_tag("fixture-node-b"))

    def test_failure_preserves_report(self):
        def fail(*_):
            raise RuntimeError("initialization failed")

        with tempfile.TemporaryDirectory() as path, patch.dict(sys.modules, {"spacemit_intent": object()}), \
                patch.object(benchmark, "collect", side_effect=fail), \
                patch.object(benchmark.socket, "gethostname", return_value="fixture-node-a"), \
                contextlib.redirect_stdout(io.StringIO()):
            output = Path(path) / "out.json"
            status = benchmark.main(["--model-dir", path, "--json", str(output),
                                     "--output", str(Path(path) / "out.md")])
            self.assertEqual(status, 1)
            report = json.loads(output.read_text())
            self.assertIn("initialization failed", report["failure"])
            self.assertEqual(report["environment"]["host"], benchmark.host_tag("fixture-node-a"))
            self.assertNotIn("fixture-node-a", output.read_text())

    def test_invalid_parameters(self):
        for extra in (["--runs", "0"], ["--questions", "9"], ["--threads", "0"],
                      ["--backend", "kev", "--threads", "4"],
                      ["--scenarios", "full", "--concurrency", "2,2"]):
            with self.subTest(extra=extra), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                benchmark.parse_args(["--model-dir", ".", *extra])


class RegressionTest(unittest.TestCase):
    def test_comparable_and_regressed_runs(self):
        baseline = [report(1), report(1.02), report(0.98)]
        self.assertFalse(check_regression.compare(baseline, report(1.05), 10, 15)[0])
        self.assertTrue(check_regression.compare(baseline, report(1.5), 10, 15)[0])

    def test_incomplete_and_incompatible_runs(self):
        incomplete = report()
        incomplete["results"] = []
        wrong_host = report()
        wrong_host["environment"]["host"] = "other"
        missing = report()
        del missing["results"][0]["metrics"]["p95_ms"]
        bad = copy.deepcopy(report())
        bad["results"][0]["metrics"]["qps"] = 100
        missing_id = copy.deepcopy(report())
        del missing_id["run_id"]
        for sample in (incomplete, wrong_host, missing, bad, missing_id, report(count=21)):
            with self.subTest(sample=sample), self.assertRaises((KeyError, ValueError)):
                check_regression.compare([report()], sample, 10, 15)

    def test_ep_environment_must_be_recorded_and_match(self):
        baseline, current = report(), report()
        for sample in (baseline, current):
            sample["config"]["ep_environment"]["SPACEMIT_EP_TEST_FUSION"] = "1"
        self.assertFalse(check_regression.compare([baseline], current, 10, 15)[0])
        current["config"]["ep_environment"]["SPACEMIT_EP_TEST_FUSION"] = "0"
        with self.assertRaisesRegex(ValueError, "incompatible config"):
            check_regression.compare([baseline], current, 10, 15)
        for sample in (baseline, current):
            del sample["config"]["ep_environment"]
        with self.assertRaisesRegex(ValueError, "Laya ep_environment"):
            check_regression.compare([baseline], current, 10, 15)

    def test_kev_requires_server_arguments_and_library_fingerprints(self):
        self.assertFalse(check_regression.compare([kev_report()], kev_report(), 10, 15)[0])
        for field, value in (
            ("server_argv", None),
            ("server_argv", []),
            ("server_argv", ["--model", "<dynamic>", "--port"]),
            ("server_argv", ["--model", "<dynamic>", "--port", 1234]),
            ("server_libraries", None),
            ("server_libraries", []),
            ("server_libraries", {"/usr/lib/libggml.so": "invalid-digest"}),
            ("server_libraries", {"libggml.so": "a" * 64}),
        ):
            with self.subTest(field=field, value=value):
                baseline, current = kev_report(), kev_report()
                for sample in (baseline, current):
                    if value is None:
                        del sample["config"][field]
                    else:
                        sample["config"][field] = value
                with self.assertRaisesRegex(ValueError, field):
                    check_regression.compare([baseline], current, 10, 15)

        baseline, current = kev_report(), kev_report()
        for sample in (baseline, current):
            sample["config"]["server_libraries"] = {}
        self.assertFalse(check_regression.compare([baseline], current, 10, 15)[0])

    def test_duplicate_run_ids_are_rejected(self):
        base1 = report()
        base2 = report()
        cloned_current = copy.deepcopy(base1)
        with self.assertRaises(ValueError):
            check_regression.compare([base1, base2], cloned_current, 10, 15)
        with self.assertRaises(ValueError):
            check_regression.compare([base1, copy.deepcopy(base1)], report(), 10, 15)

        with tempfile.TemporaryDirectory() as path, contextlib.redirect_stderr(io.StringIO()):
            root = Path(path)
            b1 = root / "b1.json"
            b2 = root / "b2.json"
            cur = root / "cur.json"
            b1.write_text(json.dumps(base1), encoding="utf-8")
            b2.write_text(json.dumps(base2), encoding="utf-8")
            cur.write_text(json.dumps(cloned_current), encoding="utf-8")
            rc = check_regression.main(["--baseline", str(b1), "--baseline", str(b2), "--current", str(cur)])
            self.assertEqual(rc, 2)
