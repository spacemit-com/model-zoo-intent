#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""
Kev backend real-model acceptance test.

Requires a Kev GGUF and a llama-server binary. The test constructs a
IntentEngine with engine="kev", exercises all three question types, validates
error handling, checks response consistency across repeated calls, and
records latency and runtime version.

Environment variables (or --args):
  SPACEMIT_INTENT_KEV_MODEL_DIR    directory containing a Kev GGUF
  SPACEMIT_INTENT_KEV_SERVER_PATH  path to llama-server binary (optional; falls back to PATH)

Usage:
  python3 tests/test_kev_integration.py \\
      --model-dir ~/.cache/models/intent/kev-0.8b-q8 \\
      --server-path /path/to/llama-server \\
      [--runs 15] [--threads 4]
"""

import argparse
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
    raise AssertionError("invalid input was accepted; expected an exception")


def check_response(request, result):
    """Validate a Kev response against the request structure.

    Kev does NOT produce action.act_probability — omit that check compared
    to the Laya integration test.
    """
    require("answers" in result, "response missing 'answers'")
    require("usage" in result, "response missing 'usage'")
    require(list(result["answers"]) == list(request["questions"]),
            f"answer order differs: {list(result['answers'])} != {list(request['questions'])}")
    require(result["usage"]["input_tokens"] > 0, "input_tokens must be positive")
    require(result["usage"]["output_tokens"] == 0, "output_tokens must be 0 for decision models")

    for key, question in request["questions"].items():
        answer = result["answers"][key]
        require(answer["type"] == question["type"],
                f"answer type differs for '{key}': {answer['type']} != {question['type']}")
        if question["type"] != "noul":
            require("confidence" in answer, f"answer '{key}' missing confidence")
        if "confidence" in answer:
            require(math.isfinite(answer["confidence"]) and 0 <= answer["confidence"] <= 1,
                    f"invalid confidence for '{key}': {answer['confidence']}")
        # Kev has no action head — do not check act_probability
        require("action" not in answer,
                f"unexpected 'action' field in Kev answer for '{key}'")

        if question["type"] == "noul":
            require("noul" in answer, f"noul answer '{key}' missing 'noul' field")
            require(math.isfinite(answer["noul"]) and 0 <= answer["noul"] <= 1,
                    f"invalid noul value for '{key}': {answer['noul']}")
        elif question["type"] == "choice":
            require("choice" in answer, f"choice answer '{key}' missing 'choice' field")
            require("probabilities" in answer, f"choice answer '{key}' missing 'probabilities'")
            probs = answer["probabilities"]
            criteria = question["criteria"]
            criteria_keys = list(criteria.keys()) if isinstance(criteria, dict) else list(criteria)
            require(list(probs) == criteria_keys,
                    f"probabilities order differs for '{key}': {list(probs)} != {criteria_keys}")
            require(answer["choice"] in criteria_keys,
                    f"choice '{answer['choice']}' not in criteria for '{key}'")
            require(all(math.isfinite(p) and 0 <= p <= 1 for p in probs.values()),
                    f"invalid option probability in '{key}'")
            require(abs(sum(probs.values()) - 1) <= 0.0033,
                    f"probabilities do not sum to 1 for '{key}': {sum(probs.values())}")
        elif question["type"] == "score":
            require("score" in answer, f"score answer '{key}' missing 'score' field")
            require("probabilities" in answer, f"score answer '{key}' missing 'probabilities'")
            n_levels = len(question["criteria"])
            require(0 <= answer["score"] <= n_levels - 1,
                    f"score out of range for '{key}': {answer['score']}")
        else:
            raise AssertionError(f"unexpected question type '{question['type']}'")


def main():
    from spacemit_intent import IntentConfig, IntentEngine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir",
                        default=None,
                        help="Directory containing the Kev GGUF "
                             "(default: $SPACEMIT_INTENT_KEV_MODEL_DIR)")
    parser.add_argument("--server-path",
                        default=None,
                        help="Path to llama-server binary "
                             "(default: $SPACEMIT_INTENT_KEV_SERVER_PATH or PATH)")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8,
                        help="num_threads for IntentConfig (default: 8; use 4 on K1)")
    parser.add_argument("--runs", type=int, default=15,
                        help="Number of timed runs after warmup (default: 15)")
    args = parser.parse_args()

    import os
    model_dir = args.model_dir or os.environ.get("SPACEMIT_INTENT_KEV_MODEL_DIR")
    server_path = args.server_path or os.environ.get("SPACEMIT_INTENT_KEV_SERVER_PATH", "")
    if not model_dir:
        raise SystemExit("--model-dir or $SPACEMIT_INTENT_KEV_MODEL_DIR is required")
    require(args.runs >= 1, "runs must be positive")

    # ---- Preset and config validation (pre-construction) ----
    rejects(lambda: IntentConfig.preset("missing"))
    available = IntentConfig.available_presets()
    require("kev" in available, f"'kev' not in available_presets: {available}")
    require("laya" in available, f"'laya' not in available_presets: {available}")

    for field, value in (
        ("pad_multiple", 1),
        ("provider", "spacemit"),
        ("num_threads", 0),
        ("num_threads", 9),
    ):
        invalid = IntentConfig.preset("kev")
        setattr(invalid, field, value)
        rejects(lambda: IntentEngine(invalid),
                exceptions=(ValueError, RuntimeError))

    # Missing GGUF directory
    missing_dir = IntentConfig.preset("kev")
    missing_dir.model_dir = str(Path(model_dir) / "__missing__")
    rejects(lambda: IntentEngine(missing_dir), exceptions=(ValueError, RuntimeError))

    # ---- Construct the real engine ----
    config = IntentConfig.preset("kev")
    config.model_dir  = model_dir
    config.num_threads = args.threads
    if server_path:
        config.server_path = server_path

    print("Constructing KevBackend (spawning llama-server)...")
    engine = IntentEngine(config)
    caps = engine.get_capabilities()
    require(not caps.action_probability,
            "Kev must not declare action_probability capability")
    require(caps.max_score_levels == 10,
            f"Kev max_score_levels should be 10, got {caps.max_score_levels}")
    runtime = engine.get_runtime_version()
    require("version unknown" not in runtime,
            f"failed to read llama-server runtime version: {runtime}")
    print(f"Runtime: {runtime}")
    print(f"Capabilities: action_probability={caps.action_probability}, "
          f"max_questions={caps.max_questions}, max_options={caps.max_options}, "
          f"max_score_levels={caps.max_score_levels}")

    # ---- All three question types ----
    choice_req = {
        "state": "用户说：向左转",
        "questions": {
            "direction": {
                "type": "choice",
                "instructions": "用户要求哪个方向？",
                "criteria": {"left": "向左", "right": "向右"},
            }
        },
    }
    score_req = {
        "state": "This is very urgent, need help immediately",
        "questions": {
            "urgency": {
                "type": "score",
                "instructions": "How urgent is this?",
                "criteria": ["can wait", "this week", "today", "right now"],
            }
        },
    }
    noul_req = {
        "state": "I am extremely angry about this situation",
        "questions": {
            "angry": {
                "type": "noul",
                "instructions": "Is the user angry?",
            }
        },
    }
    mixed_req = {
        "state": {"battery": 20, "location": "corridor"},
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "What should the robot do?",
                "criteria": {"charge": "go charge", "continue": "keep going"},
            },
            "needs_charge": {
                "type": "noul",
                "instructions": "Does the robot need to charge?",
            },
        },
    }

    print("\n--- Warmup and baseline ---")
    for name, req in (("choice", choice_req), ("score", score_req),
                      ("noul", noul_req), ("mixed", mixed_req)):
        result = engine.call(req)
        check_response(req, result)
        print(f"PASS {name}")

    # ---- Repeated-call consistency ----
    print("\n--- Repeated-call consistency ---")
    baseline = engine.call(choice_req)
    check_response(choice_req, baseline)
    baseline_choice = baseline["answers"]["direction"]["choice"]
    max_probability_delta = 0.0
    for i in range(5):
        again = engine.call(choice_req)
        check_response(choice_req, again)
        current_answer = again["answers"]["direction"]
        require(current_answer["choice"] == baseline_choice,
                f"repeated call {i} changed the selected choice")
        for label, value in baseline["answers"]["direction"]["probabilities"].items():
            max_probability_delta = max(
                max_probability_delta,
                abs(current_answer["probabilities"][label] - value),
            )
    require(max_probability_delta <= 0.1,
            f"repeated-call probability drift exceeded 0.1: {max_probability_delta}")
    print("PASS repeated_choice_consistency; max_probability_delta="
          f"{max_probability_delta:.4f}")

    # ---- Invalid input rejection ----
    print("\n--- Invalid input rejection ---")
    invalid_inputs = [
        {},
        {"state": "s", "questions": {}},
        "not json",
        " " * 65537,
        [1, 2],
        # score >10 levels
        {
            "state": "test",
            "questions": {"q": {
                "type": "score",
                "instructions": "rate",
                "criteria": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"],
            }},
        },
    ]
    for bad in invalid_inputs:
        rejects(lambda: engine.call(bad),
                exceptions=(ValueError, RuntimeError, TypeError))
    print("PASS invalid_input_rejection")

    # ---- Latency benchmark on choice_req ----
    print(f"\n--- Latency benchmark ({args.runs} runs) ---")
    times = []
    for i in range(args.runs):
        start = time.perf_counter()
        result = engine.call(choice_req)
        times.append((time.perf_counter() - start) * 1000)
        check_response(choice_req, result)
        answer = result["answers"]["direction"]
        require(answer["choice"] == baseline_choice,
                f"timed run {i} changed the selected choice")
        for label, value in baseline["answers"]["direction"]["probabilities"].items():
            max_probability_delta = max(
                max_probability_delta,
                abs(answer["probabilities"][label] - value),
            )
    require(max_probability_delta <= 0.1,
            f"benchmark probability drift exceeded 0.1: {max_probability_delta}")

    # ---- Report ----
    report = {
        "backend_status": "PASS",
        "runtime": engine.get_runtime_version(),
        "engine": "kev",
        "model_dir": model_dir,
        "num_threads": args.threads,
        "capabilities": {
            "action_probability": caps.action_probability,
            "max_questions": caps.max_questions,
            "max_options": caps.max_options,
            "max_score_levels": caps.max_score_levels,
        },
        "warmups": 2,
        "runs": args.runs,
        "median_call_ms": statistics.median(times),
        "min_call_ms": min(times),
        "max_call_ms": max(times),
        "max_probability_delta_from_baseline": max_probability_delta,
        "probability_delta_tolerance": 0.1,
        "samples_ms": times,
        "question_types_tested": ["choice", "score", "noul", "mixed"],
        "baseline_response": baseline,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
