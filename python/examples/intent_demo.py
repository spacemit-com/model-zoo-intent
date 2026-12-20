#!/usr/bin/env python3
# Copyright (C) 2026 SpacemiT (Hangzhou) Technology Co. Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Run a Laya request through the same native backend as spacemit-intent-demo."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from spacemit_intent import IntentConfig, IntentEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--provider", choices=("spacemit", "cpu"), default="spacemit")
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--runs", type=int, choices=range(1, 1001), default=20, metavar="1..1000")
    args = parser.parse_args()
    config = IntentConfig.preset("laya")
    config.model_dir, config.provider, config.num_threads = args.model_dir, args.provider, args.threads
    engine = IntentEngine(config)
    request = args.request.read_text(encoding="utf-8")

    def timed():
        start = time.perf_counter()
        response = engine.call(request)
        return (time.perf_counter() - start) * 1000, response

    # One untimed call first: it also prepares the EP for this input shape.
    warmup_ms, response = timed()
    print(f"warmup_ms={warmup_ms:.2f} (1 call, not counted)", file=sys.stderr)
    times = []
    for _ in range(args.runs):
        elapsed, response = timed()
        times.append(elapsed)
    times.sort()
    print(f"call_ms median={statistics.median(times):.2f} min={times[0]:.2f} max={times[-1]:.2f}"
          f" over {args.runs} calls", file=sys.stderr)
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
