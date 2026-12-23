#!/usr/bin/env python3
"""Run the lightweight test suite with every safety lock engaged.

The suite uses synthetic tensors and small random-weight models only: no datasets, no
downloads, no network (non-loopback sockets are blocked), and every optimizer step raises.
This wrapper additionally clears the five enable-flags, sets ``FM_TEST_MODE=1`` and
``FM_TRAINING_HARD_LOCK=1``, and applies a timeout.

    python scripts/run_tests.py                       # whole suite
    python scripts/run_tests.py tests/architecture -k rope
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("TRAINING_ENABLED", "TOKENIZER_TRAINING_ENABLED", "DATASET_DOWNLOAD_ENABLED", "RL_ENABLED",
         "DISTRIBUTED_TRAINING_ENABLED")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeout", type=int, default=900, help="seconds before the run is stopped (default 900)")
    args, pytest_args = parser.parse_known_args(argv)

    env = {k: v for k, v in os.environ.items() if k not in FLAGS}
    env.update({"FM_TEST_MODE": "1", "FM_TRAINING_HARD_LOCK": "1", "PYTHONPATH": str(ROOT / "src")})
    env.pop("FM_API_KEY", None)
    command = [sys.executable, "-m", "pytest", "-q", *pytest_args]
    try:
        return subprocess.run(command, cwd=ROOT, env=env, timeout=args.timeout, check=False).returncode
    except subprocess.TimeoutExpired:
        print(f"test run stopped after {args.timeout}s", file=sys.stderr)
        return 124


if __name__ == "__main__":
    sys.exit(main())
