#!/usr/bin/env sh
# Use a fresh output directory to retain prior runs.
set -eu
cd "$(dirname "$0")/.."
out="outputs/run_$(date -u +%Y%m%dT%H%M%SZ)_$$"
python -B tools/verify_results.py
python -B tests/test_queue.py
python -B tests/test_flow.py
python -B tools/reproduce.py --out "$out" "$@"
python -B tools/check_run.py "$out"
