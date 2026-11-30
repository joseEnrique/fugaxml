#!/bin/sh
# Real-data suite with OzaBag and ARF over every row (ARF on Airlines stays
# at 50 000 rows, see compare.py). Detached from the terminal:
#   nohup setsid benchmarks/overnight.sh > benchmarks/results/<tag>/run.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export JAVA_HOME=$PWD/.tools/jdk PATH=$PWD/.tools/jdk/bin:$PATH
exec .venv/bin/python benchmarks/compare.py --suite real --full --tag 2026-11-28-real-full --timeout 14400
