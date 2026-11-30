#!/bin/sh
cd "$(dirname "$0")/../../.." || exit 1
export JAVA_HOME=$PWD/.tools/jdk PATH=$PWD/.tools/jdk/bin:$PATH
exec .venv/bin/python benchmarks/arf_rtg.py --tag 2026-11-29-arf-rtg --reps 3 --skip river,capymoa,rustystream
