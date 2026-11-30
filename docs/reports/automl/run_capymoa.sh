#!/bin/bash
# Runs every experiment with CapyMOA (sequentially, so that timings do not interfere).
# environment: PATH with .venv/bin, JAVA_HOME=.tools/jdk (see benchmarks/README.md)
cd "$(dirname "$0")" || exit 1
for e in exp1 exp1b exp2 exp3 exp4; do python automl_compare.py $e --lib capymoa --runs 5; done
python automl_compare.py exp5 --lib capymoa --runs 3
# added after the first batch: SH with 5 seeds of the randomised candidates
for e in exp3 exp4; do python automl_compare.py $e --lib capymoa --runs 5 --only SuccessiveHalving_baseseeds; done
