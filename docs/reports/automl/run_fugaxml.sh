#!/bin/bash
# Runs every experiment with fugaxml: one thread, then all cores.
# environment: PATH with .venv/bin, JAVA_HOME=.tools/jdk (see benchmarks/README.md)
cd "$(dirname "$0")" || exit 1
for e in exp1 exp1b exp2 exp3 exp4; do python automl_compare.py $e --lib fugaxml --runs 5; done
python automl_compare.py exp5 --lib fugaxml --runs 5
for e in exp1 exp1b exp3 exp4 exp5; do python automl_compare.py $e --lib fugaxml --runs 5 --jobs 16 --only AutoClass,SuccessiveHalving; done
python automl_compare.py exp2 --lib fugaxml --runs 1 --jobs 16 --only SuccessiveHalving
for e in exp3 exp4; do python automl_compare.py $e --lib fugaxml --runs 5 --only SuccessiveHalving_baseseeds; done
