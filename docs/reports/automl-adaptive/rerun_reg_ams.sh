#!/bin/bash
# Re-measures every regression AMS row after the warm-up median was added
# (the first batch's AMS rows were deleted from raw/reg_*.csv).
cd "$(dirname "$0")"
for e in friedman friedman_drift linear_abrupt hyperplane; do
  python run_reg.py $e --only "AMS*"
  python run_reg.py $e --jobs 16 --only "AMS"
done
for m in mae r2; do
  python run_reg.py friedman_drift --select $m --only "AMS*"
done
