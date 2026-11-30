#!/bin/bash
# fugaxml runs of automl2: every classification experiment with one thread,
# then AMS / SuccessiveHalving / AutoClass again with 16 threads (timing only:
# results are identical), then the regression experiments.
cd "$(dirname "$0")"
for e in elec20k_ht75 elec8k_mixed14 sea_mixed14 agrawal_mixed14 rbf_mixed14 sine_mixed14; do
  python run_cls.py $e --lib fugaxml
  python run_cls.py $e --lib fugaxml --jobs 16 --only "AMS,AMS_bs,SuccessiveHalving,AutoClass"
done
for e in friedman friedman_drift linear_abrupt hyperplane; do
  python run_reg.py $e
  python run_reg.py $e --jobs 16 --only "AMS,SuccessiveHalving"
done
for m in mae r2; do
  python run_reg.py friedman_drift --select $m --only "SuccessiveHalving*,Bandit*,AMS*"
done
