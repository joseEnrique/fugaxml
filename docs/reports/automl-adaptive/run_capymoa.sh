#!/bin/bash
# CapyMOA runs of automl2 (two sequential queues in parallel; ~2 h on this machine).
# The CapyMOA rows of the experiments shared with docs/reports/automl (SH, Bandit,
# AutoClass on elec8k/sea, SH and Bandit on elec20k) are imported by import_previous.py.
cd "$(dirname "$0")"
(python run_cls.py agrawal_mixed14 --lib capymoa) > raw/capymoa_agrawal.log 2>&1 &
(
python run_cls.py rbf_mixed14 --lib capymoa
python run_cls.py sine_mixed14 --lib capymoa
python run_cls.py elec20k_ht75 --lib capymoa --only "AutoClass,single:*"
python run_cls.py elec8k_mixed14 --lib capymoa --only "single:*"
python run_cls.py sea_mixed14 --lib capymoa --only "single:*"
) > raw/capymoa_queue2.log 2>&1 &
wait
