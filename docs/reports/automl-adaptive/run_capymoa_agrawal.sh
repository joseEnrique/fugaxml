#!/bin/bash
# The Agrawal CapyMOA runs (the longest: AutoClass ~9 min per run) were killed
# twice in a combined queue (7.7 GB RAM, other JVMs); they were finally run as
# two processes after queue 2 of run_capymoa.sh, AutoClass run0 having been
# recorded by an earlier attempt (hence --first-run 1); that AutoClass process
# died again after run1 (memory, while the test suite ran) and runs 2-4 were
# resumed with --first-run 2.
cd "$(dirname "$0")"
python run_cls.py agrawal_mixed14 --lib capymoa --only "SuccessiveHalving,Bandit,SuccessiveHalving_bs,single:*,single_bs:*" > raw/capymoa_agrawal_b.log 2>&1 &
python run_cls.py agrawal_mixed14 --lib capymoa --only AutoClass --first-run 1 > raw/capymoa_agrawal_ac.log 2>&1 &
wait
