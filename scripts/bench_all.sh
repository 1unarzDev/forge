#!/bin/sh
# Rebuild every dev result after a model change (sequential: the machine is shared).
export PYTHONPATH=. TMPDIR=$PWD/.tmp
nice -n 10 .venv/bin/python scripts/bench_dev.py --seeds 12 --bases 8 --K 6 --out results/dev/policies.csv > results/dev/b8.log 2>&1
nice -n 10 .venv/bin/python scripts/bench_baselines.py --seeds 12 --bases 8 --workers 4 --out results/dev/baselines.csv > results/dev/bb8.log 2>&1
nice -n 10 .venv/bin/python scripts/bench_dev.py --seeds 6 --bases 20 --K 4 --train 4 --out results/dev/policies20.csv > results/dev/b20.log 2>&1
nice -n 10 .venv/bin/python scripts/dashboard.py > /dev/null
