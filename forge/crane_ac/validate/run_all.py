"""Regenerate results/crane_ac/validation.csv: every scenario (CRANE vs the MuJoCo twin) plus the speed table.

    NUMBA_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python -m forge.crane_ac.validate.run_all [--only s1,s2,...] [--no-speed]

Columns: scenario, metric, crane, mujoco, unit, note.  Sections: s1..s5 (scenarios), sens (CRANE solver-parameter
sweep), speed (throughput; set TMPDIR to a disk path if /tmp is a full tmpfs, NVRTC writes there).  A blank crane or mujoco cell means the metric is a comparison
of the two (an RMSE between trajectories) or exists in one engine only.  Each scenario's rows are written as soon as it
finishes, so a partial run still leaves a valid file (rows of the scenarios not re-run are kept from the old file).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import numpy as np

COLS = ('scenario', 'metric', 'crane', 'mujoco', 'unit', 'note')
OUT = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'crane_ac', 'validation.csv')
ORDER = ('s1', 's2', 's3', 's4', 's5', 'sens', 'speed')


def _cell(v):
    if isinstance(v, (float, np.floating)):
        return '' if math.isnan(v) else f'{float(v):.6g}'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def _load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def _write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    key = lambda r: ORDER.index(r['scenario'].split()[0]) if r['scenario'].split()[0] in ORDER else len(ORDER)
    rows = sorted(rows, key=key)                       # stable: keeps each scenario's own row order
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: _cell(r.get(c, '')) for c in COLS})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='comma list of s1,s2,s3,s4,s5,sens,speed')
    ap.add_argument('--no-speed', action='store_true')
    ap.add_argument('--out', default=os.path.normpath(OUT))
    a = ap.parse_args(argv)
    todo = [s for s in ORDER if (not a.only or s in a.only.split(',')) and not (s == 'speed' and a.no_speed)]
    from forge.crane_ac.validate import s1_single, s2_pair, s3_stack, s4_arm, s5_dock, sensitivity, speed
    mods = dict(s1=s1_single, s2=s2_pair, s3=s3_stack, s4=s4_arm, s5=s5_dock, sens=sensitivity, speed=speed)
    rows = _load(a.out)
    for s in todo:
        t = time.time()
        new = mods[s].run()
        rows = [r for r in rows if r['scenario'].split()[0] != s] + new
        _write(a.out, rows)
        print(f'{s}: {len(new)} rows, {time.time() - t:.0f} s', flush=True)
    print(a.out)


if __name__ == '__main__':
    main()
