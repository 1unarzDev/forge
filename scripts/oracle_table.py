"""Gap table from results/dev/oracle_*.csv: per method mean value share of the bound (value / bound), gap
(1 - value / bound), first-wave share of the single-stage DP optimum, certificate violations, seconds.

Rows of all given files are pooled per world (e.g. a separate rollout / ALNS run on the same missions); a mission's
bound is the smallest proven bound any run reports for it (every one is valid), and 'best-known' is the best
method value per mission.

  python scripts/oracle_table.py results/dev/oracle_v1.csv [results/dev/oracle_v1_rollout.csv ...]
"""
import csv
import sys
from collections import defaultdict

import numpy as np

pool = defaultdict(list)
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        pool[r['world']].append(r)

for world, rows in pool.items():
    b, w, tr, inc = {}, {}, {}, {}
    for r in rows:
        s = r['mission']
        b[s] = min(b.get(s, np.inf), float(r['bound']))
        w[s] = float(r['worth'])
        tr[s] = float(r['trivial'])
        inc[s] = max(inc.get(s, 0.0), float(r['relax_incumbent']))
    by = defaultdict(dict)
    for r in rows:
        if r['method'] != 'bound-only':
            by[r['method']][r['mission']] = r
    ms = sorted(b)
    print(f'{world}: {len(ms)} missions; bound / worth {np.mean([b[s] / w[s] for s in ms]):.3f}, '
          f'trivial / worth {np.mean([tr[s] / w[s] for s in ms]):.3f}, '
          f'relaxation incumbent / bound {np.mean([inc[s] / b[s] for s in ms]):.4f}')
    if not by:
        continue
    best = {s: max(float(rs[s]['value']) for rs in by.values() if s in rs) for s in ms if any(s in rs for rs in by.values())}
    print(f"{'method':22s} {'n':>3s} {'value/worth':>11s} {'value/bound':>11s} {'gap':>14s} {'wave/DP':>8s} "
          f"{'viol':>5s} {'s/mission':>9s}")
    table = []
    for m, rs in by.items():
        rr = list(rs.values())
        vb = np.array([float(r['value']) / b[r['mission']] for r in rr])
        vw = np.array([float(r['frac']) for r in rr])
        wave = np.array([float(r['first_wave']) / float(r['dp_first_wave']) if float(r['dp_first_wave']) > 0 else 1.0
                         for r in rr])
        table.append((vb.mean(), m, len(rr), vw.mean(), vb, wave.mean(), sum(int(r['violations']) for r in rr),
                      np.mean([float(r['secs']) for r in rr])))
    vbb = np.array([best[s] / b[s] for s in best])
    table.append((vbb.mean(), 'best-known', len(vbb), np.mean([best[s] / w[s] for s in best]), vbb, np.nan, 0, np.nan))
    for _, m, n, vw, vb, wave, viol, secs in sorted(table, key=lambda z: -z[0]):
        se = vb.std(ddof=1) / np.sqrt(len(vb)) if len(vb) > 1 else 0.0
        print(f'{m:22s} {n:3d} {vw:11.4f} {vb.mean():11.4f} {1 - vb.mean():8.4f}±{se:.4f} {wave:8.3f} {viol:5d} '
              f'{secs:9.1f}')
    print(f"oracle seconds/mission: columns {np.mean([float(r['secs_cols']) for r in rows]):.0f}, "
          f"relaxation {np.mean([float(r['secs_cp']) for r in rows]):.0f}, "
          f"DP {np.mean([float(r['secs_dp']) for r in rows]):.2f}")
