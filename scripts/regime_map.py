"""Regime map from scripts/bench_fixed.py results: where the modular fleet's reshaping pays against equal-resource fixed
fleets, and what the modular fleet's overhead costs.

  python scripts/regime_map.py results/fixed/*.csv [--forge alns-greedy] [--out results/fixed/regime_map.csv]

Per regime: forge (default alns-greedy) minus each fixed-fleet method (fixed-ssi, fixed-alns, big-ssi, big-alns,
mono-menu-oracle) and minus ssi / menu-oracle, paired over test missions (mean ± s.e., W/T/L), plus fixed-best = the
better of fixed-ssi and fixed-alns by test mean (chosen on the test set: in the fixed fleet's favour).
Overhead runs (regimes o*: dock time, connector class) give forge's value against dock seconds per attempt; the
linear fit V(T) = V0 - k T and the break-even T* = (V_forge(25) - V_fixed) / k + 25 are printed.
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('csvs', nargs='+')
ap.add_argument('--forge', default='alns-greedy')
ap.add_argument('--out', default='')
a = ap.parse_args()

D = defaultdict(lambda: defaultdict(dict))        # regime -> method -> seed -> frac
MERGES = defaultdict(lambda: defaultdict(dict))
TD = {}
for p in a.csvs:
    for r in csv.DictReader(open(p)):
        D[r['regime']][r['method']][int(r['seed'])] = float(r['frac'])
        MERGES[r['regime']][r['method']][int(r['seed'])] = float(r['merges'])
        if r.get('t_dock'):
            TD[(r['regime'], r['method'])] = (float(r['t_dock']), float(r['p_dock']), r['connector'])


def paired(x, y):
    s = sorted(set(x) & set(y))
    d = np.array([x[k] - y[k] for k in s])
    if len(d) == 0:
        return None
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return d.mean(), se, int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum()), len(d)


FIX = ('fixed-ssi', 'fixed-alns', 'big-ssi', 'big-alns', 'mono-menu-oracle', 'ssi', 'menu-oracle', 'modular-menu-oracle', 'alns-ssi-frozen')
rows = []
print(f'{"regime":8s} {a.forge:>12s} ' + ' '.join(f'{m:>22s}' for m in ('fixed-best',) + FIX[:5]))
for reg in sorted(D):
    R = D[reg]
    if a.forge not in R:
        continue
    fb = max((m for m in ('fixed-ssi', 'fixed-alns') if m in R), key=lambda m: np.mean(list(R[m].values())),
             default=None)
    cells = []
    for m in (fb,) + FIX:
        if m is None or m not in R:
            cells.append('')
            continue
        st = paired(R[a.forge], R[m])
        name = 'fixed-best' if m is fb and len(cells) == 0 else m
        rows.append(dict(regime=reg, forge=a.forge, vs=name, vs_method=m, mean=round(st[0], 4), se=round(st[1], 4),
                         W=st[2], T=st[3], L=st[4], n=st[5],
                         forge_frac=round(np.mean(list(R[a.forge].values())), 4),
                         vs_frac=round(np.mean(list(R[m].values())), 4),
                         forge_merges=round(np.mean(list(MERGES[reg][a.forge].values())), 2)))
        cells.append(f'{st[0]:+.3f}±{st[1]:.3f} {st[2]}/{st[3]}/{st[4]}')
    print(f'{reg:8s} {np.mean(list(R[a.forge].values())):12.4f} ' + ' '.join(f'{c:>22s}' for c in cells[:6]))

# overhead: forge value vs dock time on the paper world (r0 + o* runs with the default connector)
pts = []
for reg in D:
    if a.forge in D[reg] and (reg, a.forge) in TD:
        T, p, conn = TD[(reg, a.forge)]
        if conn == 'f100_assumed' and (reg == 'r0' or reg.startswith('oT')):
            pts.append((T / p, np.mean(list(D[reg][a.forge].values())), reg))
if len(pts) >= 3:
    pts.sort()
    x = np.array([q[0] for q in pts])
    y = np.array([q[1] for q in pts])
    k, v0 = np.polyfit(x, y, 1)
    print('\nforge value vs expected dock seconds per attempt (T/p):',
          ', '.join(f'{q[2]} {q[0]:.0f}s {q[1]:.4f}' for q in pts))
    print(f'linear fit: V = {v0:.4f} {k * 1000:+.4f} per 1000 s of T/p')
    if 'r0' in D:
        for m in ('fixed-ssi', 'fixed-alns', 'big-alns'):
            if m in D['r0'] and k < 0:
                vf = np.mean(list(D['r0'][m].values()))
                print(f'  break-even vs {m} ({vf:.4f}): T/p* = {(v0 - vf) / -k:.0f} s per dock attempt')
if a.out:
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
