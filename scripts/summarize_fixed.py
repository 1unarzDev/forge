"""Summaries of scripts/bench_fixed.py runs: per regime, mean ± s.e. of the value share per method and paired
differences (mean ± s.e., W/T/L over test missions) of every method against the references.

  python scripts/summarize_fixed.py results/fixed/*.csv [--ref alns-greedy,splitmerge-rollout] [--out table.csv]
"""
import argparse
import csv
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('csvs', nargs='+')
ap.add_argument('--ref', default='alns-greedy,splitmerge-rollout,fixed-alns')
ap.add_argument('--out', default='')
ap.add_argument('--tie', type=float, default=1e-9)
ap.add_argument('--kinds', default='', help='comma-separated methods: per-family value share table (by_kind column)')
a = ap.parse_args()
import json                              # noqa: E402
kinds = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))     # regime -> family -> method -> [share]

data = defaultdict(dict)                 # regime -> method -> seed -> frac
notes = defaultdict(dict)
for p in a.csvs:
    with open(p) as f:
        for r in csv.DictReader(f):
            data[r['regime']].setdefault(r['method'], {})[int(r['seed'])] = float(r['frac'])
            notes[r['regime']][r['method']] = r.get('note', '')
            if r.get('by_kind'):
                for k, v in json.loads(r['by_kind']).items():
                    kinds[r['regime']][k][r['method']].append(v)


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


out = []
for reg in sorted(data):
    D = data[reg]
    print(f'== regime {reg}')
    for m in sorted(D, key=lambda m: -np.mean(list(D[m].values()))):
        v = np.array(list(D[m].values()))
        print(f'  {m:20s} {v.mean():.4f} ± {se(v):.4f}  (n={len(v)})')
        out.append(dict(regime=reg, method=m, ref='', mean=round(v.mean(), 4), se=round(se(v), 4), n=len(v), W='', T='',
                        L='', note=notes[reg].get(m, '')))
    for ref in a.ref.split(','):
        if ref not in D:
            continue
        for m in D:
            if m == ref:
                continue
            s = sorted(set(D[m]) & set(D[ref]))
            if not s:
                continue
            d = np.array([D[ref][k] - D[m][k] for k in s])
            W, T, L = int((d > a.tie).sum()), int((abs(d) <= a.tie).sum()), int((d < -a.tie).sum())
            print(f'  {ref:18s} - {m:20s} {d.mean():+.4f} ± {se(d):.4f}  W/T/L {W}/{T}/{L}  (n={len(s)})')
            out.append(dict(regime=reg, method=m, ref=ref, mean=round(d.mean(), 4), se=round(se(d), 4), n=len(s),
                            W=W, T=T, L=L, note=''))
    if a.kinds and kinds[reg]:
        ms = [m for m in a.kinds.split(',') if any(m in kinds[reg][k] for k in kinds[reg])]
        print('  family share  ' + ' '.join(f'{m[:12]:>12s}' for m in ms))
        for k in sorted(kinds[reg]):
            print(f'  {k:13s} ' + ' '.join(f'{np.mean(kinds[reg][k][m]) if kinds[reg][k][m] else float("nan"):12.3f}'
                                           for m in ms))
if a.out:
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
