"""Per-family completion of two rows on paired seeds (e.g. forge vs a fixed design).

  python scripts/family_table.py A.csv:regime:method B.csv:regime:method [...]

Prints, per task family, the mean completed share over the seeds both rows share, the paired difference (first row
minus each other row) with s.e. and W/T/L, and each row's fixed-body notes (the design) once.
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np


def load(spec):
    path, reg, meth = spec.split(':')
    out, note = {}, None
    for r in csv.DictReader(open(path)):
        if r['regime'] == reg and r['method'] == meth and r.get('by_kind'):
            out[int(r['seed'])] = (float(r['frac']), json.loads(r['by_kind']))
            note = r.get('note')
    return out, note


rows = [(s, *load(s)) for s in sys.argv[1:]]
seeds = sorted(set.intersection(*(set(d) for _, d, _ in rows)))
fams = sorted({f for _, d, _ in rows for s in seeds for f in d[s][1]})
print(f'paired seeds: {len(seeds)} ({seeds[0]}..{seeds[-1]})')
for spec, _, note in rows:
    print(f'  {spec}: {note}')
hdr = ['family'] + [s.split(':', 1)[1] for s, _, _ in rows] + [f'd vs {s.split(":", 1)[1]}' for s, _, _ in rows[1:]]
print(' | '.join(hdr))


def cell(x):
    return x if x is not None else float('nan')


for f in ['frac'] + fams:
    vals = []
    for _, d, _ in rows:
        v = [d[s][0] if f == 'frac' else d[s][1].get(f) for s in seeds]
        vals.append(v)
    line = [f] + [f'{np.nanmean([cell(x) for x in v]):.3f}' for v in vals]
    for v in vals[1:]:
        dd = np.array([a - b for a, b in zip(vals[0], v) if a is not None and b is not None])
        if not len(dd):
            line.append('-')
            continue
        se = dd.std(ddof=1) / np.sqrt(len(dd)) if len(dd) > 1 else 0.0
        w, t = int((dd > 1e-9).sum()), int((abs(dd) <= 1e-9).sum())
        line.append(f'{dd.mean():+.3f}+-{se:.3f} ({w}/{t}/{len(dd) - w - t})')
    print(' | '.join(line))
