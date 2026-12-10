"""Paired summary of one or more result CSVs (policies.csv columns): mean value share per method and paired
differences against reference methods over the seeds every method shares.

  python scripts/summarize.py results/dev/main8.csv [more.csv ...] [--refs ssi,menu-oracle] [--out merged.csv]
"""
import argparse
import csv
import math

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('files', nargs='+')
ap.add_argument('--refs', default='ssi,menu-oracle,splitmerge-rollout')
ap.add_argument('--out', default='')
a = ap.parse_args()

rows, seen = [], set()
for f in a.files:
    with open(f) as fh:
        for r in csv.DictReader(fh):
            k = (r['mission'], r['method'])
            if k not in seen:                      # first file wins on duplicates
                seen.add(k)
                rows.append(r)
if a.out:
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

methods = list(dict.fromkeys(r['method'] for r in rows))
val = {m: {r['mission']: float(r['frac']) for r in rows if r['method'] == m} for m in methods}
secs = {m: [float(r['secs'] or 0) for r in rows if r['method'] == m] for m in methods}
common = set.intersection(*(set(v) for v in val.values()))
print(f'{len(common)} missions shared by all {len(methods)} methods')
for m in sorted(methods, key=lambda m: -np.mean(list(val[m].values()))):
    v = np.array(list(val[m].values()))
    print(f'  {m:22s} {v.mean():.4f} ± {v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0:.4f}  '
          f'(n={len(v)})  {np.mean(secs[m]):.1f} s/mission')
for ref in a.refs.split(','):
    if ref not in val:
        continue
    for m in methods:
        if m == ref:
            continue
        ks = sorted(set(val[m]) & set(val[ref]))
        if len(ks) < 2:
            continue
        d = np.array([val[m][k] - val[ref][k] for k in ks])
        print(f'  {m:22s} - {ref:18s} {d.mean():+.4f} ± {d.std(ddof=1) / math.sqrt(len(d)):.4f}  '
              f'(W/T/L {int((d > 1e-9).sum())}/{int((abs(d) <= 1e-9).sum())}/{int((d < -1e-9).sum())}, n={len(d)})')
