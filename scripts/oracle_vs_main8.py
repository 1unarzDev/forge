"""Clairvoyant bound on the dynamic dev missions (bench_oracle.py --dynamic --methods '') against the recorded method
values of results/dev/main8.csv (same generator call: 8 bases, load 4, scale 3, arrival 0.5). Missions are matched by
name and worth must agree (otherwise the world changed since main8 and the row is skipped).

  python scripts/oracle_vs_main8.py results/dev/oracle_v1_dyn.csv results/dev/main8.csv
"""
import csv
import sys
from collections import defaultdict

import numpy as np

orc = {r['mission']: r for r in csv.DictReader(open(sys.argv[1]))}
rows = list(csv.DictReader(open(sys.argv[2])))
gap = defaultdict(list)
skipped = set()
for r in rows:
    o = orc.get(r['mission'])
    if o is None:
        continue
    worth = float(r['value']) / float(r['frac']) if float(r['frac']) > 0 else None
    if worth is None or abs(worth - float(o['worth'])) > 0.01 * float(o['worth']):
        skipped.add(r['mission'])
        continue
    gap[r['method']].append(float(r['value']) / float(o['bound']))
print(f'{len(orc)} bounded missions; skipped (world changed): {sorted(skipped)}')
print(f"bound / worth {np.mean([float(o['bound']) / float(o['worth']) for o in orc.values()]):.3f}")
for m, v in sorted(gap.items(), key=lambda kv: -np.mean(kv[1])):
    v = np.array(v)
    print(f'{m:22s} n={len(v):2d} value/bound {v.mean():.4f}  gap {1 - v.mean():.4f} ± {v.std(ddof=1) / np.sqrt(len(v)):.4f}')
