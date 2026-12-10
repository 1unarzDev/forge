"""Designer-knows-the-distribution test: forge vs the converged fixed design (designed on F0) when the test missions
differ, next to the fixed design tuned on the shifted distribution itself (oracle designer).

  python scripts/shift_table.py results/fixed/conv [--forge alns-greedy] [--fixed fixed-alns]

Regime labels (scripts/bench_fixed.py --regime): X = forge and fixed-converged (designs/F0c.json), Xb = fixed with the
equal-budget (528) design (designs/F0.json), Xo = oracle designer (converged budget, tuned on X's own training seeds).
Rows: forge - fixed-converged, forge - fixed-528, forge - oracle designer, and oracle - converged (how much of the
fixed fleet's loss is having been designed for another distribution). mean +- s.e. over paired seeds, W/T/L.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('dir')
ap.add_argument('--forge', default='alns-greedy')
ap.add_argument('--fixed', default='fixed-alns')
ap.add_argument('--kinds', action='store_true', help='family shares per row')
a = ap.parse_args()

D = defaultdict(dict)                     # (regime, method) -> seed -> frac
K = defaultdict(lambda: defaultdict(list))
for p in glob.glob(os.path.join(a.dir, '*.csv')):
    for r in csv.DictReader(open(p)):
        D[(r['regime'], r['method'])][int(r['seed'])] = float(r['frac'])
        if r.get('by_kind'):
            for f, v in json.loads(r['by_kind']).items():
                K[(r['regime'], r['method'])][f].append(v)


def pair(x, y):
    s = sorted(set(x) & set(y))
    if not s:
        return '-'
    d = np.array([x[k] - y[k] for k in s])
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    w, t, l = int((d > 1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())
    return f'{d.mean():+.4f} ± {se:.4f} ({w}/{t}/{l}, n={len(d)})'


def mean(x):
    return f'{np.mean(list(x.values())):.4f}' if x else '  -   '


base = {r for r, _ in D}
regs = sorted((r for r in base if not (r[-1] in 'bo' and r[:-1] in base)), key=lambda r: (r != 'F0', r))
print(f'forge = {a.forge}, fixed = {a.fixed}; values are mean value shares')
for r in regs:
    fg, fc = D.get((r, a.forge), {}), D.get((r, a.fixed), {})
    fb, fo = D.get((r + 'b', a.fixed), {}), D.get((r + 'o', a.fixed), {})
    if not fg and not fc:
        continue
    print(f'== {r}: forge {mean(fg)}  fixed-converged {mean(fc)}  fixed-528 {mean(fb)}  oracle-designer {mean(fo)}')
    print(f'   forge - fixed-converged  {pair(fg, fc)}')
    print(f'   forge - fixed-528        {pair(fg, fb)}')
    print(f'   forge - oracle designer  {pair(fg, fo)}')
    print(f'   oracle - converged       {pair(fo, fc)}')
    if a.kinds:
        fams = sorted(set(K[(r, a.forge)]) | set(K[(r, a.fixed)]))
        print('   family share  ' + ' '.join(f'{f:>7s}' for f in fams))
        for lab, key in (('forge', (r, a.forge)), ('fixed-conv', (r, a.fixed)), ('oracle', (r + 'o', a.fixed))):
            if K[key]:
                print(f'   {lab:12s}  ' + ' '.join(f'{np.mean(K[key][f]):7.3f}' if K[key].get(f) else '      -'
                                               for f in fams))
