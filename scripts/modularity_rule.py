"""When does modularity pay? Empirical rule from scripts/bench_fixed.py runs on the frozen world (results/fixed/<dir>).

  python scripts/modularity_rule.py results/fixed/frz [--seeds 0-23] [--forge alns-greedy]

1. Family decomposition. Single-family missions (f1*) give delta_f = forge - fixed-best per family. A mixed mission's
   additive prediction is sum_f omega_f delta_f with omega_f its share of worth in family f (from the generated test
   missions); the measured delta minus the prediction is the variety premium (positive: mixing families is worth
   more to a reshaping fleet than the families are separately).
2. Dock time. Forge's value against the expected seconds per dock attempt T/p (regimes F0, oT*; connector f100); the
   linear fit V(T/p) and the break-even T/p* at which forge falls to the designed fixed fleet's F0 value.
3. Connector class. Forge's value and litter share by connector class (face mass per base, bending strength) next to
   the monolithic fixed fleet: does a stronger latch close the litter gap?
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
ap.add_argument('--bases', type=int, default=8)
a = ap.parse_args()

D = defaultdict(lambda: defaultdict(dict))         # regime -> method -> seed -> frac
K = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))     # regime -> method -> family -> shares
META = {}
for p in glob.glob(os.path.join(a.dir, '*.csv')):
    for r in csv.DictReader(open(p)):
        D[r['regime']][r['method']][int(r['seed'])] = float(r['frac'])
        if r.get('by_kind'):
            for f, v in json.loads(r['by_kind']).items():
                K[r['regime']][r['method']][f].append(v)
        META[(r['regime'], r['method'])] = r


def mean(x):
    return float(np.mean(list(x.values())))


def paired(x, y):
    s = sorted(set(x) & set(y))
    d = np.array([x[k] - y[k] for k in s])
    return d.mean(), (d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0), len(d)


def fixed_best(reg):
    c = [m for m in ('fixed-ssi', 'fixed-alns') if m in D[reg]]
    return max(c, key=lambda m: mean(D[reg][m])) if c else None


# ---------------------------------------------------------------- 1. family decomposition
FAM_REG = {'f1H': {'move_heavy': 1.0}, 'f1T': {'move_small': 1.0}, 'f1R': {'reach': 1.0}, 'f1W': {'tow': 1.0},
           'f1I': {'inspect': 1.0}, 'f2HT': {'move_small': 0.4, 'move_heavy': 0.2},
           'f2RW': {'reach': 0.15, 'tow': 0.1}, 'f3HTR': {'move_small': 0.4, 'move_heavy': 0.2, 'reach': 0.15},
           'f5': None}
SINGLE = {'f1H': 'move_heavy', 'f1T': 'move_small', 'f1R': 'reach', 'f1W': 'tow', 'f1I': 'inspect'}
print('== 1. family decomposition (no manipulation tasks; forge = %s, fixed = fixed-best)' % a.forge)
delta = {}
for reg in SINGLE:
    if reg in D and a.forge in D[reg] and fixed_best(reg):
        m, s, n = paired(D[reg][a.forge], D[reg][fixed_best(reg)])
        delta[SINGLE[reg]] = m
        print(f'  {reg:6s} {SINGLE[reg]:11s} forge {mean(D[reg][a.forge]):.3f} fixed {mean(D[reg][fixed_best(reg)]):.3f}'
              f'  delta {m:+.4f} ± {s:.4f} (n={n})')
if len(delta) == len(SINGLE):
    from forge.mission.world import generate_v2
    seeds = sorted(D['f5'][a.forge]) if 'f5' in D else list(range(24))
    for reg, mix in FAM_REG.items():
        if reg in SINGLE or reg not in D or a.forge not in D[reg] or not fixed_best(reg):
            continue
        kw = {'manip': {'share': 0.0}, **({'mix': mix} if mix else {})}
        worth = defaultdict(float)
        for s in seeds:
            w = generate_v2(s, a.bases, load=4.0, scale=3.0, **kw)
            for t in w.tasks:
                fam = ('move_small' if t.divisible else 'move_heavy') if t.kind == 'move' else t.kind
                worth[fam] += t.worth * (t.n_items if t.kind == 'move' and t.divisible else 1)
        tot = sum(worth.values())
        pred = sum(worth[f] / tot * delta[f] for f in worth)
        m, s, n = paired(D[reg][a.forge], D[reg][fixed_best(reg)])
        print(f'  {reg:6s} measured {m:+.4f} ± {s:.4f}  additive prediction {pred:+.4f}  variety premium {m - pred:+.4f}'
              '   worth shares ' + ' '.join(f'{f}:{worth[f] / tot:.2f}' for f in sorted(worth)))

# ---------------------------------------------------------------- 2. dock time
print('\n== 2. dock time (connector f100): forge value vs expected seconds per dock attempt T/p')
pts = []
for reg in ('F0', 'oT0', 'oT60', 'oT120', 'oT240'):
    r = META.get((reg, a.forge))
    if r and r['connector'] == 'f100_assumed':
        tp = float(r['t_dock']) / float(r['p_dock'])
        pts.append((tp, mean(D[reg][a.forge]), reg, float(np.mean([float(x) for x in [r['merges']]]))))
merges = {reg: np.mean([float(rr['merges']) for p in glob.glob(os.path.join(a.dir, f'{reg}_mod.csv'))
                        for rr in csv.DictReader(open(p)) if rr['method'] == a.forge]) for _, _, reg, _ in pts}
for tp, v, reg, _ in sorted(pts):
    print(f'  {reg:6s} T/p {tp:6.1f} s   value {v:.4f}   merges/mission {merges[reg]:.1f}')
if len(pts) >= 3 and 'F0' in D and fixed_best('F0'):
    x = np.array([q[0] for q in pts])
    y = np.array([q[1] for q in pts])
    k, v0 = np.polyfit(x, y, 1)
    vf = mean(D['F0'][fixed_best('F0')])
    print(f'  fit V = {v0:.4f} {k * 100:+.4f} per 100 s of T/p;  fixed-best F0 {vf:.4f}'
          + (f';  break-even T/p* = {(v0 - vf) / -k:.0f} s per dock attempt' if k < 0 else ''))

# ---------------------------------------------------------------- 3. connector class
print('\n== 3. connector class: forge value and litter / crate share')
from forge.exec import fixed as _fx                                     # noqa: E402
from forge.spec.catalog_v2 import CONNECTORS                            # noqa: E402
_fx.register()
fb = fixed_best('F0')
rows = [('F0', 'f100_assumed')] + [(r, c) for r, c in (('oQC11', 'qc11'), ('oQC20', 'qc20'), ('oQC40', 'qc40'),
                                                        ('oHOT', 'hotdock'), ('oIdeal', 'monolithic'))]
for reg, conn in rows:
    if reg not in D or a.forge not in D[reg]:
        continue
    c = CONNECTORS[conn]
    kk = K[reg][a.forge]
    lit = np.mean(kk['litter']) if kk.get('litter') else float('nan')
    cra = np.mean(kk['crate']) if kk.get('crate') else float('nan')
    m, s, n = paired(D[reg][a.forge], D['F0'][fb]) if fb else (float('nan'), 0, 0)
    print(f'  {conn:13s} face {c.face_mass * 6:.2f} kg/base  bend {min(c.bending, 9999):6.1f} N·m   value '
          f'{mean(D[reg][a.forge]):.4f}  vs fixed-best {m:+.4f} ± {s:.4f}   litter {lit:.3f}  crate {cra:.3f}')
if fb:
    kk = K['F0'][fb]
    print(f'  fixed fleet ({fb}, monolithic)                       value {mean(D["F0"][fb]):.4f}'
          f'                          litter {np.mean(kk["litter"]):.3f}  crate {np.mean(kk["crate"]):.3f}')
