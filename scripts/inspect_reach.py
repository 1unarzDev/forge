"""Which camera-body shapes can reach each inspection node from the depot (router time finite), on V2 missions.

  python scripts/inspect_reach.py [--seeds 0-11 | --seed-list 29841,29842,...] [--out results/fixed/inspect_reach.txt]

Explains the inspect family gap between forge and fixed designs whose cameras sit on single mecanum bases: rubble
nodes behind gaps need a longer (or big-wheel) body, low-ceiling slots need a single base, so no one fixed shape
reaches every inspection; a modular fleet reshapes per task.
"""
import argparse
import math
import subprocess
import sys
from collections import Counter

from forge.exec import fleet as fl
from forge.exec.fleet import Fleet
from forge.mission.world import generate_v2

SHAPES = {'Bm435+cam': [('Bm435', ['camera'])], 'Bbig+cam': [('Bbig', ['camera'])],
          'row2 Bm312+cam,Bm435': [('Bm312', ['camera']), ('Bm435', [])],
          'row3 Bm117+cam,Bbig,Bm312': [('Bm117', ['camera']), ('Bbig', []), ('Bm312', [])],
          'row2 Bbig+cam,Bm117': [('Bbig', ['camera']), ('Bm117', [])]}

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='0-11', help='range lo-hi')
ap.add_argument('--seed-list', default=None, help='comma list (overrides --seeds), e.g. the final 8-base seeds')
ap.add_argument('--out', default=None, help='also write the report here (with command, commit, world, seeds)')
a = ap.parse_args()
if a.seed_list:
    seeds = [int(x) for x in a.seed_list.split(',')]
else:
    lo, _, hi = a.seeds.partition('-')
    seeds = list(range(int(lo), int(hi or lo) + 1))
per, combos, n = Counter(), Counter(), 0
for seed in seeds:
    w = generate_v2(seed, n_bases=8, load=4.0, scale=3.0)
    f = Fleet(w, 'greedy', 0)
    tasks = w.tasks.values() if isinstance(w.tasks, dict) else w.tasks
    for t in (t for t in tasks if t.kind == 'inspect'):
        ok = set()
        for k, spec in SHAPES.items():
            us = [fl.Unit(i, b, list(at)) for i, (b, at) in enumerate(spec)]
            if math.isfinite(f.router.time(lambda us=us: fl.compose(us, 'row'), w.depot, t.a, fl.sig_exact(us, 'row'))):
                ok.add(k)
        n += 1
        per.update(ok)
        combos[tuple(sorted(ok))] += 1
try:
    commit = subprocess.run(['git', 'rev-parse', '--short=8', 'HEAD'], capture_output=True, text=True).stdout.strip()
except OSError:
    commit = '?'
L = [f'command: python scripts/inspect_reach.py {" ".join(sys.argv[1:])}',
     f'commit: {commit}',
     'world: generate_v2(seed, n_bases=8, load=4.0, scale=3.0) = frozen V2 (paper-world-v1), physical layer off; '
     'reach = finite router time depot -> inspection node for the body shape (forge.exec.fleet.Router, F-100 faces)',
     f'seeds: {len(seeds)} ({seeds[0]}..{seeds[-1]})',
     f'{n} inspection tasks; reachable by:']
L += [f'  {k:28s} {per[k]:3d}/{n} ({per[k] / n:.2f})' for k in SHAPES]
L += [f'  any shape                    {n - combos[()]:3d}/{n}', 'reachable-set histogram:']
L += [f'  {v:3d}  {" | ".join(k) or "(none)"}' for k, v in combos.most_common()]
print('\n'.join(L))
if a.out:
    with open(a.out, 'w') as f:
        f.write('\n'.join(L) + '\n')
