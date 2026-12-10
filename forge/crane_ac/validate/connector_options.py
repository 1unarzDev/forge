"""How many move_heavy options of the dev missions each connector class removes.

    PYTHONPATH=. .venv/bin/python -m forge.crane_ac.validate.connector_options

Dev missions: forge.mission.world.generate(seed, n_bases=8, load=4, scale=3), seeds 0-11.  For every move_heavy task
(one rigid litter / pallet / crate) the splitmerge planner's option generator (forge.exec.fleet.Fleet.options) runs
with the whole fleet idle at the depot at the task's release, once with the face check off (FACE_LOAD_FRAC = inf: the
capability layer before 12-06) and once per connector class.  Options are matched by (kind, bases, member units);
writes results/crane_ac/connector_options.csv: seed, task, object, mass, kind, n, options_without_faces and the
options left under each class.
"""
import csv
import math
import os
from collections import Counter

from forge.cap import mech
from forge.exec import fleet as F
from forge.mission.world import generate
from forge.spec.catalog_v2 import CONNECTORS

SEEDS = range(12)


def _reset():
    for c in (F.EDGE_CAP, F.ROUTERS, F.TOTES, F.REACH):
        c.clear()


def _keys(fl, task):
    _reset()
    idle = list(fl.bodies)
    opts = fl.options(task, idle, task.release)
    return Counter((o.kind, o.n, tuple(sorted(tuple(g) for g in o.groups)) if o.groups else tuple(
        sorted(u for b in o.members for u in fl.bodies[b].units))) for o in opts)


def main():
    classes = list(CONNECTORS)
    rows = []
    frac0, conn0 = mech.FACE_LOAD_FRAC, mech.CONNECTOR
    try:
        for seed in SEEDS:
            w = generate(seed, n_bases=8, load=4, scale=3)
            for t in w.tasks:
                if t.kind != 'move' or t.divisible:
                    continue
                obj = {2.0: 'litter', 1.2: 'pallet', 0.6: 'crate'}.get(t.length, '?')
                mech.FACE_LOAD_FRAC = math.inf
                base = _keys(F.Fleet(w, policy='splitmerge', seed=seed), t)
                mech.FACE_LOAD_FRAC = frac0
                left = {}
                for c in classes:
                    mech.CONNECTOR = c
                    left[c] = _keys(F.Fleet(w, policy='splitmerge', seed=seed), t)
                mech.CONNECTOR = conn0
                for kind in ('single', 'latched', 'coalition'):
                    b = Counter({k: v for k, v in base.items() if k[0] == kind})
                    r = dict(seed=seed, task=t.id, object=obj, mass=round(t.mass, 1), kind=kind,
                             options_without_faces=sum(b.values()))
                    for c in classes:
                        r[c] = sum((left[c] & b).values())
                    r['new_under_faces'] = sum(sum((left[c] - base).values()) for c in classes)
                    rows.append(r)
    finally:
        mech.FACE_LOAD_FRAC, mech.CONNECTOR = frac0, conn0
        _reset()
    os.makedirs('results/crane_ac', exist_ok=True)
    with open('results/crane_ac/connector_options.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    tasks = {(r['seed'], r['task']) for r in rows}
    tot = sum(r['options_without_faces'] for r in rows)
    print(f'{len(tasks)} move_heavy tasks, {tot} options without the face check')
    for c in classes:
        lost = tot - sum(r[c] for r in rows)
        dead = sum(1 for s, k in tasks if sum(r['options_without_faces'] for r in rows if (r['seed'], r['task']) == (s, k)) > 0
                   and sum(r[c] for r in rows if (r['seed'], r['task']) == (s, k)) == 0)
        by = {kind: sum(r['options_without_faces'] - r[c] for r in rows if r['kind'] == kind)
              for kind in ('single', 'latched', 'coalition')}
        byo = {o: sum(r['options_without_faces'] - r[c] for r in rows if r['object'] == o) for o in ('litter', 'pallet', 'crate')}
        print(f'{c}: {lost}/{tot} options infeasible ({lost / max(tot, 1):.1%}); by kind {by}; by object {byo}; '
              f'tasks left with no option {dead}')
    return rows


if __name__ == '__main__':
    main()
