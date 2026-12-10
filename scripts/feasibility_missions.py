"""Dev missions with and without the learned feasibility hook (greedy split-merge, expected mode; values with the
hook are risk-discounted expected values).  PYTHONPATH=. python scripts/feasibility_missions.py 0 1 2 3"""
import sys, time
from forge.exec.fleet import Fleet
from forge.learn.feasibility import load_hook
from forge.mission.world import generate
seeds = [int(x) for x in sys.argv[1:]] or [0, 1, 2]
cfgs = [('off', None), ('faults p.5', load_hook(p_min=0.5, wear='faults')),
        ('faults p.8', load_hook(p_min=0.8, wear='faults')), ('harness p.5', load_hook(p_min=0.5, wear='harness'))]
for s in seeds:
    w = generate(s, n_bases=8)
    row = []
    for nm, h in cfgs:
        t = time.time()
        r = Fleet(w, 'splitmerge', 0, False, score='lam', lam=0.002, feasibility=h).run()
        row.append(f'{nm}: frac {r["frac"]:.3f} done {r["tasks_done"]}/{r["n_tasks"]} merges {r["merges"]}')
    print(f'seed {s}: ' + ' | '.join(row), flush=True)
