"""Do the dev missions discriminate decision rules? greedy vs random split-merge vs tuned-free menu across
load (tasks per base) and site scale. Writes results/dev/pressure.csv."""
import csv, sys
import numpy as np
from forge.mission.world import generate
from forge.exec.fleet import Fleet
from forge.exec.baselines import RandomFleet
from forge.exec import cache
cache.load()
rows = []
for load in (2.0, 4.0, 6.0):
    for scale in (1.0, 3.0):
        for seed in range(6):
            w = generate(seed, n_bases=8, load=load, scale=scale)
            g = Fleet(w, 'splitmerge', seed, score='lam', lam=0.002, prune=True).run()['frac']
            r = np.mean([RandomFleet(w, mode='task', seed=seed, rseed=seed * 10 + k).run()['frac'] for k in range(3)])
            s = Fleet(w, 'singles', seed).run()['frac']
            rows.append(dict(load=load, scale=scale, seed=seed, greedy=g, random=round(r, 4), singles=s))
        sub = [x for x in rows if x['load'] == load and x['scale'] == scale]
        d = np.array([x['greedy'] - x['random'] for x in sub])
        print(f'load {load} scale {scale}: greedy {np.mean([x["greedy"] for x in sub]):.3f} random '
              f'{np.mean([x["random"] for x in sub]):.3f} singles {np.mean([x["singles"] for x in sub]):.3f} '
              f'greedy-random {d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(len(d)):.3f}', flush=True)
cache.save()
with open('results/dev/pressure.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
