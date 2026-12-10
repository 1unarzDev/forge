import sys
import numpy as np
from forge.mission.world import generate
from forge.exec.fleet import Fleet
V = {'eager': dict(lazy=False), 'lazy': dict(lazy=True),
     'lazy-l0.005': dict(lazy=True, score='lam', lam=0.005), 'lazy-l0.01': dict(lazy=True, score='lam', lam=0.01),
     'lazy-l0.002': dict(lazy=True, score='lam', lam=0.002)}
res = {k: [] for k in V}
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    w = generate(seed, n_bases=8)
    for k, kw in V.items():
        res[k].append(Fleet(w, 'splitmerge', seed, **kw).run()['frac'])
for k, v in res.items():
    print(f'{k:14s} mean {np.mean(v):.3f}', np.round(v, 3))
