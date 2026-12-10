"""Mission-grouped k-fold cross-validation of Q-model settings on one iteration's advantage data: mean decision
regret (target max - target at argmax Q, value-scale units) and top-1 agreement, vs the policy's own choice.

  python scripts/cv_qvalue.py --iter 0 --folds 5
"""
import argparse, itertools, json

import numpy as np

from forge.learn import qvalue as qv

ap = argparse.ArgumentParser()
ap.add_argument('--iter', type=int, default=0)
ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--grid', default='[{"hidden":[64,64],"listw":1,"center":0},{"hidden":[32],"listw":0,"center":1},'
                '{"hidden":[64,64],"listw":0,"center":1},{"hidden":[32],"listw":1,"center":1}]')
ap.add_argument('--clip', type=float, default=3.0)
ap.add_argument('--drop', default='', help='comma list of features zeroed (ablation)')
a = ap.parse_args()

d = qv.load_dir(f'results/learn/pi{a.iter}/data')
X, y, g, pi, seed = d['X'], np.clip(d['y'], -a.clip, a.clip), d['g'], d['pi'], d['seed']
for nm in filter(None, a.drop.split(',')):
    X[:, qv.IX[nm]] = 0.0
seeds = np.unique(seed)
rng = np.random.default_rng(0)
fold = dict(zip(rng.permutation(seeds), itertools.cycle(range(a.folds))))
fid = np.array([fold[s] for s in seed])
print(f'iter {a.iter}: {len(y)} rows, {len(np.unique(g))} decisions, {len(seeds)} missions, {a.folds} folds')
base = qv.decision_metrics(pi, y, g)
print(f'  pi{a.iter} own choice      top-1 {base[0]:.3f}  regret {base[1]:.4f}')
for cfg in json.loads(a.grid):
    acc, reg, n = 0.0, 0.0, 0
    for k in range(a.folds):
        te = fid == k
        tr_seeds = np.unique(seed[~te])
        inner = np.isin(seed, rng.choice(tr_seeds, max(1, len(tr_seeds) // 8), replace=False)) & ~te
        tr = ~te & ~inner
        m = qv.MLP(hidden=tuple(cfg['hidden']), seed=k).fit(
            X[tr], y[tr], X[inner], y[inner], epochs=a.epochs, g=g[tr], gv=g[inner], listw=cfg['listw'],
            center=bool(cfg['center']), tau=cfg.get('tau', 0.1), wd=cfg.get('wd', 1e-4))
        nd = len(np.unique(g[te]))
        ac, rg = qv.decision_metrics(m.predict(X[te]), y[te], g[te])
        acc += ac * nd
        reg += rg * nd
        n += nd
    print(f'  {json.dumps(cfg):60s} top-1 {acc / n:.3f}  regret {reg / n:.4f}', flush=True)
