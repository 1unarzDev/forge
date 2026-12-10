"""Approximate policy iteration for the learned option value (forge/learn/qvalue.py).

  gen    run pi_k (pi_0 = greedy; pi_k = argmax Q_{k-1}) with epsilon exploration on training missions (seeds
         1000 + i, the same for every k; conditions from qvalue.train_config) and write advantage targets of pi_k, one file per
         mission, to results/learn/pi{k}/data/ (incremental: existing files are skipped, so a kill loses little)
  train  fit Q_k on results/learn/pi{k}/data -> results/learn/q{k}.npz (the model that defines pi_{k+1});
         holds out 15 % of the missions for early stopping and decision metrics
  val    run greedy and pi_1..pi_{k+1} on validation missions (seeds 5000+, training conditions) -> mean frac

  python scripts/learn_qvalue.py gen --iter 0 --n 120 --workers 3
  python scripts/learn_qvalue.py train --iter 0
  python scripts/learn_qvalue.py val --iter 0 --n 24
"""
import argparse, fcntl, glob, json, os, pickle, sys, time
from multiprocessing import Pool

import numpy as np

from forge.exec import cache, fleet
from forge.learn import qvalue as qv

ap = argparse.ArgumentParser()
ap.add_argument('cmd', choices=('gen', 'train', 'val'))
ap.add_argument('--iter', type=int, default=0)
ap.add_argument('--n', type=int, default=100)
ap.add_argument('--start', type=int, default=0)
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--explore', type=float, default=0.1)
ap.add_argument('--rep', type=int, default=0, help='gen: replicate index (other exploration and recorded decisions)')
ap.add_argument('--world', default='v1', choices=('v1', 'v2first', 'v2', 'v2var', 'mix'),
                help='mission generator for gen/val (qv.world_of); v2 / mix runs live under results/learn/<world>/')
ap.add_argument('--exact-keys', action='store_true', help='Fleet.EXACT_KEYS for gen/val (arrangement-exact caches)')
ap.add_argument('--only', default='', help='gen: explicit comma list of training seeds')
ap.add_argument('--minb', type=int, default=0, help='gen: only missions with at least this many bases')
ap.add_argument('--small_first', type=int, default=0, help='gen: small fleets first even with --only / ranges '
                                                              '(a second process sharing an iteration from the other end)')
ap.add_argument('--maxb', type=int, default=99, help='gen/val: only missions with at most this many bases')
ap.add_argument('--hidden', default='128,64')
ap.add_argument('--epochs', type=int, default=80)
ap.add_argument('--pool', type=int, default=1, help='train on data of the last `pool` iterations (1: on-policy only)')
ap.add_argument('--clip', type=float, default=3.0, help='targets clipped to +-clip (value-scale units)')
ap.add_argument('--listw', type=float, default=0.0, help='weight of the listwise (ListNet) term')
ap.add_argument('--tau', type=float, default=0.1, help='target softmax temperature of the listwise term')
ap.add_argument('--wd', type=float, default=1e-3)
ap.add_argument('--warm', type=int, default=1, help='train: warm-start Q_k from Q_{k-1}')
ap.add_argument('--ens', type=int, default=3, help='bagged ensemble members')
ap.add_argument('--center', type=int, default=1, help='decision-centred (shift-invariant) regression')
ap.add_argument('--persist', type=int, default=1, help='load / merge the shared on-disk mechanics cache (0: per-process caches only; the merged pickle grows to GBs under exact keys)')
ap.add_argument('--target', default='known', choices=('known', 'full'),
                help='gen: advantage targets from known tasks (rollout-visible) or the full mission (future arrivals)')
ap.add_argument('--extra', default='', help='train: comma list of extra data dirs to pool')
ap.add_argument('--tag', default='', help='train: suffix of the saved model name')
ap.add_argument('--topm', type=int, default=0, help='gen/val: restrict the learned argmax to the greedy top-M (0: all)')
ap.add_argument('--margin', type=float, default=0.0, help='gen/val: bonus of the greedy choice (value-scale units)')
ap.add_argument('--nowait', type=int, default=0, help='gen/val: WAIT only where greedy waits')
ap.add_argument('--variants', default='', help='val: JSON list of {topm, margin, nowait} policy variants per model')
ap.add_argument('--models', default='', help='val: comma list of model paths (default greedy, q0..q{iter})')
a = ap.parse_args()
ROOT = 'results/learn' + ('' if a.world == 'v1' else f'/{a.world}') + ('_full' if a.target == 'full' else '')
if a.exact_keys:
    fleet.Fleet.EXACT_KEYS = True
_N = [0]


def merge_cache():
    """Merge this worker's mechanics caches into the shared cache file (locked), so later runs start warm."""
    p = cache._path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = dict(edge={}, reach={}, totes={})
        if os.path.exists(p):
            with open(p, 'rb') as f:
                d = pickle.load(f)
        d['edge'].update(fleet.EDGE_CAP); d['reach'].update(fleet.REACH); d['totes'].update(fleet.TOTES)
        with open(p + '.tmp', 'wb') as f:
            pickle.dump(d, f)
        os.replace(p + '.tmp', p)
    fleet.EDGE_CAP.update(d['edge']); fleet.REACH.update(d['reach']); fleet.TOTES.update(d['totes'])   # pull others'


def init():
    from forge.learn import fastmech
    fastmech.install()                                  # bitwise-identical, faster first-touch mechanics
    if a.persist:
        cache.load()


def gen_one(seed, model, out):
    t0 = time.time()
    if os.path.exists(f'{out}/m{seed}.npz'):            # written meanwhile by a concurrent gen process
        return seed, -1, float('nan'), 0.0, 0.0
    path, nd, frac = qv.gen_mission(seed, model, out, explore=a.explore, tag=f'pi{a.iter}', topm=a.topm, rep=a.rep,
                                    margin=a.margin, nowait=bool(a.nowait), world=a.world,
                                    full=a.target == 'full')
    _N[0] += 1
    if a.persist:
        merge_cache()
    else:                                               # bounded memory: per-mission caches only
        for d in (fleet.EDGE_CAP, fleet.EDGE_P, fleet.TOTES, fleet.REACH, fleet.GRASP, fleet.ROUTERS, qv.CAPC):
            d.clear()
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return seed, nd, frac, time.time() - t0, rss


def val_cfg(seed):
    return qv.train_config(qv.TRAIN_SEED0 + seed)       # same condition distribution as training, separate seeds


def val_one(seed, policies):
    """Greedy first (warms this mission's mechanics cache), then every (model, variant) on the same mission."""
    for d in (fleet.EDGE_CAP, fleet.EDGE_P, fleet.TOTES, fleet.REACH, fleet.GRASP, fleet.ROUTERS, qv.CAPC):
        d.clear()                                       # reproducible rows: no cache values from other missions
    w = qv.make_world(seed, val_cfg(seed), a.world)
    out = []
    for model, var in [(None, '{}')] + policies:
        m = qv.MLP.load(model) if model else None
        t0 = time.time()
        r = qv.QFleet(w, m, seed=seed, **json.loads(var)).run()
        out.append((None if model is None else f'{model} {var}', r['frac'], time.time() - t0))
    fleet.ROUTERS.pop(id(w), None)
    return seed, out


def gen_star(x):
    return gen_one(*x)


def val_star(x):
    return val_one(*x)


def train(k):
    ds = [qv.load_dir(dd) for j in range(max(0, k - a.pool + 1), k + 1)
          for dd in sorted(glob.glob(f'{ROOT}/pi{j}/data*'))]          # data, data_r1, ... (replicates)
    ds += [qv.load_dir(dd) for dd in a.extra.split(',') if dd]       # pooled data of other tracks (e.g. v1 + v2first)
    ds = [d for d in ds if d is not None]
    g0 = 0
    for x in ds:                                        # decision ids unique across pooled iterations
        x['g'] = x['g'] + g0
        g0 = int(x['g'].max()) + 1
    d = {key: np.concatenate([x[key] for x in ds]) for key in ds[0]}
    seeds = np.unique(d['seed'])
    assert seeds.min() >= qv.TRAIN_SEED0
    rng = np.random.default_rng(k)
    vs = set(rng.choice(seeds, max(1, int(0.15 * len(seeds))), replace=False).tolist())
    va = np.isin(d['seed'], list(vs))
    X, y, g = d['X'], d['y'], d['g']
    y = np.clip(y, -a.clip, a.clip)
    print(f'train Q{k}: {len(y)} rows, {len(np.unique(g))} decisions, {len(seeds)} missions '
          f'(val {va.sum()} rows / {len(vs)} missions)', flush=True)
    hid = tuple(int(h) for h in a.hidden.split(','))
    members = []
    prev = None
    if a.warm and k > 0:                                # warm start from Q_{k-1} (same architecture)
        prev = qv.MLP.load(f'{ROOT}/q{k - 1}.npz')
        prev = prev.members if isinstance(prev, qv.Ensemble) else [prev]
    tr_seeds = np.array(sorted(set(seeds.tolist()) - vs))
    for j in range(a.ens):                              # bagged members: each early-stops on its own inner split
        r = np.random.default_rng(1000 * k + j)
        inner = np.isin(d['seed'], r.choice(tr_seeds, max(1, len(tr_seeds) // 8), replace=False)) & ~va
        tr = ~va & ~inner
        members.append(qv.MLP(d=X.shape[1], hidden=hid, seed=100 * k + j).fit(
            X[tr], y[tr], X[inner], y[inner], epochs=a.epochs, g=g[tr], gv=g[inner], listw=a.listw, tau=a.tau,
            wd=a.wd, center=bool(a.center), init=prev[j % len(prev)] if prev else None))
    m = members[0] if a.ens == 1 else qv.Ensemble(members)
    q = m.predict(X[va])                                # held-out missions: never used for fitting or stopping
    acc, reg = qv.decision_metrics(q, y[va], g[va])
    acc0, reg0 = qv.decision_metrics(d['pi'][va], y[va], g[va])          # pi_k's own choice (marked 1)
    gr = np.where(X[va][:, qv.IX['wait']] > 0, 0.0, X[va][:, qv.IX['score']])   # greedy score ranking, WAIT = 0
    accg, regg = qv.decision_metrics(gr, y[va], g[va])
    mae = float(np.mean(np.abs(q - y[va])))
    print(f'Q{k} val: MAE {mae:.3f}  top-1 {acc:.3f} regret {reg:.3f} | pi{k} choice top-1 {acc0:.3f} regret {reg0:.3f}'
          f' | greedy-score top-1 {accg:.3f} regret {regg:.3f}', flush=True)
    m.save(f'{ROOT}/q{k}{a.tag}.npz')
    with open(f'{ROOT}/q{k}{a.tag}.json', 'w') as f:
        json.dump(dict(rows=int(len(y)), decisions=int(len(np.unique(g))), missions=int(len(seeds)), mae=mae,
                       top1=acc, regret=reg, pi_top1=acc0, pi_regret=reg0, greedy_top1=accg, greedy_regret=regg,
                       hidden=hid, pool=a.pool, clip=a.clip, center=a.center, listw=a.listw, tau=a.tau, wd=a.wd,
                       epochs=a.epochs, ens=a.ens, warm=a.warm), f, indent=1)


if __name__ == '__main__':
    k = a.iter
    T0 = time.time()
    if a.cmd == 'gen':
        out = f'{ROOT}/pi{k}/data' + (f'_r{a.rep}' if a.rep else '')
        model = f'{ROOT}/q{k - 1}.npz' if k > 0 else None
        # every iteration runs on the same training missions (its own policy visits its own states there); the
        # mechanics of a mission's terrain are then cached, which makes later iterations ~20x cheaper
        seeds = ([int(x) for x in a.only.split(',')] if a.only else
                 [qv.TRAIN_SEED0 + i for i in range(a.start, a.start + a.n)])
        seeds = [s for s in seeds if not os.path.exists(f'{out}/m{s}.npz')
                 and a.minb <= qv.train_config(s)['n_bases'] <= a.maxb]
        # small fleets first: they warm the shared mechanics cache (body signatures) cheaply for the big ones
        seeds.sort(key=lambda s: qv.train_config(s)['n_bases'] * (-1 if a.only and not a.small_first else 1))
        print(f'gen pi{k}: {len(seeds)} missions, model {model}', flush=True)
        with Pool(a.workers, initializer=init) as pool:
            for j, (s, nd, frac, dt, rss) in enumerate(pool.imap_unordered(gen_star, [(s, model, out) for s in seeds])):
                c = qv.train_config(s)
                print(f'  [{j + 1}/{len(seeds)}] m{s} n{c["n_bases"]} L{c["load"]} d{c["drift"]}: {nd} decisions, '
                      f'frac {frac:.3f}, {dt:.0f} s, rss {rss:.0f} MB  [{time.time() - T0:.0f} s]', flush=True)
    elif a.cmd == 'train':
        train(k)
    else:
        models = a.models.split(',') if a.models else [''] + [f'{ROOT}/q{j}.npz' for j in range(k + 1)]
        var = json.loads(a.variants) if a.variants else [dict(topm=a.topm, margin=a.margin, nowait=bool(a.nowait))]
        pol = [(m, json.dumps(v)) for m in models if m for v in var]
        seeds = [s for s in range(qv.VAL_SEED0, qv.VAL_SEED0 + 1000) if val_cfg(s)['n_bases'] <= a.maxb][:a.n]
        res = {}
        with Pool(a.workers, initializer=init) as pool:
            for s, out in pool.imap_unordered(val_star, [(s, pol) for s in seeds]):
                for key, frac, dt in out:
                    res.setdefault(key, {})[s] = (frac, dt)
                print(f'    s{s} n{val_cfg(s)["n_bases"]} ' + ' | '.join(f'{f:.4f}' for _, f, _ in out), flush=True)
        models = [None] + [f'{m} {v}' for m, v in pol]
        base = res[None]
        for m in models:
            fr = np.array([res[m][s][0] for s in sorted(base)])
            d = fr - np.array([base[s][0] for s in sorted(base)])
            print(f'  {str(m):28s} frac {fr.mean():.4f}  - greedy {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}'
                  f' (W/T/L {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()})  '
                  f'{np.mean([res[m][s][1] for s in base]):.1f} s/mission', flush=True)
