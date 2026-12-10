"""Cited baselines on dev missions -> results/dev/baselines.csv (same columns as results/dev/policies.csv).

Each baseline (forge/exec/baselines.py) is tuned on training missions (seeds 1000..1000+train-1) with the menu
baseline's evaluation budget (22 partitions x 6 missions = 132 mission evaluations), then run unchanged on dev
seeds 0..seeds-1. random-sm rows are the mean of --reps policy seeds per mission."""
import argparse, csv, functools, subprocess, time
from multiprocessing import Pool

import numpy as np

from forge.exec.baselines import GRIDS, grids, tune
from forge.exec.famstats import FX_KEYS, families
from forge.exec.baselines import make as _make
from forge.exec.faults import attach, named
from forge.mission.world import generate

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=12)
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--train', type=int, default=6)
ap.add_argument('--budget', type=int, default=132)
ap.add_argument('--reps', type=int, default=5)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--only', default='')
ap.add_argument('--out', default='results/dev/baselines.csv')
ap.add_argument('--sampled', action='store_true')
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--drift', type=float, default=0.0)
ap.add_argument('--connector', default='f100_assumed')
ap.add_argument('--arrival', type=float, default=0.5)
ap.add_argument('--exact-keys', action='store_true', help='arrangement-exact cache keys for every method')
ap.add_argument('--world', default='v1', help='v1 | v2 (forge.mission.world.generate_v2)')
ap.add_argument('--world-kw', default='{}')
ap.add_argument('--faults', default='off', help='physical layer, as bench_auction --faults (tuning and dev)')
ap.add_argument('--seed-list', default='', help='comma-separated dev seeds (shards; overrides --seeds)')
ap.add_argument('--params', default='', help='JSON {method: params}: skip tuning for these (required on fresh blocks)')
ap.add_argument('--t-dock', type=float, default=None, help='fleet.T_DOCK_NOM override (F9 dock cells)')
ap.add_argument('--p-dock', type=float, default=None, help='fleet.P_DOCK override (F9 dock cells)')
from forge import blocks as _blocks
_blocks.add_arg(ap)
a = ap.parse_args()
import forge.exec.fleet as _fl
if a.t_dock is not None:
    _fl.T_DOCK_NOM = a.t_dock
if a.p_dock is not None:
    _fl.P_DOCK = a.p_dock
import json as _jj
PARAMS = _jj.loads(a.params) if a.params else {}
if a.exact_keys:
    from forge.exec.fleet import Fleet as _F
    _F.EXACT_KEYS = True
from forge.cap import mech as _mech
_mech.CONNECTOR = a.connector


@functools.lru_cache(maxsize=None)
def world(seed, bases):
    import json as _j
    from forge.mission.world import generate_v2
    gen = generate_v2 if a.world == 'v2' else generate
    return gen(seed, n_bases=bases, load=a.load, scale=a.scale, drift=a.drift, arrival_share=a.arrival,
               **_j.loads(a.world_kw))


def make(name, w, seed, sampled=False, **kw):  # fault seed = the run's seed arg, as bench_auction
    cfg = named(a.faults, seed)                 # with a physical layer: sampled execution, as bench_faults
    return attach(_make(name, w, seed, sampled or cfg is not None, **kw), cfg)


SEEDS = [int(x) for x in a.seed_list.split(',')] if a.seed_list else list(range(a.seeds))
SEEDS = _blocks.check(SEEDS, a.block)                         # raises outside the declared block
_blocks.check(range(1000, 1000 + a.train), 'train')             # tuning missions
G = grids(a.bases, a.budget)                                   # partition grids follow --bases (frozen compositions: as many as fit the budget)


def train_eval(name, bases, ci, mi):
    p = G[name][ci]
    extra = dict(rseed=1000 + mi) if name == 'random-sm' else {}
    return make(name, world(1000 + mi, bases), 0, **p, **extra).run()['frac']


def dev_eval(name, params, seed, bases, sampled, reps, commit):
    w = world(seed, bases)
    t0 = time.time()
    fs = ([make(name, w, seed, sampled, **params, rseed=100 * seed + r) for r in range(reps)] if name == 'random-sm'
          else [make(name, w, seed, sampled, **params)])
    rs = [f.run() for f in fs]
    mean = {k: float(np.mean([r[k] for r in rs])) for k in ('frac', 'value', 'tasks_done', 'merges', 'docks_failed')}
    return dict(mission=w.name, seed=seed, bases=bases, method=name, frac=round(mean['frac'], 4),
                value=round(mean['value'], 2), tasks_done=round(mean['tasks_done'], 2), n_tasks=rs[0]['n_tasks'],
                merges=round(mean['merges'], 2), docks_failed=round(mean['docks_failed'], 2),
                secs=round((time.time() - t0) / len(rs), 2), commit=commit,
                note=' '.join(f'{k}={v}' for k, v in params.items()) + (f' reps={reps}' if len(rs) > 1 else ''),
                fam=families(fs[0].w, fs[0].log), meta=_blocks.meta(a, params),
                **({k: rs[0].get(k, '') for k in FX_KEYS} if a.faults != 'off' else {}))


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    names = [n for n in GRIDS if not a.only or n in a.only.split(',')]
    _blocks.fresh_flags(a, a.block, tuned=any(n not in PARAMS for n in names))
    if a.block in _blocks.FRESH and 'ssi' in names:
        raise _blocks.BlockError('fresh blocks: ssi comes from bench_auction only (one producer per arm)')
    rows = []
    with Pool(a.workers) as pool:
        def pmap(f, *its):
            return pool.starmap(f, zip(*its))
        for name in names:
            t0 = time.time()
            if name in PARAMS:                      # given (fresh runs): never tuned here
                params = {k: (tuple(v) if k == 'partition' else v) for k, v in PARAMS[name].items()}
                print(f'{name}: params given {params}', flush=True)
            else:
                best, hist, used = tune(G[name], functools.partial(train_eval, name, a.bases), a.train, a.budget, pmap)
                params = G[name][best]
                top = sorted(hist, key=lambda c: (-len(hist[c]), -np.mean(hist[c])))[:3]
                print(f'{name}: {len(G[name])} configs, {used} train evaluations, {time.time() - t0:.0f} s; best '
                      f'{params} train {np.mean(hist[best]):.4f}; runners-up '
                      + '; '.join(f'{G[name][c]} {np.mean(hist[c]):.4f}' for c in top if c != best), flush=True)
            res = pool.starmap(dev_eval, [(name, params, s, a.bases, a.sampled, a.reps, commit) for s in SEEDS])
            rows += res
            print(f'{name:18s} dev {np.mean([r["frac"] for r in res]):.3f} ± '
                  f'{np.std([r["frac"] for r in res]) / np.sqrt(len(res)):.3f}', flush=True)
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    try:
        if a.block in _blocks.FRESH:
            raise FileNotFoundError
        with open('results/dev/policies.csv') as f:
            rows += [r for r in csv.DictReader(f) if int(r['seed']) in SEEDS and int(r['bases']) == a.bases]
    except FileNotFoundError:
        pass
    for m in dict.fromkeys(r['method'] for r in rows):
        v = [float(r['frac']) for r in rows if r['method'] == m]
        print(f'{m:18s} {np.mean(v):.3f} ± {np.std(v) / np.sqrt(len(v)):.3f}  (n={len(v)})')
