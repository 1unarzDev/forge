"""Decoder-based ALNS planner (forge/plan/alns.py) vs splitmerge-greedy and splitmerge-rollout, paired, on dev
missions -> results/dev/alns.csv (same columns as results/dev/policies.csv).

Equal tuning (BENCHMARKS.md): greedy's lambda is tuned exactly as in scripts/bench_dev.py (22-point grid x 6 training
missions = 132 runs); rollout and ALNS use that lambda, as rollout does in bench_dev. ALNS then tunes its operator
set, per-epoch decode budget and SA temperature on the same training missions (seeds 1000..1005) with the same
132-run budget, through forge.exec.baselines.tune (successive halving when the grid does not fit). Greedy, rollout
and ALNS are all recomputed here on the same missions, so the differences are paired.

  python scripts/bench_alns.py                                  # 8 bases, seeds 0-11 (default dev)
  python scripts/bench_alns.py --bases 20 --seeds 6 --out results/dev/alns20.csv
"""
import argparse, csv, functools, json, subprocess, time
from multiprocessing import Pool

import numpy as np

from forge.exec import cache
from forge.exec.baselines import tune
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate
from forge.plan.alns import OPS, ALNSFleet

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=12)
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--train', type=int, default=6)
ap.add_argument('--budget', type=int, default=132)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--K', type=int, default=6)
ap.add_argument('--sampled', action='store_true')
ap.add_argument('--params', default='', help='JSON {budget, temp, ops[, lam]}: skip ALNS tuning (lambda is still '
                'tuned on the greedy grid unless given)')
ap.add_argument('--r1', type=int, default=1, help='R1 option generation (Fleet r1=True), as the lead benchmark')
ap.add_argument('--out', default='results/dev/alns.csv')
a = ap.parse_args()

PERM = ('heavy_earlier', 'swap_urgency', 'segment_shuffle', 'regret_reinsert')
SIZE = ('heavy_earlier', 'merge_for_task', 'split_for_parallel', 'flip_pref')
BRIEF6 = ('heavy_earlier', 'merge_for_task', 'split_for_parallel', 'swap_urgency', 'segment_shuffle', 'regret_reinsert')
OPSETS = {'all': OPS, 'brief6': BRIEF6, 'perm': PERM, 'size': SIZE}
# grid v2 (after R1): perm-only and size-only op sets lost clearly in v1 (results/dev/alns_pre_r1.log) and are dropped;
# prefix = dispatches decoded by the encoding before the greedy continuation (None: all); seeds = rollout seeds
GRID = [dict(budget=b, temp=T, ops=o, prefix=p, seeds=k) for b in (64, 256) for T in (0.01, 0.05)
        for o in ('all', 'brief6') for p in (1, None) for k in (0, 6)]
OPT = dict(prune=True, r1=bool(a.r1))                                       # option set shared by all three
LAM_GRID = tuple(np.round(np.r_[0.0, np.geomspace(2e-4, 0.05, 21)], 5))     # as scripts/bench_dev.py


def init():
    cache.load()


@functools.lru_cache(maxsize=None)
def world(seed, bases):
    return generate(seed, n_bases=bases, load=a.load, scale=a.scale)


def greedy_train(lam, mi):
    return Fleet(world(1000 + mi, a.bases), 'splitmerge', 0, score='lam', lam=lam, **OPT).run()['frac']


def alns_train(lam, ci, mi):
    p = GRID[ci]
    return ALNSFleet(world(1000 + mi, a.bases), budget=p['budget'], temp=p['temp'], ops=OPSETS[p['ops']], lam=lam,
                     prefix=p.get('prefix'), seeds=p.get('seeds', 0), rseed=1000 + mi, **OPT).run()['frac']


def dev_eval(method, params, seed, commit):
    w = world(seed, a.bases)
    lam = params['lam']
    t0 = time.time()
    if method == 'splitmerge-greedy':
        r = Fleet(w, 'splitmerge', seed, a.sampled, score='lam', lam=lam, **OPT).run()
        note = f'lam={lam} r1={a.r1}'
    elif method == 'splitmerge-rollout':
        r = Rollout(w, K=a.K, seed=seed, sampled=a.sampled, lam=lam, **OPT).run()
        note = f'lam={lam} r1={a.r1} K={a.K}'
    else:
        f = ALNSFleet(w, budget=params['budget'], temp=params['temp'], ops=OPSETS[params['ops']], lam=lam, seed=seed,
                      prefix=params.get('prefix'), seeds=params.get('seeds', 0), sampled=a.sampled, rseed=seed, **OPT)
        r = f.run()
        st = f.stats
        note = (f"lam={lam} r1={a.r1} budget={params['budget']} temp={params['temp']} ops={params['ops']} prefix={params.get('prefix')} seeds={params.get('seeds', 0)} "
                f"epochs={st['epochs']} decodes={st['decodes']} alns_wins={st['alns_wins']}")
    return dict(mission=w.name, seed=seed, bases=a.bases, method=method, frac=r['frac'], value=r['value'],
                tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=r['merges'], docks_failed=r['docks_failed'],
                secs=round(time.time() - t0, 2), commit=commit, note=note)


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    T0 = time.time()
    with Pool(a.workers, initializer=init) as pool:
        params = json.loads(a.params) if a.params else {}
        if 'lam' not in params:
            fr = pool.starmap(greedy_train, [(l, mi) for l in LAM_GRID for mi in range(a.train)])
            lam_s = {l: np.mean(fr[i * a.train:(i + 1) * a.train]) for i, l in enumerate(LAM_GRID)}
            lam = float(max(lam_s, key=lam_s.get))
            print(f'lambda tuned on train ({len(fr)} greedy runs): {lam} ({lam_s[lam]:.4f})  [{time.time() - T0:.0f} s]',
                  flush=True)
            params['lam'] = lam
        if 'budget' in params:
            print('given ALNS params (no ALNS tuning):', params, flush=True)
        else:
            lam = params['lam']

            def pmap(f, *its):
                return pool.starmap(f, zip(*its))
            best, hist, used = tune(GRID, functools.partial(alns_train, lam), a.train, a.budget, pmap)
            params = dict(lam=lam, **GRID[best])
            for c in sorted(hist, key=lambda c: (-len(hist[c]), -np.mean(hist[c]))):
                print(f'  {GRID[c]}  n={len(hist[c])}  train {np.mean(hist[c]):.4f}')
            print(f'ALNS tuned ({used} train runs): {params}  [{time.time() - T0:.0f} s]', flush=True)
        methods = ('splitmerge-greedy', 'splitmerge-rollout', 'alns')
        jobs = [(m, params, s, commit) for s in range(a.seeds) for m in methods]
        rows = pool.starmap(dev_eval, sorted(jobs, key=lambda j: j[0] != 'alns'))   # long jobs first
    rows.sort(key=lambda r: (r['seed'], methods.index(r['method'])))
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    frac = {m: np.array([r['frac'] for r in rows if r['method'] == m]) for m in methods}
    secs = {m: np.array([r['secs'] for r in rows if r['method'] == m]) for m in methods}
    print(f'dev {a.bases} bases, seeds 0-{a.seeds - 1}, load {a.load}, scale {a.scale}  [{time.time() - T0:.0f} s]')
    for m in methods:
        print(f'  {m:20s} {frac[m].mean():.4f} ± {frac[m].std(ddof=1) / np.sqrt(len(frac[m])):.4f}   '
              f'{secs[m].mean():.1f} s/mission')
    for ref in ('splitmerge-greedy', 'splitmerge-rollout'):
        d = frac['alns'] - frac[ref]
        print(f'  alns - {ref:20s} {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}  '
              f'(wins {int((d > 1e-9).sum())}, ties {int((abs(d) <= 1e-9).sum())}, losses {int((d < -1e-9).sum())})')
