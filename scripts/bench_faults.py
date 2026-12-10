"""Faults, wear, unit variance and energy on dev missions -> results/dev/faults.csv (+ faults_events.csv, faults_pvo.csv).

Every method runs in sampled mode on dev seeds 0..seeds-1 (8 bases, load 4, scale 3) under these configs:
  off        faults=None: the base executor (sampled docks only)
  on-h0      unit variance + energy + dock split, no mid-mission faults
  h0.05/0.2/1.0   everything on, wheel-fault hazard per base operating hour (module and latch hazards scale with it)
  lowsoc     h0.2 with start-of-mission charge U(0.10, 0.45) instead of U(0.30, 1.0) (energy stress)
Free parameters are tuned exactly as in bench_dev.py / bench_baselines.py, on fault-free training missions
(seeds 1000..1005, expected mode, 132 evaluations each): the menu partition, splitmerge lambda (greedy and rollout),
the SSI partition and lambda.
"""
import argparse
import csv
import functools
import os
import subprocess
import time
from multiprocessing import Pool

import numpy as np

from forge.exec.baselines import GRIDS, SSIFleet, make, partitions, tune
from forge.exec.faults import RESPONSES, FaultConfig, attach
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=12)
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--train', type=int, default=6)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--K', type=int, default=6)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--configs', default='off,on-h0,h0.05,h0.2,h1.0,lowsoc')
ap.add_argument('--methods', default='singles,menu-tuned,ssi,splitmerge-greedy,splitmerge-rollout')
ap.add_argument('--out', default='results/dev/faults.csv')
a = ap.parse_args()

CONFIGS = {
    'off': None,
    'on-h0': FaultConfig(hazard=0.0),
    'h0.05': FaultConfig(hazard=0.05),
    'h0.2': FaultConfig(hazard=0.2),
    'h1.0': FaultConfig(hazard=1.0),
    'lowsoc': FaultConfig(hazard=0.2, soc0=(0.10, 0.45)),
}


@functools.lru_cache(maxsize=None)
def world(seed):
    return generate(seed, n_bases=a.bases, load=a.load, scale=a.scale)


def train_menu(p, m):
    return Fleet(world(1000 + m), 'menu', 0, menu=list(p)).run()['frac']


def train_lam(lam, m):
    return Fleet(world(1000 + m), 'splitmerge', 0, score='lam', lam=lam, prune=True, r1=True).run()['frac']


def train_ssi(ci, m):
    return make('ssi', world(1000 + m), 0, **GRIDS['ssi'][ci]).run()['frac']


def build(method, w, seed, cfg, P):
    if method == 'singles':
        return Fleet(w, 'singles', seed, True, faults=cfg)
    if method == 'menu-tuned':
        return Fleet(w, 'menu', seed, True, menu=P['menu'], faults=cfg)
    if method == 'ssi':
        return attach(SSIFleet(w, seed=seed, sampled=True, **P['ssi']), cfg)
    if method == 'splitmerge-greedy':
        return Fleet(w, 'splitmerge', seed, True, score='lam', lam=P['lam'], prune=True, r1=True, faults=cfg)
    return Rollout(w, K=a.K, seed=seed, sampled=True, lam=P['lam'], prune=True, r1=True, faults=cfg)


def run_one(cname, seed, method, P, commit):
    w = world(seed)
    cfg = CONFIGS[cname]
    t0 = time.time()
    f = build(method, w, seed, cfg, P)
    r = f.run()
    note = {'menu-tuned': str(P['menu']), 'ssi': ' '.join(f'{k}={v}' for k, v in P['ssi'].items()),
            'splitmerge-greedy': f"lam={P['lam']}", 'splitmerge-rollout': f"lam={P['lam']} K={a.K}"}.get(method, '')
    row = dict(config=cname, hazard=cfg.hazard if cfg else 0.0, mission=w.name, seed=seed, bases=a.bases,
               method=method, frac=r['frac'], value=r['value'], tasks_done=r['tasks_done'], n_tasks=r['n_tasks'],
               merges=r['merges'], docks_failed=r['docks_failed'])
    for k in ('faults', 'aborts', 'dock_aborts', 'shortfalls', 'dock_fail_capture', 'dock_fail_latch',
              'dock_fail_verify', 'broken', 'home_trips', 'energy_rejects', 'soc_min') + tuple(
              f'resp_{x}' for x in RESPONSES):
        row[k] = r.get(k, '')
    row.update(secs=round(time.time() - t0, 2), commit=commit, note=note)
    ev, pvo = [], []
    if f.fx is not None:
        for e in f.fx.events:
            ev.append(dict(config=cname, seed=seed, method=method, t=round(float(e['t']), 1), type=e['type'],
                           sub=e['sub'], mode=e['mode'], task=e['task'], job_kind=e['job_kind'], n=e['n'],
                           planned=round(float(e['planned']), 2), resp=e['resp'], opts=e.get('opts', ''),
                           est=round(float(e['est']), 2) if e.get('est') is not None else '',
                           recovered=e.get('recovered', 0.0), failed=int(bool(e.get('failed')))))
        if cname == 'h0.2':
            for p in f.fx.pvo:
                pvo.append(dict(config=cname, seed=seed, method=method,
                                **{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                   for k, v in p.items()}))
    return row, ev, pvo


def write(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    methods = a.methods.split(',')
    configs = a.configs.split(',')
    with Pool(a.workers, maxtasksperchild=8) as pool:
        def pmap(f, *its):
            return pool.starmap(f, zip(*its))
        t0 = time.time()
        menus = [tuple(p) for p in partitions(a.bases)]
        b, hist, _ = tune(menus, lambda c, m: train_menu(menus[c], m), a.train, 132,
                          lambda f, cs, ms: pool.starmap(train_menu, [(menus[c], m) for c, m in zip(cs, ms)]))
        menu = list(menus[b])
        lams = list(np.round(np.r_[0.0, np.geomspace(2e-4, 0.05, 21)], 5))
        bl, _, _ = tune(lams, None, a.train, 132,
                        lambda f, cs, ms: pool.starmap(train_lam, [(lams[c], m) for c, m in zip(cs, ms)]))
        lam = float(lams[bl])
        bs, _, _ = tune(GRIDS['ssi'], None, a.train, 132, lambda f, cs, ms: pool.starmap(train_ssi, list(zip(cs, ms))))
        P = dict(menu=menu, lam=lam, ssi=GRIDS['ssi'][bs])
        print(f'tuned on train ({time.time() - t0:.0f} s): menu {menu}, lambda {lam}, ssi {P["ssi"]}', flush=True)
        order = sorted(((c, s, m) for c in configs for s in range(a.seeds) for m in methods),
                       key=lambda x: (x[2] != 'splitmerge-rollout', x[0], x[1]))
        res = pool.starmap(run_one, [(c, s, m, P, commit) for c, s, m in order])
    rows = sorted((r for r, _, _ in res), key=lambda r: (configs.index(r['config']), r['seed'],
                                                          methods.index(r['method'])))
    events = [e for _, ev, _ in res for e in ev]
    pvo = [p for _, _, pv in res for p in pv]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    write(a.out, rows)
    write(a.out.replace('.csv', '_events.csv'), events)
    write(a.out.replace('.csv', '_pvo.csv'), pvo)
    print(f'\n{"config":8s} ' + ' '.join(f'{m:>20s}' for m in methods))
    for c in configs:
        cells = []
        for m in methods:
            v = [r['frac'] for r in rows if r['config'] == c and r['method'] == m]
            cells.append(f'{np.mean(v):.3f} ± {np.std(v) / np.sqrt(len(v)):.3f}'.rjust(20))
        print(f'{c:8s} ' + ' '.join(cells))
    print('\nmid-carry responses (all methods, all fault configs): chosen n, mean planned value, mean recovered')
    for x in RESPONSES:
        es = [e for e in events if e['type'] == 'carry' and e['resp'] == x]
        if es:
            print(f'  {x:8s} n={len(es):4d} planned {np.mean([e["planned"] for e in es]):6.1f} '
                  f'recovered {np.mean([e["recovered"] for e in es]):6.1f} failed {sum(e["failed"] for e in es)}')
