"""Scale benchmark: split-merge greedy, rollout(greedy) and SSI at 8-100 bases -> results/dev/scale.csv.

Missions: generate(seed, n_bases, load=4, scale=3) (same site graph at every size; tasks = load x bases), test seeds
0..seeds-1, training seeds 1000.. . Value share = value / worth (`frac`). Seconds per mission are CPU seconds of the
worker process (the machine is shared and oversubscribed, so wall time is also recorded but not compared).

Small tuning grids, the same size for every tuned method (4 configs x `train` training missions each, picked by mean
frac with forge.exec.baselines.tune, exhaustive):
  greedy   lam in LAMS, premerge on (tuning picked premerge at 8 and 20 bases in bench_auction / bench_alns)
  ssi      frozen partition [2]*k + singles with k in {round(n/8), round(n/4)} (a quarter or half of the bases in
           pairs: the k x m + singles family of bench_dev, m = 2, around the partitions tuned at 8 bases)
           x lam {0, 0.005}
  rollout  K = 6, greedy's tuned lam (no tuning of its own, as in bench_auction / bench_dev)
Every run starts from cold executor caches in a fresh process (no persistent mechanics cache): the executor's
signature-keyed caches can make results depend on evaluation history, so runs are kept history-free.
Rows are appended as jobs finish; a rerun skips rows already in the CSV (kills lose little).

  python scripts/bench_scale.py --bases 8,20,50,100 --seeds 4 --workers 3
"""
import argparse, csv, json, os, resource, signal, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--bases', default='8,20,50,100')
ap.add_argument('--seeds', type=int, default=4)
ap.add_argument('--train', type=int, default=2)
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--K', type=int, default=6)
ap.add_argument('--H', type=float, default=None, help='truncated rollout horizon [s] (decision-changing) for bases >= --H-from')
ap.add_argument('--H-from', type=int, default=10**9)
ap.add_argument('--methods', default='greedy,ssi,rollout')
ap.add_argument('--timeout', type=float, default=4 * 3600, help='CPU seconds per run before it is recorded as timeout')
ap.add_argument('--out', default='results/dev/scale.csv')
a = ap.parse_args()

LAMS = (0.0055, 0.01657, 0.02879, 0.03794)
OPT = dict(prune=True, r1=True, premerge=True)
FIELDS = ['kind', 'bases', 'scale', 'method', 'seed', 'config', 'frac', 'value', 'worth', 'tasks_done', 'n_tasks',
          'merges', 'cpu_s', 'wall_s', 'rss_mb', 'commit', 'note']


def grid(method, n):
    if method == 'greedy':
        return [dict(lam=l) for l in LAMS]
    if method == 'ssi':
        ks = sorted({max(1, round(n / 8)), max(1, round(n / 4))})
        if len(ks) == 1:
            ks.append(ks[0] + 1)
        return [dict(partition=[2] * k + [1] * (n - 2 * k), lam=l) for k in ks for l in (0.0, 0.005)]
    raise KeyError(method)


def make(method, w, seed, cfg):
    from forge.exec.baselines import SSIFleet
    from forge.exec.fleet import Fleet, Rollout
    if method == 'greedy':
        return Fleet(w, 'splitmerge', seed, score='lam', lam=cfg['lam'], **OPT)
    if method == 'rollout':
        return Rollout(w, K=a.K, H=cfg.get('H'), seed=seed, lam=cfg['lam'], **OPT)
    if method == 'ssi':
        return SSIFleet(w, partition=tuple(cfg['partition']), lam=cfg['lam'], seed=seed)
    raise KeyError(method)


class Timeout(Exception):
    pass


def _alarm(*_):
    raise Timeout()


def job(kind, n, method, seed, cfg, commit):
    from forge.mission.world import generate
    w = generate(seed, n_bases=n, load=a.load, scale=a.scale)
    signal.signal(signal.SIGXCPU, _alarm)
    soft = int(time.process_time() + a.timeout)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, resource.RLIM_INFINITY))
    c0, t0 = time.process_time(), time.time()
    row = dict(kind=kind, bases=n, scale=a.scale, method=method, seed=seed, config=json.dumps(cfg), commit=commit,
               note='')
    try:
        r = make(method, w, seed, cfg).run()
        row.update(frac=r['frac'], value=r['value'], worth=r['worth'], tasks_done=r['tasks_done'],
                   n_tasks=r['n_tasks'], merges=r['merges'])
    except Timeout:
        row.update(frac='', value='', worth='', tasks_done='', n_tasks=len(w.tasks), merges='', note='timeout')
    row.update(cpu_s=round(time.process_time() - c0, 2), wall_s=round(time.time() - t0, 2),
               rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    return row


def _job(j):
    return job(*j)


def done_rows():
    if not os.path.exists(a.out):
        return []
    with open(a.out) as f:
        return list(csv.DictReader(f))


def key(r):
    return (r['kind'], int(r['bases']), float(r['scale']), r['method'], int(r['seed']), r['config'])


def run_jobs(pool, jobs, have):
    todo = [j for j in jobs if (j[0], j[1], a.scale, j[2], j[3], json.dumps(j[4])) not in have]
    new = not os.path.exists(a.out)
    out = []
    with open(a.out, 'a', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            wr.writeheader()
        for row in pool.imap_unordered(_job, todo):
            wr.writerow(row)
            f.flush()
            out.append(row)
            print(f"{row['kind']:5s} n={row['bases']:3d} {row['method']:8s} s={row['seed']:4d} frac={row['frac']} "
                  f"cpu={row['cpu_s']} s rss={row['rss_mb']} MB {row['note']}", flush=True)
    return out


def frac_of(rows, kind, n, method, cfg):
    v = [float(r['frac']) for r in rows if r['kind'] == kind and int(r['bases']) == n and r['method'] == method
         and float(r['scale']) == a.scale and r['config'] == json.dumps(cfg) and r['frac'] != '']
    return v


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    methods = a.methods.split(',')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    params = {}
    with Pool(a.workers, maxtasksperchild=1) as pool:
        for n in [int(x) for x in a.bases.split(',')]:
            have = {key(r) for r in done_rows()}
            tuned = [m for m in ('greedy', 'ssi') if m in methods or (m == 'greedy' and 'rollout' in methods)]
            run_jobs(pool, [('train', n, m, 1000 + i, cfg, commit) for m in tuned for cfg in grid(m, n)
                            for i in range(a.train)], have)
            rows = done_rows()
            P = {}
            for m in tuned:
                g = grid(m, n)
                sc = [np.mean(frac_of(rows, 'train', n, m, c) or [-1]) for c in g]
                P[m] = g[int(np.argmax(sc))]
                print(f'n={n} {m} tuned: {P[m]} (train {max(sc):.4f}; grid ' +
                      ', '.join(f'{s:.4f}' for s in sc) + ')', flush=True)
            P['rollout'] = dict(P.get('greedy'), **({'H': a.H} if a.H and n >= a.H_from else {}))
            params[n] = P
            have = {key(r) for r in done_rows()}
            order = [m for m in ('rollout', 'ssi', 'greedy') if m in methods]          # long jobs first
            run_jobs(pool, [('test', n, m, s, P[m], commit) for m in order for s in range(a.seeds)], have)
    rows = done_rows()
    print(f'\nscale benchmark, load {a.load}, site scale {a.scale}, test seeds 0-{a.seeds - 1}')
    print(f"{'bases':>5s} {'method':8s} {'frac':>14s} {'cpu s/mission':>14s} {'rss MB':>7s}")
    for n in sorted({int(r['bases']) for r in rows}):
        for m in methods:
            rr = [r for r in rows if r['kind'] == 'test' and int(r['bases']) == n and r['method'] == m
                  and float(r['scale']) == a.scale]
            ok = [r for r in rr if r['frac'] != '']
            if not rr:
                continue
            f = np.array([float(r['frac']) for r in ok])
            cpu = np.array([float(r['cpu_s']) for r in rr])
            se = f.std(ddof=1) / np.sqrt(len(f)) if len(f) > 1 else 0.0
            print(f'{n:5d} {m:8s} {f.mean() if len(f) else float("nan"):.4f} ± {se:.4f} {cpu.mean():14.1f} '
                  f"{max(float(r['rss_mb']) for r in rr):7.0f}"
                  + (f'  ({len(rr) - len(ok)} timeout)' if len(ok) < len(rr) else ''))
    json.dump(params, open(os.path.splitext(a.out)[0] + '_params.json', 'w'), indent=1)
