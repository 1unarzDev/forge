"""Mission validation (B2): per-task attribution on the dev missions, split by task family.

Re-runs every main8 method (parameters as tuned in results/dev/main8.log, no retuning) and every fixed partition of
the fleet, and records the value each task received and the body kind that served it. Adds three oracles:

  ceiling   per task, the best value ANY body or coalition from the inventory can get if the whole fleet is free at
            the depot at the task's release (every sub-multiset of the bases, row/block, lifters/cameras mounted from
            the pool, latched or coalition; the executor's own _eval / _coalitions). worth - ceiling = value no
            fleet shape can reach (capability, distance or deadline). Bodies of at most N_MAX bases (the executor's
            limit); sub-inventories go smallest first and stop at full worth (same ceiling, ~3x faster; best_n is
            then the smallest body that reaches it).
  single    the same oracle restricted to one base per body and no coalition: ceiling - single = value that needs a
            merged body (latched or coalition) even with no competition for bases.
  windows   per window the best of all fixed partitions on the tasks released in it (fleet back at the depot at the
            window start): how often the best partition changes. Two window sets (column `mode`): `equal` slices of
            the arrival window, and `waves` (one window per arrival burst; warehouse arrivals come in 2-4 bursts).
Above 10 bases the partitions are bench_auction's k x m + singles family (37 at 20 bases).

  python scripts/attrib_dev.py --workers 10 --out results/dev/attrib      # -> attrib_tasks.csv, attrib_runs.csv,
                                                                          #    attrib_ceiling.csv, attrib_windows.csv
  python scripts/attrib_dev.py --world v2 --bases 20 --gen '{"heavy_site": null}' --out results/dev/wa/x
"""
import argparse, copy, csv, itertools, json, math, os, subprocess, time
from multiprocessing import Pool

import numpy as np

from forge.exec import cache
from forge.exec import fleet as F
from forge.exec.baselines import SSIFleet, partitions
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import World, generate, generate_v2
from forge.plan.alns import OPS, ALNSFleet
from forge.plan.auction import SplitMergeAuction

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=12)
ap.add_argument('--seed0', type=int, default=0)
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--methods', default='splitmerge-greedy,splitmerge-rollout,ssi,alns-greedy,alns-ssi-frozen,auction,'
                                     'singles,coalition,menu,ceiling,windows')
ap.add_argument('--windows', type=int, default=4)
ap.add_argument('--windows-mode', default='both', help='both | equal (a.windows equal slices of the arrival window) | '
                'waves (one window per arrival wave: releases split at gaps > 5 %% of the window, waves of < 3 tasks '
                'joined to the previous one)')
ap.add_argument('--gen', default='{}', help='JSON extra kwargs for world.generate (opt-in generator changes)')
ap.add_argument('--world', default='v1', help='v1 (generate) | v2 (generate_v2; --gen overrides V2)')
ap.add_argument('--out', default='results/dev/attrib')
a = ap.parse_args()

# results/dev/main8.log "params:" line (tuned at 10f0bd1f; equal tuning budget, BENCHMARKS.md)
P = {"greedy": {"lam": 0.01657, "premerge": True}, "ssi": {"partition": (2, 2, 2, 1, 1), "lam": 0.005},
     "auction": {"lam": 0.02, "tiers": 0, "premerge": True}}
ALNS = dict(budget=256, temp=0.01, ops=OPS, prefix=None, seeds=6)
OPT = dict(prune=True, r1=True)
GEN = json.loads(a.gen)


def world(seed):
    gen = generate_v2 if a.world == 'v2' else generate
    return gen(seed, n_bases=a.bases, load=a.load, scale=a.scale, **GEN)


def menus(n):
    """Every partition up to 10 bases; above, bench_auction's k x m + singles family (37 partitions at 20)."""
    if n <= 10:
        return [tuple(p) for p in partitions(n)]
    return [tuple([m] * k + [1] * (n - m * k)) for m in range(1, min(n, 10) + 1) for k in range(1, n // m + 1)
            if m > 1 or k == n]


def family(t):
    if t.kind == 'move':
        if t.divisible:
            return 'move_small'
        return {2.0: 'litter', 1.2: 'pallet', 0.6: 'crate'}.get(t.length, 'heavy')
    return t.kind


def worth_of(t):
    return t.worth * (t.n_items if t.kind == 'move' and t.divisible else 1)


def make(method, w, seed):
    g, s, au = P['greedy'], P['ssi'], P['auction']
    if method == 'splitmerge-greedy':
        return Fleet(w, 'splitmerge', seed, score='lam', **g, **OPT)
    if method == 'splitmerge-rollout':
        return Rollout(w, K=6, seed=seed, **g, **OPT)
    if method == 'ssi':
        return SSIFleet(w, seed=seed, **s)
    if method == 'alns-greedy':
        return ALNSFleet(w, **ALNS, base='greedy', seed=seed, rseed=seed, **g, **OPT)
    if method == 'alns-ssi-frozen':
        return ALNSFleet(w, **ALNS, base='ssi', policy='menu', menu=list(s['partition']), lam=s['lam'], seed=seed,
                         rseed=seed)
    if method == 'auction':
        return SplitMergeAuction(w, seed=seed, **au, **OPT)
    if method == 'singles':
        return Fleet(w, 'singles', seed)
    if method == 'coalition':
        return Fleet(w, 'coalition', seed)
    if method.startswith('menu'):
        return Fleet(w, 'menu', seed, menu=list(json.loads(method[4:])))
    raise KeyError(method)


def per_task(w, f):
    """task id -> (value, kinds served, max bases in a serving job, last t_end)."""
    out = {t.id: [0.0, set(), 0, 0.0] for t in w.tasks}
    for (t0, t1, tid, kind, jkind, n, items, val) in f.log:
        if tid not in out:
            continue
        r = out[tid]
        r[0] += val
        if val > 0:
            r[1].add(jkind)
            r[2] = max(r[2], n)
            r[3] = max(r[3], t1)
    return out


def run_method(method, seed, commit):
    w = world(seed)
    t0 = time.time()
    f = make(method, w, seed)
    r = f.run()
    pt = per_task(w, f)
    rows = [dict(seed=seed, method=method, task=t.id, family=family(t), worth=round(worth_of(t), 3),
                 value=round(pt[t.id][0], 3), kinds='+'.join(sorted(pt[t.id][1])), n_max=pt[t.id][2],
                 release=round(t.release, 1)) for t in w.tasks]
    run = dict(seed=seed, method=method, frac=r['frac'], value=r['value'], merges=r['merges'],
               secs=round(time.time() - t0, 1), commit=commit)
    return rows, [run]


# ------------------------------------------------------------------------------------------------ oracles
def sub_inventories(inv):
    keys = [k for k in F.BASE_ORDER if inv.get(k, 0)]
    for cnt in itertools.product(*[range(inv[k] + 1) for k in keys]):
        if 0 < sum(cnt) <= F.N_MAX:                    # the executor forms bodies of at most N_MAX bases
            yield {k: c for k, c in zip(keys, cnt)}


def isolated_best(w, task, singles_only=False, start=(0.0, '', 0)):
    """Best per-item value of `task` alone, the whole fleet idle at the depot at its release (see module doc).
    Sub-inventories go smallest first and stop once a body gets the full worth (value_at <= worth), so best_n is
    the smallest body that reaches the ceiling; `start` seeds the search with the singles result."""
    best_item, best_kind, best_n = start
    best_item /= (task.n_items if task.kind == 'move' and task.divisible else 1)
    subs = ([{k: 1} for k in F.BASE_ORDER if w.inventory.get(k, 0)] if singles_only
            else sorted(sub_inventories(w.inventory), key=lambda d: sum(d.values())))
    for sub in subs:
        if best_item >= task.worth - 1e-9:
            break
        if not singles_only and sum(sub.values()) == 1:
            continue                                   # covered by the singles pass that seeds `start`
        inv = dict(sub, lifter=w.inventory.get('lifter', 0), camera=w.inventory.get('camera', 0))
        tk = copy.copy(task)
        tk.id = 0
        ww = World(w.xy, w.edges, w.depot, [tk], w.horizon, inv, w.name + '-iso')
        F.ROUTERS.pop(id(ww), None)
        fl = Fleet(ww, 'splitmerge', 0, typed=True, premerge=True)
        idle = list(fl.bodies)
        opts = fl.options(tk, idle, tk.release)
        if singles_only:
            opts = [o for o in opts if o.n == 1 and o.kind != 'coalition']
        for o in opts:
            v = o.value / max(o.items, 1)
            if v > best_item + 1e-9:
                best_item, best_kind, best_n = v, o.kind, o.n
        F.ROUTERS.pop(id(ww), None)
    n = task.n_items if task.kind == 'move' and task.divisible else 1
    return best_item * n, best_kind, best_n


def run_ceiling(seed, commit):
    w = world(seed)
    rows = []
    for t in w.tasks:
        v_one, k_one, n_one = isolated_best(w, t, singles_only=True)
        v_any, k_any, n_any = isolated_best(w, t, start=(v_one, k_one, n_one))
        rows.append(dict(seed=seed, task=t.id, family=family(t), worth=round(worth_of(t), 3),
                         ceiling=round(v_any, 3), single=round(v_one, 3), best_kind=k_any, best_n=n_any,
                         mass=t.mass, length=t.length, height=t.height, release=round(t.release, 1)))
    return rows, []


def window_edges(w, mode):
    """Window start times: `equal` a.windows slices of the arrival window; `waves` one window per arrival wave."""
    win = 0.6 * w.horizon
    if mode == 'waves':
        rel = sorted(t.release for t in w.tasks)
        starts, cnt = [rel[0]], [0]
        for i, r in enumerate(rel):
            if i and r - rel[i - 1] > 0.05 * win and cnt[-1] >= 3:
                starts.append(r)
                cnt.append(0)
            cnt[-1] += 1
        if len(cnt) > 1 and cnt[-1] < 3:
            starts.pop()
        return np.array([0.0] + starts[1:] + [math.inf])
    edges = np.linspace(0.0, win, a.windows + 1)
    edges[-1] = math.inf
    return edges


def run_windows(seed, commit):
    """Best fixed partition per arrival window (tasks released in the window, fleet at the depot at its start)."""
    w = world(seed)
    parts = menus(a.bases)
    rows = []
    modes = ('equal', 'waves') if a.windows_mode == 'both' else (a.windows_mode,)
    for mode in modes:
        edges = window_edges(w, mode)
        for k in range(len(edges) - 1):
            lo, hi = edges[k], edges[k + 1]
            tasks = [copy.copy(t) for t in w.tasks if lo <= t.release < hi]
            if not tasks:
                continue
            for i, t in enumerate(tasks):
                t.id, t.release = i, t.release - lo
            ww = World(w.xy, w.edges, w.depot, tasks, w.horizon - lo, dict(w.inventory), f'{w.name}-w{k}')
            worth = sum(worth_of(t) for t in tasks)
            for p in parts:
                r = Fleet(ww, 'menu', seed, menu=list(p)).run()
                rows.append(dict(seed=seed, mode=mode, window=k, t0=round(lo, 1), n_tasks=len(tasks),
                                 partition=str(p), value=r['value'], worth=round(worth, 3)))
            F.ROUTERS.pop(id(ww), None)
    return rows, []


def job(kind, seed, commit):
    cache.load()
    if kind == 'ceiling':
        return 'ceiling', run_ceiling(seed, commit)
    if kind == 'windows':
        return 'windows', run_windows(seed, commit)
    return 'tasks', run_method(kind, seed, commit)


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    methods = a.methods.split(',')
    kinds = []
    for m in methods:
        if m == 'menu':
            kinds += ['menu' + json.dumps(list(p)).replace(' ', '') for p in menus(a.bases)]
        else:
            kinds.append(m)
    slow = ('alns-greedy', 'splitmerge-rollout', 'ceiling')
    jobs = sorted([(k, s, commit) for s in range(a.seed0, a.seed0 + a.seeds) for k in kinds],
                  key=lambda j: (j[0] not in slow, j[0] != 'alns-greedy'))
    files = {k: open(f'{a.out}_{k}.csv', 'w', newline='') for k in ('tasks', 'runs', 'ceiling', 'windows')}
    writers = {}
    T0 = time.time()
    done = 0
    with Pool(a.workers) as pool:
        res =[pool.apply_async(job, j) for j in jobs]
        pending = list(zip(jobs, res))
        while pending:
            for jj, r in list(pending):
                if not r.ready():
                    continue
                pending.remove((jj, r))
                kind, (rows, runs) = r.get()
                for name, rs in ((kind, rows), ('runs', runs)):
                    if not rs:
                        continue
                    if name not in writers:
                        writers[name] = csv.DictWriter(files[name], fieldnames=list(rs[0]))
                        writers[name].writeheader()
                    writers[name].writerows(rs)
                    files[name].flush()
                done += 1
                print(f'[{time.time() - T0:7.0f} s] {done}/{len(jobs)} {jj[0]} seed {jj[1]}', flush=True)
            time.sleep(1.0)
    for f in files.values():
        f.close()
