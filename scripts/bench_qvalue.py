"""Learned option-value policy (forge/learn/qvalue.py) vs greedy, rollout K6 and SSI, paired, on dev and held-out
conditions -> results/learn/bench_<cond>.csv (policies.csv columns) and a summary.

Conditions (missions generated at run time, seeds 0..n-1; the model never saw any of them):
  dev8     8 bases, load 4, scale 3 (dev seeds 0-11)
  dev20    20 bases, load 4, scale 3 (seeds 0-5)
  d5a8     drift 5, arrival share 0.8 (held out: training used arrival 0.5)
  hotdock  connector class 'hotdock' (mech.CONNECTOR; held out: training used the catalogue default)
  load6    load 6 (held out: training used loads 3-5)
  v2       the current dev world v2 (forge.mission.world.generate_v2 with world.V2: warehouse demand, capability-
           spanning ranges, one Bbig, W-a rubble gaps / heavy_site / phases = paper world), 8 bases, load 4, scale 3;
           no learned model has seen it. v2-20: same at 20 bases (seeds 0-5)
  v2ph     the demand-shift condition world.V2_PHASES (phases (3.0, 3)); v2ph-20 at 20 bases
  v2first  the first v2 (world.V2_0, v1 rubble gaps, no heavy_site / phases; qv.make_world 'v2first')
--exact-keys sets Fleet.EXACT_KEYS for every method (arrangement-exact mechanics-cache keys; no history dependence).
--gparams overrides the greedy parameters of greedy / rollout / alns-greedy (e.g. main's v2-tuned lam 0.01257,
premerge off, results/dev/main8_v2.csv) and, unless --lbase is given, the learned policy's base greedy too.
alns-greedy: forge.plan.alns.ALNSFleet with bench_auction's parameters (budget 256, temp 0.01, all ops, 6 seeds).
Tuned parameters as in the existing scripts: greedy lam 0.01657, premerge, prune, r1 (scripts/bench_auction.py);
rollout K6 over that greedy; SSI partition (2,2,2,1,1), lam 0.005 at 8 bases. At 20 bases SSI's partition and lam
is tuned on training missions 1000-1003 over bench_auction's 20-base partition family (lam 0.005 as at 8 bases),
132-run budget with forge.exec.baselines.tune (`--ssi20` to skip).

  python scripts/bench_qvalue.py --cond dev8 --model results/learn/q1.npz
"""
import argparse, csv, json, os, subprocess, time
from multiprocessing import Pool

import numpy as np

from forge.cap import mech
from forge.exec import cache, fleet
from forge.exec.baselines import SSIFleet, partitions, tune
from forge.exec.fleet import Fleet, Rollout
from forge.learn import qvalue as qv
from forge import blocks
from forge.mission.world import generate

ap = argparse.ArgumentParser()
ap.add_argument('--cond', default='dev8', choices=('dev8', 'dev20', 'd5a8', 'hotdock', 'load6', 'v2', 'v2first', 'v2-20', 'v2ph', 'v2ph-20'))
ap.add_argument('--exact-keys', action='store_true', help='arrangement-exact cache keys for every method')
ap.add_argument('--lbase', default='', help='JSON overrides of the learned policy base greedy (default: --gparams)')
ap.add_argument('--gparams', default='', help='JSON overrides of greedy params for greedy/rollout/alns-greedy')
ap.add_argument('--seed-list', default='', help='comma-separated seeds (overrides --seeds)')
ap.add_argument('--seeds', type=int, default=None)
ap.add_argument('--model', default='')
ap.add_argument('--methods', default='greedy,learned,learned-K2,rollout-K6,ssi')
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--faults', default='off', help='physical layer (forge.exec.faults.named): off | on | on-h0 | h0.05 | '
                'h1.0 | lowsoc; every method executes sampled on true unit values, planners and Q features see the '
                'self-test estimates, rollout / Q-guided clones plan in expectation (Fleet.clone: sampled=False)')
ap.add_argument('--ssi', default='', help='JSON {partition, lam} for SSI at 8 bases (default (2,2,2,1,1), lam 0.005)')
ap.add_argument('--ssi20', default='', help='JSON {partition, lam} for 20 bases (skip tuning)')
ap.add_argument('--out', default='')
ap.add_argument('--topm', type=int, default=0)
ap.add_argument('--margin', type=float, default=0.0)
ap.add_argument('--nowait', type=int, default=0)
blocks.add_arg(ap)
a = ap.parse_args()

COND = {'dev8': dict(n_bases=8, load=4.0, scale=3.0), 'dev20': dict(n_bases=20, load=4.0, scale=3.0),
        'd5a8': dict(n_bases=8, load=4.0, scale=3.0, drift=5.0, arrival_share=0.8),
        'hotdock': dict(n_bases=8, load=4.0, scale=3.0), 'load6': dict(n_bases=8, load=6.0, scale=3.0),
        'v2': dict(n_bases=8, load=4.0, scale=3.0), 'v2first': dict(n_bases=8, load=4.0, scale=3.0),
        'v2-20': dict(n_bases=20, load=4.0, scale=3.0), 'v2ph': dict(n_bases=8, load=4.0, scale=3.0),
        'v2ph-20': dict(n_bases=20, load=4.0, scale=3.0)}[a.cond]


def GEN(seed, **cfg):
    return qv.make_world(seed, cfg, {'v2': 'v2', 'v2-20': 'v2', 'v2first': 'v2first', 'v2ph': 'v2ph', 'v2ph-20': 'v2ph'}.get(a.cond, 'v1'))



N_SEEDS = a.seeds or (6 if a.cond.endswith('20') else 12)
SEEDS = [int(x) for x in a.seed_list.split(',')] if a.seed_list else list(range(N_SEEDS))
SEEDS = blocks.check(SEEDS, a.block)                                  # declared seed blocks (forge/blocks.py)
G = dict(qv.GREEDY, **(json.loads(a.gparams) if a.gparams else {}))     # greedy / rollout / alns-greedy params
if a.exact_keys:
    Fleet.EXACT_KEYS = True
LBASE = json.loads(a.lbase) if a.lbase else (json.loads(a.gparams) if a.gparams else {})   # learned base = greedy
ALNS = dict(budget=256, temp=0.01, prefix=None, seeds=6)              # scripts/bench_auction.py --alns default
SSI8 = dict(partition=(2, 2, 2, 1, 1), lam=0.005)
if a.ssi:
    SSI8 = dict(json.loads(a.ssi))
    SSI8['partition'] = tuple(SSI8['partition'])


def init():
    from forge.learn import fastmech
    fastmech.install()                                  # bitwise-identical, faster first-touch mechanics
    if a.cond == 'hotdock':
        mech.CONNECTOR = 'hotdock'


def menus(n):                                          # scripts/bench_auction.py
    if n <= 10:
        return [tuple(p) for p in partitions(n)]
    return [tuple([m] * k + [1] * (n - m * k)) for m in range(2, min(n, 10) + 1) for k in range(1, n // m + 1)]


GRID = [dict(partition=p, lam=0.005) for p in menus(COND['n_bases'])]     # SSI partitions (lam as at 8 bases)


def ssi_train(ci, mi):
    w = GEN(1000 + mi, **COND)
    r = SSIFleet(w, seed=0, **GRID[ci]).run()['frac']
    fleet.ROUTERS.pop(id(w), None)
    return r


def clear():
    """Empty every mechanics / routing cache. The executor's global caches key edges by rounded terrain, so values
    first computed on another mission leak into this one (results then depend on what a worker ran before); a
    cleared cache per mission makes every row reproducible on its own."""
    for d in (fleet.EDGE_CAP, fleet.EDGE_P, fleet.TOTES, fleet.REACH, fleet.GRASP, fleet.ROUTERS, qv.CAPC):
        d.clear()


FX_KEYS = ('faults', 'aborts', 'dock_aborts', 'shortfalls', 'dock_fail_capture', 'dock_fail_latch', 'dock_fail_verify',
           'broken', 'home_trips', 'energy_rejects', 'soc_min')                   # scripts/bench_auction.py


def make(method, w, seed, ssi):
    f = _make(method, w, seed, ssi)
    from forge.exec.faults import attach, named
    cfg = named(a.faults, seed)
    if cfg is None:
        return f
    f.sampled = True        # execute on true unit values, sampled dock stages and fault clocks (clones plan in expectation)
    return attach(f, cfg)


def _make(method, w, seed, ssi):
    if method == 'greedy':
        return Fleet(w, 'splitmerge', seed, **G)
    if method == 'greedy-qbase':                        # greedy with the learned policy's base params (qv.GREEDY)
        return Fleet(w, 'splitmerge', seed, **qv.GREEDY)
    if method == 'rollout-K6':
        return Rollout(w, K=6, seed=seed, **{k: v for k, v in G.items() if k != 'score'})
    if method == 'alns-greedy':
        from forge.plan.alns import OPS, ALNSFleet
        return ALNSFleet(w, **ALNS, ops=OPS, base='greedy', seed=seed, rseed=seed,
                         **{k: v for k, v in G.items() if k != 'score'})
    if method == 'ssi':
        return SSIFleet(w, seed=seed, **ssi)
    assert method == 'learned' or method.startswith('learned-K'), method
    K = int(method.split('-K')[1]) if '-K' in method else 0
    # learned-K<k>: rollout with the learned continuation over the base greedy's top-k options (topm = k) + WAIT
    return qv.QFleet(w, qv.MLP.load(a.model), K=K, seed=seed, topm=a.topm, margin=a.margin, nowait=bool(a.nowait),
                     **LBASE)


def family(t):                                         # scripts/attrib_dev.py
    if t.kind == 'move':
        if t.divisible:
            return 'totes'
        return {2.0: 'litter', 1.2: 'pallet', 0.6: 'crate'}.get(t.length, 'heavy')
    return t.kind


def fam_shares(w, f):
    """family -> [value, worth] from the fleet's job log (value share per task family, as attrib_dev)."""
    out = {}
    for t in w.tasks:
        out.setdefault(family(t), [0.0, 0.0])[1] += t.worth * (t.n_items if t.kind == 'move' and t.divisible else 1)
    fam = {t.id: family(t) for t in w.tasks}
    for (t0, t1, tid, kind, jkind, n, items, val) in f.log:
        if tid in fam:
            out[fam[tid]][0] += val
    return {k: [round(v, 2), round(x, 2)] for k, (v, x) in out.items()}


def run_seed(seed, methods, ssi, commit):
    """All methods on one mission in one process: cleared caches, a greedy warm-up (first-touch terrain mechanics),
    then each method timed in turn."""
    clear()
    w = GEN(seed, **COND)
    Fleet(w, 'splitmerge', seed, **G).run()
    rows = []
    for method in methods:
        t0 = time.time()
        f = make(method, w, seed, ssi)
        r = f.run()
        note = {'greedy': G, 'greedy-qbase': qv.GREEDY, 'rollout-K6': dict(G, K=6), 'ssi': ssi,
                'alns-greedy': dict(G, **ALNS)}.get(
            method, dict(model=a.model, topm=a.topm, margin=a.margin, nowait=a.nowait, base=dict(qv.GREEDY, **LBASE)))
        rows.append(dict(mission=w.name, seed=seed, bases=COND['n_bases'], method=method, frac=r['frac'],
                         value=r['value'], tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=r['merges'],
                         docks_failed=r['docks_failed'], secs=round(time.time() - t0, 2), commit=commit,
                         note=json.dumps(note, default=str) + f' cond={a.cond} exact_keys={a.exact_keys} faults={a.faults}',
                         fam=json.dumps(fam_shares(f.w, f)),
                         **({k: r.get(k, '') for k in FX_KEYS} if a.faults != 'off' else {})))
    clear()
    return rows


def star(x):
    return run_seed(*x)


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    methods = a.methods.split(',')
    T0 = time.time()
    with Pool(a.workers, initializer=init) as pool:
        ssi = SSI8
        if COND['n_bases'] == 8 and 'ssi' in methods and not a.ssi:
            raise SystemExit('--ssi {partition, lam} is required for ssi at 8 bases (re-tuned params)')
        if COND['n_bases'] != 8 and 'ssi' in methods:
            if a.ssi20:
                ssi = json.loads(a.ssi20)
                ssi['partition'] = tuple(ssi['partition'])
            else:
                best, hist, used = tune(GRID, ssi_train, 4, 132, lambda f, *its: pool.starmap(f, zip(*its)))
                ssi = GRID[best]
                print(f'ssi partition tuned on train 1000-1003 ({used} runs, lam 0.005): {ssi}  '
                      f'[{time.time() - T0:.0f} s]', flush=True)
        rows = []
        for rs in pool.imap_unordered(star, [(s, methods, ssi, commit) for s in SEEDS]):
            rows += rs
            print(f"  s{rs[0]['seed']:<3d} " + ' | '.join(f"{r['method']} {r['frac']:.4f} ({r['secs']:.0f} s)" for r in rs)
                  + f'  [{time.time() - T0:.0f} s]', flush=True)
    rows.sort(key=lambda r: (r['seed'], methods.index(r['method'])))
    out = a.out or f'results/learn/bench_{a.cond}.csv'
    with open(out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    fr = {m: np.array([r['frac'] for r in rows if r['method'] == m]) for m in methods}
    sc = {m: np.array([r['secs'] for r in rows if r['method'] == m]) for m in methods}
    print(f'{a.cond} {COND}, seeds {SEEDS}, exact_keys {a.exact_keys}, greedy {G}, model {a.model}  '
          f'[{time.time() - T0:.0f} s]')
    for m in methods:
        print(f'  {m:12s} {fr[m].mean():.4f} ± {fr[m].std(ddof=1) / np.sqrt(len(fr[m])):.4f}  {sc[m].mean():7.1f} s/mission')
    fams = sorted({k for r in rows for k in json.loads(r['fam'])})
    print('  value share by family (sum value / sum worth over seeds): ' + ' '.join(f'{k:>10s}' for k in fams))
    for m in methods:
        tot = {k: [0.0, 0.0] for k in fams}
        for r in rows:
            if r['method'] == m:
                for k, (v, x) in json.loads(r['fam']).items():
                    tot[k][0] += v
                    tot[k][1] += x
        print(f'  {m:12s} ' + ' '.join(f'{tot[k][0] / tot[k][1]:10.3f}' if tot[k][1] else f'{"-":>10s}' for k in fams))
    for m in [x for x in methods if x.startswith('learned')]:
        for ref in [x for x in methods if not x.startswith('learned')]:
            d = fr[m] - fr[ref]
            print(f'  {m} - {ref:10s} {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} '
                  f'(W/T/L {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()})')
