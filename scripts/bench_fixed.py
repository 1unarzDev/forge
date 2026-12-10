"""Fair fleet comparison at equal resources: the modular fleet (forge) vs fixed fleets of purpose-built robots
(forge/exec/fixed.py), designed on mission distribution A and tested on distribution B (B = A: no shift).

Two sides, run as separate invocations (separate processes): executor caches are keyed by body signature, not by
connector class, so modular (connector faces, docking) and monolithic runs must never share a process.

  --side modular   tuned on A's training missions (seeds train-base.., budget evaluations each, forge.exec.baselines.tune):
                     greedy  lambda x premerge (bench_auction's G_GRID)   -> splitmerge-greedy, splitmerge-rollout, alns-greedy
                     ssi     frozen partition x lambda (GRIDS['ssi'])      -> ssi, alns-ssi-frozen
                   untuned: singles; modular-menu-oracle (executor menu dispatch, best partition x composition per test mission, in hindsight)
  --side fixed     monolithic bodies (no faces, rigid joints, no docking; --connector to ablate), design tuned on A with
                   SSI as the evaluator and the same budget:
                     design  forge.exec.fixed.design_pool('designed')     -> fixed-ssi, fixed-alns
                     big     design_pool('big'): <= 3 robots of >= 2 bases -> big-ssi, big-alns
                   untuned: mono-menu-oracle (menu partitions as monolithic bodies, best per test mission, in hindsight)

  python scripts/bench_fixed.py --side modular --world-a '{}' --out results/fixed/r0_mod.csv
  python scripts/bench_fixed.py --side fixed   --world-a '{}' --out results/fixed/r0_fix.csv
  python scripts/summarize_fixed.py results/fixed/r0_*.csv
"""
import argparse
import csv
import functools
import json
import multiprocessing as mp
import os
import re
import subprocess
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--side', required=True, choices=('modular', 'fixed'))
ap.add_argument('--regime', default='r0', help='label written into every row')
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--world-a', default='{}', help='JSON generate_v2 overrides of the design / tuning distribution A')
ap.add_argument('--world-b', default=None, help='JSON overrides of the test distribution B (default: A)')
ap.add_argument('--train', type=int, default=24)
ap.add_argument('--train-base', type=int, default=2000)
ap.add_argument('--budget', type=int, default=528, help='training-mission evaluations per tuned method')
ap.add_argument('--design-budget', type=int, default=None, help='fixed side: design budget (default --budget)')
ap.add_argument('--top-k', type=int, default=8, help='fixed side: keep the top K designs of the fixed-ssi search '
                '(params design_top) for a fixed-alns re-score')
ap.add_argument('--rescore', default='', help='fixed side: comma list of params files; re-score their design_top '
                '(first --rescore-k each) and winners under fixed-alns on all training missions, the best mean '
                'becomes the design (the designer\'s second stage); big is taken from the first file')
ap.add_argument('--rescore-k', type=int, default=8)
ap.add_argument('--seed-list', default=','.join(map(str, range(12))))
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--methods', default='')
ap.add_argument('--alns', default='{"budget": 256, "temp": 0.01, "ops": "all", "prefix": null, "seeds": 6}')
ap.add_argument('--K', type=int, default=6)
ap.add_argument('--params', default='', help='JSON of tuned params, or @file (skip tuning for the keys present)')
ap.add_argument('--params-out', default='', help='write the tuned params (incl. the fixed designs) as JSON here')
ap.add_argument('--exact-keys', action='store_true', help='accepted for symmetry with the other benches: exact keys '
                'are always on here')
ap.add_argument('--tune-only', action='store_true')
ap.add_argument('--connector', default=None, help='modular: f100_assumed; fixed: monolithic (ablation: f100_assumed)')
ap.add_argument('--bonus', default='{}', help='fixed side: extra inventory {key: count} (equal mass / equal cost)')
ap.add_argument('--t-dock', type=float, default=None, help='s per dock attempt (fleet.T_DOCK_NOM, swept)')
ap.add_argument('--p-dock', type=float, default=None, help='dock success per attempt (fleet.P_DOCK, swept)')
ap.add_argument('--faults', default='off', help='physical layer (forge/exec/faults.py named conditions: off | on | '
                'on-h0 | h0.05 | h1.0 | lowsoc), sampled, fault seed = mission seed; tuning / design, evaluation and '
                'oracles alike (as bench_auction). Monolithic robots: no dock stages or latch faults, a failed base '
                'stays in its robot degraded (forge.exec.fixed)')
ap.add_argument('--out', required=True)
from forge import blocks as _blocks                                           # noqa: E402
_blocks.add_arg(ap)
a = ap.parse_args()

from forge.cap import mech                                                    # noqa: E402
from forge.exec import fixed                                                  # noqa: E402
from forge.exec import baselines as _bl                                       # noqa: E402
from forge.exec.baselines import GRIDS, SSIFleet, partitions, tune            # noqa: E402
from forge.exec.fleet import Fleet, Rollout                                   # noqa: E402
from forge.mission.world import generate_v2                                   # noqa: E402
from forge.plan.alns import OPS, ALNSFleet                                    # noqa: E402

Fleet.EXACT_KEYS = True                 # arrangement-exact cache keys for every method (paper rule)
WA = json.loads(a.world_a)
WB = json.loads(a.world_b) if a.world_b is not None else WA
BONUS = json.loads(a.bonus)
if a.side == 'fixed':
    fixed.activate(a.connector or fixed.MONO)
else:
    if a.connector == fixed.MONO:                         # ideal connector on the modular fleet (overhead ablation)
        fixed.register()
    mech.CONNECTOR = a.connector or 'f100_assumed'
from forge.exec import fleet as _fleet                                        # noqa: E402
if a.t_dock is not None:
    _fleet.T_DOCK_NOM = a.t_dock
if a.p_dock is not None:
    _fleet.P_DOCK = a.p_dock
SEEDS = [int(x) for x in a.seed_list.split(',') if x != '']
SEEDS = _blocks.check(SEEDS, a.block)                         # raises outside the declared block
TRAIN = [a.train_base + i for i in range(a.train)]
_blocks.check(TRAIN, 'train')                                 # tuning / design missions

BRIEF6 = ('heavy_earlier', 'merge_for_task', 'split_for_parallel', 'swap_urgency', 'segment_shuffle', 'regret_reinsert')
OPSETS = {'all': OPS, 'brief6': BRIEF6}
LAMS = tuple(np.round(np.r_[0.0, np.geomspace(2e-4, 0.05, 21)], 5))
G_GRID = [dict(lam=float(lam), premerge=p) for p in (False, True) for lam in LAMS]     # = bench_auction.G_GRID
OPT = dict(prune=True, r1=True)


def menus(n):
    if n <= 10:
        return [tuple(p) for p in partitions(n)]
    return [tuple([m] * k + [1] * (n - m * k)) for m in range(2, min(n, 10) + 1) for k in range(1, n // m + 1)]


S_GRID = GRIDS['ssi'] if a.bases == 8 else _bl.grids(a.bases)['ssi']   # partition x lambda x (base order, kit)
_COMPS = tuple(dict.fromkeys((c.get('order'), c.get('kit')) for c in S_GRID))   # frozen compositions SSI tunes


@functools.lru_cache(maxsize=None)
def world(seed, which='B'):
    return generate_v2(seed, n_bases=a.bases, load=a.load, scale=a.scale, **(WA if which == 'A' else WB))


_bases, _att = fixed.inventory_of(world(TRAIN[0], 'A'), BONUS)
DB = a.design_budget or a.budget
# the designed fleets get SSI's lambda values (GRIDS['ssi'] widened 2026-12-07); the menu-convention designs (SSI's
# grid as fixed bodies) are kept whole and max(DB // 6, DB // 4 - |menu set|) other configs are sampled (88 / 108
# at 528), at least as many as before the widening, so successive halving still evaluates the winner on every
# training mission
S_LAMS = tuple(sorted({c['lam'] for c in S_GRID}))
_POOL = dict(lams=S_LAMS, cap=DB // 4, rest_cap=DB // 6,      # menu set read from the menu policy under each kit rule
             world=None if BONUS else world(TRAIN[0], 'A'), kits=_COMPS,    # SSI tunes (unless bonus units);
             max_total=DB * 11 // 24)       # <= 242 configs at 528: tune() still runs the winner on all 24 missions
D_GRID = fixed.design_pool(_bases, _att, 'designed', **_POOL) if a.side == 'fixed' else []
B_GRID = fixed.design_pool(_bases, _att, 'big', **_POOL) if a.side == 'fixed' else []


def alns_kw():
    al = json.loads(a.alns)
    return dict(budget=al['budget'], temp=al['temp'], ops=OPSETS[al['ops']], prefix=al['prefix'], seeds=al['seeds'])


def kof(method, default):
    m = re.match(r'(.*)-K(\d+)$', method)
    return (m.group(1), int(m.group(2))) if m else (method, default)


def fault_cfg(seed):
    """Physical layer (forge.exec.faults.named, as scripts/bench_auction.py): None when off; fault seed = mission seed
    (training missions included). Applied alike to tuning / design, test evaluation and the menu oracles."""
    from forge.exec.faults import named
    return named(a.faults, seed)


def with_faults(f, seed):
    cfg = fault_cfg(seed)
    if cfg is None:
        return f
    from forge.exec.faults import attach
    f.sampled = True        # true unit values, sampled dock stages and fault clocks (clones plan in expectation)
    return attach(f, cfg)


def make(method, w, seed, P, rseed=0):
    return with_faults(_make(method, w, seed, P, rseed), seed)


def _make(method, w, seed, P, rseed=0):
    method, K = kof(method, None)
    g, s = P.get('greedy'), P.get('ssi')
    if method == 'splitmerge-greedy':
        return Fleet(w, 'splitmerge', seed, score='lam', **g, **OPT)
    if method == 'splitmerge-rollout':
        return Rollout(w, K=K or a.K, seed=seed, **g, **OPT)
    if method == 'alns-greedy':
        return ALNSFleet(w, **alns_kw(), base='greedy', seed=seed, rseed=rseed, **g, **OPT)
    if method == 'alns-ssi-frozen':
        return ALNSFleet(w, **alns_kw(), base='ssi', policy='menu', menu=list(s['partition']), lam=s['lam'], seed=seed,
                         rseed=rseed, kit=s.get('kit'), order=s.get('order'))
    if method == 'ssi':
        return SSIFleet(w, seed=seed, partition=tuple(s['partition']), lam=s['lam'], kit=s.get('kit'),
                        order=s.get('order'))
    if method == 'singles':
        return Fleet(w, 'singles', seed)
    kind, planner = method.split('-', 1)                 # fixed-ssi, fixed-alns, big-ssi, big-alns
    d = P['design' if kind == 'fixed' else 'big']
    if planner == 'ssi':
        return fixed.ssi(w, d['design'], d['lam'], seed)
    if planner == 'alns':
        return fixed.alns(w, d['design'], d['lam'], seed, rseed=rseed, **alns_kw())
    raise KeyError(method)


def train_eval(key, ci, mi):
    w = world(TRAIN[mi], 'A')
    if key == 'greedy':
        f = Fleet(w, 'splitmerge', 0, score='lam', **G_GRID[ci], **OPT)
    elif key == 'ssi':
        f = SSIFleet(w, **S_GRID[ci])
    else:
        c = (D_GRID if key == 'design' else B_GRID)[ci]
        f = fixed.ssi(w, c['design'], c['lam'])
    return with_faults(f, TRAIN[mi]).run()['frac']       # tuned under the condition it is evaluated in


def rescore_eval(cands, ci, mi):
    """Designer stage 2: a candidate design under fixed-alns (the evaluated planner) on training mission mi."""
    w = world(TRAIN[mi], 'A')
    c = cands[ci]
    f = fixed.alns(w, c['design'], c['lam'], 0, rseed=0, **alns_kw())
    return with_faults(f, TRAIN[mi]).run()['frac']


def oracle(seed, commit, P=None):
    w = world(seed)
    best = None
    cfg = fault_cfg(seed)
    if cfg is not None:
        from forge.exec.faults import attach
    for p in menus(a.bases):
        for o, k in _COMPS:                             # partition x frozen composition (base order, kit), as SSI
            f = Fleet(w, 'menu', seed, cfg is not None, menu=list(p), kit=k, order=o)
            if cfg is not None:
                f = attach(f, cfg)
            r = f.run()
            if best is None or r['value'] > best[1]['value']:
                best = ((p, o, k), r, f.log, f.w)
    p, r, log, wf = best
    name = 'modular-menu-oracle' if a.side == 'modular' else 'mono-menu-oracle'   # executor menu dispatch, not
    return row(w, seed, name, r, 0.0, commit, str(p), log, wf, P=P)                # bench_auction's SSI menu-oracle


def by_kind(w, log, wf=None):
    """Value share per task family ({family: value got / worth}); families as in the world (move split by rigid).
    Under the physical layer the fleet runs on a copy `wf` of the world with child tasks for reopened items (families
    from wf, worth from the original w); log entries that are not tasks (home trips, id -1) carry no value."""
    def family(tk):                     # rigid objects by footprint (world.generate): litter 2.0 m, pallet 1.2, crate 0.6
        if tk.kind != 'move':
            return tk.kind
        if tk.divisible:
            return 'totes'
        return {2.0: 'litter', 1.2: 'pallet', 0.6: 'crate'}.get(round(tk.length, 1), 'rigid')
    fam = {tk.id: family(tk) for tk in (wf or w).tasks}
    worth, got = {}, {}
    for tk in w.tasks:
        worth[fam[tk.id]] = worth.get(fam[tk.id], 0.0) + tk.worth * (tk.n_items if tk.kind == 'move' and tk.divisible
                                                                     else 1)
    for entry in log:
        if entry[2] in fam:
            got[fam[entry[2]]] = got.get(fam[entry[2]], 0.0) + entry[-1]
    return json.dumps({k: round(got.get(k, 0.0) / v, 4) for k, v in sorted(worth.items()) if v > 0})


FX_KEYS = ('faults', 'aborts', 'dock_aborts', 'shortfalls', 'dock_fail_capture', 'dock_fail_latch', 'dock_fail_verify',
           'broken', 'degraded_kept', 'home_trips', 'energy_rejects', 'soc_min', 'resp_unload', 'resp_limp',
           'resp_support', 'resp_swap')


def row(w, seed, method, r, secs, commit, note, log=(), wf=None, P=None):
    out = dict(regime=a.regime, side=a.side, mission=w.name, seed=seed, bases=a.bases, method=method, frac=r['frac'],
               value=r['value'], tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=r.get('merges', 0),
               docks_failed=r.get('docks_failed', 0), secs=round(secs, 2), commit=commit, note=note,
               by_kind=by_kind(w, log, wf), t_dock=_fleet.T_DOCK_NOM, p_dock=_fleet.P_DOCK, connector=mech.CONNECTOR,
               meta=_blocks.meta(a, P))
    if a.faults != 'off':                       # columns only with the physical layer (faults-off rows as before)
        out.update(fault_cond=a.faults, **{k: r.get(k, '') for k in FX_KEYS})
    return out


def note_of(method, P):
    base, _ = kof(method, None)
    if base in ('splitmerge-greedy', 'splitmerge-rollout', 'alns-greedy'):
        return json.dumps(P['greedy'])
    if base in ('ssi', 'alns-ssi-frozen'):
        return json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in P['ssi'].items()})
    if base == 'singles':
        return ''
    d = P['design' if base.startswith('fixed') else 'big']
    return f"lam={d['lam']} mass={fixed.fleet_mass(d['design'], mech.CONNECTOR):.2f} {fixed.label(d['design'])}"


def dev_eval(method, P, seed, commit):
    w = world(seed)
    t0 = time.time()
    f = make(method, w, seed, P, rseed=seed)
    r = f.run()
    return row(w, seed, method, r, time.time() - t0, commit, note_of(method, P), f.log, f.w, P=P)


def dejson(P):
    def dz(c):
        if not isinstance(c['design'], tuple):
            c['design'] = tuple((sh, tuple((b, tuple(at)) for b, at in us)) for sh, us in c['design'])
        return c
    for k in ('design', 'big'):
        if k in P:
            dz(P[k])
    for c in P.get('design_top', ()):
        dz(c)
    if 'ssi' in P:
        P['ssi']['partition'] = tuple(P['ssi']['partition'])
    return P


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    T0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tuned = (('greedy', G_GRID), ('ssi', S_GRID)) if a.side == 'modular' else (('design', D_GRID), ('big', B_GRID))
    with mp.get_context('fork').Pool(a.workers) as pool:
        def pmap(f, *its):
            return pool.starmap(f, zip(*its))
        ptxt = open(a.params[1:]).read() if a.params.startswith('@') else a.params
        P = json.loads(ptxt) if ptxt else {}
        P = dejson(P.get('params', P))                    # a --params-out file or a bare params dict
        # fresh blocks: headline settings required, nothing tuned (forge/blocks.py)
        _blocks.fresh_flags(a, a.block, tuned=bool(a.rescore) or any(k not in P for k, _ in tuned))
        if a.rescore and a.side == 'fixed':               # designer stage 2: re-score the fixed-ssi top-K under ALNS
            cands, seen, src = [], set(), []
            for i, pf in enumerate(a.rescore.split(',')):
                Q = dejson(json.load(open(pf)).get('params', {}))
                if i == 0 and 'big' in Q and 'big' not in P:
                    P['big'] = Q['big']
                for c in [Q['design']] + list(Q.get('design_top', []))[:a.rescore_k]:
                    k = (fixed._canon(c['design']), c['lam'])
                    if k not in seen:
                        seen.add(k)
                        cands.append({'design': c['design'], 'lam': c['lam']})
                        src.append(os.path.basename(pf))
            jobs = [(ci, mi) for ci in range(len(cands)) for mi in range(a.train)]
            sc = pmap(functools.partial(rescore_eval, cands), *zip(*jobs))
            means = [float(np.mean([v for (ci, _), v in zip(jobs, sc) if ci == k])) for k in range(len(cands))]
            best = int(np.argmax(means))                  # ties: the earliest (the first file's fixed-ssi winner)
            P['design'] = cands[best]
            P['design_rescore'] = [dict(label=fixed.label(c['design']), lam=c['lam'], train_alns=round(m, 4),
                                        source=sv) for c, m, sv in zip(cands, means, src)]
            for r in sorted(P['design_rescore'], key=lambda r: -r['train_alns']):
                print(f"rescore: {r['train_alns']:.4f} {r['label']} lam={r['lam']} ({r['source']})", flush=True)
            print(f'rescore: {len(cands)} candidates x {a.train} missions under fixed-alns; best '
                  f'{fixed.label(P["design"]["design"])} lam={P["design"]["lam"]} train {means[best]:.4f}'
                  f'  [{time.time() - T0:.0f} s]', flush=True)
        for key, grid in tuned:
            if key in P:
                continue
            budget = DB if key in ('design', 'big') else a.budget
            best, hist, used = tune(grid, functools.partial(train_eval, key), a.train, budget, pmap)
            P[key] = grid[best]
            if key == 'design' and a.top_k:               # candidates for the fixed-alns re-score (--rescore)
                P['design_top'] = [grid[c] for c in sorted(hist, key=lambda c: (-len(hist[c]), -np.mean(hist[c]),
                                                                                 c))[:a.top_k]]
            top = sorted(hist, key=lambda c: (-len(hist[c]), -np.mean(hist[c])))[:4]
            show = (lambda c: f"{fixed.label(grid[c]['design'])} lam={grid[c]['lam']}") if key in ('design', 'big') \
                else (lambda c: str(grid[c]))
            print(f'{key}: {len(grid)} configs, {used} train runs; best {show(best)} train {np.mean(hist[best]):.4f} '
                  f'(n={len(hist[best])}); runners-up ' + '; '.join(f'{show(c)} {np.mean(hist[c]):.4f}'
                                                                   for c in top if c != best)
                  + f'  [{time.time() - T0:.0f} s]', flush=True)
        print('params:', json.dumps(P, default=list), flush=True)
        for key in ('design', 'big'):                     # a design must use exactly the (bonus) inventory
            if key in P:
                fixed.check(P[key]['design'], _bases, _att)
                for s in SEEDS:
                    fixed.check(P[key]['design'], *fixed.inventory_of(world(s, 'B'), BONUS))
        if a.params_out:
            meta = dict(regime=a.regime, side=a.side, bases=a.bases, n_units=len(_bases),
                        inventory=dict(bases=_bases, attachments=_att), world_a=WA, world_b=WB, bonus=BONUS,
                        train=TRAIN, budget=a.budget, design_budget=DB, connector=mech.CONNECTOR, commit=commit,
                        faults=a.faults,
                        labels={k: fixed.label(P[k]['design']) for k in ('design', 'big') if k in P})
            old = json.load(open(a.params_out)) if os.path.exists(a.params_out) else {}
            merged = dict(old.get('params', {}), **P)        # the two sides of one condition share a file
            metas = dict(old.get('meta_by_side', {}), **{a.side: meta})
            with open(a.params_out, 'w') as f:
                json.dump(dict(meta_by_side=metas, params=merged), f, default=list, indent=1)
        if a.tune_only:
            raise SystemExit(0)
        default = ('alns-greedy', 'splitmerge-rollout', 'splitmerge-greedy', 'ssi', 'singles') if a.side == 'modular' \
            else ('fixed-alns', 'big-alns', 'fixed-ssi', 'big-ssi')
        methods = tuple(m for m in a.methods.split(',') if m and 'oracle' not in m) if a.methods else default
        do_oracle = (not a.methods) or any('oracle' in m for m in a.methods.split(','))
        jobs = sorted([(m, P, s, commit) for s in SEEDS for m in methods],
                      key=lambda j: not any(x in j[0] for x in ('rollout', 'alns')))
        res = [pool.apply_async(dev_eval, j) for j in jobs] + \
              ([pool.apply_async(oracle, (s, commit, P)) for s in SEEDS] if do_oracle else [])
        rows = [r.get() for r in res]
    rows.sort(key=lambda r: (r['seed'], r['method']))
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f'{a.side} regime {a.regime}: {a.bases} bases, seeds {SEEDS}, A={WA} B={WB} bonus={BONUS} '
          f'[{time.time() - T0:.0f} s]')
    for m in dict.fromkeys(r['method'] for r in rows):
        v = np.array([r['frac'] for r in rows if r['method'] == m])
        s = np.array([r['secs'] for r in rows if r['method'] == m])
        print(f'  {m:20s} {v.mean():.4f} ± {v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0:.4f}  '
              f'{s.mean():.1f} s/mission')
