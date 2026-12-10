"""Split-merge auction (forge/plan/auction.py) alone, as rollout base policy and as ALNS base policy, against greedy,
rollout(greedy), SSI and menu-oracle, paired on the same dev missions -> results/dev/auction.csv (policies.csv columns).

Equal tuning (BENCHMARKS.md, 132 training runs on seeds 1000..1000+train-1 each, forge.exec.baselines.tune):
  greedy    lambda (22-point grid) x premerge {off, on}            -> rollout(greedy) uses it, K fixed as in bench_dev
  ssi       frozen partition x lambda (GRIDS['ssi']; at >8 bases the k x m + singles family of bench_dev's menus)
  auction   lambda x tiers x premerge                              -> auction-rollout (K fixed) and alns-auction use it
  alns-auction: the ALNS v2 parameters tuned in scripts/bench_alns.py (budget, temp, ops, prefix, seeds), not retuned
menu-oracle: best SSI config (S_GRID: partition x lambda x base order x kit) per mission on that mission, SSI's
dispatch (upper bound for fixed partitions; no tuning budget; before 2026-12-07 the executor's rate-score 'menu'
dispatch over partition x kit).
premerge (forge/exec/fleet.py): members may merge where one of them stands and drive on latched, instead of only at
the pick node (without it, tasks only merged bodies can reach are infeasible for split-merge from singles).

  python scripts/bench_auction.py                                   # 8 bases, seeds 0-11
  python scripts/bench_auction.py --bases 20 --seeds 6 --train 4 --K 4 --out results/dev/auction20.csv
"""
import argparse, csv, functools, json, re, subprocess, time
from multiprocessing import Pool

import numpy as np

from forge.exec import cache
from forge.exec.faults import attach
from forge.exec.baselines import COMPS, GRIDS, SSI_LAMS, SSIFleet, comps, partitions, tune
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate
from forge.plan.alns import OPS, ALNSFleet
from forge.plan.auction import AuctionRollout, SplitMergeAuction
from forge.plan.alns_hold import ALNSHold
from forge.plan.greedy_plus import ALNSPlus, GreedyPlus
from forge.plan.reshape import ReshapeSSI

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=12)
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--train', type=int, default=6)
ap.add_argument('--budget', type=int, default=132)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--K', type=int, default=6, help='rollout(greedy) K, as bench_dev')
ap.add_argument('--Ka', type=int, default=3, help='auction-rollout K')
ap.add_argument('--alns', default='{"budget": 256, "temp": 0.01, "ops": "all", "prefix": null, "seeds": 6}')
ap.add_argument('--params', default='', help='JSON {greedy:{..}, ssi:{..}, auction:{..}, rssi:{..}}: skip tuning')
ap.add_argument('--plus', default='{"fill": false, "wait": 120}',
                help='greedy-plus / alns-plus rules (forge/plan/greedy_plus.py), not tuned')
ap.add_argument('--hold', default='{"wait": 900}', help='alns-hold: reservation window (s), not tuned')
ap.add_argument('--kit', default='spread', help="frozen-body kit rule where none is tuned (forge.exec.fleet.frozen_kit)")
ap.add_argument('--unmount', action='store_true', help='Fleet.UNMOUNT: depot unmounting of arms / grippers for totes')
ap.add_argument('--kits', default='spread,roundrobin', help='kit rules tuned with the partition (ssi / rssi grid) and '
                'searched by the menu oracle; roundrobin alone = the frozen kit before 2026-12-07')
ap.add_argument('--orders', default='strong,weak,mixed', help='frozen base-to-body rules tuned with the partition '
                '(forge.exec.fleet.body_groups; compositions forge.exec.baselines.COMPS); strong alone = before 2026-12-07')
ap.add_argument('--feas', default='{"p_min": 0.7}', help="'<method>+feas' variants: feasibility hook settings")
ap.add_argument('--rssi', default='{"rounds": 2, "samples": 4, "look": 600}',
                help='reshape-ssi knobs (forge/plan/reshape.py) fixed during tuning; its partition x lam is tuned on '
                     "SSI's grid with SSI's budget")
ap.add_argument('--methods', default='')
ap.add_argument('--out', default='results/dev/auction.csv')
ap.add_argument('--seed-list', default='', help='comma-separated dev seeds (shards; overrides --seeds)')
from forge import blocks as _blocks
_blocks.add_arg(ap)
ap.add_argument('--t-dock', type=float, default=None, help='fleet.T_DOCK_NOM override (F9 dock cells)')
ap.add_argument('--p-dock', type=float, default=None, help='fleet.P_DOCK override (F9 dock cells)')
ap.add_argument('--drift', type=float, default=0.0)
ap.add_argument('--arrival', type=float, default=0.5)
ap.add_argument('--connector', default='f100_assumed')
ap.add_argument('--exact-keys', action='store_true', help='arrangement-exact cache keys for every method')
ap.add_argument('--fastmech', action='store_true',
                help='forge.learn.fastmech (bitwise-identical mechanics, ~2x faster cold missions) in every worker')
ap.add_argument('--world', default='v1', help='v1 (dev generator) | v2 (forge.mission.world.generate_v2)')
ap.add_argument('--world-kw', default='{}', help='JSON overrides for the world generator (e.g. {"arrivals": "uniform"})')
ap.add_argument('--no-oracle', action='store_true')
ap.add_argument('--tune-only', action='store_true', help='print the tuned params line and exit')
ap.add_argument('--faults', default='off', help='physical layer (forge/exec/faults.py): off | on (energy, dock split, '
                'unit variance + wear, sourced hazard 0.2/h) | on-h0 (no mid-mission faults) | h0.05 | h1.0 | lowsoc; '
                'applied to tuning, evaluation and the menu oracle alike, fault draws seeded by mission seed')
a = ap.parse_args()
if a.exact_keys:
    from forge.exec.fleet import Fleet as _F
    _F.EXACT_KEYS = True
from forge.exec.fleet import Fleet as _F
_F.FROZEN_KIT = a.kit
_F.UNMOUNT = a.unmount
SEEDS = [int(x) for x in a.seed_list.split(',')] if a.seed_list else list(range(a.seeds))
SEEDS = _blocks.check(SEEDS, a.block)                         # raises outside the declared block
_blocks.fresh_flags(a, a.block, tuned=not a.params)            # fresh: headline flags, never tune
import forge.exec.fleet as _fl
if a.t_dock is not None:
    _fl.T_DOCK_NOM = a.t_dock
if a.p_dock is not None:
    _fl.P_DOCK = a.p_dock
_blocks.check(range(1000, 1000 + a.train), 'train')             # tuning missions
from forge.cap import mech as _mech
_mech.CONNECTOR = a.connector

BRIEF6 = ('heavy_earlier', 'merge_for_task', 'split_for_parallel', 'swap_urgency', 'segment_shuffle', 'regret_reinsert')
OPSETS = {'all': OPS, 'brief6': BRIEF6}
LAMS = tuple(np.round(np.r_[0.0, np.geomspace(2e-4, 0.05, 21)], 5))
G_GRID = [dict(lam=float(l), premerge=p) for p in (False, True) for l in LAMS]
A_GRID = [dict(lam=l, tiers=k, premerge=p) for l in (0.0, 0.002, 0.005, 0.01, 0.02, 0.04) for k in (0, 2)
          for p in (False, True)]


def menus(n):
    if n <= 10:
        return [tuple(p) for p in partitions(n)]
    return [tuple([m] * k + [1] * (n - m * k)) for m in range(2, min(n, 10) + 1) for k in range(1, n // m + 1)]


KITS = tuple(a.kits.split(','))
ORDS = tuple(a.orders.split(','))
_CP = [c for c in COMPS if c[0] in ORDS and c[1] in KITS] or [(ORDS[0], KITS[0])]   # frozen compositions searched
# frozen compositions (base order, kit; forge.exec.baselines.COMPS) are tuned with the partition; at > 8 bases only
# as many as fit the tuning budget (tune() evaluates every config once): 20 bases 36 menus x 3 lambda = 108, all four
# (432); 50 bases 94 x 3 = 282, the first only (strong order, spread kit); 100 bases 191 menus: the first only and
# lambda in {0.01, 0.02} (382), the two best lambdas at 8 and 20 bases, so the coarser grid loses little
_SL = SSI_LAMS
if len(menus(a.bases)) * len(_SL) > a.budget:
    _SL = (0.01, 0.02)
S_GRID = ([g for g in GRIDS['ssi'] if (g['order'], g['kit']) in _CP] if a.bases == 8 else
          [dict(partition=p, lam=l, order=o, kit=k) for o, k in comps(len(menus(a.bases)) * len(_SL), a.budget, _CP)
           for p in menus(a.bases) for l in _SL])
OPT = dict(prune=True, r1=True)


def init():
    cache.load()
    if a.fastmech:
        from forge.learn import fastmech
        fastmech.install()


@functools.lru_cache(maxsize=None)
def world(seed):
    import json as _j
    from forge.mission.world import generate_v2
    gen = generate_v2 if a.world == 'v2' else generate
    return gen(seed, n_bases=a.bases, load=a.load, scale=a.scale, drift=a.drift, arrival_share=a.arrival,
               **_j.loads(a.world_kw))


def sample_world(seed):
    """Generator draws for reshape-ssi's sampled futures (the mission distribution, not the mission)."""
    return world.__wrapped__(seed)


def kof(method, default):
    """Compute-sweep variants: '<method>-K<k>' (e.g. splitmerge-rollout-K16, ssi-rollout-K8)."""
    m = re.match(r'(.*)-K(\d+)$', method)
    return (m.group(1), int(m.group(2))) if m else (method, default)


def alns_kw(al):
    kw = dict(budget=al['budget'], temp=al['temp'], ops=OPSETS[al['ops']], prefix=al['prefix'], seeds=al['seeds'])
    if al.get('window') is not None:
        kw['window'] = al['window']
    if al.get('reuse'):
        kw['reuse'] = True
    if al.get('refresh'):
        kw['refresh'] = al['refresh']
    return kw


def alns_variant(method):
    """'alns-greedy[-W<s>][-B<n>][-R][-F<s>]': windowed decode (to t + s), budget n, -R follow the last plan until an
    arrival, -F<s> and search again s seconds after the last search (scaling variants); None if not one."""
    m = re.match(r'alns-(?:greedy|plus|hold)((?:-(?:[WBF]\d+|R))*)$', method)
    if not m or method == 'alns-greedy':
        return None
    al = json.loads(a.alns)
    for tag, v in re.findall(r'-([WBFR])(\d*)', m.group(1)):
        if tag == 'R':
            al['reuse'] = True
        else:
            al[{'W': 'window', 'B': 'budget', 'F': 'refresh'}[tag]] = int(v)
    return al


_HOOK = []


def feas_hook():
    """Learned feasibility residual (forge/learn/feasibility.py, worker 9): edges with P(success) < p_min (--feas,
    0.7) are infeasible; risk=False (risk mode is not merged with the memoised executor); loaded once per process."""
    if not _HOOK:
        from forge.learn.feasibility import load_hook
        _HOOK.append(load_hook(p_min=json.loads(a.feas)['p_min'], risk=False))
    return _HOOK[0]


ALL_ARMS = ('splitmerge-greedy-all', 'alns-greedy-all')
KIT_ARMS = ('splitmerge-greedy-kit', 'alns-greedy-kit')   # F2b: forge with the kit premounted at t = 0 (spread rule,
                                                          # as the frozen baselines), depot pool emptied: no on-demand mounting


def make(method, w, seed, P, rseed=0):
    if method in ALL_ARMS:                      # '<method>-all': Fleet.ALLSETS on this fleet only (instance flag:
        f = make(method[:-len('-all')], w, seed, P, rseed)   # clones / decoders copy it; pool workers run mixed arms)
        f.ALLSETS = True
        return f
    if method.endswith('+feas'):                # '<method>+feas': the method's planner and tuned params, with the
        old = Fleet.feasibility                 # feasibility hook on its executor (and on every clone / decoder)
        Fleet.feasibility = feas_hook()
        try:
            f = _make(method[:-len('+feas')], w, seed, P, rseed)
        finally:
            Fleet.feasibility = old
    elif method in KIT_ARMS:
        from forge.exec.fleet import MOUNTABLE, frozen_kit
        f = _make(method[:-len('-kit')], w, seed, P, rseed)
        frozen_kit(f.units, [[u.id] for u in f.units], f.pool, P.get('ssi', {}).get('kit', 'spread'))
        for att in MOUNTABLE:
            f.pool[att] = 0
    else:
        f = _make(method, w, seed, P, rseed)
    cfg = fault_cfg(seed)
    if cfg is None:
        return f
    f.sampled = True        # execute on true unit values, sampled dock stages and fault clocks (clones plan in expectation)
    return attach(f, cfg)


def fault_cfg(seed):
    from forge.exec.faults import named
    return named(a.faults, seed)


def _make(method, w, seed, P, rseed=0):
    g, s, au, al = P.get('greedy'), P.get('ssi'), P.get('auction'), json.loads(a.alns)
    method, K = kof(method, None)
    if method == 'splitmerge-greedy':
        return Fleet(w, 'splitmerge', seed, score='lam', **g, **OPT)
    if method == 'singles':                     # trivial policy: every base its own body, never docks (field practice)
        return Fleet(w, 'singles', seed, **OPT)
    if method == 'splitmerge-rollout':
        return Rollout(w, K=K or a.K, seed=seed, **g, **OPT)
    if method == 'ssi-rollout':                 # SSI as rollout base on its frozen partition: K seeds, prefix 1
        return ALNSFleet(w, budget=K + 2, ops=(), seeds=K, prefix=1, base='ssi', policy='menu',
                         menu=list(s['partition']), lam=s['lam'], kit=s.get('kit'), order=s.get('order'), seed=seed,
                         rseed=rseed)
    if method.startswith('alns-hold'):          # ALNS with coalition reservation (forge/plan/alns_hold.py)
        al = alns_variant(method)
        kw = dict(alns_kw(al), ops=alns_kw(al)['ops'] + ('reserve',))
        return ALNSHold(w, **kw, wait=json.loads(a.hold)['wait'], base='greedy', seed=seed, rseed=rseed, **g, **OPT)
    if method.startswith('alns-plus'):          # ALNS over the greedy-plus rules (forge/plan/greedy_plus.py)
        al = alns_variant(method)
        return ALNSPlus(w, **alns_kw(al), **json.loads(a.plus), base='greedy', seed=seed, rseed=rseed, **g, **OPT)
    if method == 'greedy-plus':
        return GreedyPlus(w, seed=seed, **json.loads(a.plus), **g, **OPT)
    if method == 'alns-greedy' or alns_variant(method):
        al = alns_variant(method) or al
        return ALNSFleet(w, **alns_kw(al), base='greedy', seed=seed, rseed=rseed, **g, **OPT)
    if method == 'alns-ssi-frozen':             # ablation: same search over frozen SSI bodies (no merge / split)
        return ALNSFleet(w, **alns_kw(al), base='ssi', policy='menu', menu=list(s['partition']), lam=s['lam'], kit=s.get('kit'),
                         order=s.get('order'), seed=seed, rseed=rseed)
    if method == 'alns-auction-nomerge':        # ablation: auction base and decoder without merges / splits
        return ALNSFleet(w, **alns_kw(al), base='auction', nomerge=True, seed=seed, rseed=rseed, lam=au['lam'],
                         tiers=au['tiers'], premerge=au['premerge'], **OPT)
    if method == 'ssi':
        return SSIFleet(w, seed=seed, **s)
    if method.startswith('reshape-ssi'):        # ablations: -known (no sampled futures), -mergeonly, -splitonly
        kw = dict(json.loads(a.rssi), **P['rssi'])
        if '-known' in method:
            kw['samples'] = 0
        if '-mergeonly' in method:
            kw['moves'] = ('merge',)
        if '-splitonly' in method:
            kw['moves'] = ('split',)
        return ReshapeSSI(w, seed=seed, gen=sample_world, sseed=rseed, **kw)
    if method == 'auction':
        return SplitMergeAuction(w, seed=seed, **au, **OPT)
    if method == 'auction-rollout':
        return AuctionRollout(w, K=a.Ka, seed=seed, **au, **OPT)
    if method == 'alns-auction':
        return ALNSFleet(w, budget=al['budget'], temp=al['temp'], ops=OPSETS[al['ops']], prefix=al['prefix'],
                         seeds=al['seeds'], base='auction', seed=seed, rseed=rseed, lam=au['lam'], tiers=au['tiers'],
                         premerge=au['premerge'], **OPT)
    raise KeyError(method)


def train_eval(method, grid, ci, mi):
    key = {'splitmerge-greedy': 'greedy', 'ssi': 'ssi', 'auction': 'auction', 'reshape-ssi': 'rssi'}[method]
    return make(method, world(1000 + mi), 0, {key: grid[ci]}).run()['frac']


def menu_oracle(seed, commit):
    w = world(seed)
    t0 = time.time()
    best = None
    for g in S_GRID:
        f = make('ssi', w, seed, {'ssi': g})
        r = f.run()
        if best is None or r['value'] > best[1]['value']:
            best = (g, r, f)
    p, r, f = best
    return dict(mission=w.name, seed=seed, bases=a.bases, method='menu-oracle', frac=r['frac'], value=r['value'],
                tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=0, docks_failed=r['docks_failed'],
                secs=round(time.time() - t0, 2), commit=commit, note=str(p), fam=families(f.w, f.log),
                meta=_blocks.meta(a, {'S_GRID': len(S_GRID)}), **fx_stats(r))


def dev_eval(method, P, seed, commit):
    w = world(seed)
    t0 = time.time()
    f = make(method, w, seed, P, rseed=seed)
    r = f.run()
    base, K = kof(method.removesuffix('+feas').removesuffix('-all').removesuffix('-kit'), None)
    al = json.loads(a.alns)
    if base.startswith('reshape-ssi'):
        base = 'reshape-ssi'
    if alns_variant(base):
        al, base = dict(alns_variant(base), **(json.loads(a.plus) if 'plus' in base else {}),
                        **(json.loads(a.hold) if 'hold' in base else {})), 'alns-greedy'
    if base == 'greedy-plus':
        P = dict(P, greedy=dict(P['greedy'], **json.loads(a.plus)))
        base = 'splitmerge-greedy'
    note = {'reshape-ssi': dict(P.get('rssi', {}), **json.loads(a.rssi)),
            'splitmerge-greedy': P.get('greedy'), 'splitmerge-rollout': dict(P.get('greedy', {}), K=K or a.K), 'ssi': P.get('ssi', {}),
            'ssi-rollout': dict(P.get('ssi', {}), K=K), 'auction': P.get('auction', {}), 'auction-rollout': dict(P.get('auction', {}), K=a.Ka),
            'alns-auction': dict(P.get('auction', {}), **al), 'alns-greedy': dict(P.get('greedy', {}), **al),
            'singles': {}, 'alns-ssi-frozen': dict(P.get('ssi', {}), **al), 'alns-auction-nomerge': dict(P.get('auction', {}), nomerge=True, **al)}[base]
    return dict(mission=w.name, seed=seed, bases=a.bases, method=method, frac=r['frac'], value=r['value'],
                tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=r['merges'], docks_failed=r['docks_failed'],
                secs=round(time.time() - t0, 2), commit=commit,
                note=' '.join(f'{k}={v}' for k, v in note.items()), fam=families(f.w, f.log), meta=_blocks.meta(a, P),
                **fx_stats(r))


def family(tk):
    if tk.kind == 'move':
        return 'tote' if tk.divisible else {2.0: 'litter', 1.2: 'pallet'}.get(tk.length, 'crate')
    return tk.kind


def families(w, log):
    """Value share per task family: 'tote=0.81 litter=0.30 ...' (value received / worth, from the run's log)."""
    got, worth = {}, {}
    root = lambda tk: w.tasks[getattr(tk, 'parent', None) if getattr(tk, 'parent', None) is not None else tk.id]
    for tk in w.tasks:
        if root(tk) is not tk:                  # faults layer: an item reopened at a fault point counts for its task
            continue
        fm = family(tk)
        worth[fm] = worth.get(fm, 0.0) + tk.worth * (tk.n_items if tk.kind == 'move' and tk.divisible else 1)
    for rec in log:
        fm = family(root(w.tasks[rec[2]]))
        got[fm] = got.get(fm, 0.0) + rec[7]
    return ' '.join(f'{k}={got.get(k, 0.0) / v:.3f}' for k, v in sorted(worth.items()) if v > 0)


FX_KEYS = ('faults', 'aborts', 'dock_aborts', 'shortfalls', 'dock_fail_capture', 'dock_fail_latch', 'dock_fail_verify',
           'broken', 'home_trips', 'energy_rejects', 'soc_min')


def fx_stats(r):
    return {k: r.get(k, '') for k in FX_KEYS} if a.faults != 'off' else {}


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    T0 = time.time()
    with Pool(a.workers, initializer=init) as pool:
        def pmap(f, *its):
            return pool.starmap(f, zip(*its))
        P = json.loads(a.params) if a.params else {}
        need = {m.removesuffix('+feas') for m in a.methods.split(',')} if a.methods else None
        uses = {'greedy': ('splitmerge-greedy', 'splitmerge-rollout', 'alns-greedy', 'greedy-plus') + ALL_ARMS + KIT_ARMS
                + tuple(m for m in (need or ()) if alns_variant(m)),
                'ssi': ('ssi', 'ssi-rollout', 'alns-ssi-frozen'),
                'auction': ('auction', 'auction-rollout', 'alns-auction', 'alns-auction-nomerge'),
                'rssi': ('reshape-ssi', 'reshape-ssi-known', 'reshape-ssi-mergeonly', 'reshape-ssi-splitonly',
                         'reshape-ssi-known-mergeonly', 'reshape-ssi-known-splitonly')}
        for method, key, grid in (('splitmerge-greedy', 'greedy', G_GRID), ('ssi', 'ssi', S_GRID),
                                  ('auction', 'auction', A_GRID), ('reshape-ssi', 'rssi', S_GRID)):
            if key in P or (need is not None and not {kof(m, None)[0] for m in need} & set(uses[key])):
                continue
            best, hist, used = tune(grid, functools.partial(train_eval, method, grid), a.train, a.budget, pmap)
            P[key] = grid[best]
            top = sorted(hist, key=lambda c: (-len(hist[c]), -np.mean(hist[c])))[:4]
            print(f'{method}: {len(grid)} configs, {used} train runs; best {grid[best]} train {np.mean(hist[best]):.4f}'
                  '; runners-up ' + '; '.join(f'{grid[c]} {np.mean(hist[c]):.4f}' for c in top if c != best)
                  + f'  [{time.time() - T0:.0f} s]', flush=True)
        if P.get('rssi') == 'ssi':                      # dev shortcut: reshape-ssi starts from SSI's tuned params
            P['rssi'] = dict(P['ssi'])
        for key in ('ssi', 'rssi'):
            if key in P and isinstance(P[key].get('partition'), list):
                P[key]['partition'] = tuple(P[key]['partition'])
        print('params:', json.dumps({k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()}
                                     for k, v in P.items()}), flush=True)
        if a.tune_only:
            raise SystemExit(0)
        methods = tuple(a.methods.split(',')) if a.methods else (
            'splitmerge-greedy', 'splitmerge-rollout', 'ssi', 'auction', 'auction-rollout', 'alns-auction')
        jobs = sorted([(m, P, s, commit) for s in SEEDS for m in methods],
                      key=lambda j: not any(x in j[0] for x in ('rollout', 'alns', 'reshape')))     # long jobs first
        part = open(a.out + '.partial', 'w')            # rows as they finish: survives a straggler or a kill

        def done(row):
            part.write(json.dumps(row) + '\n'); part.flush()
            print(f"done {row['method']:20s} seed {row['seed']:5d} frac {row['frac']:.4f} {row['secs']:7.0f} s"
                  f"  [{time.time() - T0:.0f} s]", flush=True)
        res = [pool.apply_async(dev_eval, j, callback=done) for j in jobs] + \
              ([] if a.no_oracle else [pool.apply_async(menu_oracle, (s, commit), callback=done) for s in SEEDS])
        rows = [r.get() for r in res]
        part.close()
    order = methods + (() if a.no_oracle else ('menu-oracle',))
    rows.sort(key=lambda r: (r['seed'], order.index(r['method'])))
    with open(a.out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    frac = {m: np.array([r['frac'] for r in rows if r['method'] == m]) for m in order}
    secs = {m: np.array([r['secs'] for r in rows if r['method'] == m]) for m in order}
    print(f'dev {a.bases} bases, seeds {SEEDS[0]}..{SEEDS[-1]} (n={len(SEEDS)}), load {a.load}, scale {a.scale}  [{time.time() - T0:.0f} s]')
    for m in order:
        print(f'  {m:20s} {frac[m].mean():.4f} ± {frac[m].std(ddof=1) / np.sqrt(len(frac[m])):.4f}   '
              f'{secs[m].mean():.1f} s/mission')
    for ref in ('ssi', 'menu-oracle', 'splitmerge-greedy', 'splitmerge-rollout'):
        for m in methods:
            if m == ref or ref not in frac:
                continue
            d = frac[m] - frac[ref]
            print(f'  {m:20s} - {ref:18s} {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}  '
                  f'(W/T/L {int((d > 1e-9).sum())}/{int((abs(d) <= 1e-9).sum())}/{int((d < -1e-9).sum())})')
