"""External optimality anchor: methods vs the Service-Adams single-stage DP and the mission relaxation bound on
static dev missions (every task known at t = 0) -> results/dev/oracle.csv.

Per mission (one process each; the oracle and the methods share the executor's mechanics caches):
  1. coalition columns from the executor (forge.oracle.columns)
  2. mission bound: CP-SAT on the time-indexed flow relaxation (forge.oracle.bound) -> proven objective bound
  3. single-stage DP at t = 0 (forge.oracle.sa_dp) -> exact optimum of the relaxed first wave
  4. methods built as in scripts/bench_auction.py `make` with the tuned params of results/dev/main8.log; every
     executed job is certified against the columns (forge.oracle.certify)

  # paper-world-v1 (frozen world.V2: steps, grasp / drag with arms and grippers), static by release zeroing,
  # arrangement-exact keys; bound only (no methods) -> rows method=bound-only; columns cached for later certification
  python scripts/bench_oracle.py --world v2 --exact-keys --methods '' --seed-list 0,1 --workers 3 \
      --cols-cache .tmp/cols --out results/dev/oracle_bound.csv
  # fresh (F7, after the method tag): --block fresh8 --seed-list <first 12 of fresh8> --params '<tag params JSON>';
  # oracle_table pools runs (smallest bound per mission)
  python scripts/oracle_table.py results/paper/oracle_bound.csv results/paper/oracle_methods.csv
  python scripts/bench_oracle.py --world v1 --seeds 12
  python scripts/bench_oracle.py --world v2 --methods splitmerge-greedy,ssi,menu-oracle --seed-list 0,1
  python scripts/bench_oracle.py --dynamic ...   # the dev missions as they are (arrivals): a clairvoyant bound
"""
import argparse, csv, json, os, resource, subprocess, time

P = {"greedy": {"lam": 0.01657, "premerge": True}, "ssi": {"partition": [2, 2, 2, 1, 1], "lam": 0.005},
     "auction": {"lam": 0.02, "tiers": 0, "premerge": True}}          # results/dev/main8.log (commit 10f0bd1f)
ALNS = dict(budget=256, temp=0.01, prefix=None, seeds=6)               # bench_auction default (main8)

ap = argparse.ArgumentParser()
ap.add_argument('--world', default='v1')
ap.add_argument('--seeds', type=int, default=12)
ap.add_argument('--seed-list', default='')
ap.add_argument('--params', default='', help='JSON tuned params (the tag line); required on fresh blocks')
from forge import blocks as _blocks
_blocks.add_arg(ap)
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--dynamic', action='store_true', help='keep arrivals (default: static, all tasks at t = 0)')
ap.add_argument('--methods', default='splitmerge-greedy,splitmerge-rollout,ssi,menu-oracle')
ap.add_argument('--K', type=int, default=6)
ap.add_argument('--step', type=float, default=60.0)
ap.add_argument('--time-limit', type=float, default=120.0)
ap.add_argument('--workers', type=int, default=4)
ap.add_argument('--cp-workers', type=int, default=1)
ap.add_argument('--solver', default='highs', help='highs | cpsat | both (bound = the smaller proven bound)')
ap.add_argument('--flows', default='cum', help='none | H | cum (forge.oracle.bound.linear_model)')
ap.add_argument('--out', default='')
ap.add_argument('--cols-cache', default='', help='directory for pickled columns per mission (re-solve experiments)')
ap.add_argument('--exact-keys', action='store_true', help='arrangement-exact cache keys (Fleet.EXACT_KEYS) for every '
                'method and for the oracle columns')
ap.add_argument('--static', default='auto', help="how a static mission is made: 'share' = generator arrival_share=0 "
                "(v1 dev runs), 'zero' = the generated mission with every release set to 0 (warehouse arrivals ignore "
                "arrival_share); auto = share for v1, zero otherwise")
ap.add_argument('--world-kw', default='{}', help='JSON overrides for the world generator')
a = ap.parse_args()
if a.params:
    P = json.loads(a.params)
_blocks.fresh_flags(a, a.block, tuned=not a.params)
if a.static == 'auto':
    a.static = 'share' if a.world == 'v1' else 'zero'
if a.exact_keys:
    from forge.exec.fleet import Fleet as _F
    _F.EXACT_KEYS = True


def world(seed):
    import dataclasses
    from forge.mission.world import generate, generate_v2
    kw = dict(n_bases=a.bases, load=a.load, scale=a.scale, **json.loads(a.world_kw))
    if not a.dynamic and a.static == 'share':
        kw['arrival_share'] = 0.0
    w = generate_v2(seed, **kw) if a.world == 'v2' else generate(seed, **kw)
    if not a.dynamic and a.static == 'zero':     # the same tasks, every one known and available at t = 0
        w.tasks = [dataclasses.replace(t, release=0.0) for t in w.tasks]
    return w


def src_hash():
    """Digest of the code the columns depend on (mechanics, executor, world, columns): part of the cache key."""
    import glob, hashlib
    h = hashlib.sha1()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for pat in ('forge/cap/*.py', 'forge/exec/*.py', 'forge/mission/*', 'forge/spec/*.py', 'forge/oracle/columns.py'):
        for f in sorted(glob.glob(os.path.join(root, pat))):
            if os.path.isfile(f):
                h.update(f[len(root):].encode() + open(f, 'rb').read())
    return h.hexdigest()[:10]


def make(method, w, seed):
    from forge.exec.baselines import SSIFleet
    from forge.exec.fleet import Fleet, Rollout
    from forge.plan.alns import OPS, ALNSFleet
    opt = dict(prune=True, r1=True)
    g, s = P['greedy'], P['ssi']
    if method == 'splitmerge-greedy':
        return Fleet(w, 'splitmerge', seed, score='lam', **g, **opt)
    if method == 'splitmerge-rollout':
        return Rollout(w, K=a.K, seed=seed, **g, **opt)
    if method == 'ssi':
        return SSIFleet(w, seed=seed, **dict(s, partition=tuple(s['partition'])))
    if method.startswith('sa-k'):                # Service-Adams k-bounded greedy, frozen bodies (forge/exec/baselines_sa)
        from forge.exec.baselines_sa import SAKFleet
        part = P.get('sa', {}).get('partition', s['partition'])
        return SAKFleet(w, partition=tuple(part), k=int(method[4:] or 2), seed=seed)
    if method == 'alns-greedy':
        return ALNSFleet(w, ops=OPS, base='greedy', seed=seed, rseed=seed, **ALNS, **g, **opt)
    if method == 'alns-ssi-frozen':
        return ALNSFleet(w, ops=OPS, base='ssi', policy='menu', menu=list(s['partition']), lam=s['lam'],
                         seed=seed, rseed=seed, **{k: v for k, v in ALNS.items()})
    raise KeyError(method)


def run_mission(seed, commit):
    os.nice(5)
    from forge.cap import mech
    from forge.exec import cache
    from forge.exec.baselines import partitions
    from forge.exec.fleet import Fleet
    from forge.oracle.bound import build, solve_cpsat, solve_highs, trivial_bound
    from forge.oracle.certify import certify, dp_options, first_wave, record
    from forge.oracle.columns import capacity, mission_columns
    from forge.oracle.sa_dp import single_stage
    cache.load()
    w = world(seed)
    T0 = time.time()
    # exact key: world family, static mode / dynamic (the v1 name does not encode arrival_share), generator
    # overrides, exact cache keys, and the digest of the code the columns depend on
    import hashlib
    kw_tag = '-' + hashlib.sha1(a.world_kw.encode()).hexdigest()[:6] if a.world_kw != '{}' else ''
    key = (f"{a.world}-{'dyn' if a.dynamic else 'static-' + a.static}-{w.name}{kw_tag}"
           f"{'-xk' if a.exact_keys else ''}-{src_hash()}")
    cpath = os.path.join(a.cols_cache, f'{key}.pkl') if a.cols_cache else None
    if cpath and os.path.exists(cpath):
        import pickle
        cols = pickle.load(open(cpath, 'rb'))
    else:
        cols = mission_columns(w)
        if cpath:
            import pickle
            os.makedirs(a.cols_cache, exist_ok=True)
            pickle.dump(cols, open(cpath, 'wb'))
    t_cols = time.time() - T0
    model = build(w, cols, step=a.step)
    sols = []
    if a.solver in ('highs', 'both'):
        sols.append(dict(solve_highs(model, flows=a.flows, time_limit=a.time_limit), solver='highs'))
    if a.solver in ('cpsat', 'both'):
        sols.append(dict(solve_cpsat(model, time_limit=a.time_limit, workers=a.cp_workers), solver='cpsat'))
    res = min(sols, key=lambda r: r['bound'])
    res['incumbent'] = max((r['incumbent'] or 0.0) for r in sols)
    res['status'] = ';'.join(f"{r['solver']}:{r['status']}:{r['bound']:.2f}" for r in sols)
    res['secs'] = round(sum(r['secs'] for r in sols), 1)
    triv = trivial_bound(w, cols)
    t1 = time.time()
    dp_v, dp_plan = single_stage(dp_options(w, cols, 0.0, model['L']), capacity(w))
    t_dp = time.time() - t1
    worth = sum(tk.worth * (tk.n_items if tk.kind == 'move' and tk.divisible else 1) for tk in w.tasks)
    base = dict(world=a.world + ('-dyn' if a.dynamic else '-static'), mission=w.name, seed=seed, worth=round(worth, 2),
                bound=round(res['bound'], 2), relax_incumbent=round(res['incumbent'] or 0.0, 2),
                cp_status=res['status'], trivial=round(triv, 2), dp_first_wave=round(dp_v, 2),
                n_cols=sum(len(c) for c in cols.values()), n_vars=res['n_vars'], secs_cols=round(t_cols, 1),
                peak_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
                secs_cp=res['secs'], secs_dp=round(t_dp, 2), commit=commit)
    print(f"seed {seed} bound {res['bound']:.2f} ({res['status']}) dp {dp_v:.2f} cols {base['n_cols']} "
          f"[cols {t_cols:.0f} s, relaxation {res['secs']:.0f} s, peak {base['peak_mb']} MB]", flush=True)
    rows = []
    if not a.methods:                            # bound only (e.g. the dynamic dev missions vs results/dev/main8.csv)
        return [dict(base, method='bound-only', value=0.0, frac=0.0, bound_frac=round(res['bound'] / worth, 4),
                     gap=1.0, first_wave=0.0, wave_gap=1.0, mapped=0.0, violations=0, cap_ok=True, secs=0.0, note='')]
    for m in a.methods.split(','):
        t2 = time.time()
        if m == 'menu-oracle':
            best = None
            for p in partitions(a.bases):
                f = record(Fleet(w, 'menu', seed, menu=list(p)))
                r = f.run()
                if best is None or r['value'] > best[1]['value']:
                    best = (f, r, p)
            f, r, note = best
        elif m == 'relax-dispatch':              # the relaxation's integer plan list-scheduled in the executor
            from forge.oracle.primal import PlanDispatch, plan_jobs
            xs = next((s_['x'] for s_ in sols if s_.get('x') is not None), None)
            best = None
            for fill, lam in ((False, 0.0), (True, 0.0), (True, P['greedy']['lam'])):
                f = record(PlanDispatch(w, plan_jobs(model, xs) if xs is not None else [], fill=fill, lam=lam))
                r = f.run()
                if best is None or r['value'] > best[1]['value']:
                    best = (f, r, f'fill={fill} lam={lam}')
            f, r, note = best
        else:
            f = record(make(m, w, seed))
            r = f.run()
            note = ''
        secs = time.time() - t2
        c = certify(model, cols, f.rec)
        if a.cols_cache:                         # executed jobs, for re-certification against a changed relaxation
            import pickle
            pickle.dump(f.rec, open(os.path.join(a.cols_cache, f'{key}.{m}.rec.pkl'), 'wb'))
        fw = first_wave(f.rec)
        rows.append(dict(base, method=m, value=r['value'], frac=r['frac'], bound_frac=round(res['bound'] / worth, 4),
                         gap=round(1 - r['value'] / res['bound'], 4) if res['bound'] > 0 else 0.0,
                         first_wave=round(fw, 2), wave_gap=round(1 - fw / dp_v, 4) if dp_v > 0 else 0.0,
                         mapped=round(c['mapped'], 2), violations=len(c['violations']), cap_ok=c['cap_ok'],
                         secs=round(secs, 1), note=str(note) + (' viol=' + json.dumps(c['violations'][:3], default=str)
                                                                if c['violations'] else '')))
        print(f"seed {seed} {m:20s} value {r['value']:8.2f} bound {res['bound']:8.2f} gap {rows[-1]['gap']:.3f} "
              f"wave {fw:7.2f}/{dp_v:7.2f} viol {len(c['violations'])} cap_ok {c['cap_ok']} [{secs:.0f} s]", flush=True)
    return rows


if __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    seeds = [int(x) for x in a.seed_list.split(',')] if a.seed_list else list(range(a.seeds))
    seeds = _blocks.check(seeds, a.block)
    out = a.out or f"results/dev/oracle_{a.world}{'_dyn' if a.dynamic else ''}.csv"
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    # ProcessPoolExecutor, not multiprocessing.Pool: a worker killed by the OOM killer raises BrokenProcessPool here
    # instead of hanging the pool forever (seen on the shared machine); finished missions are already in `out`
    from concurrent.futures import ProcessPoolExecutor, as_completed
    rows, failed = [], []
    with ProcessPoolExecutor(a.workers, max_tasks_per_child=1) as ex:
        futs = {ex.submit(run_mission, s, commit): s for s in seeds}
        for fu in as_completed(futs):
            try:
                rows += fu.result()
            except Exception as e:                   # noqa: BLE001 - report and keep the other missions
                failed.append(futs[fu])
                print(f'seed {futs[fu]} FAILED: {type(e).__name__}: {e}', flush=True)
                continue
            rows.sort(key=lambda x: (x['seed'], x['method']))
            with open(out, 'w', newline='') as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
    if failed:
        print('failed seeds:', ','.join(map(str, sorted(failed))))
    print('wrote', out)
