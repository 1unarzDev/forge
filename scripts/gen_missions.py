"""Mission-level effect of generated embodiments: greedy split/merge on generate_v2 missions with and without the
generator's top-k designs in options() (forge/exec/fleet.py gen=, forge/learn/generator.py).

Arms (same executor settings; --exact-keys gives every arm arrangement-exact cache keys, used for all reported runs):
  greedy        rows / blocks in nearest-unit order (today's executor)
  greedy-typed  + strong-first and fast-first unit orders (typed=True)
  greedy-gen    + the generator's top-k designs per task (shape, unit types and order, attachment placement)
  greedy-typed-gen
  greedy-genfb  generated designs only for tasks none of the executor's own options can serve (gen_mode='fallback')
  rollout, rollout-gen, rollout-genfb   one-step rollout (fleet.Rollout, K candidates) without / with them

    TMPDIR=.tmp PYTHONPATH=. nice python scripts/gen_missions.py --seed-list 100,101 --exact-keys --workers 3

Every arm uses greedy's lambda (--lam, default the lead's frozen-world re-tune 0.02184, premerge on) unless --lam-arm
gives it its own. --tune ARM tunes that arm's lambda as bench_auction tunes greedy's (forge.exec.baselines.tune over
the same 22-point LAMS grid on training seeds 1000..1000+train-1, successive halving within --budget runs) and prints
the --lam-arm entry. --faults NAME runs every arm under a named physical layer (forge.exec.faults.named, sampled
execution), as bench_auction --faults.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import time
from multiprocessing import Pool

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', default='100-111', help='lo-hi (dev: not 0-11; final: fresh seeds from the lead)')
ap.add_argument('--seed-list', default='', help='comma-separated seeds (overrides --seeds)')
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--world-kw', default='{}')
ap.add_argument('--arms', default='greedy,greedy-gen,greedy-typed,greedy-typed-gen')
ap.add_argument('--model', default='results/learn/generator_model.json')
ap.add_argument('--k', type=int, default=4)
ap.add_argument('--K', type=int, default=6, help='rollout candidates (rollout arms)')
ap.add_argument('--lam', type=float, default=None, help='greedy value - lam x base-seconds (every arm without its own '
                '--lam-arm entry; default 0.02184, greedy re-tuned on the frozen world, premerge on; required on a '
                'fresh block)')
ap.add_argument('--lam-arm', default='{}', help='JSON {arm: lambda}, e.g. a --tune result')
ap.add_argument('--faults', default='off', help='physical layer: off | on | on-h0 | h0.05 | h1.0 | lowsoc (bench_auction)')
ap.add_argument('--tune', default='', help='ARM: tune its lambda on training seeds 1000.. (LAMS grid) and exit')
ap.add_argument('--resume', default='', help='--tune: earlier tune log(s), comma-separated; its "tune ARM lam L seed S '
                'frac F" lines are reused (same code and arguments only)')
ap.add_argument('--train', type=int, default=48)
ap.add_argument('--budget', type=int, default=1056, help='tuning runs (greedy at the tag: 22 lambdas x 48 missions '
                'exhaustive = 1056; premerge fixed on, as greedy tuned it)')
ap.add_argument('--n-sample', type=int, default=3000)
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--out', default='results/learn/generator_missions.csv')
ap.add_argument('--exact-keys', action='store_true', help='arrangement-exact cache keys for every arm (Fleet.EXACT_KEYS)')
ap.add_argument('--world', default='v2', choices=['v2'], help='world generator (always generate_v2; for blocks.meta)')
from forge import blocks                     # noqa: E402
blocks.add_arg(ap)
a = ap.parse_args()

lo, hi = (int(x) for x in a.seeds.split('-'))
SEEDS = [int(x) for x in a.seed_list.split(',')] if a.seed_list else list(range(lo, hi + 1))
LAM_ARM = json.loads(a.lam_arm)
ARMS = a.arms.split(',')
GIVEN = a.lam is not None and all(m in LAM_ARM for m in ARMS if m in ('greedy-gen', 'rollout-gen'))
if a.lam is None:
    a.lam = 0.02184
if not a.tune:
    SEEDS = blocks.check(SEEDS, a.block)       # declared seed blocks (fresh blocks need the method tag)
# fresh blocks: headline flags (--faults, --exact-keys) and given lambdas (--lam, --lam-arm for every -gen arm with
# its own tune), never --tune
blocks.fresh_flags(a, a.block, tuned=bool(a.tune) or not GIVEN)
KW = dict(premerge=True, prune=True, r1=True, lam=a.lam, score='lam')
LAMS = tuple(np.round(np.r_[0.0, np.geomspace(2e-4, 0.05, 21)], 5))      # = scripts/bench_auction.py LAMS
_GEN = {}


def params():
    """Every result-relevant setting of the arms (hashed into each row's meta by forge.blocks.meta)."""
    import hashlib
    with open(a.model, 'rb') as fh:
        sha = hashlib.sha1(fh.read()).hexdigest()[:10]
    return dict(lam=a.lam, lam_arm=LAM_ARM, k=a.k, K=a.K, n_sample=a.n_sample, model=a.model, model_sha=sha,
                executor=dict(KW, lam=None))


def gen():
    if 'g' not in _GEN:
        from forge.learn import generator as G
        G.register_synthetic()
        _GEN['g'] = G.Generator(G.ValueNet.load(a.model), n_enum=3, n_max=8, n_sample=a.n_sample)
    return _GEN['g']


def run(seed, arm, lam=None):
    from forge.exec import fleet as F
    if a.exact_keys:
        F.Fleet.EXACT_KEYS = True
    # every run starts from cold executor caches (as tests/exec/test_scale_identity.py cold()): with exact keys a
    # greedy run still differed after other runs in the same process (seed 111: 0.4391 vs 0.4340 cold)
    for c in (F.EDGE_CAP, F.EDGE_P, F.TOTES, F.REACH, F.GRASP, F.ROUTERS):
        c.clear()
    from forge.mission.world import generate_v2

    base = F.Rollout if arm.startswith('rollout') else F.Fleet

    class Counting(base):
        def choose(self, opts, t):
            best = super().choose(opts, t)
            if best is not None and best.info.get('gen') is not None:
                alt = [o for o in opts if o.task == best.task and o.info.get('gen') is None]
                ab = max(alt, key=lambda o: self.score_of(o, t)) if alt else None
                best.info['vs'] = dict(gen_score=self.score_of(best, t), gen_value=best.value, gen_n=best.n,
                                       gen_dt=best.t_end - t,
                                       alt_score=None if ab is None else self.score_of(ab, t),
                                       alt_value=None if ab is None else ab.value, alt_n=None if ab is None else ab.n,
                                       alt_dt=None if ab is None else ab.t_end - t, n_alt=len(alt))
            return best

        def commit(self, job, t):
            d = job.info.get('gen')
            if d is not None:
                tk = self.w.tasks[job.task]
                self.gen_used.append((tk.kind, d.family(), d.n_bases))
                self.gen_ex.append((tk, self.remaining[tk.id], d, t, job.info.get('vs')))
            super().commit(job, t)

    w = generate_v2(seed, n_bases=a.bases, load=a.load, scale=a.scale, **json.loads(a.world_kw))
    kw = dict(KW, lam=lam if lam is not None else LAM_ARM.get(arm, a.lam))
    if 'typed' in arm:
        kw['typed'] = True
    if arm.endswith('-gen') or arm.endswith('-genfb'):
        kw['gen'], kw['gen_k'] = gen(), a.k
        kw['gen_mode'] = 'fallback' if arm.endswith('-genfb') else 'add'
    t0 = time.time()
    f = Counting(w, K=a.K, seed=seed, **kw) if base is F.Rollout else Counting(w, 'splitmerge', seed, **kw)
    f.gen_used, f.gen_ex = [], []
    from forge.exec.faults import attach, named
    cfg = named(a.faults, seed)
    if cfg is not None:
        f.sampled = True        # as bench_auction: true unit values, sampled dock stages and fault clocks
        f = attach(f, cfg)
    r = f.run()
    examples = [example(w, seed, arm, *e) for e in f.gen_ex]
    fam = {}
    for _, fm, _ in f.gen_used:
        fam[fm] = fam.get(fm, 0) + 1
    from forge.exec.famstats import FX_KEYS, families
    fx = {k: r.get(k, '') for k in FX_KEYS} if a.faults != 'off' else {}
    return dict(mission=w.name, seed=seed, bases=a.bases, method=arm, arm=arm, frac=r['frac'], value=r['value'],
                tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=r['merges'],
                docks_failed=r.get('docks_failed', ''), fam=families(f.w, f.log), meta=blocks.meta(a, params()),
                **fx, gen_jobs=len(f.gen_used),
                gen_families=' '.join(f'{k}:{v}' for k, v in sorted(fam.items())),
                gen_kinds=' '.join(sorted({k for k, _, _ in f.gen_used})),
                gen_offshape=sum(e['family'] == 'other' for e in examples),
                gen_offmenu=sum(not e['in_typed_menu'] for e in examples),
                gen_off_anytype_rb=sum(e['beats_anytype_rb'] for e in examples),
                secs=round(time.time() - t0, 1)), examples


def example(w, seed, arm, task, remaining, d, t, vs=None):
    """A committed generated body vs the template bodies for the same task spec (capability layer): the typed
    executor's menu (rows / blocks in strong- and fast-first order, its attachment rule, its 2-stage stack) and
    rows / blocks with ANY base types (n <= 5). why = the template failures by reason."""
    from forge.learn import generator as G
    spec = G.Generator.with_items(G.spec_from_task(task, w), remaining) if task.kind == 'move' and task.divisible \
        else G.spec_from_task(task, w)
    inv = w.inventory
    r = G.evaluate(d, spec)
    menu = G.rows_blocks(spec.kind, inv, 8)
    rm = [G.evaluate(x, spec) for x in menu]
    anyrb = list(G.enumerate_designs(spec.kind, inv, 5, families=('row', 'block'), stacks=True))
    ra = [G.evaluate(x, spec) for x in anyrb]
    why = {}
    for x in rm:
        if not x['ok']:
            why[x['why']] = why.get(x['why'], 0) + 1
    best_m = max([x['rate'] for x in rm] + [0.0])
    best_a = max([x['rate'] for x in ra] + [0.0])
    return dict(seed=seed, arm=arm, t=round(t, 1), task=task.id, kind=spec.kind, mass=spec.mass, height=spec.height,
                standoff=spec.standoff, n_items=spec.n_items, length=spec.length,
                route=dict(gap=max([s.gap for s in spec.meet + spec.go] + [0]),
                           wmin=min([s.width for s in spec.meet + spec.go] + [5]),
                           up_deg=round(max([math.degrees(s.slope) for s in spec.go] + [0]), 1)),
                cells=list(d.cells), types=list(d.types), att=[list(x) for x in d.att], family=d.family(),
                n=d.n_bases, rate=r['rate'], ok=r['ok'], in_typed_menu=d in set(menu), best_menu_rate=best_m,
                best_anytype_rb_rate=best_a, beats_anytype_rb=bool(r['rate'] > best_a * 1.001),
                menu_why=why, gain_vs_menu=(r['rate'] / best_m if best_m > 0 else math.inf),
                executor=vs)


DONE = {}
for _p in filter(None, a.resume.split(',')):
    for _l in open(_p):
        _w = _l.split()
        if len(_w) >= 8 and _w[0] == 'tune' and _w[1] == a.tune:
            DONE[(float(_w[3]), int(_w[5]))] = float(_w[7])


def _run_job(job):
    return run(*job)


def train_eval(ci, mi):
    if (float(LAMS[ci]), 1000 + mi) in DONE:
        f = DONE[(float(LAMS[ci]), 1000 + mi)]
        print(f'tune {a.tune} lam {LAMS[ci]} seed {1000 + mi} frac {f:.4f} secs 0 (resumed)', flush=True)
        return f
    r = run(1000 + mi, a.tune, lam=float(LAMS[ci]))[0]
    print(f'tune {a.tune} lam {LAMS[ci]} seed {1000 + mi} frac {r["frac"]!r} secs {r["secs"]}', flush=True)
    return r['frac']


def tune_main():
    from forge.exec.baselines import tune
    blocks.check([1000 + i for i in range(a.train)], 'train')
    t0 = time.time()
    with Pool(a.workers) as pool:
        best, hist, used = tune(list(LAMS), train_eval, a.train, a.budget, lambda f, *its: pool.starmap(f, zip(*its)))
    top = sorted(hist, key=lambda c: (-len(hist[c]), -np.mean(hist[c])))[:5]
    print(f'{a.tune}: {len(LAMS)} lambdas, {used} train runs (seeds 1000..{999 + a.train}); best lam {LAMS[best]} '
          f'train {np.mean(hist[best]):.4f} (n={len(hist[best])}); '
          + '; '.join(f'{LAMS[c]} {np.mean(hist[c]):.4f} (n={len(hist[c])})' for c in top if c != best)
          + f'  [{time.time() - t0:.0f} s]', flush=True)
    print('--lam-arm', json.dumps({a.tune: float(LAMS[best])}), flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump(dict(arm=a.tune, lam=float(LAMS[best]), used=used, train=a.train, budget=a.budget,
                       faults=a.faults, world_kw=json.loads(a.world_kw),
                       hist={str(LAMS[c]): v for c, v in hist.items() if v}), f, indent=1)


if __name__ == '__main__' and a.tune:
    tune_main()
elif __name__ == '__main__':
    commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()
    arms = a.arms.split(',')
    jobs = [(s, m) for s in SEEDS for m in arms]
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    part = os.path.splitext(a.out)[0] + '.partial.jsonl'       # one line per finished job: a kill loses nothing
    res = []
    with Pool(a.workers) as pool, open(part, 'w') as pf:
        for r, ex in pool.imap_unordered(_run_job, jobs):
            r['commit'] = commit
            res.append((r, ex))
            pf.write(json.dumps(r, default=str) + '\n')
            pf.flush()
            print(f"done {r['arm']} seed {r['seed']} frac {r['frac']:.4f} secs {r['secs']}", flush=True)
    order = {j: i for i, j in enumerate(jobs)}
    res.sort(key=lambda x: order[(x[0]['seed'], x[0]['arm'])])
    rows = [r for r, _ in res]
    with open(os.path.splitext(a.out)[0] + '_examples.jsonl', 'w') as f:
        for _, ex in res:
            for e in ex:
                f.write(json.dumps(e, default=str) + '\n')
    for r in rows:
        r['commit'] = commit
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    by = {m: {r['seed']: r for r in rows if r['arm'] == m} for m in arms}
    for m in arms:
        v = [by[m][s]['frac'] for s in SEEDS]
        print(f'{m:18s} frac {np.mean(v):.4f} ± {np.std(v) / np.sqrt(len(v)):.4f}  secs {np.mean([by[m][s]["secs"] for s in SEEDS]):.1f}'
              f'  gen jobs {np.mean([by[m][s]["gen_jobs"] for s in SEEDS]):.1f}'
              f'  (total {sum(by[m][s]["gen_jobs"] for s in SEEDS)}: off-shape {sum(by[m][s]["gen_offshape"] for s in SEEDS)},'
              f' off typed menu {sum(by[m][s]["gen_offmenu"] for s in SEEDS)},'
              f' beat every any-type row/block {sum(by[m][s]["gen_off_anytype_rb"] for s in SEEDS)})')
    for x, y in (('greedy-gen', 'greedy'), ('greedy-genfb', 'greedy'), ('greedy-typed-gen', 'greedy-typed'),
                 ('greedy-typed', 'greedy'), ('greedy-typed-gen', 'greedy'), ('rollout-gen', 'rollout'),
                 ('rollout-genfb', 'rollout'), ('rollout', 'greedy')):
        if x in by and y in by:
            d = np.array([by[x][s]['frac'] - by[y][s]['frac'] for s in SEEDS])
            print(f'{x} - {y}: {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}  '
                  f'(W/T/L {(d > 1e-9).sum()}/{(abs(d) <= 1e-9).sum()}/{(d < -1e-9).sum()})')
