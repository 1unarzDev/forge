"""Held-out study of the body generator (forge/learn/generator.py): unseen shapes and unseen module types.

Stages (each caches its output under .tmp/gen/; results go to results/learn/):
  data   self-play datasets: random task specs x random inventories x random designs, labelled by the capability
         layer. Configs: all (real + synthetic ladder bases, every shape), rb (rows / blocks only), no117 (Bm117
         never seen), nobig (Bbig never seen).
  test   test tasks with the exhaustive design space E (every design the v2 8-base inventory can build with
         <= 5 ground cells for move / rigid / tow, <= 4 for the rest; reach with 2-stage stacks), all scored by the
         capability layer: random specs from an unseen seed + tasks of unseen generate_v2 missions (manip on).
  eval   per experiment: train ValueNet and the additive ridge on its data; per test task Spearman rho (all of E and
         the held-out subset) and top-B regret 1 - r_best_found / r_opt(E) with B capability-layer verifications, vs
         rows/blocks (today's executor), random designs at budget B, additive ridge at B.

    TMPDIR=.tmp PYTHONPATH=. nice python scripts/gen_heldout.py all --workers 3
"""
import argparse
import csv
import math
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import spearmanr

from forge.learn import generator as g

ap = argparse.ArgumentParser()
ap.add_argument('stage', choices=['data', 'test', 'eval', 'all'])
ap.add_argument('--workers', type=int, default=3)
ap.add_argument('--tasks', type=int, default=2400, help='self-play tasks per data config')
ap.add_argument('--per-task', type=int, default=24)
ap.add_argument('--n-random', type=int, default=48, help='random test specs (before dropping all-infeasible)')
ap.add_argument('--n-world', type=int, default=48, help='test tasks from unseen v2 missions')
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--out', default='results/learn/generator_heldout')
ap.add_argument('--only', default='')
ap.add_argument('--beyond', type=int, default=1)
ap.add_argument('--inv', default='', help='JSON inventory for E (default: the v2 8-base inventory with manip)')
ap.add_argument('--test-name', default='test', help='test set cache name under --tmp')
ap.add_argument('--kinds', default='', help='comma-separated task kinds to keep in the test set')
ap.add_argument('--model', default='', help='use this trained ValueNet instead of training (eval of one experiment)')
ap.add_argument('--tmp', default=os.path.join('.tmp', 'gen'))
a = ap.parse_args()

TMP = a.tmp
os.makedirs(TMP, exist_ok=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
ALL = g.REAL_BASES + tuple(g.SYNTH)
CONFIGS = {
    'all': dict(base_types=ALL),
    'rb': dict(base_types=ALL, families=('row', 'block')),
    'no117': dict(base_types=tuple(t for t in ALL if t != 'Bm117')),
    'nobig': dict(base_types=tuple(t for t in ALL if t != 'Bbig')),
}
INV8 = {'Bm435': 2, 'Bm312': 3, 'Bm117': 2, 'Bbig': 1, 'lifter': 3, 'camera': 2, 'arm': 2, 'gripper': 2}
if a.inv:
    import json as _json
    INV8 = _json.loads(a.inv)
N_E = dict(move=5, rigid=5, tow=5, reach=4, inspect=4, grasp=4, drag=4)
BUDGETS = (1, 8, 32)


def _chunk(args):
    seed, n, cfg = args
    g.register_synthetic()
    D, S = g.selfplay(seed, n, a.per_task, n_max=8, **CONFIGS[cfg])
    ok, lr = g.label(D, S)
    return D, S, ok, lr


def stage_data(pool):
    for cfg in CONFIGS:
        path = os.path.join(TMP, f'data_{cfg}.pkl')
        if os.path.exists(path):
            continue
        t0 = time.time()
        step = 100
        jobs = [(10_000 * (1 + list(CONFIGS).index(cfg)) + k, step, cfg) for k in range(a.tasks // step)]
        D, S, OK, LR = [], [], [], []
        for d, s, ok, lr in pool.imap(_chunk, jobs):
            D += d
            S += s
            OK.append(ok)
            LR.append(lr)
        OK, LR = np.concatenate(OK), np.concatenate(LR)
        with open(path, 'wb') as f:
            pickle.dump((D, S, OK, LR), f)
        print(f'data {cfg}: {len(D)} rows, feasible {OK.mean():.3f}, {time.time() - t0:.0f} s', flush=True)


def _test_task(args):
    src, spec = args
    g.register_synthetic()
    ds = list(g.enumerate_designs(spec.kind, INV8, N_E[spec.kind]))
    rs = [g.evaluate(d, spec) for d in ds]
    rate = np.array([r['rate'] for r in rs])
    return dict(src=src, spec=spec, designs=ds, rate=rate)


def test_specs():
    rng = np.random.default_rng(777)
    out = [('random', g.random_spec(rng)) for _ in range(a.n_random)]
    from forge.mission.world import generate_v2
    ws = []
    seed = 500
    rng2 = np.random.default_rng(778)
    while len(ws) < a.n_world:
        w = generate_v2(seed, n_bases=8, manip=True)
        tasks = list(w.tasks)
        for k in rng2.permutation(len(tasks))[:6]:
            ws.append((f'v2-s{seed}-t{tasks[k].id}', g.spec_from_task(tasks[k], w)))
        seed += 1
    return out + ws[:a.n_world]


def stage_test(pool):
    path = os.path.join(TMP, f'{a.test_name}.pkl')
    if os.path.exists(path):
        return
    t0 = time.time()
    specs = [x for x in test_specs() if not a.kinds or x[1].kind in a.kinds.split(',')]
    res = list(pool.imap(_test_task, specs))
    n_all = len(res)
    res = [r for r in res if r['rate'].max() > 0]
    print(f'test: {len(res)}/{n_all} tasks with a feasible design in E, '
          f'{sum(len(r["designs"]) for r in res)} designs scored, {time.time() - t0:.0f} s', flush=True)
    with open(path, 'wb') as f:
        pickle.dump(res, f)


EXPERIMENTS = {
    # name: (data config, row filter, subset of interest in E, description)
    'full': ('all', None, None, 'in-distribution reference'),
    'shape-rb': ('rb', None, lambda d: d.family() == 'other', 'trained on rows/blocks only; subset = other shapes'),
    'shape-le3': ('all', lambda d, s: len(d.cells) <= 3 and not d.stack, lambda d: len(d.cells) >= 4,
                  'trained on <= 3 cells; subset = 4-5 cells'),
    'type-117': ('no117', None, lambda d: 'Bm117' in d.types or d.stack[1:] == ('Bm117',),
                 'Bm117 never seen; subset = designs containing it'),
    'type-big': ('nobig', None, lambda d: 'Bbig' in d.types or d.stack[1:] == ('Bbig',),
                 'Bbig (conventional big wheel) never seen; subset = designs containing it'),
    'kind-manip': ('all', lambda d, s: s.kind not in ('grasp', 'drag'), None,
                   'grasp and drag tasks never seen in training; metrics on grasp / drag test tasks only'),
}
TASKSEL = {'kind-manip': lambda T: T['spec'].kind in ('grasp', 'drag')}


def _rho(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(spearmanr(x, y).correlation)


def _regret(score, rate, B, opt):
    idx = np.argsort(-score, kind='stable')[:B]
    return 1.0 - rate[idx].max() / opt


def beyond(net, test):
    """Search beyond E: the generator's pool (<= 3 cells exhaustive + sampled up to 8 bases) and model-guided beam
    search over the whole inventory (up to 8 bases); the top 8 proposals are verified by the capability layer and the
    best verified rate is compared with the exhaustive optimum over E (> 1: a better design outside E)."""
    gen = g.Generator(net, n_enum=3, n_max=8, n_sample=2000, base_types=g.REAL_BASES)
    ratios, rb_ratio, sizes, fam, t0, scored = [], [], [], {}, time.time(), 0
    for T in test:
        spec, opt = T['spec'], T['rate'].max()
        props = gen.search(spec, INV8, beam=32, iters=8, k=8)
        rs = [(g.evaluate(d, spec)['rate'], d) for d in props]
        r, d = max(rs, key=lambda x: x[0])
        ratios.append(r / opt)
        rb = max(g.evaluate(x, spec)['rate'] for x in g.rows_blocks(spec.kind, INV8, 8))
        rb_ratio.append(rb / opt)
        if r > 0:
            sizes.append(d.n_bases)
            fam[d.family()] = fam.get(d.family(), 0) + 1
    ratios, rb_ratio = np.array(ratios), np.array(rb_ratio)
    line = (f'beyond E (full model; pool + beam 32 x 8 iters over the 8-base inventory, {gen.n_scored / len(test):.0f} '
            f'model scores and 8 capability checks per task, {(time.time() - t0) / len(test):.1f} s/task):\n'
            f'  best verified / E-optimum: mean {ratios.mean():.3f}, median {np.median(ratios):.3f}, '
            f'> 1.001 in {(ratios > 1.001).mean():.2f} of tasks, infeasible in {(ratios == 0).mean():.2f}; '
            f'rows/blocks up to 8 bases / E-optimum: mean {rb_ratio.mean():.3f}\n'
            f'  chosen sizes: mean {np.mean(sizes):.2f}; families {fam}\n')
    print(line, flush=True)
    return line


def stage_eval():
    with open(os.path.join(TMP, f'{a.test_name}.pkl'), 'rb') as f:
        test = pickle.load(f)
    g.register_synthetic()
    rows = []
    summary = []
    for name, (cfg, filt, subset, desc) in EXPERIMENTS.items():
        if a.only and name not in a.only.split(','):
            continue
        with open(os.path.join(TMP, f'data_{cfg}.pkl'), 'rb') as f:
            D, S, OK, LR = pickle.load(f)
        if filt is not None:
            keep = np.array([filt(d, s_) for d, s_ in zip(D, S)])
            D = [d for d, k in zip(D, keep) if k]
            S = [s for s, k in zip(S, keep) if k]
            OK, LR = OK[keep], LR[keep]
        t0 = time.time()
        X = g.featurize(D, S)
        net = g.ValueNet.load(a.model) if a.model else g.ValueNet(X.shape[1], seed=0).fit(X, OK, LR, epochs=a.epochs)
        ridge = g.Ridge().fit(X, OK, LR)
        t_train = time.time() - t0
        meta = dict(config=cfg, experiment=name, rows=len(D), epochs=a.epochs)
        if a.model:
            pass
        elif name == 'full':
            net.save(os.path.join(os.path.dirname(a.out), 'generator_model.json'), meta=meta)
        if not a.model:
            net.save(os.path.join(os.path.dirname(a.out), f'model_{name}.json'), meta=meta)
        rng = np.random.default_rng(5)
        t_score = 0.0
        for T in [T for T in test if TASKSEL.get(name, lambda T: True)(T)]:
            ds, rate = T['designs'], T['rate']
            opt = rate.max()
            t1 = time.time()
            Xt = g.featurize(ds, T['spec'])
            sm = net.score(Xt)
            t_score += time.time() - t1
            sr = ridge.score(Xt)
            sub = np.array([subset(d) for d in ds]) if subset else np.ones(len(ds), bool)
            rb = set(g.rows_blocks(T['spec'].kind, INV8, 8))
            in_rb = np.array([d in rb for d in ds])
            r = dict(experiment=name, src=T['src'], kind=T['spec'].kind, n_E=len(ds), n_sub=int(sub.sum()),
                     opt=opt, opt_in_sub=bool(rate[sub].max() >= opt - 1e-15) if sub.any() else False,
                     opt_family=ds[int(np.argmax(rate))].family(), opt_n=ds[int(np.argmax(rate))].n_bases,
                     rho_model=_rho(sm, rate), rho_ridge=_rho(sr, rate),
                     rho_model_sub=_rho(sm[sub], rate[sub]), rho_ridge_sub=_rho(sr[sub], rate[sub]),
                     regret_rowsblocks=1.0 - (rate[in_rb].max() / opt if in_rb.any() else 0.0))
            for B in BUDGETS:
                r[f'regret_model@{B}'] = _regret(sm, rate, B, opt)
                r[f'regret_ridge@{B}'] = _regret(sr, rate, B, opt)
                r[f'regret_random@{B}'] = float(np.mean([1.0 - rate[rng.choice(len(ds), min(B, len(ds)),
                                                                              replace=False)].max() / opt
                                                         for _ in range(50)]))
            if sub.any() and rate[sub].max() > 0:
                o2 = rate[sub].max()
                for B in (1, 8):
                    r[f'subregret_model@{B}'] = _regret(sm[sub], rate[sub], B, o2)
                    r[f'subregret_ridge@{B}'] = _regret(sr[sub], rate[sub], B, o2)
            rows.append(r)
        er = [r for r in rows if r['experiment'] == name]
        m = lambda k: np.nanmean([r[k] for r in er if k in r])          # noqa: E731
        line = (f'{name:10s} ({desc}; {len(D)} train rows, {t_train:.0f} s train, '
                f'{1e6 * t_score / sum(r["n_E"] for r in er):.0f} us/design scored)\n'
                f'  rho model {m("rho_model"):.3f} ridge {m("rho_ridge"):.3f} | subset rho model '
                f'{m("rho_model_sub"):.3f} ridge {m("rho_ridge_sub"):.3f}\n'
                + ''.join(f'  regret@{B}: model {m(f"regret_model@{B}"):.3f}  ridge {m(f"regret_ridge@{B}"):.3f}  '
                          f'random {m(f"regret_random@{B}"):.3f}\n' for B in BUDGETS)
                + f'  rows/blocks (executor today, its whole space verified): regret {m("regret_rowsblocks"):.3f}; '
                  f'E-optimum outside rows/blocks in {np.mean([r["regret_rowsblocks"] > 1e-9 for r in er]):.2f} '
                  f'of tasks\n'
                + (f'  within subset: regret@1 model {m("subregret_model@1"):.3f} ridge {m("subregret_ridge@1"):.3f}; '
                   f'@8 model {m("subregret_model@8"):.3f} ridge {m("subregret_ridge@8"):.3f}; optimum in subset '
                   f'{np.mean([r["opt_in_sub"] for r in er]):.2f}\n' if subset else ''))
        print(line, flush=True)
        summary.append(line)
        if name == 'full' and a.beyond:
            summary.append(beyond(net, test))
    with open(a.out + '.csv', 'w', newline='') as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(a.out + '.txt', 'w') as f:
        f.write(f'test tasks: {len(test)}; E sizes by kind: '
                + ', '.join(f'{k} {int(np.mean([len(T["designs"]) for T in test if T["spec"].kind == k]))}'
                            for k in g.KINDS if any(T['spec'].kind == k for T in test)) + '\n\n')
        f.write('\n'.join(summary))


if __name__ == '__main__':
    if a.stage in ('data', 'test', 'all'):
        with Pool(a.workers) as pool:
            if a.stage in ('test', 'all'):
                stage_test(pool)
            if a.stage in ('data', 'all'):
                stage_data(pool)
    if a.stage in ('eval', 'all'):
        stage_eval()
