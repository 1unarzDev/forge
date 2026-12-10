"""Dev benchmark: every policy on dev missions -> results/dev/policies.csv.
menu-tuned: the best fixed partition chosen on separate training missions (seeds 1000+), applied unchanged.
menu-oracle: the best fixed partition chosen per mission on that mission (an upper bound for fixed menus)."""
import argparse, csv, subprocess, time
import numpy as np
from forge.mission.world import generate
from forge.exec.fleet import Fleet, Rollout, best_menu
from forge.exec import cache
cache.load()

ap = argparse.ArgumentParser()
ap.add_argument('--seeds', type=int, default=12)
ap.add_argument('--bases', type=int, default=8)
ap.add_argument('--train', type=int, default=6)
ap.add_argument('--out', default='results/dev/policies.csv')
ap.add_argument('--sampled', action='store_true')
ap.add_argument('--load', type=float, default=4.0)
ap.add_argument('--scale', type=float, default=3.0)
ap.add_argument('--drift', type=float, default=0.0)
ap.add_argument('--connector', default='f100_assumed')
ap.add_argument('--arrival', type=float, default=0.5)
ap.add_argument('--K', type=int, default=8)
a = ap.parse_args()
from forge.cap import mech as _mech
_mech.CONNECTOR = a.connector
commit = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()

def parts(n, mx=None):
    mx = mx or n
    if n == 0:
        yield []; return
    for k in range(min(n, mx), 0, -1):
        for rest in parts(n - k, k):
            yield [k] + rest

def menus(n):
    """All partitions up to 10 bases; above that, k equal bodies of size m plus singles (tractable family)."""
    if n <= 10:
        return [list(p) for p in parts(n)]
    return [[m] * k + [1] * (n - m * k) for m in range(2, min(n, 10) + 1) for k in range(1, n // m + 1)]

train = [generate(1000 + s, n_bases=a.bases, load=a.load, scale=a.scale, drift=a.drift, arrival_share=a.arrival) for s in range(a.train)]
scores = {tuple(p): np.mean([Fleet(w, 'menu', 0, menu=p).run()['frac'] for w in train]) for p in menus(a.bases)}
menu_tuned = list(max(scores, key=scores.get))
lam_grid = tuple(np.round(np.r_[0.0, np.geomspace(2e-4, 0.05, 21)], 5))   # 22 x 6 = 132 runs (equal budget)
lam_s = {l: np.mean([Fleet(w, 'splitmerge', 0, score='lam', lam=l, prune=True, r1=True).run()['frac'] for w in train]) for l in lam_grid}
lam = max(lam_s, key=lam_s.get)
print('menu tuned on train:', menu_tuned, 'lambda tuned on train:', lam, flush=True)

rows = []
for seed in range(a.seeds):
    w = generate(seed, n_bases=a.bases, load=a.load, scale=a.scale, drift=a.drift, arrival_share=a.arrival)
    runs = {
        'singles': lambda: Fleet(w, 'singles', seed, a.sampled).run(),
        'coalition': lambda: Fleet(w, 'coalition', seed, a.sampled).run(),
        'menu-tuned': lambda: Fleet(w, 'menu', seed, a.sampled, menu=menu_tuned).run(),
        'splitmerge-greedy': lambda: Fleet(w, 'splitmerge', seed, a.sampled, score='lam', lam=lam, prune=True, r1=True).run(),
        'splitmerge-rollout': lambda: Rollout(w, K=a.K, seed=seed, sampled=a.sampled, lam=lam, prune=True, r1=True).run(),
    }
    for name, fn in runs.items():
        t0 = time.time(); r = fn()
        rows.append(dict(mission=w.name, seed=seed, bases=a.bases, method=name, frac=r['frac'], value=r['value'],
                         tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=r['merges'],
                         docks_failed=r['docks_failed'], secs=round(time.time() - t0, 2), commit=commit,
                         note=str(menu_tuned) if name == 'menu-tuned' else (f'lam={lam}' if 'splitmerge' in name else '')))
    p, r = max(((p, Fleet(w, 'menu', seed, menu=p).run()) for p in menus(a.bases)), key=lambda pr: pr[1]['value'])
    rows.append(dict(mission=w.name, seed=seed, bases=a.bases, method='menu-oracle', frac=r['frac'], value=r['value'],
                     tasks_done=r['tasks_done'], n_tasks=r['n_tasks'], merges=0, docks_failed=0, secs=0,
                     commit=commit, note=str(p)))
    print(seed, {x['method']: x['frac'] for x in rows if x['seed'] == seed}, flush=True)
cache.save()
with open(a.out, 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader(); wr.writerows(rows)
for m in dict.fromkeys(r['method'] for r in rows):
    v = [r['frac'] for r in rows if r['method'] == m]
    print(f'{m:18s} {np.mean(v):.3f} ± {np.std(v) / np.sqrt(len(v)):.3f}')
