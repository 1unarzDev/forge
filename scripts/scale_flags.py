"""Value effect of the decision-changing flags (exact_keys, rollout horizon H). flags.py out bases seeds workers"""
import csv, os, sys, time
from multiprocessing import Pool

out, bases, seeds, workers = sys.argv[1], [int(x) for x in sys.argv[2].split(',')], int(sys.argv[3]), int(sys.argv[4])
VARIANTS = {
    'greedy': ('greedy', {}), 'greedy-xk': ('greedy', dict(exact_keys=True)),
    'rollout': ('rollout', {}), 'rollout-xk': ('rollout', dict(exact_keys=True)),
    'rollout-H600': ('rollout', dict(H=600.0)), 'rollout-H1200': ('rollout', dict(H=1200.0)),
}
KW = dict(premerge=True, prune=True, r1=True, lam=0.01657, score='lam')


def job(name, n, s):
    from forge.exec.fleet import Fleet, Rollout
    from forge.mission.world import generate
    m, x = VARIANTS[name]
    w = generate(s, n_bases=n, load=4, scale=3)
    c0 = time.process_time()
    f = Fleet(w, 'splitmerge', s, **KW, **x) if m == 'greedy' else Rollout(w, K=6, seed=s, **KW, **x)
    r = f.run()
    return dict(variant=name, bases=n, seed=s, frac=r['frac'], value=r['value'], merges=r['merges'],
                cpu_s=round(time.process_time() - c0, 1))


def _job(j):
    return job(*j)


if __name__ == '__main__':
    have = set()
    if os.path.exists(out):
        have = {(r['variant'], int(r['bases']), int(r['seed'])) for r in csv.DictReader(open(out))}
    jobs = [(v, n, s) for n in bases for s in range(seeds) for v in VARIANTS if (v, n, s) not in have]
    jobs.sort(key=lambda j: (-j[1], 'rollout' not in j[0]))
    new = not os.path.exists(out)
    with Pool(workers, maxtasksperchild=1) as pool, open(out, 'a', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=['variant', 'bases', 'seed', 'frac', 'value', 'merges', 'cpu_s'])
        if new:
            wr.writeheader()
        for row in pool.imap_unordered(_job, jobs):
            wr.writerow(row)
            f.flush()
