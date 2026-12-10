"""Seconds per mission (cold mechanics caches, then warm) for greedy / rollout at n bases; appends a CSV row."""
import sys, time, resource
from forge.exec import fleet as F
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate
n, meth, scale, seed, out = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
tag = sys.argv[6] if len(sys.argv) > 6 else ''
w = generate(seed, n_bases=n, load=4, scale=scale)
KW = dict(premerge=True, prune=True, r1=True, lam=0.01657, score='lam')
mk = (lambda: Fleet(w, 'splitmerge', seed, **KW)) if meth == 'greedy' else (lambda: Rollout(w, K=6, seed=seed, **KW))
c0 = time.process_time(); t0 = time.time(); r = mk().run(); t1 = time.time(); c1 = time.process_time()
r2 = mk().run() if '--warm' in sys.argv else r
t2 = time.time(); c2 = time.process_time()
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
row = f'{tag},{n},{meth},{scale},{seed},{t1 - t0:.2f},{t2 - t1:.2f},{c1 - c0:.2f},{c2 - c1:.2f},{r["value"]},{r["frac"]},{r["merges"]},{rss:.0f}'
print(row, flush=True)
open(out, 'a').write(row + '\n')
