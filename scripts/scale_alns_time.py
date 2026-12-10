"""ALNS (alns-greedy, bench_alns parameters) seconds per mission; appends a CSV row. alns_time.py n seed out tag"""
import sys, time, resource
from forge.mission.world import generate
from forge.plan.alns import OPS, ALNSFleet
n, seed, out, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
w = generate(seed, n_bases=n, load=4, scale=3)
c0, t0 = time.process_time(), time.time()
f = ALNSFleet(w, budget=256, temp=0.01, ops=OPS, prefix=None, seeds=6, base='greedy', seed=seed, rseed=seed,
              lam=0.03794, premerge=True, prune=True, r1=True)
r = f.run()
row = (f'{tag},{n},alns,3.0,{seed},{time.time() - t0:.1f},,{time.process_time() - c0:.1f},,{r["value"]},{r["frac"]},'
       f'{r["merges"]},{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f},{f.stats}')
print(row, flush=True)
open(out, 'a').write(row + '\n')
