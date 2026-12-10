import sys, time
from forge.mission.world import generate
from forge.exec.fleet import Fleet, best_menu
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    w = generate(seed, n_bases=8)
    row = {}
    for pol in ('singles','coalition','splitmerge'):
        t0=time.time(); r = Fleet(w, pol, seed).run(); row[pol]=(r['frac'], r['tasks_done'], r['merges'], round(time.time()-t0,1))
    t0=time.time(); p, r = best_menu(w, 8); row['menu']=(r['frac'], r['tasks_done'], str(p), round(time.time()-t0,1))
    print(seed, row, flush=True)
