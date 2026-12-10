"""cProfile one run and split own time into categories. profcat.py n meth scale seed out tag"""
import cProfile, pstats, sys, time
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate
n, meth, scale, seed, out, tag = sys.argv[1:7]
n, scale, seed = int(n), float(scale), int(seed)
w = generate(seed, n_bases=n, load=4, scale=scale)
KW = dict(premerge=True, prune=True, r1=True, lam=0.01657, score='lam')
f = Fleet(w, 'splitmerge', seed, **KW) if meth == 'greedy' else Rollout(w, K=6, seed=seed, **KW)
pr = cProfile.Profile()
c0 = time.process_time(); pr.enable(); f.run(); pr.disable(); c1 = time.process_time()
st = pstats.Stats(pr).stats
cat = dict(mechanics=0.0, routing=0.0, enumeration=0.0, cloning=0.0, other=0.0)


def kind(fn, name):
    if 'forge/cap/' in fn or 'scipy' in fn or 'numpy' in fn:
        return 'mechanics'
    if 'fleet.py' in fn and name in ('time', 'edge_time'):
        return 'routing'
    if 'fleet.py' in fn and name == '_edge_time':
        return 'mechanics'
    if name in ('clone',) or 'copy.py' in fn:
        return 'cloning'
    if 'forge/' in fn:
        return 'enumeration'
    return None


for (fn, line, name), (cc, nc, tt, ct, callers) in st.items():
    k = kind(fn, name)
    if k is not None:
        cat[k] += tt
        continue
    tot_c = sum(v[2] for v in callers.values()) or 1.0          # builtins: split by the callers' share
    for (cf, cl, cn), v in callers.items():
        cat[kind(cf, cn) or 'other'] += tt * v[2] / tot_c
tot = sum(cat.values())
row = f'{tag},{n},{meth},{scale},{seed},{c1 - c0:.1f},' + ','.join(f'{k}={v / tot:.3f}' for k, v in cat.items())
print(row, flush=True)
open(out, 'a').write(row + '\n')
