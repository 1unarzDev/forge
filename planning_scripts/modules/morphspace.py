"""Rough size of the morphology space for the small inventory (12 modules, one core).
Counts port-labelled trees rooted at the core, with 4-fold face rotations, reduced by
child-side symmetry (axisymmetric / 2-fold subtrees) and by the core's 24 cube rotations.
Ignores self-collision, statics and joint angles: it is an upper bound on valid assemblies."""
from collections import defaultdict
from math import comb
A, B, C = 0, 1, 2                      # subtree symmetry about its entry axis: full, 2-fold, none
ROT = {A: 1, B: 2, C: 4}
# type: (inventory, own class, [entry choices -> list of other ports 'in'|'side'])
T = {
 'pack':  (1, A, [['in', 'side'], ['side', 'side']]),
 'wheel': (2, A, [[]]),
 'JH':    (1, B, [['in']]),
 'JLb':   (1, B, [['in']]),
 'JLt':   (1, A, [['in']]),
 'lin':   (1, A, [['in'], ['in']]),          # body-end or rod-end entry
 'beam':  (2, A, [['in']]),
 'grip':  (1, B, [[]]),
 'foot':  (1, A, [[]]),
}
names = list(T); idx = {n: i for i, n in enumerate(names)}
inv = tuple(T[n][0] for n in names)
NMAX = sum(inv)
def add(u, v):
    w = tuple(a + b for a, b in zip(u, v))
    return w if all(a <= b for a, b in zip(w, inv)) else None
unit = {n: tuple(1 if i == idx[n] else 0 for i in range(len(names))) for n in names}
# S[n][type] = {(vec, cls): count}, summed over entry choices
S = [defaultdict(lambda: defaultdict(int)) for _ in range(NMAX + 1)]
def children(maxsize):
    """all child subtrees up to maxsize: yields (size, vec, cls, count)"""
    for k in range(1, maxsize + 1):
        for t in names:
            for (vec, cls), c in S[k][t].items():
                yield k, vec, cls, c
for n in range(1, NMAX + 1):
    kids = list(children(n - 1))
    for t in names:
        _, own, entries = T[t]
        for ports in entries:
            if len(ports) == 0:
                if n == 1: S[n][t][(unit[t], own)] += 1
            elif len(ports) == 1:                       # inline child or empty
                if n == 1: S[n][t][(unit[t], own)] += 1
                for k, vec, cls, c in kids:
                    if k != n - 1: continue
                    w = add(unit[t], vec)
                    if w is None: continue
                    mult = 1 if own == A else (1 if cls == A else 2)
                    S[n][t][(w, max(own, cls))] += c * mult
            else:                                       # pack: two other ports
                p1, p2 = ports
                if n == 1: S[n][t][(unit[t], own)] += 1
                for k, vec, cls, c in kids:             # exactly one child
                    if k != n - 1: continue
                    w = add(unit[t], vec)
                    if w is None: continue
                    for p in (p1, p2):
                        if p == 'in':
                            S[n][t][(w, max(own, cls))] += c
                        else:
                            S[n][t][(w, C)] += c * ROT[cls]
                for k1, v1, c1, n1 in kids:             # two children
                    for k2, v2, c2, n2 in kids:
                        if k1 + k2 != n - 1: continue
                        w = add(unit[t], v1)
                        w = add(w, v2) if w else None
                        if w is None: continue
                        S[n][t][(w, C)] += n1 * ROT[c1] * n2 * ROT[c2]
# root: core with 6 labelled ports, each empty or one child with full rotation multiplicity
root = {tuple(0 for _ in names): 1}
kids = [(vec, ROT[cls] * c) for k, vec, cls, c in children(NMAX)]
for port in range(6):
    new = defaultdict(int, root)
    for u, cu in root.items():
        for vec, c in kids:
            w = add(u, vec)
            if w is not None: new[w] += cu * c
    root = dict(new)
by_n = defaultdict(int); viable = 0; full = 0
for vec, c in root.items():
    by_n[sum(vec)] += c
    if vec[idx['pack']] == 1 and vec[idx['wheel']] >= 1: viable += c
    if vec == inv: full += c
tot = sum(by_n.values())
print("modules besides core | port-labelled trees | / 24 core rotations")
for n in sorted(by_n):
    print(f"   {n:2d}                |  {by_n[n]:.3e}        |  {by_n[n]/24:.3e}")
print(f"total (all sub-inventories) = {tot:.3e} ; /24 = {tot/24:.2e}")
print(f"with a pack and >=1 wheel   = {viable:.3e} ; /24 = {viable/24:.2e}")
print(f"using all 12 modules        = {full:.3e} ; /24 = {full/24:.2e}")
print(f"left-right mirror pairs halve the functional count again: ~{tot/48:.1e}")
print(f"if every face rotation counted (no child symmetry) a k-edge tree has 4^k: 4^11 = {4**11:.1e} per topology")
print(f"sub-inventories (multisets of the 11 non-core modules) = {(2)*(3)*(2)*(2)*(2)*(2)*(3)*(2)*(2)}")
