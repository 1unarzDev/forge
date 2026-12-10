"""Toy 1. Walrasian (per-item, anonymous, linear) prices fail under complementarity.
Inventory: two high-torque joints a, b.
 HEAVY task: needs both (shoulder + elbow). value V for {a,b}, 0 for a single joint.
 REACH task: needs one (either). value v for any non-empty bundle.
Checks: (1) grid search for a Walrasian equilibrium, (2) configuration-LP vs integer optimum
(Bikhchandani-Mamer: WE exists iff LP is integral), (3) tatonnement, (4) bundle (non-linear) prices clear,
(5) gap family with m joints."""
import itertools, numpy as np
from scipy.optimize import linprog

def demand(val, p, tol=1e-9):
    """set of utility-maximising bundles at item prices p."""
    best, arg = -1e18, []
    for S, x in val.items():
        u = x - sum(p[i] for i in S)
        if u > best + tol: best, arg = u, [S]
        elif abs(u - best) <= tol: arg.append(S)
    return arg

def instance(V, v, m=2):
    items = tuple(range(m))
    bundles = [frozenset(c) for r in range(m + 1) for c in itertools.combinations(items, r)]
    heavy = {S: (V if len(S) == m else 0.0) for S in bundles}
    reach = {S: (v if len(S) >= 1 else 0.0) for S in bundles}
    return items, bundles, [heavy, reach]

def integer_opt(items, bundles, vals):
    best = 0
    for S in bundles:
        for T in bundles:
            if not (S & T): best = max(best, vals[0][S] + vals[1][T])
    return best

def config_lp(items, bundles, vals):
    nb = len(bundles); c = -np.array([vals[i][S] for i in range(2) for S in bundles])
    A, b = [], []
    for i in range(2):
        r = np.zeros(2 * nb); r[i * nb:(i + 1) * nb] = 1; A.append(r); b.append(1)
    for it in items:
        r = np.array([1.0 if it in S else 0.0 for i in range(2) for S in bundles]); A.append(r); b.append(1)
    res = linprog(c, A_ub=np.array(A), b_ub=b, bounds=(0, 1), method="highs")
    return -res.fun, -res.ineqlin.marginals[2:]

V, v = 3.0, 2.0
items, bundles, vals = instance(V, v)
print("== instance: HEAVY needs both joints (V=3), REACH needs either (v=2) ==")
print("integer optimum:", integer_opt(items, bundles, vals))
lp, duals = config_lp(items, bundles, vals)
print("configuration-LP optimum: %.3f  item duals: %s  -> integrality (=duality) gap %.3f" % (lp, np.round(duals, 3), lp - 3.0))
# (1) exhaustive grid search for a Walrasian equilibrium
found = 0
grid = np.linspace(0, 4, 81)
for pa in grid:
    for pb in grid:
        p = {0: pa, 1: pb}
        for S in demand(vals[0], p):
            for T in demand(vals[1], p):
                if S & T: continue
                unsold = set(items) - S - T
                if all(p[i] < 1e-9 for i in unsold): found += 1
print("Walrasian equilibria found on an 81x81 price grid in [0,4]^2:", found)
# (3) tatonnement
p = np.zeros(2); hist = []
for k in range(4000):
    S = demand(vals[0], dict(enumerate(p)))[0]; T = demand(vals[1], dict(enumerate(p)))[0]
    z = np.array([(i in S) + (i in T) - 1 for i in items], float)
    hist.append(np.abs(z).sum()); p = np.maximum(0, p + 0.01 * z)
print("tatonnement: mean |excess demand| over last 1000 of 4000 steps = %.3f (0 would mean it cleared); final p = %s"
      % (np.mean(hist[-1000:]), np.round(p, 2)))
# (4) bundle prices (anonymous but non-linear): price singletons 2, pair 3
bp = {frozenset(): 0, frozenset({0}): 2.0, frozenset({1}): 2.0, frozenset({0, 1}): 3.0}
dem = [[S for S in bundles if abs((val[S] - bp[S]) - max(val[T] - bp[T] for T in bundles)) < 1e-9] for val in vals]
print("bundle prices {a}:2 {b}:2 {a,b}:3 -> HEAVY demand", [sorted(S) for S in dem[0]], " REACH demand", [sorted(S) for S in dem[1]],
      "=> efficient allocation (HEAVY gets both, REACH none) is supported")
# (5) family: m joints, HEAVY needs all m (value V), REACH needs one (value V)
print("== gap family (V = v = 1): LP/IP ratio vs number of complementary joints m ==")
for m in (2, 3, 4, 6, 8):
    items, bundles, vals = instance(1.0, 1.0, m)
    lp, _ = config_lp(items, bundles, vals)
    print("  m=%d  IP=%.3f  LP=%.3f  ratio=%.3f  (2-1/m=%.3f)" % (m, integer_opt(items, bundles, vals), lp, lp, 2 - 1 / m))
