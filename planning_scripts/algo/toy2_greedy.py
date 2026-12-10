"""Toy 2. Greedy best-robot-per-task loses a factor k; marginal greedy loses unboundedly under threshold complementarity.
One scarce module type (high-torque joint), k units."""
import itertools

def exact(vals, k):
    """vals[t][n] = value of task t when its robot gets n scarce modules. DP over tasks."""
    best = {0: 0.0}
    for v in vals:
        nb = {}
        for used, val in best.items():
            for n in range(len(v)):
                if used + n <= k: nb[used + n] = max(nb.get(used + n, -1), val + v[n])
        best = nb
    return max(best.values())

def greedy_best_robot(vals, k):
    """tasks in order of standalone best value; each builds its individually best robot from what is left."""
    order = sorted(range(len(vals)), key=lambda t: -max(vals[t]))
    left, tot = k, 0.0
    for t in order:
        n = max(range(min(left, len(vals[t]) - 1) + 1), key=lambda n: (vals[t][n], -n))
        tot += vals[t][n]; left -= n
    return tot

def marginal_greedy(vals, k):
    """give modules one at a time to the task with the largest marginal gain; stop when no positive gain."""
    alloc = [0] * len(vals); tot = 0.0
    for _ in range(k):
        g, t = max(((vals[t][alloc[t] + 1] - vals[t][alloc[t]]) if alloc[t] + 1 < len(vals[t]) else -1, t) for t in range(len(vals)))
        if g <= 0: break
        alloc[t] += 1; tot += g
    return tot

print("== A. factor-k instance: k joints, k tasks. Task 0 is worth 1 with one joint and 1+eps*(n-1)/(k-1) with n;")
print("   tasks 1..k-1 are worth 1 with one joint. eps = 0.01 ==")
eps = 0.01
for k in (2, 3, 4, 6, 8, 12):
    t0 = [0.0] + [1 + eps * (n - 1) / (k - 1) for n in range(1, k + 1)]
    vals = [t0] + [[0.0, 1.0] for _ in range(k - 1)]
    o, g, mg = exact(vals, k), greedy_best_robot(vals, k), marginal_greedy(vals, k)
    print("  k=%2d  OPT=%.2f  greedy-best-robot=%.2f  ratio OPT/greedy=%.2f   marginal-greedy=%.2f" % (k, o, g, o / g, mg))
print("== B. threshold complementarity: k joints; k 'light' tasks worth 1 with one joint; one HEAVY task worth M only with all k ==")
for k, M in ((2, 10), (4, 40), (4, 400), (8, 800)):
    vals = [[0.0] * k + [float(M)]] + [[0.0, 1.0] for _ in range(k)]
    o, g, mg = exact(vals, k), greedy_best_robot(vals, k), marginal_greedy(vals, k)
    print("  k=%d M=%4d  OPT=%.0f  marginal-greedy=%.0f  ratio=%.1f   greedy-best-robot=%.0f" % (k, M, o, mg, o / mg, g))
print("== C. both traps in one mission (neither greedy survives): k=5 joints ==")
k = 5
vals = [[0, 0, 0, 3.5, 3.51, 3.52],          # heavy lift: needs 3, 'likes' margin
        [0, 1.0, 1.003], [0, 1.0], [0, 1.0], [0, 1.0]]
print("  OPT=%.3f  greedy-best-robot=%.3f  marginal-greedy=%.3f" % (exact(vals, k), greedy_best_robot(vals, k), marginal_greedy(vals, k)))
