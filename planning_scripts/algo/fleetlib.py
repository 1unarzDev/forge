"""Shared toy model: T tasks, C module types, a robot for task t is a count vector n in {0..K}^C.
v_t(n) = w_t * [(1-gam) * mean_c g_c + gam * prod_c g_c] * (1 + beta * margin) - delta * mass,
g_c = min(1, n_c / r_tc) over required types: gam=0 additive-saturating, gam=1 pure bottleneck (Leontief) complementarity.
'margin' rewards over-provisioning slightly, so the standalone-best robot hoards."""
import itertools, numpy as np

def make(seed, T=6, C=4, K=3, gam=1.0, rho=0.6, beta=0.08, delta=0.01):
    rng = np.random.default_rng(seed)
    morphs = np.array(list(itertools.product(range(K + 1), repeat=C)))            # (M, C)
    r = rng.integers(0, 3, size=(T, C))
    for t in range(T):
        if r[t].sum() == 0: r[t, rng.integers(C)] = 1
    w = rng.uniform(1, 10, size=T)
    V = np.zeros((T, len(morphs)))
    for t in range(T):
        req = r[t] > 0
        gc = np.minimum(1.0, morphs[:, req] / r[t, req])
        base = (1 - gam) * gc.mean(1) + gam * gc.prod(1)
        margin = np.minimum(1, np.maximum(0, morphs[:, req] - r[t, req])).mean(1)
        V[t] = w[t] * base * (1 + beta * margin) - delta * morphs.sum(1)
        V[t, 0] = 0.0
    V = np.maximum(V, 0)
    star = V.argmax(1)                                                             # standalone-best robot per task
    b = np.maximum(1, np.round(rho * morphs[star].sum(0))).astype(int)
    return dict(morphs=morphs, V=V, b=b, star=star, T=T, C=C, w=w, r=r)

def exact(inst, allowed=None):
    """exact DP over tasks with the residual inventory as state. allowed[t] = list of morph ids (default all)."""
    morphs, V, b = inst["morphs"], inst["V"], inst["b"]
    shape = tuple(b + 1); best = np.full(shape, -np.inf); best[tuple(b)] = 0.0   # index = remaining inventory
    for t in range(inst["T"]):
        nb = best.copy()                                                           # option: task t gets no robot
        ids = range(len(morphs)) if allowed is None else allowed[t]
        for m in ids:
            n = morphs[m]
            if V[t, m] <= 0 or (n > b).any(): continue
            src = tuple(slice(int(n[c]), None) for c in range(inst["C"]))          # remaining >= n
            dst = tuple(slice(0, int(b[c] - n[c] + 1)) for c in range(inst["C"]))
            nb[dst] = np.maximum(nb[dst], best[src] + V[t, m])
        best = nb
    return best.max()

def decoupled(inst):
    """design the standalone-best robot per task, then choose the best feasible subset of tasks (exact)."""
    return exact(inst, allowed=[[inst["star"][t]] for t in range(inst["T"])])

def library(inst, L):
    """MIP over a fixed library: the L standalone-best robots per task."""
    return exact(inst, allowed=[list(np.argsort(-inst["V"][t])[:L]) for t in range(inst["T"])])

def greedy(inst):
    morphs, V = inst["morphs"], inst["V"]; left = inst["b"].copy(); tot = 0.0
    for t in np.argsort(-V.max(1)):
        ok = (morphs <= left).all(1); m = np.where(ok, V[t], -1).argmax()
        tot += V[t, m]; left = left - morphs[m]
    return tot

def lagrangian(inst, lam, Vhat=None):
    """L(lam) = sum_t max_n [v_t(n) - lam.n] + lam.b  >= OPT for every lam >= 0 (pricing over the open morphology set)."""
    V = inst["V"] if Vhat is None else Vhat
    return (V - inst["morphs"] @ lam).max(1).clip(min=0).sum() + lam @ inst["b"]
