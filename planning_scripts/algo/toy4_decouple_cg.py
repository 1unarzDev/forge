"""Toy 4. (a) price of decoupling vs scarcity rho and complementarity gam; (b) column generation with an exact and a
noisy 'learned' pricing oracle: columns touched, bound validity, T*eps bound degradation."""
import numpy as np, time
from scipy.optimize import linprog
from fleetlib import *

def master(inst, cols):
    """restricted configuration LP over cols = list of (t, m). returns value, lam (item duals), mu (task duals)."""
    T, C = inst["T"], inst["C"]; c = -np.array([inst["V"][t, m] for t, m in cols])
    A = np.zeros((T + C, len(cols)))
    for j, (t, m) in enumerate(cols): A[t, j] = 1; A[T:, j] = inst["morphs"][m]
    res = linprog(c, A_ub=A, b_ub=np.r_[np.ones(T), inst["b"]], bounds=(0, None), method="highs")
    d = -res.ineqlin.marginals
    return -res.fun, d[T:], d[:T]

def colgen(inst, Vhat=None, topk=1):
    """pricing oracle proposes argmax of (Vhat - lam.n); every proposal is VERIFIED with the true V before entering."""
    T = inst["T"]; V = inst["V"]; Vo = V if Vhat is None else Vhat
    cols = [(t, int(inst["star"][t])) for t in range(T)]; calls = T
    for it in range(200):
        val, lam, mu = master(inst, cols); added = 0
        red_hat = Vo - inst["morphs"] @ lam - mu[:, None]
        for t in range(T):
            for m in np.argsort(-red_hat[t])[:topk]:
                calls += 1                                                        # one true evaluation ('simulation')
                if V[t, m] - inst["morphs"][m] @ lam - mu[t] > 1e-7 and (t, int(m)) not in cols:
                    cols.append((t, int(m))); added += 1
        if not added: break
    return val, lam, len(cols), calls, it + 1

print("== (a) value as a fraction of the exact optimum; 20 seeds per cell; T=6 tasks, C=4 types, 256 morphologies/task ==")
print(" rho  gam | decoupled  greedy-best  lib-MIP(L=4)  lib-MIP(L=16) | LP-bound/OPT  utopia/OPT | P(decoupled optimal)")
for rho in (1.0, 0.8, 0.6, 0.4):
    for gam in (0.0, 1.0):
        R = []
        for s in range(20):
            inst = make(s, gam=gam, rho=rho); o = exact(inst)
            full = [(t, m) for t in range(inst["T"]) for m in range(len(inst["morphs"])) if inst["V"][t, m] > 0]
            lp, _, _ = master(inst, full)
            R.append([decoupled(inst) / o, greedy(inst) / o, library(inst, 4) / o, library(inst, 16) / o, lp / o,
                      inst["V"].max(1).sum() / o, decoupled(inst) >= o - 1e-9])
        R = np.array(R); m = R.mean(0); mn = R.min(0)
        print(" %.1f  %.1f |  %.3f      %.3f        %.3f         %.3f      |   %.3f       %.3f    |  %.2f   (worst decoupled %.2f, worst greedy %.2f)"
              % (rho, gam, m[0], m[1], m[2], m[3], m[4], m[5], m[6], mn[0], mn[1]))

print("== (b) column generation, T=8, C=5, K=3 -> 1024 morphologies/task (8192 columns), rho=0.5, gam=1; 10 seeds ==")
rows = []
for s in range(10):
    inst = make(100 + s, T=8, C=5, K=3, gam=1.0, rho=0.5); o = exact(inst)
    full = [(t, m) for t in range(8) for m in range(1024) if inst["V"][t, m] > 0]
    lp, _, _ = master(inst, full)
    v, lam, nc, calls, its = colgen(inst)
    rng = np.random.default_rng(s); eps = 0.5
    Vhat = inst["V"] + rng.uniform(-eps, eps, inst["V"].shape)                     # 'learned' value model, sup error eps
    v2, lam2, nc2, calls2, its2 = colgen(inst, Vhat=Vhat, topk=3)
    Lhat = lagrangian(inst, lam2, Vhat); Ltrue = lagrangian(inst, lam2)
    ip2 = None
    rows.append([o, lp, v, nc, calls, v2, nc2, calls2, Ltrue, Lhat, Lhat + 8 * eps])
    assert Ltrue >= o - 1e-6 and Lhat + 8 * eps >= Ltrue - 1e-6
R = np.array(rows)
print(" exact pricing : CG LP value / full LP = %.4f (min %.4f); columns generated mean %.0f of 8192 (%.1f%%); true evaluations mean %.0f"
      % ((R[:, 2] / R[:, 1]).mean(), (R[:, 2] / R[:, 1]).min(), R[:, 3].mean(), 100 * R[:, 3].mean() / 8192, R[:, 4].mean()))
print(" noisy oracle (sup err 0.5, top-3 proposals, each verified): CG value / full LP = %.4f (min %.4f); columns %.0f; true evaluations %.0f (%.1f%% of 8192)"
      % ((R[:, 5] / R[:, 1]).mean(), (R[:, 5] / R[:, 1]).min(), R[:, 6].mean(), R[:, 7].mean(), 100 * R[:, 7].mean() / 8192))
print(" duality gap LP/OPT mean %.3f max %.3f" % ((R[:, 1] / R[:, 0]).mean(), (R[:, 1] / R[:, 0]).max()))
print(" bound validity: exact Lagrangian at CG duals >= OPT in 10/10; (L_hat + T*eps) >= L_true in 10/10; mean L_true/OPT %.3f, mean (L_hat+T*eps)/OPT %.3f"
      % ((R[:, 8] / R[:, 0]).mean(), (R[:, 10] / R[:, 0]).mean()))
