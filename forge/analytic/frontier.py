"""Per-instance column tables: the set of bodies not dominated in (execution time, full bill of materials).

Dominance: body x dominates y if bill(x) <= bill(y) in every module type and t(x) <= t(y).  Build time is a
monotone function of the bill, so this set is exact for any objective that is non-increasing in t and in every
part count (static allocation with or without the build charge).  The (value, scarce-part) frontier of G0 s2a is
obtained by projection (scarce_frontier)."""
from __future__ import annotations
import numpy as np
from .params import TYPES

INF = np.inf


def _row_filter(L, T, chunk=128):
    """Within each arm row drop bases dominated by another base (bill <=, time <=)."""
    keep = np.isfinite(T)
    rows = np.flatnonzero(keep.any(1))
    B = T.shape[1]
    lower = np.tri(B, B, -1, dtype=bool).T                 # lower[i, j]: i < j
    same = L.domB & L.domB.T
    for i in range(0, len(rows), chunk):
        r = rows[i:i + chunk]
        t = T[r]                                           # [n, B]
        le = t[:, :, None] <= t[:, None, :]                # t_i <= t_j
        eq = t[:, :, None] == t[:, None, :]
        dom = L.domB[None] & le & ~(same[None] & eq & ~lower[None])   # i dominates j
        dom &= ~np.eye(B, dtype=bool)[None]
        keep[r] &= ~dom.any(1)
    return keep


def skyline(bill, t, chunk=256):
    """Indices of rows not dominated in (t, bill). bill [n, d] int, t [n]."""
    n = len(t)
    if n == 0:
        return np.zeros(0, int)
    order = np.lexsort((bill.sum(1), t))
    bill = bill[order].astype(np.int16); t = t[order]
    F = np.zeros((0, bill.shape[1]), np.int16); out = []
    for i in range(0, n, chunk):
        c = bill[i:i + chunk]
        alive = np.ones(len(c), bool)
        if len(F):
            for j in range(0, len(F), 2048):
                alive &= ~(F[None, j:j + 2048] <= c[:, None, :]).all(2).any(1)
        new = []
        for k in np.flatnonzero(alive):
            if new and (np.array(new) <= c[k]).all(1).any():
                continue
            new.append(c[k]); out.append(order[i + k])
        if new:
            F = np.concatenate([F, np.array(new, np.int16)])
    return np.array(out, int)


def instance_columns(L, res):
    """Frontier columns of one task instance: dict(bill, t, a, b, n_feasible).  res = the evaluator's result for the
    instance over library L: a list of (T [arms, bases] execution times, extra bill or None).  The evaluator is the
    caller's (the quarantined forge.analytic.tasks.evaluate is not imported here)."""
    bills, ts, As, Bs = [], [], [], []
    nfeas = 0
    for T, eb in res:
        T = np.ceil(T)                      # 1 s time resolution: finer differences are below this tier's accuracy
        fin = np.isfinite(T)
        nfeas += int(fin.sum())
        if not fin.any():
            continue
        # a body with an arm is dominated when the bare base -- or any bare base with a smaller bill -- is as fast
        t0 = np.where(L.domB, T[0][:, None], np.inf).min(0)          # best arm-less time among bases <= b
        drop = (T >= t0[None, :]); drop[0] = False
        T = np.where(drop, INF, T)
        keep = _row_filter(L, T)
        a, b = np.nonzero(keep)
        bl = L.abill[a] + L.bbill[b]
        if eb is not None:
            bl = bl + eb[None, :]
        bills.append(bl); ts.append(T[a, b]); As.append(a); Bs.append(b)
    if not bills:
        z = np.zeros(0, int)
        return dict(bill=np.zeros((0, len(TYPES)), np.int8), t=np.zeros(0, np.float32), a=z, b=z, n_feasible=0)
    bill = np.concatenate(bills); t = np.concatenate(ts); a = np.concatenate(As); b = np.concatenate(Bs)
    k = skyline(bill, t)
    return dict(bill=bill[k].astype(np.int8), t=t[k].astype(np.float32), a=a[k], b=b[k], n_feasible=nfeas)


def build_time(L, bill):
    return bill.astype(float) @ L.t_attach


def scarce_frontier(bill, value, idx):
    """Indices of the (value, scarce-part vector) Pareto set: for each scarce vector the best body, then dominance.
    idx: the type indices counted as scarce (the caller's choice; no fixed scarce list)."""
    if len(value) == 0:
        return np.zeros(0, int)
    s = bill[:, list(idx)].astype(np.int16)
    k = skyline(s, -np.asarray(value, float))
    return k
