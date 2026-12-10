"""Dividend (interaction) spectrum of body value over (module, position) assignments -- the N2 kill test.

A template fixes a topology: a list of positions, each with a set of admissible modules.  Positions are described
by neighbour-independent, purely topological descriptors (hops to base, hops to tool, number of supported nodes,
on/off the load path), so 'the same module in the same position' is well defined whatever the neighbours are.
On the full factorial of a template the functional-ANOVA (Hoeffding) decomposition is exact; variance_by_order
returns the share of variance carried by interactions of each order.  sign_changes counts (module, position)
substitutions whose marginal effect takes both signs across contexts."""
from __future__ import annotations
import itertools
import numpy as np


def variance_by_order(Y):
    """Y: array with one axis per factor (full factorial, equal weights). Returns {order: variance component sum}."""
    d = Y.ndim
    Y = Y - Y.mean()
    tot = float((Y ** 2).mean())
    comp = {}
    out = {}
    for k in range(1, d + 1):
        vk = 0.0
        for S in itertools.combinations(range(d), k):
            other = tuple(i for i in range(d) if i not in S)
            f = Y.mean(axis=other, keepdims=True) if other else Y.copy()
            for j in range(1, k):                                # subtract every lower-order component inside S
                for Sub in itertools.combinations(S, j):
                    f = f - comp[Sub]
            comp[S] = f
            vk += float((f ** 2).mean())
        out[k] = vk
    return out, tot


def order_shares(Y):
    v, tot = variance_by_order(Y)
    if tot <= 0:
        return None
    s = {1: v.get(1, 0) / tot, 2: v.get(2, 0) / tot, 3: v.get(3, 0) / tot}
    s['>3'] = max(0.0, 1 - s[1] - s[2] - s[3])
    return s


def sign_changes(Y, eps=1e-9, min_share=0.05):
    """For every position (axis) and every ordered pair of modules (level != reference level 0), the marginal
    effect of the substitution across all contexts.  Returns list of (axis, level, share_pos, share_neg, flips)."""
    res = []
    for ax in range(Y.ndim):
        Z = np.moveaxis(Y, ax, 0)
        for lv in range(1, Z.shape[0]):
            dlt = (Z[lv] - Z[0]).ravel()
            nz = np.abs(dlt) > eps
            if nz.sum() == 0:
                res.append((ax, lv, 0.0, 0.0, False)); continue
            pos = float((dlt[nz] > 0).mean()); neg = 1 - pos
            res.append((ax, lv, pos, neg, min(pos, neg) >= min_share))
    return res
