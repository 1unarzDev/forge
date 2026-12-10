"""Compiled step-climb sweep for mech.step_climb_ok (speed only; results bit-identical to the Python reference path
mech._step_climb_py, checked by tests/cap/test_step_nb.py on random bodies).

The same IEEE operations in the same order as mech._poses / two_contact_ok / _conforming: numba compiles scalar
float code without fast-math (no FMA contraction, no reassociation), sqrt is the correctly rounded instruction and
asin / atan2 / sin / cos call the same libm as CPython's math module (no SVML: loops are not vectorised over them).
Python max / min are written out as their exact tie rules. np.linspace stays in numpy (the caller passes it).

Returns (ok, masks): ok False if some rest pose fails the tip margin or (traction) the two-contact statics; else
the conforming-support sets (bitmasks over axle lines, first-occurrence order) whose face check the caller still
owes. The caller's answer is ok and every face check passing: the same conjunction the reference evaluates pose by
pose (only the order of the pure checks differs, so only how early it stops)."""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def _two_contact_ok(W, xc, pix, piz, pjx, pjz, ai, aj, mui, muj, Fi, Fj):
    Dx, Dz = pjx - pix, pjz - piz
    if Dx <= 1e-9:
        return False
    ell = xc - pix
    lo, hi = -math.inf, math.inf
    tolw = 1e-9 * (1.0 if 1.0 > W else W)            # 1e-9 * max(W, 1.0)
    for side in range(2):
        if side == 0:
            a, mu_, F = ai, mui, Fi
            c00, c01, c10, c11 = 0.0, W - W * ell / Dx, -1.0, -Dz / Dx
        else:
            a, mu_, F = aj, muj, Fj
            c00, c01, c10, c11 = 0.0, W * ell / Dx, 1.0, Dz / Dx
        n0, n1 = -math.sin(a), math.cos(a)
        t0, t1 = math.cos(a), math.sin(a)
        fn0, fn1 = c00 * n0 + c01 * n1, c10 * n0 + c11 * n1
        ft0, ft1 = c00 * t0 + c01 * t1, c10 * t0 + c11 * t1
        for r in range(5):
            if r == 0:
                b0, b1 = mu_ * fn0 - ft0, mu_ * fn1 - ft1
            elif r == 1:
                b0, b1 = mu_ * fn0 + ft0, mu_ * fn1 + ft1
            elif r == 2:
                b0, b1 = fn0, fn1
            elif r == 3:
                b0, b1 = F - ft0, -ft1
            else:
                b0, b1 = F + ft0, ft1
            if abs(b1) < 1e-14:
                if b0 < -tolw:
                    return False
                continue
            u = -b0 / b1
            if b1 > 0:
                if u > lo:                            # lo = max(lo, u)
                    lo = u
            else:
                if u < hi:                            # hi = min(hi, u)
                    hi = u
    return lo <= hi + tolw


@njit(cache=True)
def climb_sweep(S, R, MU, FM, h, sc, zc, gl, ext, W, traction, faces, th_c, tip_margin):
    n = S.shape[0]
    # pose positions: mech._poses' xs (the corner placements here, the rest from the caller), unique, descending
    m = 0
    for k in range(n):
        if not (h >= R[k]):
            m += gl.shape[0]
    xs = np.empty(ext.shape[0] + m)
    q = 0
    for k in range(ext.shape[0]):
        xs[q] = ext[k]
        q += 1
    for k in range(n):
        sk, rk = S[k], R[k]
        if h >= rk:
            continue
        for g in gl:
            zc_ = rk - h + g
            v = rk * rk - zc_ * zc_
            if 0.0 > v:                               # max(v, 0.0)
                v = 0.0
            xs[q] = sk + math.sqrt(v) - 1e-12
            q += 1
    xs = np.sort(xs)
    G = np.empty(n)
    CX = np.empty(n)
    CZ = np.empty(n)
    A = np.empty(n)
    hull = np.empty(n, np.int64)
    masks = np.empty(xs.shape[0], np.int64)
    nm = 0
    prev = 0.0
    for t in range(xs.shape[0] - 1, -1, -1):
        x = xs[t]
        if t < xs.shape[0] - 1 and x == prev:         # set(): equal values once
            continue
        prev = x
        for k in range(n):                            # _corner
            sk, rk = S[k], R[k]
            dl = x - sk
            if dl <= 0:
                G[k], CX[k], CZ[k], A[k] = h, sk, h, 0.0
            elif dl >= rk:
                G[k], CX[k], CZ[k], A[k] = 0.0, sk, 0.0, 0.0
            else:
                g = h - rk + math.sqrt(rk * rk - dl * dl)
                if g <= 0:
                    G[k], CX[k], CZ[k], A[k] = 0.0, sk, 0.0, 0.0
                else:
                    G[k], CX[k], CZ[k], A[k] = g, x, h, math.asin(dl / rk)
        nh = 0                                        # _upper_hull
        for ip in range(n):
            px, py = S[ip], G[ip]
            while nh >= 2:
                ax_, ay_ = S[hull[nh - 2]], G[hull[nh - 2]]
                bx_, by_ = S[hull[nh - 1]], G[hull[nh - 1]]
                if (bx_ - ax_) * (py - ay_) - (by_ - ay_) * (px - ax_) >= -1e-12:
                    nh -= 1
                else:
                    break
            hull[nh] = ip
            nh += 1
        if nh < 2:                                    # a single line: no in-plane support
            return False, masks[:0]
        bi, bj, bxc, bd = -1, -1, 0.0, 0.0
        for e in range(nh - 1):
            i, j = hull[e], hull[e + 1]
            beta = math.atan2(G[j] - G[i], S[j] - S[i])
            xc = sc - zc * math.sin(beta)
            lo, hi = CX[i], CX[j]
            if lo <= xc and xc <= hi:
                dist = 0.0
            else:
                d1, d2 = abs(xc - lo), abs(xc - hi)
                dist = d2 if d2 < d1 else d1          # min(d1, d2)
            if bi < 0 or dist < bd:
                bi, bj, bxc, bd = i, j, xc, dist
        i, j, xc = bi, bj, bxc
        first, last = CX[hull[0]], CX[hull[nh - 1]]
        t1, t2 = xc - first, last - xc
        tip = t2 if t2 < t1 else t1                   # min(t1, t2)
        if tip < tip_margin:
            return False, masks[:0]
        if traction and (A[i] > 0 or A[j] > 0):
            if not _two_contact_ok(W, xc, CX[i], CZ[i], CX[j], CZ[j], A[i], A[j], MU[i], MU[j], FM[i], FM[j]):
                return False, masks[:0]
        if faces:                                     # _conforming
            si, sj = S[i], S[j]
            ci = G[i]
            dc, den = G[j] - ci, sj - si
            mask, cnt, klo, khi = 0, 0, -1, -1
            for k in range(n):
                sk = S[k]
                hang = ci + dc * (sk - si) / den - G[k]
                d1, d2 = abs(sk - si), abs(sk - sj)
                dist = d2 if d2 < d1 else d1
                if hang <= th_c * dist + 1e-9:
                    mask |= np.int64(1) << np.int64(k)
                    cnt += 1
                    if klo < 0:
                        klo = k
                    khi = k
            if cnt == n:
                continue
            seen = False
            for u in range(nm):
                if masks[u] == mask:
                    seen = True
                    break
            if seen:
                continue
            if not (S[klo] <= xc and xc <= S[khi]):
                continue
            masks[nm] = mask
            nm += 1
    return True, masks[:nm]
