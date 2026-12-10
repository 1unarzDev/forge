"""CRANE-AC kernel: batched reduced-coordinate articulated dynamics with regularised contact (numba, CPU threads).

One env = one forest of rigid links (a link is a rigid group of latched modules), each tree rooted by a free joint,
links connected by hinge / slide joints.  Per step, per env:

  1. forward kinematics; motion subspaces S_d in world-origin Plucker coordinates (ang, lin)
  2. spatial velocities and velocity-product accelerations; composite-rigid-body mass matrix M (CRBA) and the bias
     C = RNEA(q, v, qdd = 0) with gravity as a base acceleration and the external link wrenches folded in
  3. contacts against the ground plane z = 0 (sphere, box corners, mecanum wheel disk) and box-box pairs (SAT face
     normal, incident face clipped against the reference face: corner, edge-face and face-face contact); the
     ground may have a gap (trench x0 < x < x1, per model row): no ground inside it, and a mecanum disk whose lowest
     point is over the gap touches the gap's edge lines (y-parallel lines at z = 0) with the edge normal
     Each contact force is
        normal   lambda_n = max(0, k (phi + dt phi_dot) + c phi_dot)            (penalty, position-implicit)
        friction isotropic regularised Coulomb  -mu lambda_n v_t / sqrt(|v_t|^2 + eps^2)       (box, sphere)
                 mecanum: the same law only along the roller axis a, viscous ROLLER_C along the free direction g
     and contributes its velocity derivative as three rank-one terms g_k u_k u_k^T
  4. joint actuators (velocity servo, PD servo, torque motor, DC gearmotor on its speed-torque line with a speed
     loop; force-clamped), viscous damping, penalty limits, armature; mecanum rolling resistance as a hub torque
     c_rr N r opposing the wheel spin (N = the wheel's contact normal force, regularised like friction)
  5. linearly-implicit Euler: (M + dt D) dv = dt (tau(v) - C), D = -(dF/dv) from contacts, servos, damping, limits
     (NEWTON_ITERS > 1 adds Newton passes on the same residual with contact geometry frozen: TAMSI-style)
  6. semi-implicit position update (free joints: exact quaternion exponential of the world angular velocity)

Mecanum contact model: CRANE's planar kernel (crane_ml engine/kernels/mecanum.py, GPL-3.0, same author) uses the
same split: traction only along the roller axis (its MEC branch, tanh of the slip along t) and the free roll along
the perpendicular.  Here the slip along the roller axis comes from the 3D velocity of the wheel's material point
(chassis motion + wheel spin, both from the articulated dynamics), and the normal load comes from the contact, not a
fixed static share: load transfer, tipping and wheel lift-off follow from the dynamics.  The planar kernel's
massless-wheel root solve is replaced by a wheel spin DoF with inertia, integrated implicitly.

Conventions: quaternions (w, x, y, z); free-joint velocity = (linear velocity of the link origin, world angular
velocity) -- note MuJoCo's free joint uses the body-frame angular velocity.
"""
from __future__ import annotations

import math
from collections import namedtuple

import numba
import numpy as np
from numba import njit, prange

FREE, HINGE, SLIDE = 0, 1, 2
G_SPHERE, G_BOX, G_MECANUM = 0, 1, 2
A_NONE, A_VEL, A_POS, A_MOTOR, A_DCM = 0, 1, 2, 3, 4

MODEL_FIELDS = ('nb', 'nv', 'nq', 'ng', 'npair', 'parent', 'jtype', 'qadr', 'vadr', 'anc', 'jpos', 'jrot', 'jaxis',
                'mass', 'com', 'inert', 'jdamp', 'jarm', 'jlo', 'jhi', 'jlim', 'atype', 'akp', 'akv', 'afmax',
                'gbody', 'gtype', 'gpos', 'grot', 'gsize', 'gmu', 'gmu2', 'gground', 'pair', 'pmu', 'dof_body', 'gcrr',
                'gap')
ModelArrays = namedtuple('ModelArrays', MODEL_FIELDS)
SOLVER_FIELDS = ('dt', 'k', 'c', 'eps', 'limk', 'limc', 'iters', 'tol')
Solver = namedtuple('Solver', SOLVER_FIELDS)


# ---------------------------------------------------------------------------------------------------- small math
@njit(cache=True, inline='always')
def _cross(a, b, out):
    out[0] = a[1] * b[2] - a[2] * b[1]
    out[1] = a[2] * b[0] - a[0] * b[2]
    out[2] = a[0] * b[1] - a[1] * b[0]


@njit(cache=True, inline='always')
def _quat2mat(qw, qx, qy, qz, R):
    R[0, 0] = 1 - 2 * (qy * qy + qz * qz)
    R[0, 1] = 2 * (qx * qy - qz * qw)
    R[0, 2] = 2 * (qx * qz + qy * qw)
    R[1, 0] = 2 * (qx * qy + qz * qw)
    R[1, 1] = 1 - 2 * (qx * qx + qz * qz)
    R[1, 2] = 2 * (qy * qz - qx * qw)
    R[2, 0] = 2 * (qx * qz - qy * qw)
    R[2, 1] = 2 * (qy * qz + qx * qw)
    R[2, 2] = 1 - 2 * (qx * qx + qy * qy)


@njit(cache=True, inline='always')
def _axis_rot(ax, ang, R):
    c, s = math.cos(ang), math.sin(ang)
    t = 1 - c
    x, y, z = ax[0], ax[1], ax[2]
    R[0, 0] = c + x * x * t
    R[0, 1] = x * y * t - z * s
    R[0, 2] = x * z * t + y * s
    R[1, 0] = y * x * t + z * s
    R[1, 1] = c + y * y * t
    R[1, 2] = y * z * t - x * s
    R[2, 0] = z * x * t - y * s
    R[2, 1] = z * y * t + x * s
    R[2, 2] = c + z * z * t


@njit(cache=True, inline='always')
def _mm3(A, B, out):
    for i in range(3):
        for j in range(3):
            out[i, j] = A[i, 0] * B[0, j] + A[i, 1] * B[1, j] + A[i, 2] * B[2, j]


@njit(cache=True, inline='always')
def _mv3(A, x, out):
    for i in range(3):
        out[i] = A[i, 0] * x[0] + A[i, 1] * x[1] + A[i, 2] * x[2]


# ---------------------------------------------------------------------------------------------------- kinematics
@njit(cache=True)
def fk(MA, m, q, R, P, S):
    """Link rotations R [NB,3,3], origins P [NB,3] and dof subspaces S [NV,6] (ang, lin) at the world origin."""
    nb = MA.nb[m]
    Rj = np.empty((3, 3))
    Rq = np.empty((3, 3))
    tmp = np.empty(3)
    ax = np.empty(3)
    o = np.empty(3)
    for i in range(nb):
        par = MA.parent[m, i]
        jt = MA.jtype[m, i]
        qa = MA.qadr[m, i]
        va = MA.vadr[m, i]
        if jt == FREE:
            nrm = math.sqrt(q[qa + 3] ** 2 + q[qa + 4] ** 2 + q[qa + 5] ** 2 + q[qa + 6] ** 2)
            _quat2mat(q[qa + 3] / nrm, q[qa + 4] / nrm, q[qa + 5] / nrm, q[qa + 6] / nrm, R[i])
            for k in range(3):
                P[i, k] = q[qa + k]
            for k in range(3):
                for c in range(6):
                    S[va + k, c] = 0.0
                    S[va + 3 + k, c] = 0.0
                S[va + k, 3 + k] = 1.0                    # translation along world axis k
                S[va + 3 + k, k] = 1.0                    # rotation about world axis k through the link origin
            # lin part of the rotation dofs: p x e_k
            px, py, pz = P[i, 0], P[i, 1], P[i, 2]
            S[va + 3, 3], S[va + 3, 4], S[va + 3, 5] = 0.0, pz, -py
            S[va + 4, 3], S[va + 4, 4], S[va + 4, 5] = -pz, 0.0, px
            S[va + 5, 3], S[va + 5, 4], S[va + 5, 5] = py, -px, 0.0
            continue
        if par >= 0:
            _mm3(R[par], MA.jrot[m, i], Rj)
            _mv3(R[par], MA.jpos[m, i], tmp)
            for k in range(3):
                o[k] = P[par, k] + tmp[k]
        else:
            for a in range(3):
                for b in range(3):
                    Rj[a, b] = MA.jrot[m, i, a, b]
                o[a] = MA.jpos[m, i, a]
        _mv3(Rj, MA.jaxis[m, i], ax)                     # joint axis in world
        if jt == HINGE:
            _axis_rot(MA.jaxis[m, i], q[qa], Rq)
            _mm3(Rj, Rq, R[i])
            for k in range(3):
                P[i, k] = o[k]
            _cross(o, ax, tmp)
            for k in range(3):
                S[va, k] = ax[k]
                S[va, 3 + k] = tmp[k]
        else:                                             # SLIDE
            for a in range(3):
                for b in range(3):
                    R[i, a, b] = Rj[a, b]
            for k in range(3):
                P[i, k] = o[k] + ax[k] * q[qa]
                S[va, k] = 0.0
                S[va, 3 + k] = ax[k]


@njit(cache=True, inline='always')
def _mcross(V, X, out):
    """Spatial motion cross product V x X, (ang, lin) ordering."""
    w0, w1, w2, v0, v1, v2 = V[0], V[1], V[2], V[3], V[4], V[5]
    a0, a1, a2, b0, b1, b2 = X[0], X[1], X[2], X[3], X[4], X[5]
    out[0] = w1 * a2 - w2 * a1
    out[1] = w2 * a0 - w0 * a2
    out[2] = w0 * a1 - w1 * a0
    out[3] = w1 * b2 - w2 * b1 + v1 * a2 - v2 * a1
    out[4] = w2 * b0 - w0 * b2 + v2 * a0 - v0 * a2
    out[5] = w0 * b1 - w1 * b0 + v0 * a1 - v1 * a0


@njit(cache=True, inline='always')
def _point_jac(MA, m, b, x, S, nv, J):
    """J [3, NV]: world velocity of the point x fixed on link b per dof."""
    for d in range(nv):
        if MA.anc[m, b, MA.dof_body[m, d]]:
            J[0, d] = S[d, 3] + S[d, 1] * x[2] - S[d, 2] * x[1]
            J[1, d] = S[d, 4] + S[d, 2] * x[0] - S[d, 0] * x[2]
            J[2, d] = S[d, 5] + S[d, 0] * x[1] - S[d, 1] * x[0]
        else:
            J[0, d] = 0.0
            J[1, d] = 0.0
            J[2, d] = 0.0


@njit(cache=True)
def dynamics(MA, m, q, v, grav, xfrc, R, P, S, Vb, Ab, Ic, Mm, C):
    """CRBA mass matrix Mm [NV,NV] and RNEA bias C [NV] (gravity and external link wrenches included, so that
    M qdd = tau - C).  Also leaves the link spatial velocities Vb [NB,6] in place."""
    nb, nv = MA.nb[m], MA.nv[m]
    c = np.empty(3)
    Iw = np.empty((3, 3))
    Rt = np.empty((3, 3))
    tmp6 = np.empty(6)
    hV = np.empty(6)
    fb = np.empty((nb, 6))
    for i in range(nb):
        par = MA.parent[m, i]
        va = MA.vadr[m, i]
        nd = 6 if MA.jtype[m, i] == FREE else 1
        for k in range(6):
            Vb[i, k] = Vb[par, k] if par >= 0 else 0.0
            Ab[i, k] = Ab[par, k] if par >= 0 else 0.0
        if par < 0:                                       # gravity as a base acceleration
            Ab[i, 3] -= grav[0]
            Ab[i, 4] -= grav[1]
            Ab[i, 5] -= grav[2]
        if MA.jtype[m, i] == FREE:
            # S_dot v for the rotation dofs: (0, pdot x w)
            pd0, pd1, pd2 = v[va], v[va + 1], v[va + 2]
            w0, w1, w2 = v[va + 3], v[va + 4], v[va + 5]
            Ab[i, 3] += pd1 * w2 - pd2 * w1
            Ab[i, 4] += pd2 * w0 - pd0 * w2
            Ab[i, 5] += pd0 * w1 - pd1 * w0
        else:
            if par >= 0:
                _mcross(Vb[par], S[va], tmp6)
                for k in range(6):
                    Ab[i, k] += tmp6[k] * v[va]
        for d in range(va, va + nd):
            for k in range(6):
                Vb[i, k] += S[d, k] * v[d]
        # spatial inertia about the world origin
        mi = MA.mass[m, i]
        _mv3(R[i], MA.com[m, i], c)
        for k in range(3):
            c[k] += P[i, k]
        _mm3(R[i], MA.inert[m, i], Rt)
        for a in range(3):
            for b in range(3):
                Iw[a, b] = Rt[a, 0] * R[i, b, 0] + Rt[a, 1] * R[i, b, 1] + Rt[a, 2] * R[i, b, 2]
        cx, cy, cz = c[0], c[1], c[2]
        # I_ang = Iw + m [c]x [c]x^T ; coupling m [c]x ; lin m 1
        Ic[i, 0, 0] = Iw[0, 0] + mi * (cy * cy + cz * cz)
        Ic[i, 1, 1] = Iw[1, 1] + mi * (cx * cx + cz * cz)
        Ic[i, 2, 2] = Iw[2, 2] + mi * (cx * cx + cy * cy)
        Ic[i, 0, 1] = Iw[0, 1] - mi * cx * cy
        Ic[i, 0, 2] = Iw[0, 2] - mi * cx * cz
        Ic[i, 1, 2] = Iw[1, 2] - mi * cy * cz
        Ic[i, 1, 0] = Ic[i, 0, 1]
        Ic[i, 2, 0] = Ic[i, 0, 2]
        Ic[i, 2, 1] = Ic[i, 1, 2]
        # [c]x = [[0,-cz,cy],[cz,0,-cx],[-cy,cx,0]]
        Ic[i, 0, 3], Ic[i, 0, 4], Ic[i, 0, 5] = 0.0, -mi * cz, mi * cy
        Ic[i, 1, 3], Ic[i, 1, 4], Ic[i, 1, 5] = mi * cz, 0.0, -mi * cx
        Ic[i, 2, 3], Ic[i, 2, 4], Ic[i, 2, 5] = -mi * cy, mi * cx, 0.0
        for a in range(3):
            for b in range(3):
                Ic[i, 3 + b, a] = Ic[i, a, 3 + b]
                Ic[i, 3 + a, 3 + b] = mi if a == b else 0.0
        # RNEA body force f = I A + V x* (I V) - f_ext
        for a in range(6):
            s1 = 0.0
            s2 = 0.0
            for b in range(6):
                s1 += Ic[i, a, b] * Ab[i, b]
                s2 += Ic[i, a, b] * Vb[i, b]
            fb[i, a] = s1
            hV[a] = s2
        w0, w1, w2, v0, v1, v2 = Vb[i, 0], Vb[i, 1], Vb[i, 2], Vb[i, 3], Vb[i, 4], Vb[i, 5]
        n0, n1, n2, f0, f1, f2 = hV[0], hV[1], hV[2], hV[3], hV[4], hV[5]
        fb[i, 0] += w1 * n2 - w2 * n1 + v1 * f2 - v2 * f1
        fb[i, 1] += w2 * n0 - w0 * n2 + v2 * f0 - v0 * f2
        fb[i, 2] += w0 * n1 - w1 * n0 + v0 * f1 - v1 * f0
        fb[i, 3] += w1 * f2 - w2 * f1
        fb[i, 4] += w2 * f0 - w0 * f2
        fb[i, 5] += w0 * f1 - w1 * f0
        # external wrench: force at the CoM + torque (world)
        F0, F1, F2 = xfrc[i, 0], xfrc[i, 1], xfrc[i, 2]
        fb[i, 0] -= xfrc[i, 3] + cy * F2 - cz * F1
        fb[i, 1] -= xfrc[i, 4] + cz * F0 - cx * F2
        fb[i, 2] -= xfrc[i, 5] + cx * F1 - cy * F0
        fb[i, 3] -= F0
        fb[i, 4] -= F1
        fb[i, 5] -= F2
    # backward pass: composite inertias and forces
    for i in range(nb - 1, -1, -1):
        par = MA.parent[m, i]
        if par >= 0:
            for a in range(6):
                fb[par, a] += fb[i, a]
                for b in range(6):
                    Ic[par, a, b] += Ic[i, a, b]
    for d in range(nv):
        b = MA.dof_body[m, d]
        s = 0.0
        for k in range(6):
            s += S[d, k] * fb[b, k]
        C[d] = s
        for k in range(6):
            acc = 0.0
            for j in range(6):
                acc += Ic[b, k, j] * S[d, j]
            tmp6[k] = acc
        for d2 in range(nv):
            b2 = MA.dof_body[m, d2]
            if MA.anc[m, b, b2]:                          # d2 is on b's path to the root (or b itself)
                s = 0.0
                for k in range(6):
                    s += S[d2, k] * tmp6[k]
                Mm[d, d2] = s
                Mm[d2, d] = s
            elif not MA.anc[m, b2, b]:
                Mm[d, d2] = 0.0
                Mm[d2, d] = 0.0


# ---------------------------------------------------------------------------------------------------- contacts
@njit(cache=True, inline='always')
def _add_dir(w, Jc, u, nv):
    for d in range(nv):
        w[d] = Jc[0, d] * u[0] + Jc[1, d] * u[1] + Jc[2, d] * u[2]


@njit(cache=True, inline='always')
def _law(vr0, vr1, vr2, n, pen, mu, mu2, kind, ax_t, Sv, K, cK, eps, dt, out):
    """The contact force law alone (no derivatives): world force on the first body for relative velocity vr."""
    vn = vr0 * n[0] + vr1 * n[1] + vr2 * n[2]
    lam = K * (pen - dt * vn) - cK * vn
    if lam <= 0.0:
        out[0] = out[1] = out[2] = 0.0
        return 0.0
    vt0, vt1, vt2 = vr0 - vn * n[0], vr1 - vn * n[1], vr2 - vn * n[2]
    fx, fy, fz = lam * n[0], lam * n[1], lam * n[2]
    if kind == G_MECANUM:
        sa = vt0 * ax_t[0] + vt1 * ax_t[1] + vt2 * ax_t[2]
        sg = vt0 * Sv[0] + vt1 * Sv[1] + vt2 * Sv[2]
        fa = -mu * lam * sa / math.sqrt(sa * sa + eps * eps)
        fg = -mu2 * sg
        fx += fa * ax_t[0] + fg * Sv[0]
        fy += fa * ax_t[1] + fg * Sv[1]
        fz += fa * ax_t[2] + fg * Sv[2]
    else:
        den = math.sqrt(vt0 * vt0 + vt1 * vt1 + vt2 * vt2 + eps * eps)
        fx -= mu * lam * vt0 / den
        fy -= mu * lam * vt1 / den
        fz -= mu * lam * vt2 / den
    out[0], out[1], out[2] = fx, fy, fz
    return lam


@njit(cache=True)
def _apply_contact(Jc, nv, v, n, pen, mu, mu2, kind, ax_t, Sv, K, cK, eps, dt, F, A, w, out, U, Gk):
    """Contact force at one point (relative Jacobian Jc [3,NV]); adds J^T f to F and dt * J^T (-df/dv) J to A.
    Returns the normal force; the world force on the first body goes to out[0:3]."""
    vr0 = vr1 = vr2 = 0.0
    for d in range(nv):
        vr0 += Jc[0, d] * v[d]
        vr1 += Jc[1, d] * v[d]
        vr2 += Jc[2, d] * v[d]
    vn = vr0 * n[0] + vr1 * n[1] + vr2 * n[2]            # separation speed (+ = opening)
    lam = K * (pen - dt * vn) - cK * vn
    if lam <= 0.0:
        out[0] = out[1] = out[2] = 0.0
        return 0.0
    gn = K * dt + cK                                      # -d lambda / d vn
    for k in range(3):
        U[0, k] = n[k]
    Gk[0] = gn
    vt0, vt1, vt2 = vr0 - vn * n[0], vr1 - vn * n[1], vr2 - vn * n[2]
    u = np.empty(3)
    fx, fy, fz = lam * n[0], lam * n[1], lam * n[2]
    # normal rank-one term
    _add_dir(w, Jc, n, nv)
    for a in range(nv):
        for b in range(nv):
            A[a, b] += dt * gn * w[a] * w[b]
    if kind == G_MECANUM:
        # roller axis ax_t (unit, tangent) and free direction Sv = n x ax_t
        sa = vt0 * ax_t[0] + vt1 * ax_t[1] + vt2 * ax_t[2]
        sg = vt0 * Sv[0] + vt1 * Sv[1] + vt2 * Sv[2]
        den = math.sqrt(sa * sa + eps * eps)
        fa = -mu * lam * sa / den
        ga = mu * lam * eps * eps / (den * den * den)
        fg = -mu2 * sg
        fx += fa * ax_t[0] + fg * Sv[0]
        fy += fa * ax_t[1] + fg * Sv[1]
        fz += fa * ax_t[2] + fg * Sv[2]
        _add_dir(w, Jc, ax_t, nv)
        for a in range(nv):
            for b in range(nv):
                A[a, b] += dt * ga * w[a] * w[b]
        for k in range(3):
            U[1, k] = ax_t[k]
            U[2, k] = Sv[k]
        Gk[1] = ga
        Gk[2] = mu2
        if mu2 > 0.0:
            _add_dir(w, Jc, Sv, nv)
            for a in range(nv):
                for b in range(nv):
                    A[a, b] += dt * mu2 * w[a] * w[b]
    else:
        st = math.sqrt(vt0 * vt0 + vt1 * vt1 + vt2 * vt2)
        den = math.sqrt(st * st + eps * eps)
        fx -= mu * lam * vt0 / den
        fy -= mu * lam * vt1 / den
        fz -= mu * lam * vt2 / den
        # direction of slip (or any tangent) and its perpendicular
        if st > 1e-12:
            u[0], u[1], u[2] = vt0 / st, vt1 / st, vt2 / st
        else:
            # any unit tangent
            if abs(n[0]) < 0.9:
                u[0], u[1], u[2] = 0.0, n[2], -n[1]
            else:
                u[0], u[1], u[2] = -n[2], 0.0, n[0]
            nu = math.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2)
            u[0] /= nu
            u[1] /= nu
            u[2] /= nu
        g1 = mu * lam * eps * eps / (den * den * den)
        g2 = mu * lam / den
        _add_dir(w, Jc, u, nv)
        for a in range(nv):
            for b in range(nv):
                A[a, b] += dt * g1 * w[a] * w[b]
        u2 = np.empty(3)
        _cross(n, u, u2)
        _add_dir(w, Jc, u2, nv)
        for a in range(nv):
            for b in range(nv):
                A[a, b] += dt * g2 * w[a] * w[b]
        for k in range(3):
            U[1, k] = u[k]
            U[2, k] = u2[k]
        Gk[1] = g1
        Gk[2] = g2
    for d in range(nv):
        F[d] += Jc[0, d] * fx + Jc[1, d] * fy + Jc[2, d] * fz
    out[0], out[1], out[2] = fx, fy, fz
    return lam


@njit(cache=True)
def _box_corner(MA, m, g, R, P, sx, sy, sz, out):
    b = MA.gbody[m, g]
    loc = np.empty(3)
    for k in range(3):
        loc[k] = MA.gpos[m, g, k] + MA.grot[m, g, k, 0] * sx * MA.gsize[m, g, 0] \
            + MA.grot[m, g, k, 1] * sy * MA.gsize[m, g, 1] + MA.grot[m, g, k, 2] * sz * MA.gsize[m, g, 2]
    _mv3(R[b], loc, out)
    for k in range(3):
        out[k] += P[b, k]


@njit(cache=True)
def _geom_frame(MA, m, g, R, P, Rg, cg):
    b = MA.gbody[m, g]
    _mm3(R[b], MA.grot[m, g], Rg)
    _mv3(R[b], MA.gpos[m, g], cg)
    for k in range(3):
        cg[k] += P[b, k]


@njit(cache=True)
def _wrench_add(gw, g, x, f, sign):
    gw[g, 0] += sign * (x[1] * f[2] - x[2] * f[1])
    gw[g, 1] += sign * (x[2] * f[0] - x[0] * f[2])
    gw[g, 2] += sign * (x[0] * f[1] - x[1] * f[0])
    gw[g, 3] += sign * f[0]
    gw[g, 4] += sign * f[1]
    gw[g, 5] += sign * f[2]


@njit(cache=True, inline='always')
def _contact_rec(rec, Jc, nv, v, n, pen, mu, mu2, kind, ax_t, Sv, K, cK, eps, dt, F, A, w, f, x, g1, g2):
    """Apply one contact and keep what the force report needs: J, the rank-one directions and gains, the force at
    the linearisation point, the point and the geoms (g2 >= 0: the force acts on g1 and its opposite on g2)."""
    rJ, rU, rG, rf, rx, rgeo, cnt, rp, rv = rec
    c = cnt[0]
    if c >= rJ.shape[0]:
        c = rJ.shape[0] - 1                               # overflow: keep stepping, last record overwritten
    lam = _apply_contact(Jc, nv, v, n, pen, mu, mu2, kind, ax_t, Sv, K, cK, eps, dt, F, A, w, f, rU[c], rG[c])
    if lam > 0.0:
        for r in range(3):
            acc = 0.0
            for d in range(nv):
                rJ[c, r, d] = Jc[r, d]
                acc += Jc[r, d] * v[d]
            rv[c, r] = acc
            rf[c, r] = f[r]
            rx[c, r] = x[r]
        rgeo[c, 0] = g1
        rgeo[c, 1] = g2
        rgeo[c, 2] = kind
        rp[c, 0] = mu
        rp[c, 1] = mu2
        rp[c, 2] = pen
        if cnt[0] < rJ.shape[0]:
            cnt[0] += 1
    return lam


@njit(cache=True)
def report(rec, nv, ng, dv, gfn, gw):
    """Contact forces the step actually applied: the linearised force at the solved velocity,
    f + df/dv J dv = f - sum_k g_k u_k (u_k . J dv), summed per geom (normal force, world wrench)."""
    rJ, rU, rG, rf, rx, rgeo, cnt, rp, rv = rec
    jd = np.empty(3)
    f = np.empty(3)
    for g in range(ng):
        gfn[g] = 0.0
        for k in range(6):
            gw[g, k] = 0.0
    for c in range(cnt[0]):
        for r in range(3):
            s = 0.0
            for d in range(nv):
                s += rJ[c, r, d] * dv[d]
            jd[r] = s
            f[r] = rf[c, r]
        for k in range(3):
            s = rU[c, k, 0] * jd[0] + rU[c, k, 1] * jd[1] + rU[c, k, 2] * jd[2]
            for r in range(3):
                f[r] -= rG[c, k] * s * rU[c, k, r]
        lam = f[0] * rU[c, 0, 0] + f[1] * rU[c, 0, 1] + f[2] * rU[c, 0, 2]
        if lam < 0.0:
            continue
        g1, g2 = rgeo[c, 0], rgeo[c, 1]
        gfn[g1] += lam
        _wrench_add(gw, g1, rx[c], f, 1.0)
        if g2 >= 0:
            gfn[g2] += lam
            _wrench_add(gw, g2, rx[c], f, -1.0)


@njit(cache=True)
def newton_check(rec, nv, dv, sv: Solver):
    """After a Newton step dv: (alpha, ok).  alpha < 1 limits a step whose tangential slip would reverse through the
    stiction zone (TAMSI-style transition limiter: land at eps / 2); ok = the linearised contact forces at v + dv
    match the force law within tol (|f_lin - f| <= 0.01 N + tol x lambda), i.e. the step is converged."""
    rJ, rU, rG, rf, rx, rgeo, cnt, rp, rv = rec
    eps = sv.eps
    jd = np.empty(3)
    fl = np.empty(3)
    ft = np.empty(3)
    n = np.empty(3)
    ax = np.empty(3)
    gv = np.empty(3)
    alpha = 1.0
    ok = True
    for c in range(cnt[0]):
        for r in range(3):
            s = 0.0
            for d in range(nv):
                s += rJ[c, r, d] * dv[d]
            jd[r] = s
            n[r] = rU[c, 0, r]
            ax[r] = rU[c, 1, r]
            gv[r] = rU[c, 2, r]
        kind = rgeo[c, 2]
        vr0, vr1, vr2 = rv[c, 0], rv[c, 1], rv[c, 2]
        vn = vr0 * n[0] + vr1 * n[1] + vr2 * n[2]
        dn = jd[0] * n[0] + jd[1] * n[1] + jd[2] * n[2]
        t0, t1, t2 = vr0 - vn * n[0], vr1 - vn * n[1], vr2 - vn * n[2]
        d0, d1, d2 = jd[0] - dn * n[0], jd[1] - dn * n[1], jd[2] - dn * n[2]
        if kind == G_MECANUM:
            s0 = t0 * ax[0] + t1 * ax[1] + t2 * ax[2]
            ds = d0 * ax[0] + d1 * ax[1] + d2 * ax[2]
            a0 = abs(s0)
            proj = s0 + ds if s0 >= 0 else -(s0 + ds)
        else:
            a0 = math.sqrt(t0 * t0 + t1 * t1 + t2 * t2)
            proj = (t0 * (t0 + d0) + t1 * (t1 + d1) + t2 * (t2 + d2)) / a0 if a0 > 0 else 0.0
        if a0 > eps and proj < 0.0:
            ac = (a0 - 0.5 * eps) / (a0 - proj)
            if ac < alpha:
                alpha = ac
        # linearised vs law at v + dv
        for r in range(3):
            fl[r] = rf[c, r]
        for k in range(3):
            s = rU[c, k, 0] * jd[0] + rU[c, k, 1] * jd[1] + rU[c, k, 2] * jd[2]
            for r in range(3):
                fl[r] -= rG[c, k] * s * rU[c, k, r]
        lam = _law(vr0 + jd[0], vr1 + jd[1], vr2 + jd[2], n, rp[c, 2], rp[c, 0], rp[c, 1], kind, ax, gv, sv.k, sv.c,
                   eps, sv.dt, ft)
        err = math.sqrt((fl[0] - ft[0]) ** 2 + (fl[1] - ft[1]) ** 2 + (fl[2] - ft[2]) ** 2)
        if err > 0.01 + sv.tol * lam:
            ok = False
    if alpha < 0.05:
        alpha = 0.05
    return alpha, ok


@njit(cache=True)
def _mec_contact(MA, m, g, b, x, n, a, pen, S, nv, Jc, v, rec, sv, F, A, w, f, ax_t, gv):
    """One mecanum wheel contact at point x, normal n, axle a (world): roller axis in the contact tangent plane at
    the roller angle from the axle's tangent projection, free direction n x roller axis; plus rolling resistance."""
    an = a[0] * n[0] + a[1] * n[1] + a[2] * n[2]
    at0, at1, at2 = a[0] - an * n[0], a[1] - an * n[1], a[2] - an * n[2]
    atn = math.sqrt(at0 * at0 + at1 * at1 + at2 * at2)
    at0 /= atn
    at1 /= atn
    at2 /= atn
    f0, f1, f2 = at1 * n[2] - at2 * n[1], at2 * n[0] - at0 * n[2], at0 * n[1] - at1 * n[0]   # a_t x n
    ca, sa = math.cos(MA.gsize[m, g, 2]), math.sin(MA.gsize[m, g, 2]) * MA.gsize[m, g, 1]
    ax_t[0], ax_t[1], ax_t[2] = ca * at0 + sa * f0, ca * at1 + sa * f1, ca * at2 + sa * f2
    gv[0] = n[1] * ax_t[2] - n[2] * ax_t[1]               # n x ax_t
    gv[1] = n[2] * ax_t[0] - n[0] * ax_t[2]
    gv[2] = n[0] * ax_t[1] - n[1] * ax_t[0]
    _point_jac(MA, m, b, x, S, nv, Jc)
    lam = _contact_rec(rec, Jc, nv, v, n, pen, MA.gmu[m, g], MA.gmu2[m, g], G_MECANUM, ax_t, gv, sv.k, sv.c,
                       sv.eps, sv.dt, F, A, w, f, x, g, -1)
    crr = MA.gcrr[m, g]
    if crr > 0.0 and lam > 0.0 and MA.jtype[m, b] == HINGE:
        # rolling resistance: hub torque -c_rr N r_roll opposing the spin, regularised at eps / r (implicit)
        d = MA.vadr[m, b]
        rr = MA.gsize[m, g, 0] - 0.5 * pen
        epw = sv.eps / rr
        om = v[d]
        den = math.sqrt(om * om + epw * epw)
        T = crr * lam * rr
        F[d] -= T * om / den
        A[d, d] += sv.dt * T * epw * epw / (den * den * den)


@njit(cache=True)
def contacts(MA, m, v, R, P, S, sv: Solver, F, A, rec):
    """All contact forces of one env at frozen geometry, added to F and (as dt J^T D J) to A; the per-point records
    feed report() (per-geom normal-force sums and world wrenches, torque about the world origin then force).
    """
    nv, ng = MA.nv[m], MA.ng[m]
    dt, K, cK, eps = sv.dt, sv.k, sv.c, sv.eps
    Jc = np.empty((3, nv))
    J2 = np.empty((3, nv))
    w = np.empty(nv)
    x = np.empty(3)
    n = np.empty(3)
    n[0], n[1], n[2] = 0.0, 0.0, 1.0
    ax_t = np.empty(3)
    gv = np.empty(3)
    f = np.empty(3)
    Rg = np.empty((3, 3))
    cg = np.empty(3)
    a = np.empty(3)
    n2 = np.empty(3)
    gx0, gx1 = MA.gap[m, 0], MA.gap[m, 1]
    rec[6][0] = 0
    for g in range(ng):
        if not MA.gground[m, g]:
            continue
        b = MA.gbody[m, g]
        gt = MA.gtype[m, g]
        mu, mu2 = MA.gmu[m, g], MA.gmu2[m, g]
        if gt == G_SPHERE:
            _geom_frame(MA, m, g, R, P, Rg, cg)
            r = MA.gsize[m, g, 0]
            pen = r - cg[2]
            if pen > 0.0 and not (gx0 < gx1 and gx0 < cg[0] < gx1):
                x[0], x[1], x[2] = cg[0], cg[1], cg[2] - r + 0.5 * pen
                _point_jac(MA, m, b, x, S, nv, Jc)
                _contact_rec(rec, Jc, nv, v, n, pen, mu, mu2, G_SPHERE, ax_t, gv, K, cK, eps, dt, F, A, w, f, x, g,
                             -1)
        elif gt == G_BOX:
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    for sz in (-1.0, 1.0):
                        _box_corner(MA, m, g, R, P, sx, sy, sz, x)
                        pen = -x[2]
                        if pen > 0.0 and not (gx0 < gx1 and gx0 < x[0] < gx1):
                            _point_jac(MA, m, b, x, S, nv, Jc)
                            _contact_rec(rec, Jc, nv, v, n, pen, mu, mu2, G_BOX, ax_t, gv, K, cK, eps, dt, F, A,
                                         w, f, x, g, -1)
        else:                                             # mecanum wheel disk, axle = geom y axis
            _geom_frame(MA, m, g, R, P, Rg, cg)
            r = MA.gsize[m, g, 0]
            a[0], a[1], a[2] = Rg[0, 1], Rg[1, 1], Rg[2, 1]
            na = a[2]                                     # n . a with n = z
            dx, dy, dz = na * a[0], na * a[1], -1.0 + na * a[2]
            dn = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dn < 1e-6:
                continue
            x[0], x[1], x[2] = cg[0] + r * dx / dn, cg[1] + r * dy / dn, cg[2] + r * dz / dn
            if gx0 < gx1 and gx0 < x[0] < gx1:
                # lowest point over the gap: contact with the gap's edge lines (the wheel plane meets each edge
                # line at one point e; contact if e is inside the wheel circle)
                if abs(a[1]) < 0.3:
                    continue
                for xe in (gx0, gx1):
                    ye = cg[1] - (a[0] * (xe - cg[0]) - a[2] * cg[2]) / a[1]
                    e0, e1, e2 = xe, ye, 0.0
                    v0_, v1_, v2_ = cg[0] - e0, cg[1] - e1, cg[2] - e2
                    dd = math.sqrt(v0_ * v0_ + v1_ * v1_ + v2_ * v2_)
                    pen = r - dd
                    if pen <= 0.0 or dd < 1e-9:
                        continue
                    n2[0], n2[1], n2[2] = v0_ / dd, v1_ / dd, v2_ / dd
                    x[0], x[1], x[2] = e0 - 0.5 * pen * n2[0], e1 - 0.5 * pen * n2[1], e2 - 0.5 * pen * n2[2]
                    _mec_contact(MA, m, g, b, x, n2, a, pen, S, nv, Jc, v, rec, sv, F, A, w, f, ax_t, gv)
                continue
            pen = -x[2]
            if pen <= 0.0:
                continue
            # contact point at mid-penetration (MuJoCo's convention): rolling radius r - pen / 2
            x[0] -= 0.5 * pen * dx / dn
            x[1] -= 0.5 * pen * dy / dn
            x[2] -= 0.5 * pen * dz / dn
            _mec_contact(MA, m, g, b, x, n, a, pen, S, nv, Jc, v, rec, sv, F, A, w, f, ax_t, gv)
    # box-box pairs: face-normal SAT, incident face clipped against the reference face
    Ra = np.empty((3, 3))
    Rb = np.empty((3, 3))
    ca_ = np.empty(3)
    cb_ = np.empty(3)
    ha = np.empty(3)
    hb = np.empty(3)
    loc = np.empty(3)
    poly = np.empty((16, 3))
    poly2 = np.empty((16, 3))
    for ip in range(MA.npair[m]):
        g1, g2 = MA.pair[m, ip, 0], MA.pair[m, ip, 1]
        mu = MA.pmu[m, ip]
        _geom_frame(MA, m, g1, R, P, Ra, ca_)
        _geom_frame(MA, m, g2, R, P, Rb, cb_)
        for k in range(3):
            ha[k] = MA.gsize[m, g1, k]
            hb[k] = MA.gsize[m, g2, k]
        best = 1e30
        bref = -1
        bax = -1
        for side in range(2):
            for k in range(3):
                if side == 0:
                    u0, u1, u2 = Ra[0, k], Ra[1, k], Ra[2, k]
                else:
                    u0, u1, u2 = Rb[0, k], Rb[1, k], Rb[2, k]
                ra = 0.0
                rb = 0.0
                for j in range(3):
                    ra += abs(u0 * Ra[0, j] + u1 * Ra[1, j] + u2 * Ra[2, j]) * ha[j]
                    rb += abs(u0 * Rb[0, j] + u1 * Rb[1, j] + u2 * Rb[2, j]) * hb[j]
                dist = abs(u0 * (cb_[0] - ca_[0]) + u1 * (cb_[1] - ca_[1]) + u2 * (cb_[2] - ca_[2]))
                ov = ra + rb - dist
                if ov < best:
                    best = ov
                    bref = side
                    bax = k
        if best <= 0.0:
            continue
        # reference box (owner of the axis) and incident box
        if bref == 0:
            gr, gi = g1, g2
            Rr, cr, hr, Ri, ci, hi = Ra, ca_, ha, Rb, cb_, hb
        else:
            gr, gi = g2, g1
            Rr, cr, hr, Ri, ci, hi = Rb, cb_, hb, Ra, ca_, ha
        br, bi = MA.gbody[m, gr], MA.gbody[m, gi]
        sgn = 0.0
        for k in range(3):
            sgn += Rr[k, bax] * (ci[k] - cr[k])
        sgn = 1.0 if sgn >= 0 else -1.0
        for k in range(3):
            n[k] = sgn * Rr[k, bax]                       # from reference toward incident
        # incident face: the incident box's face most opposed to n, clipped against the reference face's side
        # planes (Sutherland-Hodgman); every clipped point below the reference face is a contact
        jbest = 0
        dbest = -1.0
        for j in range(3):
            dj = abs(Ri[0, j] * n[0] + Ri[1, j] * n[1] + Ri[2, j] * n[2])
            if dj > dbest:
                dbest = dj
                jbest = j
        sj = Ri[0, jbest] * n[0] + Ri[1, jbest] * n[1] + Ri[2, jbest] * n[2]
        sj = -1.0 if sj > 0 else 1.0
        ja, jb = (jbest + 1) % 3, (jbest + 2) % 3
        npoly = 4
        for c in range(4):
            sa_ = -1.0 if c == 0 or c == 3 else 1.0
            sb_ = -1.0 if c < 2 else 1.0
            for k in range(3):
                poly[c, k] = ci[k] + sj * hi[jbest] * Ri[k, jbest] + sa_ * hi[ja] * Ri[k, ja] + sb_ * hi[jb] * Ri[k, jb]
        for j in range(3):
            if j == bax:
                continue
            for side in (-1.0, 1.0):
                # keep side * (p - cr) . u_j <= hr_j
                nout = 0
                for c in range(npoly):
                    c2 = (c + 1) % npoly
                    da = -hr[j]
                    db = -hr[j]
                    for k in range(3):
                        da += side * Rr[k, j] * (poly[c, k] - cr[k])
                        db += side * Rr[k, j] * (poly[c2, k] - cr[k])
                    if da <= 0.0:
                        for k in range(3):
                            poly2[nout, k] = poly[c, k]
                        nout += 1
                    if (da <= 0.0) != (db <= 0.0):
                        tt = da / (da - db)
                        for k in range(3):
                            poly2[nout, k] = poly[c, k] + tt * (poly[c2, k] - poly[c, k])
                        nout += 1
                npoly = nout
                for c in range(npoly):
                    for k in range(3):
                        poly[c, k] = poly2[c, k]
                if npoly == 0:
                    break
            if npoly == 0:
                break
        for c in range(npoly):
            dloc = 0.0
            for k in range(3):
                dloc += Rr[k, bax] * (poly[c, k] - cr[k])
            pen = hr[bax] - sgn * dloc
            if pen <= 0.0:
                continue
            for k in range(3):
                x[k] = poly[c, k] - 0.5 * pen * n[k]          # mid-penetration
            _point_jac(MA, m, bi, x, S, nv, Jc)
            _point_jac(MA, m, br, x, S, nv, J2)
            for r_ in range(3):
                for d in range(nv):
                    Jc[r_, d] -= J2[r_, d]
            _contact_rec(rec, Jc, nv, v, n, pen, mu, 0.0, G_BOX, ax_t, gv, K, cK, eps, dt, F, A, w, f, x, gi, gr)
        n[0], n[1], n[2] = 0.0, 0.0, 1.0


# ---------------------------------------------------------------------------------------------------- joints
@njit(cache=True)
def joint_forces(MA, m, q, v, u, act_on, sv: Solver, F, A):
    dt = sv.dt
    for i in range(MA.nb[m]):
        jt = MA.jtype[m, i]
        if jt == FREE:
            continue
        d = MA.vadr[m, i]
        qd = q[MA.qadr[m, i]]
        vd = v[d]
        tau = 0.0
        der = 0.0                                         # -dtau/dv (>= 0)
        at = MA.atype[m, i]
        if at != A_NONE and act_on[i]:
            fm = MA.afmax[m, i]
            if at == A_VEL:
                t = MA.akv[m, i] * (u[i] - vd)
                dd = MA.akv[m, i]
            elif at == A_POS:
                t = MA.akp[m, i] * (u[i] - qd) - MA.akv[m, i] * vd
                dd = MA.akv[m, i] + dt * MA.akp[m, i]
            elif at == A_DCM:
                # DC gearmotor: duty d = clip(w_ref / w0 + kp (w_ref - w), -1, 1) from the driver's speed loop,
                # torque on the speed-torque line tau = tau_s (d - w / w0); afmax = tau_s, akv = w0, akp = kp
                w0 = MA.akv[m, i]
                duty = u[i] / w0 + MA.akp[m, i] * (u[i] - vd)
                dd = fm / w0
                if duty > 1.0:
                    duty = 1.0
                elif duty < -1.0:
                    duty = -1.0
                else:
                    dd += fm * MA.akp[m, i]
                t = fm * (duty - vd / w0)
            else:
                t = u[i]
                dd = 0.0
            if t > fm:
                t = fm
                dd = 0.0
            elif t < -fm:
                t = -fm
                dd = 0.0
            tau += t
            der += dd
        tau -= MA.jdamp[m, i] * vd
        der += MA.jdamp[m, i]
        if MA.jlim[m, i]:
            lo, hi = MA.jlo[m, i], MA.jhi[m, i]
            if qd < lo:
                t = sv.limk * (lo - qd - dt * vd) - sv.limc * vd
                if t > 0:
                    tau += t
                    der += sv.limk * dt + sv.limc
            elif qd > hi:
                t = sv.limk * (hi - qd - dt * vd) - sv.limc * vd
                if t < 0:
                    tau += t
                    der += sv.limk * dt + sv.limc
        F[d] += tau
        A[d, d] += dt * der


# ---------------------------------------------------------------------------------------------------- solve + step
@njit(cache=True)
def _chol_solve(A, b, n, x):
    """In-place Cholesky of A[:n,:n] (lower) and solve A x = b."""
    for j in range(n):
        s = A[j, j]
        for k in range(j):
            s -= A[j, k] * A[j, k]
        if s <= 0.0:
            s = 1e-12
        d = math.sqrt(s)
        A[j, j] = d
        for i in range(j + 1, n):
            s = A[i, j]
            for k in range(j):
                s -= A[i, k] * A[j, k]
            A[i, j] = s / d
    for i in range(n):
        s = b[i]
        for k in range(i):
            s -= A[i, k] * x[k]
        x[i] = s / A[i, i]
    for i in range(n - 1, -1, -1):
        s = x[i]
        for k in range(i + 1, n):
            s -= A[k, i] * x[k]
        x[i] = s / A[i, i]


@njit(cache=True)
def step_env(MA, m, q, v, u, act_on, grav, xfrc, sv: Solver, ws_R, ws_P, ws_S, ws_V, ws_A, ws_I, ws_M, ws_C,
             ws_F, ws_K, ws_x, ws_v0, ws_vl, rec, gfn, gw, vdot):
    nv = MA.nv[m]
    dt = sv.dt
    fk(MA, m, q, ws_R, ws_P, ws_S)
    dynamics(MA, m, q, v, grav, xfrc, ws_R, ws_P, ws_S, ws_V, ws_A, ws_I, ws_M, ws_C)
    for i in range(MA.nb[m]):
        if MA.jtype[m, i] != FREE:
            d = MA.vadr[m, i]
            ws_M[d, d] += MA.jarm[m, i]
    for d in range(nv):
        ws_v0[d] = v[d]
    for it in range(sv.iters):
        for a in range(nv):
            ws_F[a] = 0.0
            ws_vl[a] = v[a]
            for b in range(nv):
                ws_K[a, b] = ws_M[a, b]
        contacts(MA, m, v, ws_R, ws_P, ws_S, sv, ws_F, ws_K, rec)
        joint_forces(MA, m, q, v, u, act_on, sv, ws_F, ws_K)
        # Newton on r(v) = M (v - v0) - dt (F(v) - C):   (M + dt D) dv = -r(v)
        for a in range(nv):
            s = 0.0
            for b in range(nv):
                s += ws_M[a, b] * (v[b] - ws_v0[b])
            ws_F[a] = dt * (ws_F[a] - ws_C[a]) - s
        _chol_solve(ws_K, ws_F, nv, ws_x)
        alpha, ok = newton_check(rec, nv, ws_x, sv)
        if it == sv.iters - 1:
            alpha = 1.0                                   # last pass: take the full linearised step
        for d in range(nv):
            v[d] += alpha * ws_x[d]
        if alpha == 1.0 and ok:
            break
    for d in range(nv):
        vdot[d] = (v[d] - ws_v0[d]) / dt
        ws_x[d] = v[d] - ws_vl[d]
    report(rec, nv, MA.ng[m], ws_x, gfn, gw)
    integrate(MA, m, q, v, dt)


@njit(cache=True)
def integrate(MA, m, q, v, dt):
    for i in range(MA.nb[m]):
        qa, va = MA.qadr[m, i], MA.vadr[m, i]
        if MA.jtype[m, i] == FREE:
            for k in range(3):
                q[qa + k] += dt * v[va + k]
            wx, wy, wz = v[va + 3] * dt, v[va + 4] * dt, v[va + 5] * dt
            th = math.sqrt(wx * wx + wy * wy + wz * wz)
            if th > 1e-12:
                s = math.sin(0.5 * th) / th
                dw, dx, dy, dz = math.cos(0.5 * th), wx * s, wy * s, wz * s
            else:
                dw, dx, dy, dz = 1.0, 0.5 * wx, 0.5 * wy, 0.5 * wz
            qw, qx, qy, qz = q[qa + 3], q[qa + 4], q[qa + 5], q[qa + 6]
            nw = dw * qw - dx * qx - dy * qy - dz * qz
            nx = dw * qx + dx * qw + dy * qz - dz * qy
            ny = dw * qy - dx * qz + dy * qw + dz * qx
            nz = dw * qz + dx * qy - dy * qx + dz * qw
            nn = math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
            q[qa + 3], q[qa + 4], q[qa + 5], q[qa + 6] = nw / nn, nx / nn, ny / nn, nz / nn
        else:
            q[qa] += dt * v[va]


# ---------------------------------------------------------------------------------------------------- batch drivers
@njit(cache=True, parallel=True)
def rollout(MA, midx, q, v, ctrl, act_on, grav, xfrc, sv: Solver, nstep, rec_every, qrec, gfnrec, gfn, gw, vdot):
    """Advance every env nstep steps.  ctrl [E or 1, T, NB] is held at its last row after T; q, v, gfn, gw, vdot
    are updated in place.  Every rec_every steps (if > 0) q goes to qrec [E, R, NQ] and gfn to gfnrec [E, R, NG]."""
    E = q.shape[0]
    NB, NV = MA.parent.shape[1], v.shape[1]
    NG, NP = MA.gbody.shape[1], MA.pair.shape[1]
    T = ctrl.shape[1]
    shared_ctrl = ctrl.shape[0] == 1
    nch = min(E, 256)                               # workspaces are allocated once per chunk of envs (not per env:
    for c in prange(nch):                           #   per-env allocation page-faults and serialises at large E)
        ws_R = np.empty((NB, 3, 3))
        ws_P = np.empty((NB, 3))
        ws_S = np.zeros((NV, 6))
        ws_V = np.empty((NB, 6))
        ws_A = np.empty((NB, 6))
        ws_I = np.empty((NB, 6, 6))
        ws_M = np.zeros((NV, NV))
        ws_C = np.empty(NV)
        ws_F = np.empty(NV)
        ws_K = np.empty((NV, NV))
        ws_x = np.empty(NV)
        ws_v0 = np.empty(NV)
        ws_vl = np.empty(NV)
        NC = 8 * NG + 16 * NP + 1
        rec = (np.empty((NC, 3, NV)), np.empty((NC, 3, 3)), np.empty((NC, 3)), np.empty((NC, 3)), np.empty((NC, 3)),
               np.empty((NC, 3), np.int64), np.zeros(1, np.int64), np.empty((NC, 3)), np.empty((NC, 3)))
        for e in range(c, E, nch):
            m = midx[e]
            ws_S[:] = 0.0                           # same initial workspace state as a fresh env
            ws_M[:] = 0.0
            ce = e - e if shared_ctrl else e
            r = 0
            for s in range(nstep):
                t = s if s < T else T - 1
                step_env(MA, m, q[e], v[e], ctrl[ce, t], act_on[e], grav[e], xfrc[e], sv, ws_R, ws_P, ws_S, ws_V,
                         ws_A, ws_I, ws_M, ws_C, ws_F, ws_K, ws_x, ws_v0, ws_vl, rec, gfn[e], gw[e], vdot[e])
                if rec_every > 0 and (s + 1) % rec_every == 0 and r < qrec.shape[1]:
                    for k in range(q.shape[1]):
                        qrec[e, r, k] = q[e, k]
                    for k in range(gfn.shape[1]):
                        gfnrec[e, r, k] = gfn[e, k]
                    r += 1


@njit(cache=True)
def kinematics_one(MA, m, q, R, P, S):
    fk(MA, m, q, R, P, S)


@njit(cache=True)
def mass_matrix_one(MA, m, q, v, grav, xfrc, Mm, C):
    NB, NV = MA.parent.shape[1], v.shape[0]
    R = np.empty((NB, 3, 3))
    P = np.empty((NB, 3))
    S = np.zeros((NV, 6))
    Vb = np.empty((NB, 6))
    Ab = np.empty((NB, 6))
    Ic = np.empty((NB, 6, 6))
    fk(MA, m, q, R, P, S)
    dynamics(MA, m, q, v, grav, xfrc, R, P, S, Vb, Ab, Ic, Mm, C)
