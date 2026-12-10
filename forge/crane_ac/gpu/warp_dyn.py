"""Warp port of CRANE-AC's articulated dynamics: one GPU thread per env, float64, the CPU kernel's padded model table.

Done here: fk (link poses, dof motion subspaces at the world origin), CRBA mass matrix and RNEA bias with gravity and
external link wrenches -- the same algorithm and conventions as forge.crane_ac.kernel.fk / dynamics, so M and C match
the CPU kernel to round-off (tests/crane_ac/test_crane_ac.py::test_gpu_mass_matrix_matches_cpu).

The full step is warp_step.py (same structure, precision chosen at build time).
"""
from __future__ import annotations

import numpy as np
import warp as wp

wp.config.quiet = True
f64 = wp.float64


@wp.func
def _axis_rot(ax: wp.vec3d, ang: wp.float64) -> wp.mat33d:
    c = wp.cos(ang)
    s = wp.sin(ang)
    t = wp.float64(1.0) - c
    x = ax[0]
    y = ax[1]
    z = ax[2]
    return wp.mat33d(c + x * x * t, x * y * t - z * s, x * z * t + y * s,
                     y * x * t + z * s, c + y * y * t, y * z * t - x * s,
                     z * x * t - y * s, z * y * t + x * s, c + z * z * t)


@wp.func
def _quat2mat(w: wp.float64, x: wp.float64, y: wp.float64, z: wp.float64) -> wp.mat33d:
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    return wp.mat33d(one - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w),
                     two * (x * y + z * w), one - two * (x * x + z * z), two * (y * z - x * w),
                     two * (x * z - y * w), two * (y * z + x * w), one - two * (x * x + y * y))


@wp.func
def _mcross(V: wp.spatial_vectord, X: wp.spatial_vectord) -> wp.spatial_vectord:
    return wp.spatial_vectord(V[1] * X[2] - V[2] * X[1], V[2] * X[0] - V[0] * X[2], V[0] * X[1] - V[1] * X[0],
                              V[1] * X[5] - V[2] * X[4] + V[4] * X[2] - V[5] * X[1],
                              V[2] * X[3] - V[0] * X[5] + V[5] * X[0] - V[3] * X[2],
                              V[0] * X[4] - V[1] * X[3] + V[3] * X[1] - V[4] * X[0])


@wp.kernel
def k_dynamics(nbs: wp.array(dtype=wp.int32), nvs: wp.array(dtype=wp.int32), parent: wp.array2d(dtype=wp.int32),
               jtype: wp.array2d(dtype=wp.int32), qadr: wp.array2d(dtype=wp.int32),
               vadr: wp.array2d(dtype=wp.int32), jpos: wp.array2d(dtype=wp.vec3d),
               jrot: wp.array2d(dtype=wp.mat33d), jaxis: wp.array2d(dtype=wp.vec3d),
               mass: wp.array2d(dtype=wp.float64), com: wp.array2d(dtype=wp.vec3d),
               inert: wp.array2d(dtype=wp.mat33d), dof_body: wp.array2d(dtype=wp.int32),
               anc: wp.array3d(dtype=wp.int32), midx: wp.array(dtype=wp.int32), q: wp.array2d(dtype=wp.float64),
               v: wp.array2d(dtype=wp.float64), grav: wp.array(dtype=wp.vec3d),
               xfrc: wp.array2d(dtype=wp.spatial_vectord),
               R: wp.array2d(dtype=wp.mat33d), Pp: wp.array2d(dtype=wp.vec3d), S: wp.array2d(dtype=wp.spatial_vectord),
               Vb: wp.array2d(dtype=wp.spatial_vectord), Ab: wp.array2d(dtype=wp.spatial_vectord),
               Ic: wp.array2d(dtype=wp.spatial_matrixd), fb: wp.array2d(dtype=wp.spatial_vectord),
               Mm: wp.array3d(dtype=wp.float64), C: wp.array2d(dtype=wp.float64)):
    e = wp.tid()
    m = midx[e]
    nb = nbs[m]
    nv = nvs[m]
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    # ---- forward kinematics
    for i in range(nb):
        par = parent[m, i]
        jt = jtype[m, i]
        qa = qadr[m, i]
        va = vadr[m, i]
        if jt == 0:
            qw = q[e, qa + 3]
            qx = q[e, qa + 4]
            qy = q[e, qa + 5]
            qz = q[e, qa + 6]
            nrm = wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            R[e, i] = _quat2mat(qw / nrm, qx / nrm, qy / nrm, qz / nrm)
            p = wp.vec3d(q[e, qa], q[e, qa + 1], q[e, qa + 2])
            Pp[e, i] = p
            S[e, va] = wp.spatial_vectord(zero, zero, zero, one, zero, zero)
            S[e, va + 1] = wp.spatial_vectord(zero, zero, zero, zero, one, zero)
            S[e, va + 2] = wp.spatial_vectord(zero, zero, zero, zero, zero, one)
            S[e, va + 3] = wp.spatial_vectord(one, zero, zero, zero, p[2], -p[1])
            S[e, va + 4] = wp.spatial_vectord(zero, one, zero, -p[2], zero, p[0])
            S[e, va + 5] = wp.spatial_vectord(zero, zero, one, p[1], -p[0], zero)
        else:
            Rj = jrot[m, i]
            o = jpos[m, i]
            if par >= 0:
                Rj = R[e, par] * jrot[m, i]
                o = Pp[e, par] + R[e, par] * jpos[m, i]
            ax = Rj * jaxis[m, i]
            if jt == 1:
                R[e, i] = Rj * _axis_rot(jaxis[m, i], q[e, qa])
                Pp[e, i] = o
                t = wp.cross(o, ax)
                S[e, va] = wp.spatial_vectord(ax[0], ax[1], ax[2], t[0], t[1], t[2])
            else:
                R[e, i] = Rj
                Pp[e, i] = o + ax * q[e, qa]
                S[e, va] = wp.spatial_vectord(zero, zero, zero, ax[0], ax[1], ax[2])
    # ---- RNEA forward pass and spatial inertias at the world origin
    g = grav[e]
    for i in range(nb):
        par = parent[m, i]
        va = vadr[m, i]
        jt = jtype[m, i]
        Vi = wp.spatial_vectord()
        Ai = wp.spatial_vectord()
        if par >= 0:
            Vi = Vb[e, par]
            Ai = Ab[e, par]
        else:
            Ai = wp.spatial_vectord(zero, zero, zero, -g[0], -g[1], -g[2])
        if jt == 0:
            pd0 = v[e, va]
            pd1 = v[e, va + 1]
            pd2 = v[e, va + 2]
            w0 = v[e, va + 3]
            w1 = v[e, va + 4]
            w2 = v[e, va + 5]
            Ai = Ai + wp.spatial_vectord(zero, zero, zero, pd1 * w2 - pd2 * w1, pd2 * w0 - pd0 * w2,
                                         pd0 * w1 - pd1 * w0)
            for d in range(6):
                Vi = Vi + S[e, va + d] * v[e, va + d]
        else:
            if par >= 0:
                Ai = Ai + _mcross(Vb[e, par], S[e, va]) * v[e, va]
            Vi = Vi + S[e, va] * v[e, va]
        Vb[e, i] = Vi
        Ab[e, i] = Ai
        mi = mass[m, i]
        Rm = R[e, i]
        c = Rm * com[m, i] + Pp[e, i]
        Iw = Rm * inert[m, i] * wp.transpose(Rm)
        cx = c[0]
        cy = c[1]
        cz = c[2]
        I6 = wp.spatial_matrixd(
            Iw[0, 0] + mi * (cy * cy + cz * cz), Iw[0, 1] - mi * cx * cy, Iw[0, 2] - mi * cx * cz,
            zero, -mi * cz, mi * cy,
            Iw[1, 0] - mi * cx * cy, Iw[1, 1] + mi * (cx * cx + cz * cz), Iw[1, 2] - mi * cy * cz,
            mi * cz, zero, -mi * cx,
            Iw[2, 0] - mi * cx * cz, Iw[2, 1] - mi * cy * cz, Iw[2, 2] + mi * (cx * cx + cy * cy),
            -mi * cy, mi * cx, zero,
            zero, mi * cz, -mi * cy, mi, zero, zero,
            -mi * cz, zero, mi * cx, zero, mi, zero,
            mi * cy, -mi * cx, zero, zero, zero, mi)
        Ic[e, i] = I6
        hV = I6 * Vi
        f = I6 * Ai
        f = f + wp.spatial_vectord(
            Vi[1] * hV[2] - Vi[2] * hV[1] + Vi[4] * hV[5] - Vi[5] * hV[4],
            Vi[2] * hV[0] - Vi[0] * hV[2] + Vi[5] * hV[3] - Vi[3] * hV[5],
            Vi[0] * hV[1] - Vi[1] * hV[0] + Vi[3] * hV[4] - Vi[4] * hV[3],
            Vi[1] * hV[5] - Vi[2] * hV[4], Vi[2] * hV[3] - Vi[0] * hV[5], Vi[0] * hV[4] - Vi[1] * hV[3])
        X = xfrc[e, i]                                  # (force at the CoM, torque), the CPU layout
        f = f - wp.spatial_vectord(X[3] + cy * X[2] - cz * X[1], X[4] + cz * X[0] - cx * X[2],
                                   X[5] + cx * X[1] - cy * X[0], X[0], X[1], X[2])
        fb[e, i] = f
    # ---- backward pass: composite inertias and forces
    for ii in range(nb):
        i = nb - 1 - ii
        par = parent[m, i]
        if par >= 0:
            fb[e, par] = fb[e, par] + fb[e, i]
            Ic[e, par] = Ic[e, par] + Ic[e, i]
    # ---- C = S^T f, M = S^T Ic S over ancestor pairs
    for d in range(nv):
        b = dof_body[m, d]
        Sd = S[e, d]
        C[e, d] = wp.dot(Sd, fb[e, b])
        t6 = Ic[e, b] * Sd
        for d2 in range(nv):
            b2 = dof_body[m, d2]
            if anc[m, b, b2] != 0:
                s = wp.dot(S[e, d2], t6)
                Mm[e, d, d2] = s
                Mm[e, d2, d] = s
            elif anc[m, b2, b] == 0:
                Mm[e, d, d2] = zero
                Mm[e, d2, d] = zero


class WarpDynamics:
    """Device copy of a padded model table (kernel.ModelArrays) and per-env scratch; mass_matrix() runs the kernel."""

    def __init__(self, MA, E, device='cuda:0'):
        self.device = device
        self.E = E
        NB, NV = MA.parent.shape[1], MA.dof_body.shape[1]
        self.NB, self.NV = NB, NV
        A = lambda x, dt: wp.array(np.ascontiguousarray(x), dtype=dt, device=device)
        self.m = dict(nbs=A(MA.nb, wp.int32), nvs=A(MA.nv, wp.int32), parent=A(MA.parent, wp.int32),
                      jtype=A(MA.jtype, wp.int32), qadr=A(MA.qadr, wp.int32), vadr=A(MA.vadr, wp.int32),
                      jpos=A(MA.jpos, wp.vec3d), jrot=A(MA.jrot, wp.mat33d), jaxis=A(MA.jaxis, wp.vec3d),
                      mass=A(MA.mass, wp.float64), com=A(MA.com, wp.vec3d), inert=A(MA.inert, wp.mat33d),
                      dof_body=A(MA.dof_body, wp.int32), anc=A(MA.anc.astype(np.int32), wp.int32))
        z = lambda shape, dt: wp.zeros(shape, dtype=dt, device=device)
        self.s = dict(R=z((E, NB), wp.mat33d), Pp=z((E, NB), wp.vec3d), S=z((E, NV), wp.spatial_vectord),
                      Vb=z((E, NB), wp.spatial_vectord), Ab=z((E, NB), wp.spatial_vectord),
                      Ic=z((E, NB), wp.spatial_matrixd), fb=z((E, NB), wp.spatial_vectord),
                      Mm=z((E, NV, NV), wp.float64), C=z((E, NV), wp.float64))

    def mass_matrix(self, midx, q, v, grav, xfrc):
        d = self.device
        args = dict(self.m)
        args.update(midx=wp.array(np.asarray(midx, np.int32), dtype=wp.int32, device=d),
                    q=wp.array(np.ascontiguousarray(q, float), dtype=wp.float64, device=d),
                    v=wp.array(np.ascontiguousarray(v, float), dtype=wp.float64, device=d),
                    grav=wp.array(np.ascontiguousarray(grav, float), dtype=wp.vec3d, device=d),
                    xfrc=wp.array(np.ascontiguousarray(xfrc, float), dtype=wp.spatial_vectord, device=d))
        args.update(self.s)
        order = ['nbs', 'nvs', 'parent', 'jtype', 'qadr', 'vadr', 'jpos', 'jrot', 'jaxis', 'mass', 'com', 'inert',
                 'dof_body', 'anc', 'midx', 'q', 'v', 'grav', 'xfrc', 'R', 'Pp', 'S', 'Vb', 'Ab', 'Ic', 'fb', 'Mm',
                 'C']
        wp.launch(k_dynamics, dim=self.E, inputs=[args[k] for k in order], device=d)
        return self.s['Mm'].numpy(), self.s['C'].numpy()
