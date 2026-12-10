"""CRANE-AC step on the GPU (NVIDIA Warp): one thread per env runs the CPU kernel's step (forge.crane_ac.kernel.step_env)
for nstep steps inside one launch.

Same model table (kernel.ModelArrays, padded, a row per distinct assembly; envs pick a row through midx, so one
batch holds any mix of assemblies), same algorithm: fk, CRBA + RNEA, contacts (sphere / box corners / mecanum disk
with gap edges and rolling resistance against the ground; box-box with SAT and face clipping), joint actuators (velocity,
position, torque, DC gearmotor line), damping, limits, armature, linearly-implicit Newton passes with the TAMSI-style
limiter and the force-law convergence check, the contact report at the solved velocity, and the semi-implicit update.

Differences from the CPU kernel, by design:
  * J is never stored.  J v for a contact is the point velocity from link twists; J^T f is accumulated as link
    wrenches and pushed to the dofs by one backward pass; the rank-one terms J^T u u^T J touch only the dofs on the
    contact body's path to the root (an index list per contact).
  * Scratch lives in global memory per env (M, K: NV x NV; contact records: NC x a few vectors).
  * `real` is float32 (speed) or float64 (bitwise-comparable checks against the CPU kernel); build(real) makes the
    kernel for one precision.
"""

import numpy as np
import warp as wp

from forge.crane_ac import kernel as KC

wp.config.quiet = True
_CACHE = {}


def build(real):
    if real in _CACHE:
        return _CACHE[real]
    vec3 = wp.types.vector(3, real)
    vec6 = wp.types.vector(6, real)
    mat33 = wp.types.matrix((3, 3), real)
    mat66 = wp.types.matrix((6, 6), real)
    FREE, HINGE = 0, 1
    G_SPHERE, G_BOX, G_MECANUM = 0, 1, 2
    A_NONE, A_VEL, A_POS, A_MOTOR, A_DCM = 0, 1, 2, 3, 4
    MOD = 'crane_ac_step_' + real.__name__

    wp.set_module_options({'enable_backward': False}, module=wp.get_module(MOD))   # forward only: no adjoint code

    def _struct(c):
        return wp.struct(c, module=MOD)

    @_struct
    class Model:
        nb: wp.array(dtype=wp.int32)
        nv: wp.array(dtype=wp.int32)
        ng: wp.array(dtype=wp.int32)
        npair: wp.array(dtype=wp.int32)
        parent: wp.array2d(dtype=wp.int32)
        jtype: wp.array2d(dtype=wp.int32)
        qadr: wp.array2d(dtype=wp.int32)
        vadr: wp.array2d(dtype=wp.int32)
        anc: wp.array3d(dtype=wp.int32)
        jpos: wp.array2d(dtype=vec3)
        jrot: wp.array2d(dtype=mat33)
        jaxis: wp.array2d(dtype=vec3)
        mass: wp.array2d(dtype=real)
        com: wp.array2d(dtype=vec3)
        inert: wp.array2d(dtype=mat33)
        jdamp: wp.array2d(dtype=real)
        jarm: wp.array2d(dtype=real)
        jlo: wp.array2d(dtype=real)
        jhi: wp.array2d(dtype=real)
        jlim: wp.array2d(dtype=wp.int32)
        atype: wp.array2d(dtype=wp.int32)
        akp: wp.array2d(dtype=real)
        akv: wp.array2d(dtype=real)
        afmax: wp.array2d(dtype=real)
        gbody: wp.array2d(dtype=wp.int32)
        gtype: wp.array2d(dtype=wp.int32)
        gpos: wp.array2d(dtype=vec3)
        grot: wp.array2d(dtype=mat33)
        gsize: wp.array2d(dtype=vec3)
        gmu: wp.array2d(dtype=real)
        gmu2: wp.array2d(dtype=real)
        gground: wp.array2d(dtype=wp.int32)
        pair: wp.array3d(dtype=wp.int32)
        pmu: wp.array2d(dtype=real)
        dof_body: wp.array2d(dtype=wp.int32)
        gcrr: wp.array2d(dtype=real)
        gap: wp.array2d(dtype=real)

    @_struct
    class Solver:
        dt: real
        k: real
        c: real
        eps: real
        limk: real
        limc: real
        iters: wp.int32
        tol: real

    @_struct
    class Scratch:
        R: wp.array2d(dtype=mat33)
        P: wp.array2d(dtype=vec3)
        S: wp.array2d(dtype=vec6)
        Vb: wp.array2d(dtype=vec6)
        Ab: wp.array2d(dtype=vec6)
        Ic: wp.array2d(dtype=mat66)
        fb: wp.array2d(dtype=vec6)
        W: wp.array2d(dtype=vec6)            # link wrenches (contacts) / twists of dv
        T: wp.array2d(dtype=vec6)            # link twists at the current Newton iterate
        M: wp.array3d(dtype=real)
        K: wp.array3d(dtype=real)
        C: wp.array2d(dtype=real)
        F: wp.array2d(dtype=real)
        x: wp.array2d(dtype=real)
        v0: wp.array2d(dtype=real)
        vl: wp.array2d(dtype=real)
        wv: wp.array2d(dtype=real)
        idx: wp.array2d(dtype=wp.int32)
        poly: wp.array2d(dtype=vec3)
        poly2: wp.array2d(dtype=vec3)
        rx: wp.array2d(dtype=vec3)           # contact records
        rU: wp.array2d(dtype=mat33)          # rows: n, u1, u2
        rG: wp.array2d(dtype=vec3)
        rf: wp.array2d(dtype=vec3)
        rv: wp.array2d(dtype=vec3)
        rp: wp.array2d(dtype=vec3)           # mu, mu2, pen
        rb: wp.array3d(dtype=wp.int32)       # body1, body2 (-1), geom1, geom2 (-1), kind
        cnt: wp.array(dtype=wp.int32)

    vec4 = wp.types.vector(4, real)

    @_struct
    class Env:
        """Per-env terrain and measurement channels (rollout harness).  musurf[e] >= 0: contact mu of a ground geom =
        max(MU_MIN, musurf[e] + gmu) (gmu then holds the unit's tread offset); < 0: gmu itself.  gapx[e]: ground gap
        (x0, x1) (none if x1 <= x0).  elec[e, link] = (volt, kt, i_nl, 1/eta) of a DC gearmotor (kt = 0: no meter).
        energy[e] += electrical energy (J, no regeneration); tauabs[e, link] += |tau| dt; gwacc[e, g] = sum over the
        launch's steps of geom g's contact wrench (torque about the world origin, force)."""
        musurf: wp.array(dtype=real)
        gapx: wp.array2d(dtype=real)
        elec: wp.array2d(dtype=vec4)
        energy: wp.array(dtype=real)
        tauabs: wp.array2d(dtype=real)
        gwacc: wp.array2d(dtype=vec6)

    # ------------------------------------------------------------------------------------------- small math
    @wp.func(module=MOD)
    def axis_rot(ax: vec3, ang: real) -> mat33:
        c = wp.cos(ang)
        s = wp.sin(ang)
        t = real(1.0) - c
        x = ax[0]
        y = ax[1]
        z = ax[2]
        return mat33(c + x * x * t, x * y * t - z * s, x * z * t + y * s,
                     y * x * t + z * s, c + y * y * t, y * z * t - x * s,
                     z * x * t - y * s, z * y * t + x * s, c + z * z * t)

    @wp.func(module=MOD)
    def quat2mat(w: real, x: real, y: real, z: real) -> mat33:
        one = real(1.0)
        two = real(2.0)
        return mat33(one - two * (y * y + z * z), two * (x * y - z * w), two * (x * z + y * w),
                     two * (x * y + z * w), one - two * (x * x + z * z), two * (y * z - x * w),
                     two * (x * z - y * w), two * (y * z + x * w), one - two * (x * x + y * y))

    @wp.func(module=MOD)
    def mcross(V: vec6, X: vec6) -> vec6:
        return vec6(V[1] * X[2] - V[2] * X[1], V[2] * X[0] - V[0] * X[2], V[0] * X[1] - V[1] * X[0],
                    V[1] * X[5] - V[2] * X[4] + V[4] * X[2] - V[5] * X[1],
                    V[2] * X[3] - V[0] * X[5] + V[5] * X[0] - V[3] * X[2],
                    V[0] * X[4] - V[1] * X[3] + V[3] * X[1] - V[4] * X[0])

    @wp.func(module=MOD)
    def pvel(Tw: vec6, x: vec3) -> vec3:
        """Velocity of the point x moving with the twist Tw = (ang, lin at the origin)."""
        w = vec3(Tw[0], Tw[1], Tw[2])
        return vec3(Tw[3], Tw[4], Tw[5]) + wp.cross(w, x)

    @wp.func(module=MOD)
    def ddir(Sd: vec6, x: vec3, u: vec3) -> real:
        """u . (velocity of x per unit of the dof with subspace Sd)."""
        w = vec3(Sd[0], Sd[1], Sd[2])
        return wp.dot(u, vec3(Sd[3], Sd[4], Sd[5]) + wp.cross(w, x))

    # ------------------------------------------------------------------------------------------- kinematics/dynamics
    @wp.func(module=MOD)
    def fk_dyn(md: Model, m: int, e: int, q: wp.array2d(dtype=real), v: wp.array2d(dtype=real), g: vec3,
               xfrc: wp.array2d(dtype=vec6), sc: Scratch):
        nb = md.nb[m]
        nv = md.nv[m]
        zero = real(0.0)
        one = real(1.0)
        for i in range(nb):
            par = md.parent[m, i]
            jt = md.jtype[m, i]
            qa = md.qadr[m, i]
            va = md.vadr[m, i]
            if jt == FREE:
                qw = q[e, qa + 3]
                qx = q[e, qa + 4]
                qy = q[e, qa + 5]
                qz = q[e, qa + 6]
                nrm = wp.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
                sc.R[e, i] = quat2mat(qw / nrm, qx / nrm, qy / nrm, qz / nrm)
                p = vec3(q[e, qa], q[e, qa + 1], q[e, qa + 2])
                sc.P[e, i] = p
                sc.S[e, va] = vec6(zero, zero, zero, one, zero, zero)
                sc.S[e, va + 1] = vec6(zero, zero, zero, zero, one, zero)
                sc.S[e, va + 2] = vec6(zero, zero, zero, zero, zero, one)
                sc.S[e, va + 3] = vec6(one, zero, zero, zero, p[2], -p[1])
                sc.S[e, va + 4] = vec6(zero, one, zero, -p[2], zero, p[0])
                sc.S[e, va + 5] = vec6(zero, zero, one, p[1], -p[0], zero)
            else:
                Rj = md.jrot[m, i]
                o = md.jpos[m, i]
                if par >= 0:
                    Rj = sc.R[e, par] * md.jrot[m, i]
                    o = sc.P[e, par] + sc.R[e, par] * md.jpos[m, i]
                ax = Rj * md.jaxis[m, i]
                if jt == HINGE:
                    sc.R[e, i] = Rj * axis_rot(md.jaxis[m, i], q[e, qa])
                    sc.P[e, i] = o
                    t = wp.cross(o, ax)
                    sc.S[e, va] = vec6(ax[0], ax[1], ax[2], t[0], t[1], t[2])
                else:
                    sc.R[e, i] = Rj
                    sc.P[e, i] = o + ax * q[e, qa]
                    sc.S[e, va] = vec6(zero, zero, zero, ax[0], ax[1], ax[2])
        for i in range(nb):
            par = md.parent[m, i]
            va = md.vadr[m, i]
            jt = md.jtype[m, i]
            Vi = vec6()
            Ai = vec6()
            if par >= 0:
                Vi = sc.Vb[e, par]
                Ai = sc.Ab[e, par]
            else:
                Ai = vec6(zero, zero, zero, -g[0], -g[1], -g[2])
            if jt == FREE:
                pd0 = v[e, va]
                pd1 = v[e, va + 1]
                pd2 = v[e, va + 2]
                w0 = v[e, va + 3]
                w1 = v[e, va + 4]
                w2 = v[e, va + 5]
                Ai = Ai + vec6(zero, zero, zero, pd1 * w2 - pd2 * w1, pd2 * w0 - pd0 * w2, pd0 * w1 - pd1 * w0)
                for d in range(6):
                    Vi = Vi + sc.S[e, va + d] * v[e, va + d]
            else:
                if par >= 0:
                    Ai = Ai + mcross(sc.Vb[e, par], sc.S[e, va]) * v[e, va]
                Vi = Vi + sc.S[e, va] * v[e, va]
            sc.Vb[e, i] = Vi
            sc.Ab[e, i] = Ai
            mi = md.mass[m, i]
            Rm = sc.R[e, i]
            c = Rm * md.com[m, i] + sc.P[e, i]
            Iw = Rm * md.inert[m, i] * wp.transpose(Rm)
            cx = c[0]
            cy = c[1]
            cz = c[2]
            I6 = mat66(
                Iw[0, 0] + mi * (cy * cy + cz * cz), Iw[0, 1] - mi * cx * cy, Iw[0, 2] - mi * cx * cz,
                zero, -mi * cz, mi * cy,
                Iw[1, 0] - mi * cx * cy, Iw[1, 1] + mi * (cx * cx + cz * cz), Iw[1, 2] - mi * cy * cz,
                mi * cz, zero, -mi * cx,
                Iw[2, 0] - mi * cx * cz, Iw[2, 1] - mi * cy * cz, Iw[2, 2] + mi * (cx * cx + cy * cy),
                -mi * cy, mi * cx, zero,
                zero, mi * cz, -mi * cy, mi, zero, zero,
                -mi * cz, zero, mi * cx, zero, mi, zero,
                mi * cy, -mi * cx, zero, zero, zero, mi)
            sc.Ic[e, i] = I6
            hV = I6 * Vi
            f = I6 * Ai
            f = f + vec6(
                Vi[1] * hV[2] - Vi[2] * hV[1] + Vi[4] * hV[5] - Vi[5] * hV[4],
                Vi[2] * hV[0] - Vi[0] * hV[2] + Vi[5] * hV[3] - Vi[3] * hV[5],
                Vi[0] * hV[1] - Vi[1] * hV[0] + Vi[3] * hV[4] - Vi[4] * hV[3],
                Vi[1] * hV[5] - Vi[2] * hV[4], Vi[2] * hV[3] - Vi[0] * hV[5], Vi[0] * hV[4] - Vi[1] * hV[3])
            X = xfrc[e, i]
            f = f - vec6(X[3] + cy * X[2] - cz * X[1], X[4] + cz * X[0] - cx * X[2], X[5] + cx * X[1] - cy * X[0],
                         X[0], X[1], X[2])
            sc.fb[e, i] = f
        for ii in range(nb):
            i = nb - 1 - ii
            par = md.parent[m, i]
            if par >= 0:
                sc.fb[e, par] = sc.fb[e, par] + sc.fb[e, i]
                sc.Ic[e, par] = sc.Ic[e, par] + sc.Ic[e, i]
        for d in range(nv):
            b = md.dof_body[m, d]
            Sd = sc.S[e, d]
            sc.C[e, d] = wp.dot(Sd, sc.fb[e, b])
            t6 = sc.Ic[e, b] * Sd
            for d2 in range(nv):
                b2 = md.dof_body[m, d2]
                if md.anc[m, b, b2] != 0:
                    s = wp.dot(sc.S[e, d2], t6)
                    sc.M[e, d, d2] = s
                    sc.M[e, d2, d] = s
                elif md.anc[m, b2, b] == 0:
                    sc.M[e, d, d2] = zero
                    sc.M[e, d2, d] = zero

    @wp.func(module=MOD)
    def link_twists(md: Model, m: int, e: int, vv: wp.array2d(dtype=real), sc: Scratch, out: wp.array2d(dtype=vec6)):
        nb = md.nb[m]
        for i in range(nb):
            par = md.parent[m, i]
            va = md.vadr[m, i]
            Vi = vec6()
            if par >= 0:
                Vi = out[e, par]
            if md.jtype[m, i] == FREE:
                for d in range(6):
                    Vi = Vi + sc.S[e, va + d] * vv[e, va + d]
            else:
                Vi = Vi + sc.S[e, va] * vv[e, va]
            out[e, i] = Vi

    # ------------------------------------------------------------------------------------------- contacts
    @wp.func(module=MOD)
    def rank1(md: Model, m: int, e: int, b1: int, b2: int, x: vec3, u: vec3, gain: real, sc: Scratch):
        """K += dt gain (J^T u)(J^T u)^T over the dofs on b1's / b2's paths to the root."""
        nv = md.nv[m]
        nz = int(0)
        for d in range(nv):
            bd = md.dof_body[m, d]
            w = real(0.0)
            hit = int(0)
            if md.anc[m, b1, bd] != 0:
                w = w + ddir(sc.S[e, d], x, u)
                hit = 1
            if b2 >= 0:
                if md.anc[m, b2, bd] != 0:
                    w = w - ddir(sc.S[e, d], x, u)
                    hit = 1
            if hit != 0:
                sc.idx[e, nz] = d
                sc.wv[e, nz] = w
                nz += 1
        for a in range(nz):
            da = sc.idx[e, a]
            wa = gain * sc.wv[e, a]
            for bb in range(nz):
                db = sc.idx[e, bb]
                sc.K[e, da, db] = sc.K[e, da, db] + wa * sc.wv[e, bb]

    @wp.func(module=MOD)
    def add_contact(md: Model, m: int, e: int, sv: Solver, sc: Scratch, b1: int, b2: int, x: vec3, n: vec3,
                    pen: real, mu: real, mu2: real, kind: int, axt: vec3, gv: vec3, g1: int, g2: int) -> real:
        """One contact: force law at the current iterate, its wrench on the links, its rank-one derivative terms and
        its record.  Returns the normal force."""
        dt = sv.dt
        vr = pvel(sc.T[e, b1], x)
        if b2 >= 0:
            vr = vr - pvel(sc.T[e, b2], x)
        vn = wp.dot(vr, n)
        lam = sv.k * (pen - dt * vn) - sv.c * vn
        if lam <= real(0.0):
            return real(0.0)
        gn = sv.k * dt + sv.c
        vt = vr - vn * n
        f = lam * n
        u1 = vec3()
        u2 = vec3()
        g1v = real(0.0)
        g2v = real(0.0)
        rank1(md, m, e, b1, b2, x, n, dt * gn, sc)
        if kind == G_MECANUM:
            sa = wp.dot(vt, axt)
            sg = wp.dot(vt, gv)
            den = wp.sqrt(sa * sa + sv.eps * sv.eps)
            fa = -mu * lam * sa / den
            g1v = mu * lam * sv.eps * sv.eps / (den * den * den)
            g2v = mu2
            f = f + fa * axt - mu2 * sg * gv
            u1 = axt
            u2 = gv
            rank1(md, m, e, b1, b2, x, u1, dt * g1v, sc)
            if mu2 > real(0.0):
                rank1(md, m, e, b1, b2, x, u2, dt * g2v, sc)
        else:
            st = wp.length(vt)
            den = wp.sqrt(st * st + sv.eps * sv.eps)
            f = f - (mu * lam / den) * vt
            if st > real(1e-12):
                u1 = vt / st
            else:
                if wp.abs(n[0]) < real(0.9):
                    u1 = wp.normalize(vec3(real(0.0), n[2], -n[1]))
                else:
                    u1 = wp.normalize(vec3(-n[2], real(0.0), n[0]))
            g1v = mu * lam * sv.eps * sv.eps / (den * den * den)
            g2v = mu * lam / den
            u2 = wp.cross(n, u1)
            rank1(md, m, e, b1, b2, x, u1, dt * g1v, sc)
            rank1(md, m, e, b1, b2, x, u2, dt * g2v, sc)
        # wrench on the links (pushed to the dofs after all contacts)
        tq = wp.cross(x, f)
        sc.W[e, b1] = sc.W[e, b1] + vec6(tq[0], tq[1], tq[2], f[0], f[1], f[2])
        if b2 >= 0:
            sc.W[e, b2] = sc.W[e, b2] - vec6(tq[0], tq[1], tq[2], f[0], f[1], f[2])
        c = sc.cnt[e]
        ncap = sc.rx.shape[1]
        if c >= ncap:
            c = ncap - 1
        sc.rx[e, c] = x
        sc.rU[e, c] = mat33(n[0], n[1], n[2], u1[0], u1[1], u1[2], u2[0], u2[1], u2[2])
        sc.rG[e, c] = vec3(gn, g1v, g2v)
        sc.rf[e, c] = f
        sc.rv[e, c] = vr
        sc.rp[e, c] = vec3(mu, mu2, pen)
        sc.rb[e, c, 0] = b1
        sc.rb[e, c, 1] = b2
        sc.rb[e, c, 2] = g1
        sc.rb[e, c, 3] = g2
        sc.rb[e, c, 4] = kind
        if sc.cnt[e] < ncap:
            sc.cnt[e] = sc.cnt[e] + 1
        return lam

    @wp.func(module=MOD)
    def mec_contact(md: Model, m: int, e: int, sv: Solver, sc: Scratch, g: int, b: int, x: vec3, n: vec3, a: vec3,
                    pen: real, v: wp.array2d(dtype=real), mu: real):
        an = wp.dot(a, n)
        at = wp.normalize(a - an * n)
        fdir = wp.cross(at, n)
        sz = md.gsize[m, g]
        ca = wp.cos(sz[2])
        sa = wp.sin(sz[2]) * sz[1]
        axt = ca * at + sa * fdir
        gv = wp.cross(n, axt)
        lam = add_contact(md, m, e, sv, sc, b, -1, x, n, pen, mu, md.gmu2[m, g], G_MECANUM, axt, gv, g, -1)
        crr = md.gcrr[m, g]
        if crr > real(0.0) and lam > real(0.0) and md.jtype[m, b] == HINGE:
            d = md.vadr[m, b]
            rr = sz[0] - real(0.5) * pen
            epw = sv.eps / rr
            om = v[e, d]
            den = wp.sqrt(om * om + epw * epw)
            Tq = crr * lam * rr
            sc.F[e, d] = sc.F[e, d] - Tq * om / den
            sc.K[e, d, d] = sc.K[e, d, d] + sv.dt * Tq * epw * epw / (den * den * den)

    @wp.func(module=MOD)
    def contacts(md: Model, m: int, e: int, sv: Solver, sc: Scratch, v: wp.array2d(dtype=real), en: Env):
        nb = md.nb[m]
        ng = md.ng[m]
        zero = real(0.0)
        half = real(0.5)
        nz = vec3(zero, zero, real(1.0))
        gx0 = en.gapx[e, 0]
        gx1 = en.gapx[e, 1]
        ms = en.musurf[e]
        hasgap = gx0 < gx1
        sc.cnt[e] = 0
        for i in range(nb):
            sc.W[e, i] = vec6()
        for g in range(ng):
            if md.gground[m, g] == 0:
                continue
            b = md.gbody[m, g]
            gt = md.gtype[m, g]
            mu = md.gmu[m, g]
            if ms >= zero:
                mu = wp.max(real(0.05), ms + mu)
            mu2 = md.gmu2[m, g]
            Rg = sc.R[e, b] * md.grot[m, g]
            cg = sc.R[e, b] * md.gpos[m, g] + sc.P[e, b]
            sz = md.gsize[m, g]
            if gt == G_SPHERE:
                pen = sz[0] - cg[2]
                ingap = hasgap and cg[0] > gx0 and cg[0] < gx1
                if pen > zero and not ingap:
                    x = vec3(cg[0], cg[1], cg[2] - sz[0] + half * pen)
                    add_contact(md, m, e, sv, sc, b, -1, x, nz, pen, mu, mu2, G_SPHERE, vec3(), vec3(), g, -1)
            elif gt == G_BOX:
                for c8 in range(8):
                    sx = real(1.0)
                    sy = real(1.0)
                    sz_ = real(1.0)
                    if (c8 & 1) == 0:
                        sx = real(-1.0)
                    if (c8 & 2) == 0:
                        sy = real(-1.0)
                    if (c8 & 4) == 0:
                        sz_ = real(-1.0)
                    loc = md.gpos[m, g] + md.grot[m, g] * vec3(sx * sz[0], sy * sz[1], sz_ * sz[2])
                    x = sc.R[e, b] * loc + sc.P[e, b]
                    pen = -x[2]
                    ingap = hasgap and x[0] > gx0 and x[0] < gx1
                    if pen > zero and not ingap:
                        add_contact(md, m, e, sv, sc, b, -1, x, nz, pen, mu, mu2, G_BOX, vec3(), vec3(), g, -1)
            else:
                r = sz[0]
                a = vec3(Rg[0, 1], Rg[1, 1], Rg[2, 1])
                na = a[2]
                dvec = vec3(na * a[0], na * a[1], real(-1.0) + na * a[2])
                dn = wp.length(dvec)
                if dn < real(1e-6):
                    continue
                low = cg + (r / dn) * dvec
                if hasgap and low[0] > gx0 and low[0] < gx1:
                    if wp.abs(a[1]) < real(0.3):
                        continue
                    for k in range(2):
                        xe = gx0
                        if k == 1:
                            xe = gx1
                        ye = cg[1] - (a[0] * (xe - cg[0]) - a[2] * cg[2]) / a[1]
                        ev = vec3(xe, ye, zero)
                        rel = cg - ev
                        dd = wp.length(rel)
                        pen = r - dd
                        if pen > zero and dd > real(1e-9):
                            n2 = rel / dd
                            x = ev - half * pen * n2
                            mec_contact(md, m, e, sv, sc, g, b, x, n2, a, pen, v, mu)
                    continue
                pen = -low[2]
                if pen <= zero:
                    continue
                x = low - (half * pen / dn) * dvec
                mec_contact(md, m, e, sv, sc, g, b, x, nz, a, pen, v, mu)
        # box-box pairs: SAT over the 6 face normals, incident face clipped against the reference face
        for ip in range(md.npair[m]):
            g1 = md.pair[m, ip, 0]
            g2 = md.pair[m, ip, 1]
            mu = md.pmu[m, ip]
            b1 = md.gbody[m, g1]
            b2 = md.gbody[m, g2]
            Ra = sc.R[e, b1] * md.grot[m, g1]
            ca_ = sc.R[e, b1] * md.gpos[m, g1] + sc.P[e, b1]
            Rb = sc.R[e, b2] * md.grot[m, g2]
            cb_ = sc.R[e, b2] * md.gpos[m, g2] + sc.P[e, b2]
            ha = md.gsize[m, g1]
            hb = md.gsize[m, g2]
            best = real(1e30)
            bref = int(-1)
            bax = int(-1)
            for side in range(2):
                for k in range(3):
                    u = vec3(Ra[0, k], Ra[1, k], Ra[2, k])
                    if side == 1:
                        u = vec3(Rb[0, k], Rb[1, k], Rb[2, k])
                    ra = zero
                    rb = zero
                    for j in range(3):
                        ra = ra + wp.abs(wp.dot(u, vec3(Ra[0, j], Ra[1, j], Ra[2, j]))) * ha[j]
                        rb = rb + wp.abs(wp.dot(u, vec3(Rb[0, j], Rb[1, j], Rb[2, j]))) * hb[j]
                    ov = ra + rb - wp.abs(wp.dot(u, cb_ - ca_))
                    if ov < best:
                        best = ov
                        bref = side
                        bax = k
            if best <= zero:
                continue
            gr = g1
            gi = g2
            Rr = Ra
            cr = ca_
            hr = ha
            Ri = Rb
            ci = cb_
            hi = hb
            if bref == 1:
                gr = g2
                gi = g1
                Rr = Rb
                cr = cb_
                hr = hb
                Ri = Ra
                ci = ca_
                hi = ha
            br = md.gbody[m, gr]
            bi = md.gbody[m, gi]
            ur = vec3(Rr[0, bax], Rr[1, bax], Rr[2, bax])
            sgn = real(1.0)
            if wp.dot(ur, ci - cr) < zero:
                sgn = real(-1.0)
            n = sgn * ur
            jbest = int(0)
            dbest = real(-1.0)
            for j in range(3):
                dj = wp.abs(wp.dot(vec3(Ri[0, j], Ri[1, j], Ri[2, j]), n))
                if dj > dbest:
                    dbest = dj
                    jbest = j
            ub = vec3(Ri[0, jbest], Ri[1, jbest], Ri[2, jbest])
            sj = real(1.0)
            if wp.dot(ub, n) > zero:
                sj = real(-1.0)
            ja = (jbest + 1) % 3
            jb = (jbest + 2) % 3
            uA = vec3(Ri[0, ja], Ri[1, ja], Ri[2, ja])
            uB = vec3(Ri[0, jb], Ri[1, jb], Ri[2, jb])
            fc = ci + sj * hi[jbest] * ub
            sc.poly[e, 0] = fc - hi[ja] * uA - hi[jb] * uB
            sc.poly[e, 1] = fc + hi[ja] * uA - hi[jb] * uB
            sc.poly[e, 2] = fc + hi[ja] * uA + hi[jb] * uB
            sc.poly[e, 3] = fc - hi[ja] * uA + hi[jb] * uB
            npoly = int(4)
            for j in range(3):
                if j == bax:
                    continue
                uj = vec3(Rr[0, j], Rr[1, j], Rr[2, j])
                for s2 in range(2):
                    sdir = real(1.0)
                    if s2 == 0:
                        sdir = real(-1.0)
                    nout = int(0)
                    for c in range(npoly):
                        c2 = (c + 1) % npoly
                        pa = sc.poly[e, c]
                        pb = sc.poly[e, c2]
                        da = sdir * wp.dot(uj, pa - cr) - hr[j]
                        db = sdir * wp.dot(uj, pb - cr) - hr[j]
                        if da <= zero:
                            sc.poly2[e, nout] = pa
                            nout += 1
                        if (da <= zero) != (db <= zero):
                            tt = da / (da - db)
                            sc.poly2[e, nout] = pa + tt * (pb - pa)
                            nout += 1
                    npoly = nout
                    for c in range(npoly):
                        sc.poly[e, c] = sc.poly2[e, c]
            for c in range(npoly):
                pp = sc.poly[e, c]
                pen = hr[bax] - sgn * wp.dot(ur, pp - cr)
                if pen > zero:
                    x = pp - half * pen * n
                    add_contact(md, m, e, sv, sc, bi, br, x, n, pen, mu, zero, G_BOX, vec3(), vec3(), gi, gr)
        # J^T (contact forces): link wrenches summed over subtrees, then S_d . W
        for ii in range(nb):
            i = nb - 1 - ii
            par = md.parent[m, i]
            if par >= 0:
                sc.W[e, par] = sc.W[e, par] + sc.W[e, i]
        nv = md.nv[m]
        for d in range(nv):
            sc.F[e, d] = sc.F[e, d] + wp.dot(sc.S[e, d], sc.W[e, md.dof_body[m, d]])

    # ------------------------------------------------------------------------------------------- joints
    @wp.func(module=MOD)
    def joint_forces(md: Model, m: int, e: int, sv: Solver, sc: Scratch, q: wp.array2d(dtype=real),
                     v: wp.array2d(dtype=real), u: wp.array2d(dtype=real), act_on: wp.array2d(dtype=wp.int32)):
        dt = sv.dt
        for i in range(md.nb[m]):
            jt = md.jtype[m, i]
            if jt == FREE:
                continue
            d = md.vadr[m, i]
            qd = q[e, md.qadr[m, i]]
            vd = v[e, d]
            tau = real(0.0)
            der = real(0.0)
            at = md.atype[m, i]
            if at != A_NONE and act_on[e, i] != 0:
                fm = md.afmax[m, i]
                t = real(0.0)
                dd = real(0.0)
                if at == A_VEL:
                    t = md.akv[m, i] * (u[e, i] - vd)
                    dd = md.akv[m, i]
                elif at == A_POS:
                    t = md.akp[m, i] * (u[e, i] - qd) - md.akv[m, i] * vd
                    dd = md.akv[m, i] + dt * md.akp[m, i]
                elif at == A_DCM:
                    w0 = md.akv[m, i]
                    duty = u[e, i] / w0 + md.akp[m, i] * (u[e, i] - vd)
                    dd = fm / w0
                    if duty > real(1.0):
                        duty = real(1.0)
                    elif duty < real(-1.0):
                        duty = real(-1.0)
                    else:
                        dd = dd + fm * md.akp[m, i]
                    t = fm * (duty - vd / w0)
                else:
                    t = u[e, i]
                if t > fm:
                    t = fm
                    dd = real(0.0)
                elif t < -fm:
                    t = -fm
                    dd = real(0.0)
                tau = tau + t
                der = der + dd
            tau = tau - md.jdamp[m, i] * vd
            der = der + md.jdamp[m, i]
            if md.jlim[m, i] != 0:
                lo = md.jlo[m, i]
                hi = md.jhi[m, i]
                if qd < lo:
                    t = sv.limk * (lo - qd - dt * vd) - sv.limc * vd
                    if t > real(0.0):
                        tau = tau + t
                        der = der + sv.limk * dt + sv.limc
                elif qd > hi:
                    t = sv.limk * (hi - qd - dt * vd) - sv.limc * vd
                    if t < real(0.0):
                        tau = tau + t
                        der = der + sv.limk * dt + sv.limc
            sc.F[e, d] = sc.F[e, d] + tau
            sc.K[e, d, d] = sc.K[e, d, d] + dt * der

    # ------------------------------------------------------------------------------------------- solve
    @wp.func(module=MOD)
    def chol_solve(e: int, n: int, sc: Scratch):
        for j in range(n):
            s = sc.K[e, j, j]
            for k in range(j):
                s = s - sc.K[e, j, k] * sc.K[e, j, k]
            if s <= real(0.0):
                s = real(1e-12)
            dg = wp.sqrt(s)
            sc.K[e, j, j] = dg
            for i in range(j + 1, n):
                s2 = sc.K[e, i, j]
                for k in range(j):
                    s2 = s2 - sc.K[e, i, k] * sc.K[e, j, k]
                sc.K[e, i, j] = s2 / dg
        for i in range(n):
            s = sc.F[e, i]
            for k in range(i):
                s = s - sc.K[e, i, k] * sc.x[e, k]
            sc.x[e, i] = s / sc.K[e, i, i]
        for ii in range(n):
            i = n - 1 - ii
            s = sc.x[e, i]
            for k in range(i + 1, n):
                s = s - sc.K[e, k, i] * sc.x[e, k]
            sc.x[e, i] = s / sc.K[e, i, i]

    @wp.func(module=MOD)
    def law(vr: vec3, n: vec3, pen: real, mu: real, mu2: real, kind: int, ax: vec3, gv: vec3, sv: Solver) -> vec3:
        vn = wp.dot(vr, n)
        lam = sv.k * (pen - sv.dt * vn) - sv.c * vn
        if lam <= real(0.0):
            return vec3()
        vt = vr - vn * n
        f = lam * n
        if kind == G_MECANUM:
            sa = wp.dot(vt, ax)
            sg = wp.dot(vt, gv)
            f = f - (mu * lam * sa / wp.sqrt(sa * sa + sv.eps * sv.eps)) * ax - mu2 * sg * gv
        else:
            den = wp.sqrt(wp.dot(vt, vt) + sv.eps * sv.eps)
            f = f - (mu * lam / den) * vt
        return f

    @wp.func(module=MOD)
    def rec_jdv(e: int, c: int, sc: Scratch) -> vec3:
        """Relative point velocity of record c for the link twists of dv in sc.W."""
        x = sc.rx[e, c]
        jd = pvel(sc.W[e, sc.rb[e, c, 0]], x)
        b2 = sc.rb[e, c, 1]
        if b2 >= 0:
            jd = jd - pvel(sc.W[e, b2], x)
        return jd

    @wp.func(module=MOD)
    def lin_force(e: int, c: int, jd: vec3, sc: Scratch) -> vec3:
        U = sc.rU[e, c]
        G = sc.rG[e, c]
        f = sc.rf[e, c]
        for k in range(3):
            uk = vec3(U[k, 0], U[k, 1], U[k, 2])
            f = f - G[k] * wp.dot(uk, jd) * uk
        return f

    @wp.func(module=MOD)
    def newton_check(e: int, sv: Solver, sc: Scratch) -> wp.vec2:
        alpha = real(1.0)
        ok = int(1)
        eps = sv.eps
        for c in range(sc.cnt[e]):
            jd = rec_jdv(e, c, sc)
            U = sc.rU[e, c]
            n = vec3(U[0, 0], U[0, 1], U[0, 2])
            ax = vec3(U[1, 0], U[1, 1], U[1, 2])
            gv = vec3(U[2, 0], U[2, 1], U[2, 2])
            kind = sc.rb[e, c, 4]
            vr = sc.rv[e, c]
            vn = wp.dot(vr, n)
            dn = wp.dot(jd, n)
            t = vr - vn * n
            dl = jd - dn * n
            a0 = real(0.0)
            proj = real(0.0)
            if kind == G_MECANUM:
                s0 = wp.dot(t, ax)
                ds = wp.dot(dl, ax)
                a0 = wp.abs(s0)
                proj = s0 + ds
                if s0 < real(0.0):
                    proj = -(s0 + ds)
            else:
                a0 = wp.length(t)
                if a0 > real(0.0):
                    proj = wp.dot(t, t + dl) / a0
            if a0 > eps and proj < real(0.0):
                ac = (a0 - real(0.5) * eps) / (a0 - proj)
                if ac < alpha:
                    alpha = ac
            fl = lin_force(e, c, jd, sc)
            p = sc.rp[e, c]
            ft = law(vr + jd, n, p[2], p[0], p[1], kind, ax, gv, sv)
            lam = wp.dot(ft, n)
            if wp.length(fl - ft) > real(0.01) + sv.tol * lam:
                ok = 0
        if alpha < real(0.05):
            alpha = real(0.05)
        return wp.vec2(float(alpha), float(ok))

    @wp.func(module=MOD)
    def report(md: Model, m: int, e: int, sc: Scratch, gfn: wp.array2d(dtype=real), en: Env):
        for g in range(md.ng[m]):
            gfn[e, g] = real(0.0)
        for c in range(sc.cnt[e]):
            jd = rec_jdv(e, c, sc)
            f = lin_force(e, c, jd, sc)
            U = sc.rU[e, c]
            lam = wp.dot(f, vec3(U[0, 0], U[0, 1], U[0, 2]))
            if lam < real(0.0):
                continue
            g1 = sc.rb[e, c, 2]
            gfn[e, g1] = gfn[e, g1] + lam
            tq = wp.cross(sc.rx[e, c], f)
            w6 = vec6(tq[0], tq[1], tq[2], f[0], f[1], f[2])
            en.gwacc[e, g1] = en.gwacc[e, g1] + w6
            g2 = sc.rb[e, c, 3]
            if g2 >= 0:
                gfn[e, g2] = gfn[e, g2] + lam
                en.gwacc[e, g2] = en.gwacc[e, g2] - w6

    @wp.func(module=MOD)
    def integrate(md: Model, m: int, e: int, q: wp.array2d(dtype=real), v: wp.array2d(dtype=real), dt: real):
        for i in range(md.nb[m]):
            qa = md.qadr[m, i]
            va = md.vadr[m, i]
            if md.jtype[m, i] == FREE:
                for k in range(3):
                    q[e, qa + k] = q[e, qa + k] + dt * v[e, va + k]
                wx = v[e, va + 3] * dt
                wy = v[e, va + 4] * dt
                wz = v[e, va + 5] * dt
                th = wp.sqrt(wx * wx + wy * wy + wz * wz)
                dw = real(1.0)
                dx = real(0.5) * wx
                dy = real(0.5) * wy
                dz = real(0.5) * wz
                if th > real(1e-12):
                    s = wp.sin(real(0.5) * th) / th
                    dw = wp.cos(real(0.5) * th)
                    dx = wx * s
                    dy = wy * s
                    dz = wz * s
                qw = q[e, qa + 3]
                qx = q[e, qa + 4]
                qy = q[e, qa + 5]
                qz = q[e, qa + 6]
                nw = dw * qw - dx * qx - dy * qy - dz * qz
                nx = dw * qx + dx * qw + dy * qz - dz * qy
                ny = dw * qy - dx * qz + dy * qw + dz * qx
                nzq = dw * qz + dx * qy - dy * qx + dz * qw
                nn = wp.sqrt(nw * nw + nx * nx + ny * ny + nzq * nzq)
                q[e, qa + 3] = nw / nn
                q[e, qa + 4] = nx / nn
                q[e, qa + 5] = ny / nn
                q[e, qa + 6] = nzq / nn
            else:
                q[e, qa] = q[e, qa] + dt * v[e, va]

    @wp.func(module=MOD)
    def meter(md: Model, m: int, e: int, v: wp.array2d(dtype=real), u: wp.array2d(dtype=real),
              act_on: wp.array2d(dtype=wp.int32), en: Env, dt: real):
        """Electrical energy of the DC gearmotors at the solved velocity: duty d of the speed loop, torque on the line,
        armature current i = tau / kt + i_nl sgn(d), supply power V d i (H-bridge average), none regenerated."""
        for i in range(md.nb[m]):
            if md.atype[m, i] != A_DCM or act_on[e, i] == 0:
                continue
            el = en.elec[e, i]
            if el[1] <= real(0.0):
                continue
            d = md.vadr[m, i]
            vd = v[e, d]
            fm = md.afmax[m, i]
            w0 = md.akv[m, i]
            duty = wp.clamp(u[e, i] / w0 + md.akp[m, i] * (u[e, i] - vd), real(-1.0), real(1.0))
            tau = wp.clamp(fm * (duty - vd / w0), -fm, fm)
            sg = real(0.0)
            if duty > real(0.0):
                sg = real(1.0)
            elif duty < real(0.0):
                sg = real(-1.0)
            cur = tau / el[1] + el[2] * sg
            p = el[0] * duty * cur
            if p > real(0.0):
                en.energy[e] = en.energy[e] + p * el[3] * dt
            en.tauabs[e, i] = en.tauabs[e, i] + wp.abs(tau) * dt

    # ------------------------------------------------------------------------------------------- rollout
    @wp.kernel(module=MOD)
    def k_rollout(md: Model, sv: Solver, sc: Scratch, midx: wp.array(dtype=wp.int32), q: wp.array2d(dtype=real),
                  v: wp.array2d(dtype=real), ctrl: wp.array2d(dtype=real), act_on: wp.array2d(dtype=wp.int32),
                  grav: wp.array(dtype=vec3), xfrc: wp.array2d(dtype=vec6), gfn: wp.array2d(dtype=real),
                  vdot: wp.array2d(dtype=real), nstep: int, active: wp.array(dtype=wp.int32), en: Env):
        e = wp.tid()
        if active[e] == 0:
            return
        m = midx[e]
        nv = md.nv[m]
        dt = sv.dt
        for g in range(md.ng[m]):
            en.gwacc[e, g] = vec6()
        for step in range(nstep):
            fk_dyn(md, m, e, q, v, grav[e], xfrc, sc)
            for i in range(md.nb[m]):
                if md.jtype[m, i] != FREE:
                    d = md.vadr[m, i]
                    sc.M[e, d, d] = sc.M[e, d, d] + md.jarm[m, i]
            for d in range(nv):
                sc.v0[e, d] = v[e, d]
            for it in range(sv.iters):
                for a in range(nv):
                    sc.F[e, a] = real(0.0)
                    sc.vl[e, a] = v[e, a]
                    for b in range(nv):
                        sc.K[e, a, b] = sc.M[e, a, b]
                link_twists(md, m, e, v, sc, sc.T)
                contacts(md, m, e, sv, sc, v, en)
                joint_forces(md, m, e, sv, sc, q, v, ctrl, act_on)
                for a in range(nv):
                    s = real(0.0)
                    for b in range(nv):
                        s = s + sc.M[e, a, b] * (v[e, b] - sc.v0[e, b])
                    sc.F[e, a] = dt * (sc.F[e, a] - sc.C[e, a]) - s
                chol_solve(e, nv, sc)
                link_twists(md, m, e, sc.x, sc, sc.W)
                res = newton_check(e, sv, sc)
                alpha = real(res[0])
                if it == sv.iters - 1:
                    alpha = real(1.0)
                for d in range(nv):
                    v[e, d] = v[e, d] + alpha * sc.x[e, d]
                if alpha == real(1.0) and res[1] > 0.5:
                    break
            for d in range(nv):
                vdot[e, d] = (v[e, d] - sc.v0[e, d]) / dt
                sc.x[e, d] = v[e, d] - sc.vl[e, d]
            link_twists(md, m, e, sc.x, sc, sc.W)
            report(md, m, e, sc, gfn, en)
            meter(md, m, e, v, ctrl, act_on, en, dt)
            integrate(md, m, e, q, v, dt)

    out = dict(Model=Model, Solver=Solver, Scratch=Scratch, Env=Env, k_rollout=k_rollout, vec3=vec3, vec4=vec4,
               vec6=vec6, mat33=mat33, mat66=mat66)
    _CACHE[real] = out
    return out


class GpuBatch:
    """Batch-compatible front end on the GPU: same model table as engine.Batch, envs choose rows through midx.

        b = GpuBatch([comp_a, comp_b], E=4096, midx=..., real=wp.float32)
        b.ctrl[...] = ...; b.push(); b.step(500); b.pull()      # push() uploads the whole host state
        b.ctrl[...] = ...; b.push_ctrl(); b.step(10)             # commands only, device state kept
        b.recompile(e, comp, q, v)                               # merge / split of env e between launches

    float32 note: poses are absolute (world-origin Plucker coordinates, as the CPU kernel), so float32 position
    resolution is ~1e-7 |p|; tens of metres from the origin are fine, re-centre long missions.
    """

    def __init__(self, comps, E=1, midx=None, real=wp.float32, device='cuda:0', NB=None, NV=None, NG=None,
                 NP=None, **solver_kw):
        from forge.crane_ac import engine as En
        from forge.crane_ac.model import pad_arrays
        self.K = build(real)
        self.real = real
        self.np_real = np.float32 if real == wp.float32 else np.float64
        self.device = device
        self.comps = list(comps)
        self.MAh = pad_arrays([c.arrays for c in self.comps], NB, NV, NG, NP)
        self.NB, self.NV = self.MAh.parent.shape[1], self.MAh.dof_body.shape[1]
        self.NG, self.NP = self.MAh.gbody.shape[1], self.MAh.pair.shape[1]
        self.NQ = self.NV + self.NB
        self.NC = 8 * self.NG + 16 * self.NP + 1
        self.E = E
        self.midx = np.zeros(E, np.int32) if midx is None else np.asarray(midx, np.int32)
        sv = En.solver(**solver_kw)
        S = self.K['Solver']()
        S.dt, S.k, S.c, S.eps, S.limk, S.limc, S.iters, S.tol = sv.dt, sv.k, sv.c, sv.eps, sv.limk, sv.limc, sv.iters, \
            sv.tol
        self.sv = S
        self.dt = sv.dt
        self.q = np.zeros((E, self.NQ))
        self.v = np.zeros((E, self.NV))
        for e in range(E):
            c = self.comps[self.midx[e]]
            self.q[e, :c.nq] = c.q0
        self.ctrl = np.zeros((E, self.NB))
        self.act_on = np.ones((E, self.NB), np.int32)
        self.grav = np.tile([0.0, 0.0, -9.81], (E, 1))
        self.xfrc = np.zeros((E, self.NB, 6))
        self.gfn = np.zeros((E, self.NG))
        self.active = np.ones(E, np.int32)
        self.musurf = -np.ones(E)                     # < 0: the rows' own mu
        self.gapx = np.array(self.MAh.gap[self.midx], float).reshape(E, 2)
        self.elec = np.zeros((E, self.NB, 4))
        self.energy = np.zeros(E)
        self.tauabs = np.zeros((E, self.NB))
        self.time = 0.0
        self._model()
        self._scratch()
        self.push()

    def _model(self):
        A, r, d = self.MAh, self.real, self.device
        K = self.K
        md = K['Model']()
        f = lambda x, dt: wp.array(np.ascontiguousarray(x), dtype=dt, device=d)
        R = self.np_real
        for name in ('nb', 'nv', 'ng', 'npair'):
            setattr(md, name, f(getattr(A, name).astype(np.int32), wp.int32))
        for name in ('parent', 'jtype', 'qadr', 'vadr', 'jlim', 'atype', 'gbody', 'gtype', 'gground', 'dof_body'):
            setattr(md, name, f(getattr(A, name).astype(np.int32), wp.int32))
        md.anc = f(A.anc.astype(np.int32), wp.int32)
        md.pair = f(A.pair.astype(np.int32), wp.int32)
        for name in ('jpos', 'jaxis', 'com', 'gpos', 'gsize'):
            setattr(md, name, f(getattr(A, name).astype(R), K['vec3']))
        for name in ('jrot', 'inert', 'grot'):
            setattr(md, name, f(getattr(A, name).astype(R), K['mat33']))
        for name in ('mass', 'jdamp', 'jarm', 'jlo', 'jhi', 'akp', 'akv', 'afmax', 'gmu', 'gmu2', 'pmu', 'gcrr', 'gap'):
            setattr(md, name, f(getattr(A, name).astype(R), r))
        self.md = md

    def _scratch(self):
        K, E, d, r = self.K, self.E, self.device, self.real
        z = lambda shape, dt: wp.zeros(shape, dtype=dt, device=d)
        sc = K['Scratch']()
        NB, NV, NC = self.NB, self.NV, self.NC
        sc.R, sc.P = z((E, NB), K['mat33']), z((E, NB), K['vec3'])
        sc.S = z((E, NV), K['vec6'])
        for nm in ('Vb', 'Ab', 'fb', 'W', 'T'):
            setattr(sc, nm, z((E, NB), K['vec6']))
        sc.Ic = z((E, NB), K['mat66'])
        sc.M, sc.K = z((E, NV, NV), r), z((E, NV, NV), r)
        for nm in ('C', 'F', 'x', 'v0', 'vl', 'wv'):
            setattr(sc, nm, z((E, NV), r))
        sc.idx = z((E, NV), wp.int32)
        sc.poly, sc.poly2 = z((E, 16), K['vec3']), z((E, 16), K['vec3'])
        for nm in ('rx', 'rG', 'rf', 'rv', 'rp'):
            setattr(sc, nm, z((E, NC), K['vec3']))
        sc.rU = z((E, NC), K['mat33'])
        sc.rb = z((E, NC, 5), wp.int32)
        sc.cnt = z(E, wp.int32)
        self.sc = sc
        self.d_vdot = z((E, NV), r)

    def push(self):
        R, d, K = self.np_real, self.device, self.K
        f = lambda x, dt: wp.array(np.ascontiguousarray(x), dtype=dt, device=d)
        self.d_midx = f(self.midx, wp.int32)
        self.d_q = f(self.q.astype(R), self.real)
        self.d_v = f(self.v.astype(R), self.real)
        self.d_ctrl = f(self.ctrl.astype(R), self.real)
        self.d_act = f(self.act_on, wp.int32)
        self.d_grav = f(self.grav.astype(R), K['vec3'])
        self.d_xfrc = f(self.xfrc.astype(R), K['vec6'])
        self.d_gfn = f(self.gfn.astype(R), self.real)
        self.d_active = f(self.active, wp.int32)
        en = K['Env']()
        en.musurf = f(self.musurf.astype(R), self.real)
        en.gapx = f(self.gapx.astype(R), self.real)
        en.elec = f(self.elec.astype(R), K['vec4'])
        en.energy = f(self.energy.astype(R), self.real)
        en.tauabs = f(self.tauabs.astype(R), self.real)
        en.gwacc = wp.zeros((self.E, self.NG), dtype=K['vec6'], device=d)
        self.en = en

    def push_env(self):
        """Upload terrain (grav, musurf, gapx) and the active mask into the existing device arrays."""
        R = self.np_real
        self.d_grav.assign(self.grav.astype(R))
        self.en.musurf.assign(self.musurf.astype(R))
        self.en.gapx.assign(self.gapx.astype(R))
        self.d_active.assign(np.ascontiguousarray(self.active, np.int32))

    def pull_meters(self):
        """(energy [E] J, tauabs [E, NB] N m s, gwacc [E, NG, 6] summed over the last launch's steps)."""
        self.energy = self.en.energy.numpy().astype(float)
        self.tauabs = self.en.tauabs.numpy().astype(float)
        return self.energy, self.tauabs, self.en.gwacc.numpy().astype(float)

    def push_ctrl(self):
        """Upload only the commands (ctrl, act_on, xfrc) into the existing device arrays: the device state stays."""
        R = self.np_real
        self.d_ctrl.assign(self.ctrl.astype(R))
        self.d_act.assign(np.ascontiguousarray(self.act_on, np.int32))
        self.d_xfrc.assign(self.xfrc.astype(R))

    def pull(self):
        self.q = self.d_q.numpy().astype(float)
        self.v = self.d_v.numpy().astype(float)
        self.gfn = self.d_gfn.numpy().astype(float)
        self.energy = self.en.energy.numpy().astype(float)
        self.tauabs = self.en.tauabs.numpy().astype(float)
        return self

    def launch(self, n):
        wp.launch(self.K['k_rollout'], dim=self.E,
                  inputs=[self.md, self.sv, self.sc, self.d_midx, self.d_q, self.d_v, self.d_ctrl, self.d_act,
                          self.d_grav, self.d_xfrc, self.d_gfn, self.d_vdot, int(n), self.d_active, self.en],
                  device=self.device)
        self.time += n * self.dt

    def step(self, n=1, sync=True):
        self.launch(n)
        if sync:
            wp.synchronize_device(self.device)

    def recompile(self, e, comp, q, v, row=None, pull=True):
        """Merge / split of env e between launches, as engine.Batch.recompile: env e points at a model row holding
        comp (appended, or overwriting `row`) with the transferred state (q, v); every other env keeps its row and
        state.  Several events: recompile_many([(e, comp, q, v), ...]) (one device round trip)."""
        self.recompile_many([(e, comp, q, v, row)], pull=pull)

    def recompile_many(self, events, pull=True):
        from forge.crane_ac.model import pad_arrays, set_row
        if pull:
            self.pull()
        grow = False
        for ev in events:
            e, comp, q, v = ev[:4]
            row = ev[4] if len(ev) > 4 else None
            if row is None:
                self.comps.append(comp)
                row = len(self.comps) - 1
                grow = True
            else:
                self.comps[row] = comp
                if not grow:
                    set_row(self.MAh, row, comp.arrays)
            self.midx[e] = row
            self.q[e] = 0
            self.v[e] = 0
            self.q[e, :comp.nq] = q
            self.v[e, :comp.nv] = v
            self.ctrl[e] = 0
            self.act_on[e] = 1
            self.xfrc[e] = 0
            self.gapx[e] = comp.arrays['gap'][0]
        if grow:
            self.MAh = pad_arrays([c.arrays for c in self.comps], self.NB, self.NV, self.NG, self.NP)
        self._model()
        self.push()
