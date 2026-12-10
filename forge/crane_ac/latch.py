"""F-100 latch: face loads inside rigid groups, the low-passed break rule, and the docking state machine.

Face load (CRANE).  A welded latch lives inside a rigid group, so its load is not a constraint force of the solver;
it is recovered from the group's motion: the wrench the parent side exerts on the child side is
    W = sum over everything on the child side (inertial wrench - external wrench)
with the inertial wrench from the link accelerations of the step (vdot and the velocity-product terms), external =
gravity + the contact wrenches of the child side's geoms + applied link wrenches.  Expressed in the child's port frame
(x out of the child module): Fx tension (+) / compression (-), shear |(Fy, Fz)|, torsion Mx, bending |(My, Mz)|,
moments about the pad centre (catalogue moment reference).

Break rule (catalogue DockSpec): u = max(F_t/720 + M/25 + T/15, shear/400, compression/3000) on a first-order
low-pass of the wrench with time constant FACE_FILTER (30 ms); the latch breaks when u > 1.

Docking (capture -> latch -> load transfer, #17b):
    ARMED     -> CAPTURED when the ports are inside the acceptance zone (axial <= 6 mm, lateral <= 5 mm,
                 angle <= 5 deg) and the relative port speed is <= CAPTURE_VMAX
    CAPTURED  : four hook springs (on the 56 mm square) pull the faces together, each capped so the total draw-in
                force is <= 35 N (k = 35 N/mm total, critical damping on the approaching module's mass)
    CAPTURED  -> SEATED when |dp| <= 0.5 mm and angle <= 0.5 deg for SEAT_HOLD; the weld closes (load transfer:
                 the two groups merge, a recompile)
    CAPTURED  -> FAILED after SEAT_TIMEOUT
The state machine is engine-agnostic: it reads port poses and velocities and returns hook forces; each engine applies
them its own way (CRANE: link wrenches; MuJoCo: xfrc_applied).
"""
from __future__ import annotations

import math

import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.model import Assembly, Compiled, HINGE, _subspace, rot


# ---------------------------------------------------------------------------------------------------- face loads
def link_accels(comp: Compiled, q, v, vdot):
    """Per link: (R, p, V, A) with V, A the spatial velocity and acceleration (world-origin Plucker, ang/lin)."""
    S, lp = _subspace(comp, q)
    A_ = comp.arrays
    out = []
    Vs, As = [], []
    for i, L in enumerate(comp.links):
        va = A_['vadr'][0, i]
        par = L.parent
        V = Vs[par].copy() if par >= 0 else np.zeros(6)
        Acc = As[par].copy() if par >= 0 else np.zeros(6)
        if L.joint is None:
            pd, w = v[va:va + 3], v[va + 3:va + 6]
            Acc[3:] += np.cross(pd, w)
            nd = 6
        else:
            if par >= 0:
                Vp = Vs[par]
                s = S[va]
                Acc += np.concatenate([np.cross(Vp[:3], s[:3]), np.cross(Vp[:3], s[3:]) + np.cross(Vp[3:], s[:3])]) \
                    * v[va]
            nd = 1
        for d in range(va, va + nd):
            V += S[d] * v[d]
            Acc += S[d] * vdot[d]
        Vs.append(V)
        As.append(Acc)
        out.append((lp[i][0], lp[i][1], V, Acc))
    return out


def child_side(comp: Compiled, child):
    """Parts of child's rigid subtree (spanning tree of its group) and every link hanging below them."""
    pred = comp.pred
    parts = set()
    for nd in comp.link_of_part:
        x = nd
        while x is not None:
            if x == child:
                parts.add(nd)
                break
            x = pred.get(x)
    anc = comp.arrays['anc'][0]
    roots = [i for i, L in enumerate(comp.links) if L.parent_part in parts]
    links = {j for j in range(len(comp.links)) for r in roots if anc[j, r]}
    return parts, links


def face_load(comp: Compiled, asm: Assembly, q, v, vdot, gw, grav, port, xfrc=None):
    """(tension, shear, torsion, bending, F_port[3], M_port[3]) of the face at `port` = (module, port name), the
    module owning the port being the child side.  q, v: state at the start of the step; vdot, gw: from that step."""
    mn, pn = port
    prt = asm.modules[mn].ports[pn]
    child = (mn, prt.part)
    parts, links = child_side(comp, child)
    kin = link_accels(comp, q, v, vdot)
    g = np.asarray(grav, float)
    W = np.zeros(6)                                       # (torque about the world origin, force)

    def add_item(m, c, Iw, w, V, Acc):
        vc = V[3:] + np.cross(w, c)
        ac = Acc[3:] + np.cross(Acc[:3], c) + np.cross(w, vc)
        f = m * ac - m * g
        tq = Iw @ Acc[:3] + np.cross(w, Iw @ w)
        W[:3] += np.cross(c, f) + tq
        W[3:] += f
    for i, L in enumerate(comp.links):
        R, p, V, Acc = kin[i]
        w = V[:3]
        if i in links:
            c = R @ L.com + p
            add_item(L.mass, c, R @ L.inertia @ R.T, w, V, Acc)
            # joint armature (reflected rotor inertia) is not counted: the rotor's own momentum change is
            # armature / gear ratio (1/152 for the XM540-W150), and MuJoCo's subtree sensor leaves it out too
            if xfrc is not None:
                W[:3] -= np.cross(c, xfrc[i, :3]) + xfrc[i, 3:]
                W[3:] -= xfrc[i, :3]
            continue
        for (pm, pp, Rl, pl) in L.parts:
            if (pm, pp) not in parts:
                continue
            part = asm.modules[pm].part(pp)
            Rw = R @ Rl
            c = Rw @ np.asarray(part.com) + R @ pl + p
            add_item(part.mass, c, Rw @ part.inertia @ Rw.T, w, V, Acc)
    for k, nm in enumerate(comp.geom_names):
        gm, gp = nm.split('/')[:2]
        li = comp.link_of_part[(gm, gp)]
        if li in links or (gm, gp) in parts:
            W -= gw[k]
    # move to the port and express in the port frame
    lp = kin[comp.link_of_part[child]]
    Rl, pl = next((R_, p_) for (a, b, R_, p_) in comp.links[comp.link_of_part[child]].parts if (a, b) == child)
    Rpart, ppart = lp[0] @ Rl, lp[0] @ pl + lp[1]
    Rport = Rpart @ prt.rot
    pport = Rpart @ np.asarray(prt.pos) + ppart
    F = W[3:]
    M = W[:3] - np.cross(pport, F)
    Fp, Mp = Rport.T @ F, Rport.T @ M
    return Fp[0], math.hypot(Fp[1], Fp[2]), Mp[0], math.hypot(Mp[1], Mp[2]), Fp, Mp


def utilisation(tension, shear, torsion, bending):
    return max(max(tension, 0.0) / P.FACE_TENSION + abs(bending) / P.FACE_BENDING + abs(torsion) / P.FACE_TORSION,
               shear / P.FACE_SHEAR, max(-tension, 0.0) / 3000.0)


class LowPass:
    def __init__(self, tau=P.FACE_FILTER, dt=P.DT):
        self.a = dt / (tau + dt)
        self.y = None

    def __call__(self, x):
        x = np.asarray(x, float)
        self.y = x.copy() if self.y is None else self.y + self.a * (x - self.y)
        return self.y


class BreakMonitor:
    """Low-passes (F_port, M_port) and reports u and whether the face breaks."""

    def __init__(self, tau=P.FACE_FILTER, dt=P.DT):
        self.lp = LowPass(tau, dt)
        self.u = 0.0
        self.broken = False

    def update(self, Fp, Mp):
        y = self.lp(np.concatenate([Fp, Mp]))
        self.u = utilisation(y[0], math.hypot(y[1], y[2]), y[3], math.hypot(y[4], y[5]))
        self.broken = self.broken or self.u > 1.0
        return self.u


# ---------------------------------------------------------------------------------------------------- docking
ARMED, CAPTURED, SEATED, FAILED = 'armed', 'captured', 'seated', 'failed'
MATE = rot((0, 0, 1), np.pi)                             # port b's frame = port a's frame rotated 180 deg about z


def rot_angle(R):
    return math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))


class DockLatch:
    """Engine-agnostic docking state machine for port a (target) and port b (approaching module)."""

    def __init__(self, m_b, dt=P.DT):
        self.state = ARMED
        self.t_capture = None
        self.t_seat = None
        self.hold = 0.0
        self.dt = dt
        self.k = P.DRAWIN_K / 4
        self.c = 2 * P.DRAWIN_ZETA * math.sqrt(P.DRAWIN_K * m_b) / 4
        self.fcap = P.DRAWIN_F / 4
        h = P.HOOK_HALF
        self.hooks = [np.array([0.0, sy * h, sz * h]) for sy in (-1, 1) for sz in (-1, 1)]
        self.log = []

    def errors(self, Ra, pa, Rb, pb):
        d = pb - pa
        xa = Ra[:, 0]
        axial = float(np.dot(d, xa))
        lateral = float(np.linalg.norm(d - axial * xa))
        ang = rot_angle((Ra @ MATE).T @ Rb)
        return axial, lateral, ang, float(np.linalg.norm(d))

    def update(self, t, Ra, pa, Rb, pb, va_fn, vb_fn):
        """Port frames (world) of a and b; va_fn(x)/vb_fn(x) give the world velocity of a point fixed to a/b.
        Returns [(point, force on b)] hook forces (apply -force on a at the same point)."""
        axial, lateral, ang, dist = self.errors(Ra, pa, Rb, pb)
        forces = []
        if self.state == ARMED:
            vrel = float(np.linalg.norm(vb_fn(pb) - va_fn(pa)))
            if (abs(axial) <= P.TOL_AXIAL and lateral <= P.TOL_LATERAL and ang <= P.TOL_ANGLE
                    and vrel <= P.CAPTURE_VMAX):
                self.state = CAPTURED
                self.t_capture = t
                self.capture_err = (axial, lateral, ang)
        if self.state == CAPTURED:
            for h in self.hooks:
                xa = pa + Ra @ h
                xb = pb + Rb @ (MATE.T @ h)
                f = -self.k * (xb - xa) - self.c * (vb_fn(xb) - va_fn(xa))
                n = np.linalg.norm(f)
                if n > self.fcap:
                    f *= self.fcap / n
                forces.append((xb, f))
            if dist <= P.SEAT_TOL and ang <= P.SEAT_TOL_ANG:
                self.hold += self.dt
                if self.hold >= P.SEAT_HOLD - 1e-12:
                    self.state = SEATED
                    self.t_seat = t
            else:
                self.hold = 0.0
            if self.state == CAPTURED and t - self.t_capture > P.SEAT_TIMEOUT:
                self.state = FAILED
        self.log.append((t, axial, lateral, ang, self.state))
        return forces


def wrench_from_points(forces, c):
    """Sum of point forces as (force at c, torque about c)."""
    F = np.zeros(3)
    T = np.zeros(3)
    for x, f in forces:
        F += f
        T += np.cross(x - c, f)
    return F, T
