"""F-100 connector loads and the break rule (P3 s2.2), co-designed with how a connection is represented.

Wrench source: the force/torque sensor pair at the child port site of every tree mate (exact reaction of a rigid
connection, already in the connector frame: x = face normal, so Fx is tension/compression, Fy/Fz shear, Tx torsion,
Ty/Tz bending). Weld-held connections (loops, latch draw-in) are read from the equality's efc rows instead.
The rule acts on a low-pass filtered wrench, armed only after latching completes, so neither a solver spike nor the
latch draw-in can trip it; sustained overload deletes the mate and the distal subtree separates."""
from __future__ import annotations
from dataclasses import dataclass
import weakref
import numpy as np
import mujoco
from forge.analytic.params import P3, Params


def face_loads(w):
    """(tension, compression, shear, torsion, bending) from a connector-frame wrench [Fx Fy Fz Tx Ty Tz].
    Sign: the sensor reports the force the child exerts on the parent through a site whose x points out of the
    child, so a child being pulled away from the parent (tension) reads Fx > 0. Checked in tests."""
    fx = w[..., 0]
    return (np.clip(fx, 0, None), np.clip(-fx, 0, None), np.hypot(w[..., 1], w[..., 2]), np.abs(w[..., 3]),
            np.hypot(w[..., 4], w[..., 5]))


def utilisation(w, P: Params = P3, bend=None):
    """max of the P3 interaction F_t/720 + M/25 + T/15, shear/400 and compression/3000; > 1 means overload."""
    ten, comp, sh, tor, ben = face_loads(w)
    lim_m = P.CONN_M if bend is None else np.minimum(P.CONN_M, bend)
    return np.maximum.reduce([ten / P.CONN_AX + ben / lim_m + tor / P.CONN_T, sh / P.CONN_SH, comp / P.CONN_C])


def mate_wrenches(c, d):
    """dict Mate.key() -> 6-vector, for every sensor-instrumented mate."""
    return {k: np.r_[d.sensordata[r['f']:r['f'] + 3], d.sensordata[r['t']:r['t'] + 3]] for k, r in c.mates.items()}


def weld_wrench(m, d, eq_id, site_id):
    """Wrench carried by an active weld, expressed in the frame of `site_id` (its site1), from the efc rows.
    The rotational rows are in quaternion-derivative units: torque = 0.5 x row force x torquescale (calibrated
    against a cantilever in S0 e: without the 0.5 the bending moment reads exactly 2x)."""
    rows = np.where((d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY) & (d.efc_id == eq_id))[0]
    if len(rows) < 6:
        return np.zeros(6)
    f = d.efc_force[rows]
    R = d.site_xmat[site_id].reshape(3, 3)
    ts = m.eq_data[eq_id, 10]
    return np.r_[R.T @ f[:3], 0.5 * (R.T @ f[3:6]) * ts]


def loop_sites(c):
    """Mate.key() of every loop-closing weld -> (equality id, site1 id, bending rating)."""
    out = {}
    for key, name in c.loops.items():
        _, sa, sb = name.split('|')
        (ua, pa), (ub, pb) = sa.split(':'), sb.split(':')
        bend = min(c.spec(ua).port(pa).bend or 1e9, c.spec(ub).port(pb).bend or 1e9)
        out[key] = (c.model.equality(name).id, c.model.site(sa).id, bend)
    return out


def loop_wrenches(c, d):
    """dict Mate.key() -> connector-frame 6-vector carried by every loop-closing weld (same convention as mate_wrenches)."""
    return {k: weld_wrench(c.model, d, e, s) for k, (e, s, _) in loop_sites(c).items()}


@dataclass
class BreakRule:
    tau: float = 0.02        # low-pass time constant on the wrench [s]
    arm_delay: float = 0.10  # no break evaluation for this long after a mate is created [s]
    strength: float = 1.0    # per-face strength factor (unit variance, wear)


def break_rule(c):
    """Break rule of the catalogue the scene was compiled from (v1: 30 ms low-pass, DockSpec.break_filter_s)."""
    from .spec import latch_spec
    return BreakRule(tau=latch_spec(1 if c.v1 else 0).break_tau)


class BreakMonitor:
    """Per-step: filter every mate wrench, report mates whose filtered utilisation exceeds 1.
    The wrench is read at the child port site = the pad centre in the face frame (catalogue v1 moment reference);
    bending is the vector sum of the two in-plane axes (face_loads)."""

    def __init__(self, c, rule: BreakRule = None, P: Params = P3, t0=None, strength=None):
        rule = break_rule(c) if rule is None else rule
        self.c, self.rule, self.P = c, rule, P
        self.keys = list(c.mates) + list(c.loops)       # loop-closing welds break by the same rule as tree mates
        self.nt = len(c.mates)
        self.adr = np.array([[c.mates[k]['f'], c.mates[k]['t']] for k in c.mates], int).reshape(-1, 2)
        self.loop = loop_sites(c)
        self.bend = np.array([c.mates[k]['bend'] for k in c.mates] + [self.loop[k][2] for k in c.loops])
        self.filt = np.zeros((len(self.keys), 6))
        self.born = dict(t0 or {})               # key -> creation time; absent = armed from the start
        self.strength = np.array([(strength or {}).get(k, rule.strength) for k in self.keys])
        self.peak_raw = np.zeros(len(self.keys)); self.peak_filt = np.zeros(len(self.keys))
        self.u = np.zeros(len(self.keys))

    def wrenches(self, d):
        sd = d.sensordata
        w = np.zeros((len(self.keys), 6))
        if self.nt:
            w[:self.nt] = np.concatenate([sd[self.adr[:, :1] + np.arange(3)], sd[self.adr[:, 1:] + np.arange(3)]], 1)
        for i, k in enumerate(self.keys[self.nt:]):
            w[self.nt + i] = weld_wrench(self.c.model, d, self.loop[k][0], self.loop[k][1])
        return w

    def step(self, d):
        if not self.keys:
            return []
        w = self.wrenches(d)
        a = self.c.model.opt.timestep / (self.rule.tau + self.c.model.opt.timestep)
        self.filt += a * (w - self.filt)
        u_raw = utilisation(w, self.P, self.bend) / self.strength
        u = self.u = utilisation(self.filt, self.P, self.bend) / self.strength
        self.peak_raw = np.maximum(self.peak_raw, u_raw); self.peak_filt = np.maximum(self.peak_filt, u)
        out = []
        for i in np.where(u > 1.0)[0]:
            if d.time - self.born.get(self.keys[i], -1e9) >= self.rule.arm_delay:
                out.append(self.keys[i])
        return out


DAMPER_BOUND = True      # False: the S3 draw-in damper without its bound (ablation only; SIM-D T7)
_LIVE = weakref.WeakSet()       # latches that have stepped: the episode ledger subtracts their wrench (`_x`)


def live_latches(d):
    """Latches whose draw-in wrench is in d.xfrc_applied right now."""
    return [L for L in _LIVE if getattr(L, '_d', None) is d and L._x.any()]


class Latch:
    """Capture -> force-limited draw-in -> seat, between port (a, pa) and port (b, pb) of two separate bodies.

    The hooks pull the two port frames together with a saturating spring-damper wrench (LatchSpec.draw_force /
    draw_torque), applied equal and opposite at the port, so closing a latch can never do more work than
    draw_force * distance and cannot fling a distal chain (the 'latch snap' exploit). The connection becomes rigid
    (recompile, forge.sim.topology) only once the residual is inside the seat tolerance, so the pose discontinuity
    at the merge is <= seat_lat. `work` accumulates the energy the latch put in, to be charged to the pack."""

    def __new__(cls, c, a, pa, b, pb, roll=0, spec=None):
        from .spec import DockLatch
        if cls is Latch and (isinstance(spec, DockLatch) or (spec is None and (c.spec(a).v or c.spec(b).v))):
            return super().__new__(LatchV1)        # catalogue v1 modules latch by the v1 rule
        return super().__new__(cls)

    def __init__(self, c, a, pa, b, pb, roll=0, spec=None):
        from .spec import LatchSpec
        self.c, self.sp = c, spec or LatchSpec()
        assert 'F100' in (c.spec(a).port(pa).kind, c.spec(b).port(pb).kind), 'a blank cannot latch a blank'
        m = c.model
        self.s1, self.s2 = m.site(f'{a}:{pa}').id, m.site(f'{b}:{pb}~{roll}').id
        self.b1, self.b2 = m.site_bodyid[self.s1], m.site_bodyid[self.s2]
        self.mate = (a, pa, b, pb, roll)
        self.wn = 2 * np.pi * getattr(self.sp, 'draw_hz', 8.0)
        self.Lam = None
        self.t0, self.work, self.state, self.peak_f = None, 0.0, 'idle', 0.0
        self.work_net, self._last = 0.0, None
        self._x = np.zeros((m.nbody, 6))

    def error(self, d):
        """(dp world, rotation vector world, relative lin vel, relative ang vel) of mate frame 2 w.r.t. port 1."""
        m = self.c.model
        dp = d.site_xpos[self.s2] - d.site_xpos[self.s1]
        q1, q2, qe = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(q1, d.site_xmat[self.s1]); mujoco.mju_mat2Quat(q2, d.site_xmat[self.s2])
        mujoco.mju_negQuat(qe, q1); mujoco.mju_mulQuat(qe, q2, qe)
        rv = np.zeros(3); mujoco.mju_quat2Vel(rv, qe, 1.0)
        v1, v2 = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.s1, v1, 0)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.s2, v2, 0)
        return dp, rv, v2[3:] - v1[3:], v2[:3] - v1[:3]

    def _op_inertia(self, d):
        """6x6 apparent inertia of the relative port motion, so the draw-in stage is a critically damped
        draw_hz closure for any pair of bodies (a free beam or an arm-held part) until its force cap binds."""
        m = self.c.model
        J = np.zeros((6, m.nv)); jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for s_, sg in ((self.s2, 1.0), (self.s1, -1.0)):
            mujoco.mj_jacSite(m, d, jp, jr, s_)
            J[:3] += sg * jp; J[3:] += sg * jr
        MiJt = np.zeros((6, m.nv))
        mujoco.mj_solveM(m, d, MiJt, J)
        A = J @ MiJt.T
        return np.linalg.pinv(A + 1e-9 * np.eye(6), rcond=1e-8)

    def _port_mobility(self, d):
        """6x6 mobility A = J M^-1 J^T of the relative motion of the two port frames ([lin; ang], world axes)."""
        m = self.c.model
        J = np.zeros((6, m.nv)); jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for s_, sg in ((self.s2, 1.0), (self.s1, -1.0)):
            mujoco.mj_jacSite(m, d, jp, jr, s_)
            J[:3] += sg * jp; J[3:] += sg * jr
        MiJt = np.zeros((6, m.nv))
        mujoco.mj_solveM(m, d, MiJt, J)
        return J @ MiJt.T + 1e-12 * np.eye(6)

    def in_zone(self, d):
        dp, rv, dv, _ = self.error(d)
        R1 = d.site_xmat[self.s1].reshape(3, 3)
        loc = R1.T @ dp
        return (np.hypot(loc[1], loc[2]) <= self.sp.cap_lat and abs(loc[0]) <= self.sp.cap_gap
                and np.linalg.norm(rv) <= self.sp.cap_ang and np.linalg.norm(dv) <= self.sp.cap_speed)

    def _meter(self, dv, dw, dt):
        """Book the work of the wrench applied over the step just taken: wrench times the displacement the integrator
        made, which is the velocity AFTER the step times dt (semi-implicit Euler: x1 = x0 + v1 dt).  This is the same
        product the energy audit books as external work, so the two agree step by step.  `work_net` is the signed
        sum; `work` counts only what the actuator delivered (a hook does not regenerate), and it is `work` that is
        billed and held against the work budget.  The earlier meters used the velocity before the step (v0) or the
        mean of the two (v1) and read 37 % under the audit in a draw whose velocity alternated (SIM-D defect 3)."""
        if self._last is None:
            return
        f0, t0_ = self._last[0], self._last[1]
        p = float(f0 @ dv + t0_ @ dw) * dt
        self.work_net += p
        self.work += max(0.0, p)
        self._last = None

    def step(self, d):
        """Call once per sim step BEFORE mj_step. Returns 'out' | 'drawing' | 'seated' | 'failed'."""
        m, sp = self.c.model, self.sp
        self._d = d; _LIVE.add(self)
        d.xfrc_applied -= self._x            # remove last step's contribution
        self._x[:] = 0
        if self.state in ('seated', 'failed'):
            return self.state
        if self.state == 'idle':
            if not self.in_zone(d):
                return 'out'
            self.state, self.t0, self.n_ok, self.n_step = 'drawing', d.time, 0, 0
            dp, rv, _, _ = self.error(d)
            self.e0, self.eint = np.r_[dp, rv], np.zeros(6)
        dp, rv, dv, dw = self.error(d)
        self._meter(dv, dw, m.opt.timestep)
        if d.time - self.t0 > sp.t_latch or np.linalg.norm(dp) > 3 * sp.cap_gap:
            self.state = 'failed'
            return self.state
        if self.Lam is None or self.n_step % 25 == 0:
            self.Lam = self._op_inertia(d)
        self.n_step += 1
        # cam-style closure: the reference error shrinks linearly to zero over t_draw; PI-D tracking in operational
        # space (integral term carries gravity / servo load), everything inside the force and torque caps
        ref = max(0.0, 1.0 - (d.time - self.t0) / sp.t_draw)
        e = np.r_[dp, rv] - ref * self.e0
        self.eint = self.eint + e * m.opt.timestep / sp.draw_ti
        w = self.Lam @ -(self.wn ** 2 * (e + self.eint) + 2 * sp.draw_zeta * self.wn * np.r_[dv, dw])
        f, t = w[:3], w[3:]
        if np.linalg.norm(f) > sp.draw_force or np.linalg.norm(t) > sp.draw_torque:
            self.eint = self.eint - e * m.opt.timestep / sp.draw_ti          # anti-windup while saturated
        f = f * min(1.0, sp.draw_force / max(np.linalg.norm(f), 1e-12))
        t = t * min(1.0, sp.draw_torque / max(np.linalg.norm(t), 1e-12))
        # Cartesian wrench on both bodies (xfrc_applied, so the connector force/torque sensors see the latch load)
        p = d.site_xpos[self.s2]
        for b, sg in ((self.b2, 1.0), (self.b1, -1.0)):
            self._x[b, :3] += sg * f
            self._x[b, 3:] += sg * (t + np.cross(p - d.xipos[b], f))
        d.xfrc_applied += self._x
        self._last = (f, t, dv, dw)
        self.peak_f = max(self.peak_f, float(np.linalg.norm(f)))
        ok = (np.linalg.norm(dp) <= sp.seat_lat and np.linalg.norm(rv) <= sp.seat_ang
              and np.linalg.norm(dv) <= sp.seat_speed)
        self.n_ok = self.n_ok + 1 if ok else 0
        if self.n_ok * m.opt.timestep >= 0.05:
            d.xfrc_applied -= self._x; self._x[:] = 0
            self.state = 'seated'
        return self.state


class LatchV1(Latch):
    """F-100 latch of catalogue v1 (DockSpec): capture -> force-limited spring-damper draw-in -> weld when seated.

    idle      : nothing happens until the two faces are inside the acceptance zone (5 mm, 6 mm, 5 deg, 0.05 m/s).
    capturing : the hooks engage for t_capture (0.5 s) with no force; leaving the zone drops back to idle.
    drawing   : a critically damped spring-damper between the two port frames, stiffness k = 35 N/mm, saturating at
                draw_force = 35 N.  An explicit spring of that stiffness is unstable on a light part (below 0.88 kg
                of apparent mass at 2 ms, 0.055 kg at 0.5 ms), so the fast spring is K = min(k, m_eff (0.4/dt)^2) per
                principal direction and the rest of the catalogue stiffness comes in through a first-order lag
                (S3, AS1 request 1): the residual e is replaced by e + z with T z' = (k/K - 1) e - z, so the
                quasi-static force is the catalogue's k e at every timestep (a 1 kg part sags 0.28 mm, not
                g m / K), while the fast loop keeps the stable stiffness.  T = max(20 ms, 2 (k/K) / w_fast) keeps
                the lag a factor 4 inside its stability bound (k/K < 2 w_fast T).  The lag changes neither cap:
                force <= 35 N, work <= 0.21 J, and where K = k (anything heavy) it is identically zero; the aligning torque comes from the same hooks on a 56 mm square:
                rotational stiffness k x (28 mm)^2, capped at 35 N x 28 mm.  The work delivered is metered and the
                draw-in stops at work_max = 35 N x 6 mm = 0.21 J: closing can never give a chain more energy than that.
    seated    : residual <= 0.5 mm, 0.5 deg, 5 mm/s for 50 ms; only then may the caller make the mate rigid.
    failed    : not seated within t_draw (1.5 s), driven out of reach, or the work budget is spent."""

    lag = True        # False: the S2 law (explicit spring only), kept to measure the sag it leaves

    def __init__(self, c, a, pa, b, pb, roll=0, spec=None):
        from .spec import dock_latch
        super().__init__(c, a, pa, b, pb, roll, spec or dock_latch())
        self.t_cap = None
        self.peak_t = 0.0
        self._last = None
        self.zt, self.zr = np.zeros(3), np.zeros(3)      # lag states of the stiffness the explicit spring cannot carry

    def step(self, d):
        m, sp = self.c.model, self.sp
        dt = m.opt.timestep
        self._d = d; _LIVE.add(self)
        d.xfrc_applied -= self._x
        self._x[:] = 0
        if self.state in ('seated', 'failed'):
            return self.state
        # after mj_step the site poses and velocities in `d` are one step old; an explicit spring must see the
        # current state (a one-step delay destabilises it at 2 ms)
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d)
        if self.state == 'idle':
            if not self.in_zone(d):
                return 'out'
            self.state, self.t_cap = 'capturing', d.time
        dp, rv, dv, dw = self.error(d)
        if self.state == 'capturing':
            R1 = d.site_xmat[self.s1].reshape(3, 3)
            loc = R1.T @ dp
            if (np.hypot(loc[1], loc[2]) > sp.cap_lat or abs(loc[0]) > sp.cap_gap or np.linalg.norm(rv) > sp.cap_ang):
                self.state = 'idle'              # slipped out before the hooks engaged
                return 'out'
            if d.time - self.t_cap < sp.t_capture:
                return 'capturing'
            self.state, self.t0, self.n_ok, self.n_step = 'drawing', d.time, 0, 0
        self._meter(dv, dw, dt)
        if d.time - self.t0 > sp.t_draw or np.linalg.norm(dp) > 3 * sp.cap_gap or self.work >= sp.work_max:
            self.state, self._last = 'failed', None
            return self.state
        if self.Lam is None or self.n_step % 25 == 0:
            # A = J M^-1 J^T of the relative port motion.  A physical spring-damper at the port is passive; its only
            # numerical limit is the explicit stiffness K * lambda_max(A) * dt^2 and damping C * lambda_max(A) * dt.
            A = self._port_mobility(d)
            self.Lam = A
            cap = 0.4 / dt

            def gains(B, k, c_max):   # per principal direction of the mobility block: stiffness and critical damping
                lam, V = np.linalg.eigh(B)
                lam = np.maximum(lam, 1e-9)
                K = np.minimum(k, cap ** 2 / lam)
                a = k / K if self.lag else np.ones_like(K)  # catalogue stiffness over the stable explicit one
                Ti = np.maximum(0.02, 2.0 * a / np.sqrt(K * lam))
                # critical damping for the apparent mass of the direction, but never more than the damper that reaches
                # the force cap at the seat speed (35 N at 5 mm/s = 7 kN s/m, critical for 350 kg on the catalogue
                # stiffness): above that speed the force is saturated anyway, so more damping buys nothing.  Without
                # the bound a direction the chain cannot move in (a fixed-base arm, a closed loop: mobility ~0) got
                # 2 sqrt(k / 1e-9) = 1.2e7 N s/m, and between two refreshes of these directions the travel leaked a
                # few um/s into it: tens of newtons of sideways damper force, which the cap on the norm then took out
                # of the pull.  The draw chattered at the force cap, took 3x as long and 2.4x the energy at 2 ms
                # (SIM-D defect 3: 0.61 s / 135 mJ against 0.20 s / 59 mJ at 0.5 ms).
                C = 2 * sp.zeta * np.sqrt(K / lam)
                if DAMPER_BOUND:
                    C = np.minimum(C, c_max)
                return ((V * K) @ V.T, (V * C) @ V.T, (V * ((a - 1.0) / Ti)) @ V.T, (V * (1.0 / Ti)) @ V.T)
            self.Kt, self.Ct, self.Gt, self.Lt = gains(A[:3, :3], sp.k, sp.draw_force / sp.seat_speed)     # N/m (catalogue: 35 N/mm)
            self.Kr, self.Cr, self.Gr, self.Lr = gains(A[3:, 3:], sp.k * sp.hook_arm ** 2,                # N m/rad (hooks on a 56 mm square)
                                                       sp.draw_force * sp.hook_arm ** 2 / sp.seat_speed)
        self.n_step += 1
        f = -(self.Kt @ (dp + self.zt) + self.Ct @ dv)
        t = -(self.Kr @ (rv + self.zr) + self.Cr @ dw)
        nf, nt = np.linalg.norm(f), np.linalg.norm(t)
        # the lag state follows only while the spring is not saturated, and it is fed only once the part has all but
        # come to rest (it is there to take out the standing sag under a load, not to push a part that is still
        # flying in: fed during the approach it wound up to 3 mm and threw a 0.5 kg bob on a winch line about)
        calm = np.linalg.norm(dv) <= 2 * sp.seat_speed and np.linalg.norm(dw) * sp.hook_arm <= 2 * sp.seat_speed
        if nf <= sp.draw_force:
            self.zt = self.zt + dt * ((self.Gt @ dp if calm else 0.0) - self.Lt @ self.zt)
        if nt <= sp.draw_force * sp.hook_arm:
            self.zr = self.zr + dt * ((self.Gr @ rv if calm else 0.0) - self.Lr @ self.zr)
        f = f * min(1.0, sp.draw_force / max(nf, 1e-12))
        t = t * min(1.0, sp.draw_force * sp.hook_arm / max(nt, 1e-12))
        p = d.site_xpos[self.s2]
        for b, sg in ((self.b2, 1.0), (self.b1, -1.0)):
            self._x[b, :3] += sg * f
            self._x[b, 3:] += sg * (t + np.cross(p - d.xipos[b], f))
        d.xfrc_applied += self._x
        self._last = (f, t, dv, dw)
        self.peak_f = max(self.peak_f, float(np.linalg.norm(f)))
        self.peak_t = max(self.peak_t, float(np.linalg.norm(t)))
        ok = (np.linalg.norm(dp) <= sp.seat_lat and np.linalg.norm(rv) <= sp.seat_ang
              and np.linalg.norm(dv) <= sp.seat_speed)
        self.n_ok = self.n_ok + 1 if ok else 0
        if self.n_ok * dt >= 0.05:
            d.xfrc_applied -= self._x; self._x[:] = 0
            self.state = 'seated'
        return self.state
