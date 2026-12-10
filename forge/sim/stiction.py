"""Stiction for Coulomb joints (S3, closes V0-3): a hold force that takes the load off MuJoCo's creeping friction row.

The defect.  MuJoCo's `frictionloss` is a soft constraint without a position term.  Below breakaway its force is
f_c = -D (a + b v) (D = 1/R of the row, b its velocity reference), so a held load L < tau_s is balanced only while
the joint moves at v = L / (D b): a viscous creep in proportion to load x time at any timestep (V0-3: 2.1 deg/min on a
35 N m valve at 0.9x).  `noslip` removes it but corrupts driven wheels, so it stays off.

The model.  Each Coulomb joint gets a hold force h (the stick state of the friction pair) that is fed by the force
the engine's friction row carried in the last step:

    h <- h + (dt / T_REL) f_c,      then clamped so that  |h| <= tau_s  and  |f_c + h| <= tau_s

In the engine's creep regime f_c = -c v (c = D b), so this is h = -(c / T_REL)(q - q0): a presliding spring (Dahl /
elasto-plastic friction) whose anchor is dragged whenever the clamp binds.  It is written on the force, not on the
position, on purpose: a light joint that is stopped inside one step never enters the creep regime, a position spring
then sees a deflection of v dt, saturates and fights the constraint (a limit cycle that pumped 13 W into a coasting
valve at 0.5 ms, docs/experiments/S3); the force form only ever takes over what the engine's row actually carried.

  stick   the load moves from the row to h with time constant T_REL = 50 ms; f_c -> 0, so v -> 0.  Total travel of
          a load L applied from rest: L T_REL / c (35 N m valve at 0.9x: 0.002 deg, then nothing).
  slip    the row saturates at tau_s and the clamp leaves h nothing: exact Coulomb as before.
  limit   the sum never exceeds tau_s, so breakaway, the 0.9x / 1.2x pairs and pulsed-load travel are those of the
          joint's own frictionloss.  One exception: f_c is one step old, so on the first step of a slip that starts
          from a loaded h the sum can reach tau_s + |h|.  That excess is measured after the step and handed back in
          the next one (`debt`), so the friction impulse over the two steps is exact.  The debt is formed from
          f_c + h only (never from its own return), so it cannot cascade.
  energy  h opposes the motion that built it and is bounded by tau_s; what it gives back on a reversal is the
          presliding spring's content, at most tau_s^2 T_REL / 2c per joint.  `work` is the net energy the hook has
          put into the system; the tests bound it.

Timestep.  The gain is dt / T_REL (0.04 at 2 ms, 0.01 at 0.5 ms): T1 and T2 follow the same continuous law.

Plug-in.  `JointStiction` is an Episode hook (pre / post / rebind).  Its force is a generalised force on the joint
(qfrc_applied on that one degree of freedom), like the engine's own friction row: the joint's bearing sensor and the
rules that read it (L-lin static hold, pivot pin shear) see the load exactly as before.  An equal and opposite
xfrc_applied pair on the two bodies was tried first and hid the held load from the bearing sensor (1000 N on an
L-lin read 0.2 N).  `_q` mirrors what the hook has in qfrc_applied (nv-vector, zero between steps) and `dof` lists
its degrees of freedom, for forge.validate.audit.  The state survives recompiles by joint name.  Nothing in the model
is changed."""
from __future__ import annotations
import numpy as np
import mujoco

T_REL = 0.05            # s, time in which the hold force relieves the engine's creeping friction row of a new load
ALPHA = 0.25            # largest gain per step (dt / T_REL is 0.04 at 2 ms)
_FRIC = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
_HINGE, _SLIDE = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)


class XfrcSource:
    """Bookkeeping shared by the hooks that act through xfrc_applied: `_x` mirrors exactly what this object has in
    data.xfrc_applied, it is taken out again after every step, and a recompile under a live wrench is undone by name."""

    def _x_init(self, ep):
        m, d = ep.c.model, ep.d
        old = getattr(self, '_live', {})
        for name, w in old.items():          # topology.transfer carried our wrench onto the new data: take it out
            try:
                d.xfrc_applied[m.body(name).id] -= w
            except KeyError:
                pass
        self._live = {}
        self._x = np.zeros((m.nbody, 6))

    def _x_put(self, ep):
        m, d = ep.c.model, ep.d
        d.xfrc_applied += self._x
        self._live = {m.body(int(b)).name: self._x[b].copy() for b in np.flatnonzero(np.abs(self._x).max(1) > 0)}

    def _x_take(self, ep):
        if self._live:
            ep.d.xfrc_applied -= self._x
            self._x[:] = 0
            self._live = {}


class JointStiction:
    """Episode hook: stick state on every hinge / slide joint with frictionloss > 0 (mechanisms and module joints
    alike).  `joints`: optional iterable of joint names to restrict it to."""

    def __init__(self, joints=None, t_rel=T_REL, debt=True):
        self.only = None if joints is None else set(joints)
        self.t_rel, self.use_debt = t_rel, debt
        self.hold = {}          # joint name -> h, kept across recompiles
        self.work = 0.0         # net energy the hook has put into the system [J]
        self.peak_sum = {}      # joint name -> largest |f_c + h| / tau_s seen (diagnostic)

    # ------------------------------------------------------------------ hook API
    def rebind(self, ep):
        m = ep.c.model
        self._q = np.zeros(m.nv)            # a recompile starts from fresh data: nothing of ours is in qfrc_applied
        J = [j for j in range(m.njnt) if int(m.jnt_type[j]) in (_HINGE, _SLIDE)
             and m.dof_frictionloss[m.jnt_dofadr[j]] > 0 and (self.only is None or m.joint(j).name in self.only)]
        self.names = [m.joint(j).name for j in J]
        self.dof = np.array([m.jnt_dofadr[j] for j in J], int)
        self.qadr = np.array([m.jnt_qposadr[j] for j in J], int)
        self.tau = m.dof_frictionloss[self.dof].copy() if J else np.zeros(0)
        self.fc = np.zeros(len(J))          # force of the engine's friction row in the last step
        self.cd = np.zeros(len(J))          # its creep damper D b
        # a re-rooted module's joint keeps its name but may run the other way round (Compiled.joints sign)
        sign = {n: sg for n, sg in ep.c.joints.values()}
        old = getattr(self, 'sign', {})
        self.h = np.array([self.hold.get(n, 0.0) * old.get(n, 1.0) * sign.get(n, 1.0) for n in self.names])
        self.sign = {n: sign.get(n, 1.0) for n in self.names}
        self.debt = np.zeros(len(J))        # friction given in excess of tau_s in the last step, returned in the next
        self.app = np.zeros(len(J))         # what went into the last step
        self.beta = min(ALPHA, m.opt.timestep / self.t_rel)

    def pre(self, ep):
        if not len(self.dof):
            return
        lo = np.maximum(-self.tau, -self.tau - self.fc)
        hi = np.minimum(self.tau, self.tau - self.fc)
        self.h = np.clip(self.h + self.beta * self.fc, lo, hi)
        self.app = self.h - self.debt
        self.debt[:] = 0
        self._q[self.dof] = self.app
        ep.d.qfrc_applied[self.dof] += self.app

    def post(self, ep):
        if not len(self.dof):
            return
        m, d = ep.c.model, ep.d
        d.qfrc_applied[self.dof] -= self._q[self.dof]
        self._q[:] = 0
        rows = np.flatnonzero(d.efc_type[:d.nefc] == _FRIC)
        fc = np.zeros(m.nv); cd = np.zeros(m.nv)
        ids = d.efc_id[rows]
        fc[ids] = d.efc_force[rows]
        cd[ids] = d.efc_D[rows] * d.efc_KBIP[rows, 1]
        self.fc, self.cd = fc[self.dof], cd[self.dof]
        tot = self.fc + self.h                       # friction of this step without the returned debt
        if self.use_debt:
            self.debt = tot - np.clip(tot, -self.tau, self.tau)
        self.work += float(self.app @ d.qvel[self.dof]) * m.opt.timestep
        s = np.abs(tot) / self.tau
        for i, n in enumerate(self.names):
            self.hold[n] = float(self.h[i])
            if s[i] > self.peak_sum.get(n, 0.0):
                self.peak_sum[n] = float(s[i])

    # ------------------------------------------------------------------ read-outs
    def state(self, ep=None):
        """joint name -> dict(tau_s, h, f_c, c = creep damper of the engine's row) for reports and tests."""
        return {n: dict(tau_s=float(self.tau[i]), h=float(self.h[i]), f_c=float(self.fc[i]), c=float(self.cd[i]))
                for i, n in enumerate(self.names)}


def default_hooks():
    """The contact-model hooks an evidence episode should carry, in this order: joint stiction, gripper pad stiction,
    and the grasp monitor (crush flag of fragile objects, grasp read-out).  They cost nothing in a scene without
    Coulomb joints, grippers or fragile objects."""
    from .grasp import PadStiction, GraspMonitor
    ps = PadStiction()
    return [JointStiction(), ps, GraspMonitor(stiction=ps)]
