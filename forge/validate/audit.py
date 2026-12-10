"""Per-episode bookkeeping around mj_step, usable by any episode:

  solver     iterations per step (max, mean, steps at the iteration limit), nefc / ncon peaks, MuJoCo warning counters
  energy     E = kinetic + gravitational + joint-spring energy, against the work of the actuators and of the applied
             forces. residual R(t) = E(t) - E(0) - W_act(t) - W_ext(t) can only fall in a passive world (friction,
             damping, inelastic contact). Three readings: residual_max (R above its start: energy from nowhere in an
             episode that has not dissipated yet), gain_max (R above its own level 0.2-1 s earlier: creation that
             dissipation would otherwise mask), rebound_max (R above its running minimum: includes the elastic
             energy a soft contact hands back, so it is a measure of bounce, not a violation).
  forces     any nonzero qfrc_applied, and any xfrc_applied not accounted for by a sanctioned source, is counted
  settings   fingerprint of the option struct and of the model's physical arrays before and after. Writes made through
             forge.sim.episode.Overrides (pass it as `overrides=`) are sanctioned: the fingerprint is taken with the
             native values put back, the summary reports how many such writes there were and the hash of the
             override set in force at the end

Timing: after mj_step(k -> k+1) every derived quantity in MjData (xipos, qM, actuator_force, actuator_velocity)
belongs to state k while qpos/qvel are k+1. The audit evaluates E at state k after the step that leaves it, with the
saved qpos/qvel, and books the work of the step as (force that acted) x (qvel_{k+1} dt), which is the displacement
the integrator applied. The force that acted includes the implicit velocity correction of the integrator, recovered
from M dv/dt - M qacc; without it a stiff position servo stopping a load shows a spurious +5% residual at 2 ms.
With this bookkeeping the discrete scheme itself can only lose energy (0.5 dv M dv per step), so a positive residual
is not an integration artefact. Nothing is recomputed in MjData: the trajectory is bit-identical to an un-audited
one. Totals lag the live state by one step. Assumes joint damping is the only passive velocity-dependent force."""
from __future__ import annotations
from collections import deque
import re
import hashlib
import numpy as np
import mujoco

OPT_FIELDS = ('timestep', 'gravity', 'wind', 'magnetic', 'density', 'viscosity', 'impratio', 'tolerance', 'ls_tolerance',
              'noslip_tolerance', 'ccd_tolerance', 'o_margin', 'o_solref', 'o_solimp', 'o_friction', 'integrator', 'cone',
              'jacobian', 'solver', 'iterations', 'ls_iterations', 'noslip_iterations', 'ccd_iterations',
              'disableflags', 'enableflags', 'disableactuator')
MODEL_FIELDS = ('body_mass', 'body_inertia', 'body_pos', 'body_quat', 'body_ipos', 'body_gravcomp',
                'geom_size', 'geom_pos', 'geom_quat', 'geom_friction', 'geom_solref', 'geom_solimp', 'geom_solmix',
                'geom_margin', 'geom_gap', 'geom_contype', 'geom_conaffinity', 'geom_condim', 'geom_priority',
                'jnt_range', 'jnt_stiffness', 'jnt_solref', 'jnt_solimp', 'jnt_pos', 'jnt_axis', 'qpos_spring',
                'dof_damping', 'dof_frictionloss', 'dof_armature', 'dof_solref', 'dof_solimp',
                'actuator_gainprm', 'actuator_biasprm', 'actuator_dynprm', 'actuator_gear', 'actuator_ctrlrange',
                'actuator_forcerange', 'actuator_ctrllimited', 'actuator_forcelimited',
                'eq_data', 'eq_solref', 'eq_solimp', 'eq_obj1id', 'eq_obj2id', 'eq_type', 'eq_active0',
                'site_pos', 'site_quat', 'pair_friction', 'pair_solref')
POOL_FIELDS = ('eq_obj1id', 'eq_obj2id')        # forge.sim.topology.WeldPool retargets these by design
GAIN_W, GAIN_LAG = 1.0, 0.2      # s
WARN = [mujoco.mjtWarning(i).name[7:] for i in range(mujoco.mjtWarning.mjNWARNING)]


def _h(x):
    return hashlib.sha1(np.ascontiguousarray(np.asarray(x)).tobytes()).hexdigest()[:12]


def fingerprint(model, exclude=(), overrides=None):
    """dict field -> short hash. 'opt.*' entries are the option struct; the rest are physical model arrays.
    overrides: a forge.sim.episode.Overrides of this model; its entries are hashed at their native values."""
    fp = {'opt.' + f: _h(getattr(model.opt, f)) for f in OPT_FIELDS if hasattr(model.opt, f)}
    ov = {k[0] for k in overrides.native} if overrides is not None and overrides.model is model else ()
    fp.update({f: _h(overrides.native_array(f) if f in ov else getattr(model, f))
               for f in MODEL_FIELDS if hasattr(model, f) and f not in exclude})
    return fp


def option_hash(model):
    fp = fingerprint(model, exclude=MODEL_FIELDS)
    return hashlib.sha1(''.join(k + v for k, v in sorted(fp.items())).encode()).hexdigest()[:12]


def mutated(fp0, fp1):
    return sorted(k for k in fp0 if fp1.get(k) != fp0[k])


def energy(model, d, qpos=None, qvel=None):
    """(kinetic, potential) from the derived quantities in d (xipos, qM) and the given qpos/qvel (default d's).
    Potential = gravity on every body + joint springs (hinge / slide: 1/2 k x^2; ball: 1/2 k angle^2, the face flexures
    of a closed loop in catalogue v1, whose stored energy was missing from the books before D0071)."""
    qv = d.qvel if qvel is None else qvel
    qp = d.qpos if qpos is None else qpos
    Mv = np.zeros(model.nv)
    if model.nv:
        mujoco.mj_mulM(model, d, Mv, np.ascontiguousarray(qv))
    ke = 0.5 * float(qv @ Mv)
    pe = -float(model.body_mass[1:] @ (d.xipos[1:] @ model.opt.gravity))
    k = model.jnt_stiffness
    if np.any(k > 0):
        for j in np.where((k > 0) & (model.jnt_type >= 2))[0]:
            a = model.jnt_qposadr[j]
            pe += 0.5 * k[j] * (qp[a] - model.qpos_spring[a]) ** 2
        v = np.zeros(3)
        for j in np.where((k > 0) & (model.jnt_type == 1))[0]:
            a = model.jnt_qposadr[j]
            mujoco.mju_subQuat(v, np.ascontiguousarray(qp[a:a + 4]), model.qpos_spring[a:a + 4])
            pe += 0.5 * k[j] * float(v @ v)
    return ke, pe


def energy_now(model, d):
    """Energy of the live state; runs kinematics on a scratch copy so `d` is not touched."""
    s = mujoco.MjData(model)
    s.qpos[:], s.qvel[:] = d.qpos, d.qvel
    mujoco.mj_fwdPosition(model, s)
    return energy(model, s)


class Load:
    """Sanctioned external test load: a wrench on one body through xfrc_applied (the only path the connector sensors
    see). The audit subtracts `_x`, so anything else found in xfrc_applied is unsanctioned."""

    def __init__(self, model, body):
        self.b = model.body(body).id if isinstance(body, str) else int(body)
        self._x = np.zeros((model.nbody, 6))

    def set(self, d, force=(0, 0, 0), torque=(0, 0, 0)):
        d.xfrc_applied -= self._x
        self._x[self.b, :3], self._x[self.b, 3:] = force, torque
        d.xfrc_applied += self._x


def joint_load(model, d, joint, value):
    """(force, torque) world wrench on the joint's body equal to generalised force `value` on a hinge/slide joint."""
    j = model.joint(joint)
    ax = d.xaxis[j.id] * value
    return ((0, 0, 0), ax) if int(j.type[0]) == 3 else (ax, (0, 0, 0))


# Limitation L-WINCH (D0092; ticket T10b, SIM-F).  A winch line end (a 50 g bob on a tendon) that the reel pulls against
# its own housing, the ground or a part is held inside it by millimetres to centimetres (canary seed 20261216, body 236:
# 22.6 mm in its own housing for 2.6 s).  Until T10b closes, an episode in which that happens is INVALID: the audit says
# so in summary()['invalid'] and Audit.invalid(); whoever scores an episode reads it and reports the episode instead.
WINCH_HOLD_DEPTH = 0.0015      # m, deeper than this ...
WINCH_HOLD_TIME = 0.1          # s, ... for longer than this, on consecutive booked steps
WINCH_LINE = re.compile(r'^(.+)/line\d+$')


def winch_line_ends(model):
    """{geom id: geom name} of the line-end geoms of every winch of a compiled model: a tendon `<uid>/line<i>` is a winch
    line, its bob is the body `<uid>/p1` (forge.sim.compile)."""
    out = {}
    for t in range(model.ntendon):
        k = WINCH_LINE.match(model.tendon(t).name or '')
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'{k.group(1)}/p1') if k else -1
        if b < 0:
            continue
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) == b and (model.geom_contype[g] or model.geom_conaffinity[g]):
                out[g] = model.geom(g).name or model.body(b).name
    return out


class WinchHold:
    """Runs of consecutive samples with a winch line end deeper than WINCH_HOLD_DEPTH in anything.  A run is keyed by the
    line end's name, so it goes on across a recompile; it ends on the first sample without such a contact."""

    def __init__(self, depth=WINCH_HOLD_DEPTH, time=WINCH_HOLD_TIME):
        self.depth, self.time, self.open, self.held = depth, time, {}, []

    def sample(self, t, dt, deep):
        """deep: {line-end name: (depth [m], name of the other geom)} for the line ends deeper than `depth` now."""
        for n in [n for n in self.open if n not in deep]:
            del self.open[n]
        for n, (dep, other) in deep.items():
            x = self.open.get(n)
            if x is None:
                x = self.open[n] = dict(line_end=n, t=float(t), held_s=0.0, depth=0.0, against=other, flagged=False)
            x['held_s'] += dt
            if dep > x['depth']:
                x['depth'], x['against'] = float(dep), other
            if x['held_s'] > self.time + 1e-9 and not x['flagged']:
                x['flagged'] = True
                self.held.append(x)

    def summary(self):
        w = max(self.held, key=lambda x: x['depth'], default=None)
        return dict(invalid=bool(self.held), holds=len(self.held), depth_line=self.depth, time_line=self.time,
                    worst=None if w is None else {k: w[k] for k in ('line_end', 'against', 't', 'held_s', 'depth')})

    def reason(self):
        if not self.held:
            return None
        w = max(self.held, key=lambda x: x['depth'])
        return (f"winch line end held in contact (L-WINCH, D0092): {len(self.held)} hold(s) deeper than {1e3 * self.depth:g} mm for more "
                f"than {self.time:g} s; worst {w['line_end']} in {w['against']}, {1e3 * w['depth']:.1f} mm, {w['held_s']:.2f} s from t = {w['t']:.3f} s")


class Audit:
    def __init__(self, model, data, *, energy=True, sanctioned=(), allow_qfrc_dofs=(), allow_xfrc_bodies=(),
                 pool=False, trace=0, overrides=None):
        self.winch = WinchHold()
        self.energy_on, self.trace_every = energy, trace
        self.ledger = None                    # the Episode's own ledger, found through `overrides` (see _bind)
        self._seen, self._vouched = [0, 0, 0], []
        self.sanctioned = list(sanctioned)
        self.allow_q, self.allow_x = list(allow_qfrc_dofs), list(allow_xfrc_bodies)
        self.excl = POOL_FIELDS if pool else ()
        self.n = 0
        self.niter_max = self.niter_sum = self.n_limit = self.nefc_max = self.ncon_max = 0
        self.unsanct_x = self.unsanct_q = 0
        self.unsanct_peak, self.unsanct_first = 0.0, None
        self.w_act = self.w_ext = self.w_act_pos = 0.0
        self._wb, self._w0 = 0.0, None        # loop-weld work booked so far, ledger readings when this audit began
        self._fb, self._f0 = 0.0, None                     # ledger reading of released flexure energy when this audit began
        self.E0 = self.E = None
        self.R_max, self.R_min, self.rebound, self.ke_max = -np.inf, np.inf, 0.0, 0.0
        self.mutations, self.topo_dE, self.tr = [], [], []
        self.gain, self.gain_t = 0.0, None
        self._pend, self._win = deque(), deque()
        self.warn = np.zeros(len(WARN), int)
        self.ov_writes = 0                    # sanctioned writes on models already retired
        self._bind(model, data, overrides)

    @property
    def sanctioned(self):
        return self._sanctioned

    @sanctioned.setter
    def sanctioned(self, sources):
        self._sanctioned = list(sources)
        for x in self._sanctioned:            # a load vouched for once stays vouched for the steps it was live
            if not any(x is o for o in self._vouched):
                self._vouched.append(x)
        if self.ledger is not None:
            self.ledger.declare(self._sanctioned)     # test loads this audit vouches for

    def _foreign(self):
        """Steps on which a test load nobody declared to THIS audit was live (an audit built without `sanctioned=`,
        like the task guard, accepts none)."""
        return sum(n for s, n in self.ledger.loads.values() if not any(s is o for o in self._vouched))

    def _bind(self, model, data, overrides=None):
        self.m, self.t0 = model, data.time
        self.ov = overrides if overrides is not None and overrides.model is model else None
        led = getattr(overrides, 'ledger', None)
        if led is not None and led is not self.ledger:
            # forge.sim.episode.Ledger: applied forces as they stood immediately before mj_step, and continuity of
            # qpos / qvel / act / time between steps.  This audit reads the arrays after the step, when a hook may
            # have taken its force out again (G1 pre-review, finding 2); the ledger cannot be walked around that way
            self.ledger = led
            self._seen = [led.x_steps, led.q_steps, 0]
            led.declare(self._sanctioned)
            self._seen[2] = self._foreign()
        self.fp0 = self._fp()
        self.w_dof = np.zeros(model.nv)       # actuator work per degree of freedom on this model
        self._q = np.zeros(model.nv)
        self._last_d = data                   # the data of THIS model: two rebinds with no step between are fine (AS1 #2)
        self._wl = winch_line_ends(model)

    def _fp(self):
        return fingerprint(self.m, self.excl, self.ov)

    def rebind(self, model, data, overrides=None):
        """Continue on a recompiled model (topology change). `data` must be forward-consistent (topology.transfer is).
        Checks the outgoing model for mutation and records the energy jump of the transition.  May be called any
        number of times in a row, also before the first step.  overrides: the Overrides of the NEW model."""
        self._check_model(self._last_d)
        if self.energy_on and self.E is not None:
            e_old = sum(energy_now(self.m, self._last_d))
            e_new = sum(energy(model, data))
            self.topo_dE.append(e_new - e_old)
        self._bind(model, data, overrides)

    def _check_model(self, d):
        """Retire the current model/data pair: record mutations and bank its warning counters."""
        mut = mutated(self.fp0, self._fp())
        if mut:
            self.mutations.append(dict(t=float(d.time), fields=mut))
        if self.ov is not None:
            self.ov_writes += self.ov.n
        self.warn += np.array([w.number for w in d.warning])

    def step(self, d):
        qp, qv = d.qpos.copy(), d.qvel.copy()
        mujoco.mj_step(self.m, d)
        self.post(d, qp, qv)

    def post(self, d, qp, qv):
        """Bookkeeping for the step just taken from (qp, qv). Call right after mj_step if not using step()."""
        m = self.m
        self.n += 1
        self._last_d = d
        ni = int(d.solver_niter.max())
        self.niter_max = max(self.niter_max, ni); self.niter_sum += ni
        self.n_limit += ni >= m.opt.iterations
        self.nefc_max = max(self.nefc_max, int(d.nefc)); self.ncon_max = max(self.ncon_max, int(d.ncon))
        if self._wl:
            self._winch(d)
        # ---- applied forces
        x = d.xfrc_applied
        if self.sanctioned:
            x = x.copy()
            for s in self.sanctioned:
                sx = getattr(s, '_x', None)
                if sx is not None and sx.shape == x.shape:
                    x -= sx
        if self.ledger is not None:
            # a latch drawing on this data is a sanctioned source of the episode ledger (it registers itself and is
            # checked there before the step); the same wrench is not counted a second time here
            from forge.sim.connector import live_latches
            for L in live_latches(d):
                if L._x.shape == x.shape and not any(L is s_ for s_ in self.sanctioned):
                    x = x - L._x
        if self.allow_x:
            x = x.copy(); x[self.allow_x] = 0
        mx = float(np.abs(x).max()) if x.size else 0.0
        q = d.qfrc_applied
        if self.sanctioned:
            for s in self.sanctioned:
                sq = getattr(s, '_q', None)
                if sq is not None and getattr(sq, 'shape', None) == q.shape and np.any(sq):
                    q = q - sq
        if self.allow_q:
            q = q.copy(); q[self.allow_q] = 0
        mq = float(np.abs(q).max()) if q.size else 0.0
        self._ledger_forces(mx > 1e-9, mq > 1e-12)
        if max(mx, mq) > 1e-9:
            self.unsanct_peak = max(self.unsanct_peak, mx, mq)
            if self.unsanct_first is None:
                self.unsanct_first = dict(t=float(d.time - m.opt.timestep), kind='xfrc' if mx >= mq else 'qfrc',
                                          body=m.body(int(np.abs(x).max(1).argmax())).name if mx >= mq else None)
        if not self.energy_on:
            return
        # ---- energy at the state the step left (k), then the work of the step k -> k+1
        ke, pe = energy(m, d, qp, qv)
        self.E = ke + pe
        if self.E0 is None:
            self.E0 = self.E
        R = self.E - self.E0 - self.w_act - self.w_ext - self._wb + self._fb
        self._wb = self._weld()               # the weld work of the step just taken belongs to the next state
        self._fb = self._flex()               # and so does the flexure energy of a loop that opened in it
        self.R_min = min(self.R_min, R)
        self.R_max = max(self.R_max, R)
        self.rebound = max(self.rebound, R - self.R_min)
        self.ke_max = max(self.ke_max, ke)
        dt = m.opt.timestep
        # windowed gain: R against its own maximum between GAIN_W and GAIN_LAG ago. Long dissipation cannot mask it
        # (unlike R_max) and energy handed back by a soft contact does not trigger it (unlike rebound), because the
        # window still holds the level from before the contact loaded.
        t = d.time - dt
        self._pend.append((t, R))
        while self._pend and self._pend[0][0] <= t - GAIN_LAG:
            ts, Rs = self._pend.popleft()
            while self._win and self._win[-1][1] <= Rs:
                self._win.pop()
            self._win.append((ts, Rs))
        while self._win and self._win[0][0] < t - GAIN_W:
            self._win.popleft()
        if self._win and R - self._win[0][1] > self.gain:
            self.gain, self.gain_t = R - self._win[0][1], float(t)
        if self.trace_every and (self.n - 1) % self.trace_every == 0:
            self.tr.append((float(d.time - dt), ke, pe, self.w_act, self.w_ext, R))
        v1 = d.qvel
        dv = v1 - qv
        # the integrator applies velocity-dependent forces implicitly: M dv/h = M qacc + D dv. The actuator share of
        # D dv is what is left after joint damping, so the force that really acted is qfrc_actuator + that share.
        a1, a2 = np.zeros(m.nv), np.zeros(m.nv)
        mujoco.mj_mulM(m, d, a1, np.ascontiguousarray(dv)); mujoco.mj_mulM(m, d, a2, d.qacc)
        f_act = d.qfrc_actuator + (a1 / dt - a2) + m.dof_damping * dv
        dw = f_act * v1 * dt
        self.w_dof += dw
        self.w_act += float(dw.sum()); self.w_act_pos += float(np.clip(dw, 0, None).sum())
        self._q[:] = d.qfrc_applied
        for b in np.where(np.abs(d.xfrc_applied).max(1) > 0)[0]:
            mujoco.mj_applyFT(m, d, d.xfrc_applied[b, :3], d.xfrc_applied[b, 3:], d.xipos[b], int(b), self._q)
        self.w_ext += float(self._q @ v1) * dt
    def _weld(self):
        """Work of loop-closing welds the episode ledger has metered since this audit began, inside the allowance of
        the latches that seated them (Ledger docstring in forge.sim.episode); anything beyond stays in the residual."""
        L = self.ledger
        if L is None or not hasattr(L, 'w_weld'):
            return 0.0
        if self._w0 is None:
            self._w0 = (L.w_weld, L.weld_allow)
        return max(0.0, min(L.w_weld - self._w0[0], L.weld_allow - self._w0[1]))

    def _flex(self):
        """Elastic energy of face flexures that left the model with their joints since this audit began (a loop opened:
        Ledger.e_flex, D0071).  It was in the potential a moment before, so the residual gets it back by name."""
        L = self.ledger
        if L is None or not hasattr(L, 'e_flex'):
            return 0.0
        if self._f0 is None:
            self._f0 = L.e_flex
        return L.e_flex - self._f0

    def _ledger_forces(self, bx=False, bq=False):
        """Count unsanctioned steps: what this audit saw after the step, or what the episode ledger saw before it
        (including steps this audit was not called for, e.g. the step of a recompile)."""
        L = self.ledger
        if L is None:
            self.unsanct_x += bx; self.unsanct_q += bq
            return
        f = self._foreign()
        dx, dq = L.x_steps - self._seen[0] + f - self._seen[2], L.q_steps - self._seen[1]
        self._seen = [L.x_steps, L.q_steps, f]
        self.unsanct_x += max(int(dx), int(bx)); self.unsanct_q += max(int(dq), int(bq))
        if (dx or dq) and self.unsanct_first is None:
            self.unsanct_first = L.first or dict(t=float(self._last_d.time), kind='xfrc', at='before mj_step',
                                                 body='undeclared test load')
            self.unsanct_peak = max(self.unsanct_peak, L.peak)

    def _state_breaks(self):
        """State discontinuities of the episode ledger, in the form of the mutation list (a write to qpos / qvel /
        act / time outside the engine is reported like a write to the model)."""
        if self.ledger is None:
            return []
        self.ledger.check()                   # also a write after the last step, before the outcome is read
        return [dict(t=b['t'], fields=list(b['fields'])) for b in self.ledger.breaks]

    def _winch(self, d):
        m, deep, n = self.m, {}, int(d.ncon)
        if n:
            dist = np.asarray(d.contact.dist[:n])
            geom = np.asarray(d.contact.geom[:n]).reshape(n, 2)
            for i in np.flatnonzero(dist < -self.winch.depth):
                for g, o in ((int(geom[i][0]), int(geom[i][1])), (int(geom[i][1]), int(geom[i][0]))):
                    nm = self._wl.get(g)
                    if nm is not None and -dist[i] > deep.get(nm, (0.0, None))[0]:
                        deep[nm] = (float(-dist[i]), m.geom(o).name or m.body(int(m.geom_bodyid[o])).name)
        self.winch.sample(d.time, float(m.opt.timestep), deep)

    def invalid(self):
        """Reasons why this episode may not be scored (a known simulator limitation was active); [] when there is none.
        Not part of `clean()`: the forces and the model are in order, the episode is outside what the simulator claims."""
        r = self.winch.reason()
        return [r] if r else []

    def summary(self, d=None):
        d = d or getattr(self, '_last_d', None)
        if self.ledger is not None:
            self._ledger_forces()
        muts, warn = list(self.mutations) + self._state_breaks(), self.warn.copy()
        if d is not None:
            mut = mutated(self.fp0, self._fp())
            if mut:
                muts.append(dict(t=float(d.time), fields=mut))
            warn = warn + np.array([w.number for w in d.warning])
        warn = {k: int(v) for k, v in zip(WARN, warn) if v}
        out = dict(steps=self.n, dt=float(self.m.opt.timestep), option_hash=option_hash(self.m),
                   solver=dict(niter_max=self.niter_max, niter_mean=self.niter_sum / max(self.n, 1),
                               steps_at_limit=int(self.n_limit), nefc_max=self.nefc_max, ncon_max=self.ncon_max,
                               warnings=warn),
                   forces=dict(unsanctioned_xfrc_steps=self.unsanct_x, unsanctioned_qfrc_steps=self.unsanct_q,
                               peak=self.unsanct_peak, first=self.unsanct_first),
                   mutations=muts,
                   overrides=dict(writes=self.ov_writes + (self.ov.n if self.ov is not None else 0),
                                  active=len(self.ov.native) if self.ov is not None else 0,
                                  fingerprint=self.ov.fingerprint() if self.ov is not None else '0'))
        out['winch_hold'] = self.winch.summary()
        out['invalid'] = self.invalid()
        if self.ledger is not None:
            out['ledger'] = self.ledger.summary()
        if self.energy_on and self.E is not None:
            out['energy'] = dict(dE=self.E - self.E0, w_act=self.w_act, w_act_positive=self.w_act_pos, w_ext=self.w_ext,
                                 w_weld=self._weld(), e_flex_released=self._flex(),
                                 residual_end=self.E - self.E0 - self.w_act - self.w_ext - self._weld() + self._fb,
                                 residual_max=self.R_max,
                                 rebound_max=self.rebound, gain_max=self.gain, gain_t=self.gain_t, ke_max=self.ke_max, topo_dE=list(self.topo_dE))
        return out

    def clean(self, d=None):
        """No unsanctioned force and no model mutation so far."""
        d = d or getattr(self, '_last_d', None)
        if self.ledger is not None:
            self._ledger_forces()
        return not (self.unsanct_x or self.unsanct_q or self.mutations or mutated(self.fp0, self._fp())
                    or self._state_breaks())


def merge_solver(stats):
    """Aggregate the 'solver' dicts of several episode summaries."""
    stats = [s for s in stats if s]
    if not stats:
        return {}
    w = {}
    for s in stats:
        for k, v in s.get('warnings', {}).items():
            w[k] = w.get(k, 0) + v
    return dict(episodes=len(stats), niter_max=max(s['niter_max'] for s in stats),
                niter_mean=float(np.mean([s['niter_mean'] for s in stats])),
                steps_at_limit=int(sum(s['steps_at_limit'] for s in stats)), nefc_max=max(s['nefc_max'] for s in stats),
                warnings=w)
