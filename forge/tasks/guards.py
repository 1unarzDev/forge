"""Success guards as hooks of forge.sim.episode.Episode (T0 s0 G1-G6 and the family guards).

Every guard reads MuJoCo state (xmat, contacts, velocities) and the episode's own event list; none reads a
controller.  Each has rebind(ep) (ids are looked up again after every recompile) and post(ep) (after every engine
step and after the limit rules of that step).  A guard that is violated records the first violation in `.bad`
(dict with t, kind and the measured value) and keeps its peak statistics in `.stats`; the task runner stops the
episode on a terminal guard.  `Flag` guards never fail an episode, they label it."""
from __future__ import annotations
import math
import numpy as np
import mujoco
from forge.validate.contact import robot_geoms, body_geoms, named_geoms

G1_EVENTS = ('break', 'thermal_trip', 'rod_side', 'lin_overload', 'pin_shear', 'hub_moment', 'payload')
Z = np.array([0.0, 0.0, 1.0])
G = 9.81


def geom_mask(model, geoms):
    m = np.zeros(model.ngeom, bool)
    if geoms:
        m[list(geoms)] = True
    return m


def contact_forces(model, d, A, B):
    """Contacts between geom masks A and B: list of (world force on the B side [3], contact index)."""
    n = d.ncon
    if n == 0:
        return []
    g = d.contact.geom[:n]
    fwd = A[g[:, 0]] & B[g[:, 1]]
    rev = A[g[:, 1]] & B[g[:, 0]]
    out, f6 = [], np.zeros(6)
    for i in np.flatnonzero(fwd | rev):
        mujoco.mj_contactForce(model, d, int(i), f6)
        F = d.contact[int(i)].frame.reshape(3, 3).T @ f6[:3]
        out.append((F if fwd[i] else -F, int(i)))
    return out


def touching(d, A, B):
    n = d.ncon
    if n == 0:
        return False
    g = d.contact.geom[:n]
    hit = (A[g[:, 0]] & B[g[:, 1]]) | (A[g[:, 1]] & B[g[:, 0]])
    return bool((hit & (d.contact.dist[:n] < 1e-4)).any())


class Guard:
    name = 'guard'
    terminal = True

    def __init__(self):
        self.bad = None
        self.stats = {}

    def rebind(self, ep):
        pass

    def post(self, ep):
        pass

    def trip(self, ep, kind, **detail):
        if self.bad is None:
            self.bad = dict(t=float(ep.d.time), guard=self.name, kind=kind, **detail)

    def peak(self, key, v):
        if v > self.stats.get(key, -math.inf):
            self.stats[key] = float(v)

    def report(self):
        return dict(name=self.name, ok=self.bad is None, bad=self.bad, stats=dict(self.stats))


class Operability(Guard):
    """G1 (D0020, extended to every family by D0021): for the whole episode every core stays within `limit` degrees
    of its support plane in pitch and in roll and is never inverted; no connector breaks, no face goes over its
    rating (the 30 ms low-passed break rule of the episode loop), no drive trips thermally, no module overloads.
    `support(pos)` returns the candidate unit normals of the support plane under a core at `pos` (default: world z;
    on a slope the terrain normal; near a slope's foot or crest both, and the smaller tilt counts)."""
    name = 'G1_operability'

    def __init__(self, cores=None, limit=30.0, support=None, events=G1_EVENTS):
        super().__init__()
        self.cores, self.limit, self.support, self.kinds = cores, limit, support, set(events)
        self.n_ev = 0

    def rebind(self, ep):
        m, morph = ep.c.model, ep.c.scene.morph
        cores = self.cores or [u for u, t in morph.units.items() if ep.c.spec(u).family == 'X-core' or t == 'core']
        self.bodies = [(u, m.body(f'{u}/p0').id) for u in cores]

    def tilt(self, ep, b):
        R = ep.d.xmat[b].reshape(3, 3)
        best = None
        for n in (self.support(ep.d.xpos[b]) if self.support else (Z,)):
            v = R.T @ np.asarray(n, float)
            if v[2] <= 0:
                cand = (180.0, 180.0, True)
            else:
                cand = (abs(math.degrees(math.atan2(v[0], v[2]))), abs(math.degrees(math.atan2(v[1], v[2]))), False)
            if best is None or max(cand[:2]) < max(best[:2]):
                best = cand
        return best

    def post(self, ep):
        for u, b in self.bodies:
            pitch, roll, inv = self.tilt(ep, b)
            self.peak('pitch_deg', pitch); self.peak('roll_deg', roll)
            if inv:
                self.trip(ep, 'inverted', core=u)
            elif pitch > self.limit or roll > self.limit:
                self.trip(ep, 'tilt', core=u, pitch=pitch, roll=roll)
        ev = ep.events
        if len(ev) > self.n_ev:
            for e in ev[self.n_ev:]:
                if e['kind'] in self.kinds:
                    self.trip(ep, e['kind'], key=str(e['key']))
                    self.stats.setdefault('events', []).append(e['kind'])
            self.n_ev = len(ev)


class ForceAlarm(Guard):
    """G6 rigid-environment alarm, also the rated anchors and mounts: the contact force that everything else puts on
    the named fixed geoms (prefix match) must stay below `limit` [N].  The alarm reads the 30 ms low-passed
    magnitude (the same filter as the face ratings; one stiff solver step is not an overload); the raw peak is kept
    in stats.  `axis` restricts the reading to one world direction (e.g. lateral force on a hole)."""

    def __init__(self, name, prefixes, limit, tau=0.03, axis=None, lateral=False, raw=False, by='all'):
        super().__init__()
        self.by = by                    # 'robot': count only what the robot puts on the named geoms (a hinged leaf
                                        # touching its own post is not load on the mount)
        self.name, self.prefixes, self.limit, self.tau, self.axis, self.raw = name, tuple(prefixes), limit, tau, axis, raw
        self.lateral = lateral          # with `axis`: read the force perpendicular to it instead of along it
        self.f = 0.0

    def rebind(self, ep):
        m = ep.c.model
        g = set()
        for p in self.prefixes:
            g |= named_geoms(m, p)
        self.B = geom_mask(m, g)
        self.A = ~self.B
        self.A[[i for i in range(m.ngeom) if m.geom_bodyid[i] == 0 and i not in g]] = False   # world on world: none
        if self.by == 'robot':
            self.A = geom_mask(m, robot_geoms(ep.c))

    def post(self, ep):
        m, d = ep.c.model, ep.d
        F = np.zeros(3)
        for f, _ in contact_forces(m, d, self.A, self.B):
            F += f
        if self.axis is not None:
            a = np.asarray(self.axis, float)
            x = float(np.linalg.norm(F - (F @ a) * a)) if self.lateral else abs(float(F @ a))
        else:
            x = float(np.linalg.norm(F))
        al = m.opt.timestep / (self.tau + m.opt.timestep)
        self.f += al * (x - self.f)
        self.peak('raw_peak_N', x); self.peak('filtered_peak_N', self.f)
        if (x if self.raw else self.f) > self.limit:
            self.trip(ep, 'force_alarm', force=float(x if self.raw else self.f), limit=self.limit)


class Crush(Guard):
    """F4: the contact force any one body puts on the object stays below its crush limit at EVERY physics step
    (raw, no filter).  Support surfaces listed in `exempt` (prefixes of fixed geoms) are not counted when
    `count_support` is False: an object resting on a table is not being crushed by it."""

    def __init__(self, obj, limit, exempt=(), name='crush', t_arm=0.3):
        super().__init__()
        self.name, self.obj, self.limit, self.exempt = name, obj, limit, tuple(exempt)
        self.t_arm = t_arm          # the object is placed 0.5 mm above its support at compile time: let it land first

    def rebind(self, ep):
        m = ep.c.model
        self.O = geom_mask(m, body_geoms(m, self.obj))
        ex = set()
        for p in self.exempt:
            ex |= named_geoms(m, p)
        self.A = ~self.O
        if ex:
            self.A[list(ex)] = False
        self.gb = m.geom_bodyid

    def post(self, ep):
        m, d = ep.c.model, ep.d
        if d.time < self.t_arm:
            return
        per = {}
        for f, i in contact_forces(m, d, self.A, self.O):
            c = d.contact[i]
            other = c.geom1 if self.O[c.geom2] else c.geom2
            b = int(self.gb[other])
            per[b] = per.get(b, 0.0) + f
        x = max((float(np.linalg.norm(v)) for v in per.values()), default=0.0)
        self.peak('peak_N', x)
        if x > self.limit:
            self.trip(ep, 'crushed', force=x, limit=self.limit)


class BodyMotion(Guard):
    """Limits on one free body, each optional: speed [m/s] (`when(ep)` gates it), downward speed, tilt from its
    start attitude [deg], horizontal travel from its start [m], low-passed acceleration [m/s2] (tau 30 ms)."""

    def __init__(self, name, body, speed=None, down_speed=None, tilt=None, travel=None, accel=None, tau=0.03, when=None,
                 t_arm=0.0):
        super().__init__()
        self.name, self.body = name, body
        self.lim = dict(speed=speed, down_speed=down_speed, tilt=tilt, travel=travel, accel=accel)
        self.tau, self.when, self.t_arm = tau, when, t_arm
        self.R0 = self.p0 = self.v_prev = None
        self.a = np.zeros(3)

    def rebind(self, ep):
        m = ep.c.model
        self.b = m.body(self.body).id
        self.dof = int(m.body_dofadr[self.b])
        if self.R0 is None:
            mujoco.mj_forward(m, ep.d)
            self.R0 = ep.d.xmat[self.b].reshape(3, 3).copy()
            self.p0 = ep.d.xpos[self.b].copy()

    def post(self, ep):
        d, L = ep.d, self.lim
        if d.time < self.t_arm:
            return
        v = d.qvel[self.dof:self.dof + 3].copy()          # free joint: world linear velocity
        sp = float(np.linalg.norm(v))
        self.peak('speed', sp)
        if self.v_prev is not None:
            dt = ep.c.model.opt.timestep
            al = dt / (self.tau + dt)
            self.a += al * ((v - self.v_prev) / dt - self.a)
            self.peak('accel', float(np.linalg.norm(self.a)))
        self.v_prev = v
        gate = self.when is None or self.when(ep)
        if L['speed'] is not None and gate and sp > L['speed']:
            self.trip(ep, 'speed', speed=sp, limit=L['speed'])
        if L['down_speed'] is not None and gate and -v[2] > L['down_speed']:
            self.trip(ep, 'dropped', down_speed=float(-v[2]), limit=L['down_speed'])
        if L['accel'] is not None and self.stats.get('accel', 0.0) > L['accel']:
            self.trip(ep, 'accel', accel=self.stats['accel'], limit=L['accel'])
        if L['tilt'] is not None:
            R = d.xmat[self.b].reshape(3, 3)
            t = math.degrees(math.acos(float(np.clip((R @ self.R0.T)[2, 2], -1, 1))))
            self.peak('tilt_deg', t)
            if t > L['tilt']:
                self.trip(ep, 'tilt', tilt=t, limit=L['tilt'])
        if L['travel'] is not None:
            s = float(np.linalg.norm((d.xpos[self.b] - self.p0)[:2]))
            self.peak('travel', s)
            if s > L['travel']:
                self.trip(ep, 'travel', travel=s, limit=L['travel'])


class CoreAccel(Guard):
    """F5: low-passed (30 ms) acceleration of every core below `limit` [m/s2] (no launches)."""
    name = 'core_accel'

    def __init__(self, limit=30.0, tau=0.03):
        super().__init__()
        self.limit, self.tau, self.prev, self.a = limit, tau, {}, {}

    def rebind(self, ep):
        m, morph = ep.c.model, ep.c.scene.morph
        self.bodies = [m.body(f'{u}/p0').id for u, t in morph.units.items() if t == 'core']

    def post(self, ep):
        d, dt = ep.d, ep.c.model.opt.timestep
        al = dt / (self.tau + dt)
        for b in self.bodies:
            v = d.cvel[b][3:].copy()
            if b in self.prev:
                a = self.a.get(b, np.zeros(3))
                a = a + al * ((v - self.prev[b]) / dt - a)
                self.a[b] = a
                x = float(np.linalg.norm(a))
                self.peak('accel', x)
                if x > self.limit and d.time > 0.2:
                    self.trip(ep, 'launch', accel=x, limit=self.limit)
            self.prev[b] = v


class PushReport(Guard):
    """F3 sustained-push report (not a failure): contact force of the robot on the object along `axis`, low-passed
    at 0.25 s, with the raw peak; `impulsive` is set when the object advanced while the mean push was below
    0.9 x resistance (V0-1: the episode must then be re-run at T2)."""
    name = 'push_report'
    terminal = False

    def __init__(self, obj, resistance, axis=(1, 0, 0), tau=0.25):
        super().__init__()
        self.obj, self.res, self.axis, self.tau = obj, resistance, np.asarray(axis, float), tau
        self.f, self.sum, self.n, self.x0 = 0.0, 0.0, 0, None

    def rebind(self, ep):
        m = ep.c.model
        self.O = geom_mask(m, body_geoms(m, self.obj))
        self.R = geom_mask(m, robot_geoms(ep.c))
        self.b = m.body(self.obj).id

    def post(self, ep):
        m, d = ep.c.model, ep.d
        x = sum((float(f @ self.axis) for f, _ in contact_forces(m, d, self.R, self.O)), 0.0)
        al = m.opt.timestep / (self.tau + m.opt.timestep)
        self.f += al * (x - self.f)
        self.peak('raw_peak_N', x); self.peak('sustained_peak_N', self.f)
        px = float(d.xpos[self.b] @ self.axis)
        if self.x0 is None:
            self.x0 = px
        if abs(float(d.cvel[self.b][3:] @ self.axis)) > 0.005:       # only while the object is moving
            self.sum += x; self.n += 1
        mean = self.sum / max(self.n, 1)
        self.stats.update(mean_push_while_moving_N=mean, advanced_m=px - self.x0, resistance_N=self.res,
                          impulsive=bool(px - self.x0 > 0.02 and mean < 0.9 * self.res))


class AuditGuard(Guard):
    """G5: forge.validate.audit.Audit run beside the episode loop (bookkeeping only; the trajectory is unchanged).
    Fails on an unsanctioned applied force or a mutated model; the energy books are optional (they cost about as
    much as the step itself)."""
    name = 'G5_audit'

    def __init__(self, energy=False):
        super().__init__()
        self.energy, self.audit, self.qp = energy, None, None

    def rebind(self, ep):
        from forge.validate.audit import Audit
        if self.audit is None:
            self.audit = Audit(ep.c.model, ep.d, energy=self.energy, overrides=getattr(ep, 'overrides', None))
        else:
            self.audit.rebind(ep.c.model, ep.d, overrides=getattr(ep, 'overrides', None))
        self.qp = None

    def pre(self, ep):
        self.qp, self.qv = ep.d.qpos.copy(), ep.d.qvel.copy()

    def post(self, ep):
        if self.qp is None or len(self.qp) != ep.c.model.nq:       # the step recompiled the scene
            return
        self.audit.post(ep.d, self.qp, self.qv)
        if self.audit.unsanct_x or self.audit.unsanct_q:
            self.trip(ep, 'unsanctioned_force', first=self.audit.unsanct_first)
        inv = self.audit.invalid()
        if inv:      # a known simulator limitation is active (L-WINCH, D0092): the episode is INVALID, neither pass nor fail
            self.trip(ep, 'invalid_episode', invalid=True, reasons=inv)

    def report(self):
        r = super().report()
        r['invalid'] = [] if self.audit is None else self.audit.invalid()
        if self.audit is not None and self.audit.n:
            s = self.audit.summary()
            r['stats'] = dict(steps=s['steps'], solver=s['solver'], forces=s['forces'], mutations=len(s['mutations']),
                              energy=s.get('energy'))
            if s['mutations'] and r['ok']:
                r['ok'], r['bad'] = False, dict(kind='model_mutation', guard=self.name, fields=s['mutations'][0]['fields'])
        return r


def episode_invalid(outcome):
    """Reasons why the outcome of forge.tasks.core.evaluate is INVALID (the audit found a known simulator limitation
    active, D0092); [] for a valid episode.  An invalid episode is neither a pass nor a fail: whoever counts outcomes
    asks this first and reports the episode apart."""
    out = []
    for g in outcome.get('guards', []):
        out += [x for x in g.get('invalid', []) if x not in out]
    v = outcome.get('violation') or {}
    if not out and v.get('invalid'):                     # the guards' own list is the later, fuller reading of the same holds
        out = list(v.get('reasons', []))
    return out


class Settle:
    """G3 settled read.  Quiet = every task object slower than 0.02 m/s and 0.05 rad/s and (unless `hold`) no contact
    between the robot and a task object.  settled(ep) is True once that has held for `window` (2 s) without a break;
    `t_read` is then the time of the read."""

    def __init__(self, objects, joints=(), hold=False, window=2.0, v=0.02, w=0.05):
        self.objects, self.joints, self.hold, self.window, self.v, self.w = list(objects), list(joints), hold, window, v, w
        self.since = None

    def rebind(self, ep):
        m = ep.c.model
        self.bodies = [m.body(o).id for o in self.objects]
        self.dofs = [int(m.joint(j).dofadr[0]) for j in self.joints]
        self.jrev = [int(m.joint(j).type[0]) == 3 for j in self.joints]
        og = set()
        for o in self.objects:
            og |= body_geoms(m, o)
        for j in self.joints:
            og |= body_geoms(m, m.body(int(m.joint(j).bodyid[0])).name)
        self.O = geom_mask(m, og)
        self.R = geom_mask(m, robot_geoms(ep.c))

    def quiet(self, ep):
        d = ep.d
        for b in self.bodies:
            if np.linalg.norm(d.cvel[b][3:]) > self.v or np.linalg.norm(d.cvel[b][:3]) > self.w:
                return False
        for dof, rev in zip(self.dofs, self.jrev):
            if abs(d.qvel[dof]) > (self.w if rev else self.v):
                return False
        return self.hold or not touching(d, self.R, self.O)

    def post(self, ep):
        if self.quiet(ep):
            if self.since is None:
                self.since = float(ep.d.time)
        else:
            self.since = None

    def settled(self, ep):
        return self.since is not None and ep.d.time - self.since >= self.window
