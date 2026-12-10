"""Parametrised primitive programs: one primitive sequence per task family, shared by every body.

A Program maps a parameter vector to a controller for forge.tasks.core.evaluate.  The binding to a body is generic:
drives are the velocity actuators of the core's component (forge.tasks.rig.Rig / assembly.base.Base), joints are the
position actuators in chain order, sensors are found by module type.  No body name appears in this file.

Each family has two spaces:
  primary     the scripted reference's own knobs (its values are the default point, so candidate 0 of the primary IS the
              reference controller) -- speed, stop margin, stand-off, lay angle, aim offset on top of the geometric aim
  specialist  a superset: two-phase speed profile, reverse run-up, acceleration ramp, every joint free (no IK)
`lift` maps a primary solution into the specialist space, so the specialist can start from it.

Primitives used (all closed-loop on simulated pose, all through actuator setpoints): drive_to (line drive with heading
hold, taper and stall give-up), stop, retreat, posture (joint setpoints), aim (sensor axis onto a surveyed point), dwell.
C2 adds: traverse (F5, F13; diagonal edge crossing and stall retries for the specialist), pick-and-place (F1, F4),
hook-and-pull (F2, F6 drawer), valve (F6), and the sealed families' programs (F5 gap, F6 door, F7, F12: sanity runs only).
Not covered: F10 (waits for K-wrist compliance), turning manoeuvres, wheelbarrow / inchworm, multi-body."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from forge.tasks.rig import Rig

GIVE_UP = 4.0        # [s] without 5 mm of progress before a drive primitive stops trying (reference: 15 s)


@dataclass(frozen=True)
class P:
    name: str
    lo: float
    hi: float
    default: float
    log: bool = False

    def decode(self, u):
        u = float(np.clip(u, 0.0, 1.0))
        return self.lo * (self.hi / self.lo) ** u if self.log else self.lo + (self.hi - self.lo) * u

    def encode(self, x):
        x = float(np.clip(x, self.lo, self.hi))
        return math.log(x / self.lo) / math.log(self.hi / self.lo) if self.log else (x - self.lo) / (self.hi - self.lo)


class Program:
    """space(task) -> [P]; run(task, theta dict) -> info dict.  controller(theta) is what evaluate() takes."""
    family = ''
    mode = ''

    def space(self, task):
        raise NotImplementedError

    def run(self, task, th):
        raise NotImplementedError

    def decode(self, task, u):
        return {p.name: p.decode(x) for p, x in zip(self.space(task), u)}

    def encode(self, task, th):
        return np.array([p.encode(th.get(p.name, p.default)) for p in self.space(task)])

    def default(self, task):
        return np.array([p.encode(p.default) for p in self.space(task)])

    def controller(self, u, info=None):
        def ctl(task):
            from forge.tasks.core import Stop
            try:
                out = self.run(task, self.decode(task, u))
            except Unbound as e:
                task.notes.append(f'no binding: the body has no {e}')
                raise Stop('controller') from None
            if info is not None:
                info.update(out or {})
        return ctl


class Unbound(Exception):
    """The body has no module this program needs (no gripper, no hook, ...): the label is a failure with that note."""


# ------------------------------------------------------------------------------------------------- binding helpers
def pos_joints(task):
    """[(uid, k)] of the position-controlled joints, in morphology (chain) order."""
    c = task.c
    order = list(c.scene.morph.units)
    js = [(u, k) for (u, k), (aid, sg, mode) in c.acts.items() if mode == 'pos' and aid is not None]
    return sorted(js, key=lambda j: (order.index(j[0]), j[1]))


def joint_range(task, j):
    aid = task.c.acts[j][0]
    lo, hi = task.c.model.actuator_ctrlrange[aid]
    return float(lo), float(hi)


def sensors(task):
    return [u for u, t in task.c.scene.morph.units.items() if t in ('cam', 'lidar')]


def guard(task, name):
    return next((g for g in task.guards if g.name == name), None)


def _run_up(rig, d):
    if d > 0.01:
        rig.drive_to(rig.pose2('core')[0] - d, reverse=True, give_up=GIVE_UP)
        rig.stop(0.1)


# ------------------------------------------------------------------------------------------------- F3 push
class F3Push(Program):
    """C2: two-phase speed and reverse run-up are primary parameters (C1 found them with the specialist)."""
    family, mode = 'F3', 'primary'

    def space(self, task):
        return [P('v0', 0.03, 0.40, 0.05, log=True), P('v1', 0.03, 0.40, 0.05, log=True), P('lead', -0.01, 0.06, 0.004),
                P('taper', 0.5, 8.0, 1.5, log=True), P('runup', 0.0, 0.25, 0.0)]

    def run(self, task, th):
        return _push(task, th['v0'], th['v1'], th['lead'], th['taper'], th['runup'], 0.5)


class F3PushX(Program):
    family, mode = 'F3', 'specialist'

    def space(self, task):
        return F3Push().space(task) + [P('ramp', 0.2, 3.0, 0.5, log=True), P('retries', 0.0, 2.99, 0.0), P('back', 0.03, 0.25, 0.10)]

    def lift(self, task, th, info):
        return dict(th, ramp=0.5, retries=0.0, back=0.10)

    def run(self, task, th):
        return _push(task, th['v0'], th['v1'], th['lead'], th['taper'], th['runup'], th['ramp'], int(th['retries']), th['back'])


def _push(task, v0, v1, lead, taper, runup, ramp, retries=0, back=0.10):
    """Push the object along +x until its centre is `lead` short of the goal: speed v0 over the first half of the
    way, v1 over the second, tapering near the goal; optional reverse run-up first; on a stall back off by `back` and
    come again, at most `retries` times.  Then stop and back off."""
    rig = Rig(task)
    gx = float(task.meta['goal'][0])
    rem = lambda: gx - float(task.pos('obj')[0]) - lead
    r0 = rem()
    _run_up(rig, runup)
    for k in range(retries + 1):
        ok = True
        if abs(v1 - v0) > 1e-9 and rem() > 0.5 * r0:
            ok = rig.drive_to(rem=rem, cruise=v0, ramp=ramp, taper=1e3, give_up=GIVE_UP, until=lambda r: rem() <= 0.5 * r0)
        if ok:
            ok = rig.drive_to(rem=rem, cruise=v1, ramp=ramp, taper=taper, give_up=GIVE_UP)
        if ok or k == retries:
            break
        _run_up(rig, back)
    rig.stop(0.3)
    rig.drive_to(rig.pose2('core')[0] - 0.10, reverse=True, give_up=GIVE_UP)
    rig.stop(0.2)
    return {}


# ------------------------------------------------------------------------------------------------- F8 look
def _dwell(task, T=3.5, need=1.2):
    g = guard(task, 'view_dwell')
    task.run(T, until=(lambda: g.run >= need) if g is not None else None, every=5)


class F8Look(Program):
    family, mode = 'F8', 'primary'

    def space(self, task):
        return [P('dx', -0.40, 0.05, 0.0), P('lay', 0.2, 1.0, 1.0), P('aim', -0.35, 0.35, 0.0)]

    def run(self, task, th):
        """Drive to the stand-off (+dx), lay the sensor forward with the first joint (fraction `lay` of 90 deg), point
        its optical axis at the surveyed target with the last joint (+ `aim` offset), hold still."""
        rig = Rig(task)
        js, cams = pos_joints(task), sensors(task)
        rig.drive_to(task.meta['x_stand'] + th['dx'], give_up=GIVE_UP)
        rig.stop(0.2)
        q = {j: 0.0 for j in js}
        if js:
            j0 = js[0]
            q[j0] = rig.bend_sign(*j0) * th['lay'] * (math.pi / 2 - 0.01)
            rig.set_joint(j0[0], q[j0], j0[1])
            task.run(1.0)
            if len(js) > 1 and cams:
                jl = js[-1]
                b = task.body_id(f'{cams[0]}/p0')
                p, R = task.d.xpos[b], task.d.xmat[b].reshape(3, 3)
                t = task.meta['target']
                dep = math.atan2(p[2] - t[2], t[0] - p[0])              # depression of the sight line
                elev = math.asin(float(np.clip(R[2, 0], -1, 1)))        # elevation of the optical axis (module +x) now
                lo, hi = joint_range(task, jl)
                q[jl] = float(np.clip(rig.bend_sign(*jl) * (dep + elev + th['aim']), lo, hi))
                rig.set_joint(jl[0], q[jl], jl[1])
        _dwell(task)
        return dict(q={f'{u}:{k}': v for (u, k), v in q.items()})


class F8LookX(Program):
    family, mode = 'F8', 'specialist'

    def space(self, task):
        ps = [P('dx', -0.60, 0.10, 0.0)]
        for u, k in pos_joints(task):
            lo, hi = joint_range(task, (u, k))
            ps.append(P(f'q:{u}:{k}', lo, hi, 0.0))
        return ps

    def lift(self, task, th, info):
        out = dict(dx=th['dx'])
        out.update({f'q:{k}': v for k, v in (info.get('q') or {}).items()})
        return out

    def run(self, task, th):
        """Stand-off and every joint setpoint free (no IK, no aim rule)."""
        rig = Rig(task)
        rig.drive_to(task.meta['x_stand'] + th['dx'], give_up=GIVE_UP)
        rig.stop(0.2)
        for u, k in pos_joints(task):
            rig.set_joint(u, th[f'q:{u}:{k}'], k)
        task.run(1.0)
        _dwell(task)
        return dict(q={f'{u}:{k}': th[f'q:{u}:{k}'] for u, k in pos_joints(task)})


# ------------------------------------------------------------------------------------------------- F11 push over
def _tilt(task):
    R = task.d.xmat[task.body_id('obj')].reshape(3, 3)
    return math.acos(float(np.clip(R[2, 2], -1, 1)))


class F11Tip(Program):
    family, mode = 'F11', 'primary'

    def space(self, task):
        return [P('v', 0.02, 0.30, 0.05, log=True), P('margin', -0.05, 0.30, 0.06), P('retreat', 0.05, 0.30, 0.15)]

    def run(self, task, th):
        return _tip(task, th['v'], th['v'], th['margin'], th['retreat'], 0.0, 0.5)


class F11TipX(Program):
    family, mode = 'F11', 'specialist'

    def space(self, task):
        return [P('v0', 0.02, 0.40, 0.05, log=True), P('v1', 0.02, 0.40, 0.05, log=True), P('margin', -0.10, 0.40, 0.06),
                P('retreat', 0.0, 0.30, 0.15), P('runup', 0.0, 0.25, 0.0), P('ramp', 0.2, 3.0, 0.5, log=True)]

    def lift(self, task, th, info):
        return dict(v0=th['v'], v1=th['v'], margin=th['margin'], retreat=th['retreat'], runup=0.0, ramp=0.5)

    def run(self, task, th):
        return _tip(task, th['v0'], th['v1'], th['margin'], th['retreat'], th['runup'], th['ramp'])


def _tip(task, v0, v1, margin, retreat, runup, ramp):
    """Push at v0 until the box starts to rotate (3 deg), at v1 until it is `margin` past its balance angle, stop
    and back away by `retreat` while it falls; optional reverse run-up first."""
    rig = Rig(task)
    bal = task.meta['balance']
    _run_up(rig, runup)
    x = rig.pose2('core')[0]
    ok = True
    if abs(v1 - v0) > 1e-9:
        ok = rig.drive_to(x + 1.5, cruise=v0, ramp=ramp, give_up=GIVE_UP, until=lambda r: _tilt(task) > 0.05)
    if ok:
        rig.drive_to(x + 1.5, cruise=v1, ramp=ramp, give_up=GIVE_UP, until=lambda r: _tilt(task) > bal + margin)
    rig.stop(0.1)
    if retreat > 0.005:
        rig.drive_to(rig.pose2('core')[0] - retreat, reverse=True, give_up=GIVE_UP)
    rig.stop(0.2)
    return {}


# ------------------------------------------------------------------------------------------------- traverse (F5, F13)
def _traverse(task, x_goal, edges, policy, cruise, ramp, yaw=0.0, retries=0, back=0.15, patience=15.0):
    """Drive the core to x_goal along +x under the D0023 speed policy (CRAWL while a driven element is at an edge; the
    edge speed is NOT a parameter).  yaw != 0: cross the edges on a diagonal (heading `yaw` from 0.45 m before the
    first edge to 0.45 m past the last one), so the wheels of an axle meet the edge one after the other.  On a stall
    (no 5 mm of progress for `patience` s) back off by `back` and come again, at most `retries` times."""
    from forge.tasks.rig import CRAWL
    from forge.sim.assembly.base import wrap
    rig = Rig(task)
    if abs(yaw) < 1e-3 and retries == 0:
        ok = rig.drive_to(x_goal, edges=edges, policy=policy, cruise=cruise, ramp=ramp, give_up=patience)
        return dict(stalled=not ok)
    st = dict(v=0.0, x=rig.pose2('core')[0], t=task.t, stalled=False)
    dt = 0.01

    def ctl(_):
        x, _, th, _, _ = rig.pose2('core')
        diag = bool(edges) and edges[0] - 0.45 <= x <= edges[-1] + 0.45
        h = yaw if diag else 0.0
        target = min(rig.policy_speed(edges, policy, cruise), max(CRAWL, 1.5 * abs(x_goal - x)))
        if abs(wrap(th - h)) > 0.15:
            target = min(target, CRAWL)                       # turning: skid-steer scrubs
        st['v'] += float(np.clip(target - st['v'], -ramp * dt, ramp * dt))
        rig.base.cmd_w(st['v'], float(np.clip(-2.0 * wrap(th - h), -0.6, 0.6)))

    def done(_):
        x = rig.pose2('core')[0]
        if x > st['x'] + 0.005:
            st.update(x=x, t=task.t)
        elif task.t - st['t'] > patience:
            st['stalled'] = True
            return True
        return x >= x_goal - 0.002
    for k in range(retries + 1):
        st.update(stalled=False, x=rig.pose2('core')[0], t=task.t)
        rig.run(1e9, ctl, until=done)
        if not st['stalled'] or k == retries:
            break
        rig.base._wi = 0.0
        rig.drive_to(rig.pose2('core')[0] - back, reverse=True, give_up=GIVE_UP)
        st['v'] = 0.0
    rig.base._wi = 0.0
    return dict(stalled=st['stalled'])


class Cross(Program):
    """F5 step / gap crossing and F13 shuttle: one line drive that stops `margin` past the far zone.  C2 fix: the
    diagonal edge crossing (yaw) is a primary parameter -- the specialist found it for B2c on a step and on a sill.
    yaw = 0 exactly is the reference controller (rig.drive_to); any other value uses the heading-hold loop of _traverse."""
    mode = 'primary'

    def __init__(self, family, ramp0):
        self.family, self.ramp0 = family, ramp0

    def space(self, task):
        return [P('cruise', 0.08, 0.30, 0.20, log=True), P('ramp', 0.1, 2.0, self.ramp0, log=True), P('margin', 0.03, 0.25, 0.08 if self.family == 'F5' else 0.10),
                P('yaw', 0.0, 0.45, 0.0)]

    def goal(self, task, th):
        m = task.meta
        return (m['far_x'] if self.family == 'F5' else m['D']) + m['rear'] + th['margin']

    def run(self, task, th, retries=0, back=0.15, patience=15.0):
        m = task.meta
        out = _traverse(task, self.goal(task, th), m['edges'], m['policy'], th['cruise'], th['ramp'], th['yaw'], retries, back, patience)
        rig = Rig(task)
        if abs(th['yaw']) >= 1e-3 or retries:
            rig.run(4.0, lambda r: rig.base.cmd_w(0.0, float(np.clip(-2.0 * rig.pose2('core')[2], -0.6, 0.6))),
                    until=lambda r: abs(rig.pose2('core')[2]) < 0.02)
            rig.base._wi = 0.0
        rig.stop(0.2 if self.family == 'F5' else 0.3)
        return out


class CrossX(Cross):
    mode = 'specialist'

    def space(self, task):
        return Cross.space(self, task) + [P('retries', 0.0, 2.99, 0.0), P('back', 0.05, 0.30, 0.15), P('patience', 3.0, 15.0, 15.0)]

    def lift(self, task, th, info):
        return dict(th, retries=0.0, back=0.15, patience=15.0)

    def run(self, task, th):
        return Cross.run(self, task, th, int(th['retries']), th['back'], th['patience'])


# ------------------------------------------------------------------------------------------------- pick and place (F1, F4)
def _need(it, what):
    try:
        return next(it)
    except StopIteration:
        raise Unbound(what) from None


class PickPlace(Program):
    mode = 'primary'

    def __init__(self, family):
        self.family = family

    def space(self, task):
        return [P('v', 0.05, 0.25, 0.10, log=True), P('grip', 0.6, 2.0, 1.0, log=True), P('lift', 0.02, 0.10, 0.04), P('v_low', 0.02, 0.12, 0.05, log=True)]

    def run(self, task, th):
        return _pick_place(task, **th)


class PickPlaceX(PickPlace):
    mode = 'specialist'
    EXTRA = dict(arm=1.5, dzg=0.0, dxg=0.0, drel=-0.001, back=0.06, t_open=0.6)

    def space(self, task):
        return PickPlace.space(self, task) + [P('arm', 0.5, 3.0, 1.5, log=True), P('dzg', -0.03, 0.03, 0.0), P('dxg', -0.02, 0.02, 0.0),
                                              P('drel', -0.004, 0.010, -0.001), P('back', 0.03, 0.15, 0.06), P('t_open', 0.3, 1.5, 0.6)]

    def lift(self, task, th, info):
        return dict(th, **self.EXTRA)


def _pick_place(task, v, grip, lift, v_low, arm=1.5, dzg=0.0, dxg=0.0, drel=-0.001, back=0.06, t_open=0.6):
    """forge.tasks.pickplace.pick_place with its constants as parameters: level the gripper at the object's height
    (+dzg), drive in at v until the pad centre is dxg past the object, close at grip x the T0 friction rule (inside the
    gripper's rated command range), lift by `lift`, carry at v, lower at v_low to drel above the surface, open, retreat."""
    from forge.tasks.pickplace import tip_site, grip_command, PAD
    from forge.tasks.core import Stop
    rig = Rig(task)
    m = task.meta
    try:
        site, g = tip_site(task.c)
    except StopIteration:
        raise Unbound('gripper') from None
    lim = dict(task.c.spec(g).limits)
    F = float(np.clip(grip * grip_command(task.c, g, m['mass'], m.get('obj_mu')), lim['grip_min'], lim['grip_max']))
    zg = m['z_grasp'] + dzg
    pad_f = lambda: float(rig.site(site)[0][0] + PAD * rig.site(site)[1][0, 0])
    hold = lambda z: (lambda r: rig.arm.servo(site, z=z, pitch=0.0))
    rig.grip(g, -lim['grip_max'])
    q = rig.solve_forward(site, z=zg, pitch=0.0)
    if q is None:
        task.notes.append('no IK solution for the grasp height')
        raise Stop('controller')
    rig.arm.move(q, speed=arm)
    rig.servo_to(site, T=2.0, z=zg, pitch=0.0)
    x_obj = float(task.pos('obj')[0]) + dxg
    q_pre = lim['stroke'] / 2 - m['width'] / 2 - 0.006

    def approach(r):
        rig.arm.servo(site, z=zg, pitch=0.0)
        rig.grip(g, lim['grip_max'] if task.c.q(task.d, g, 0) < q_pre else 0.0)
    rig.drive_to(rem=lambda: x_obj - pad_f(), cruise=v, tick=approach, give_up=GIVE_UP)
    rig.stop(0.2)
    rig.close_on(g, m['width'], F, hold(zg), margin=0.0007, hold=0.4)
    z_carry = max(zg, m['z_release']) + lift
    rig.servo_to(site, T=3.0, z=z_carry, pitch=0.0)
    gx = float(m['goal'][0])
    rig.drive_to(rem=lambda: gx - float(task.pos('obj')[0]), cruise=v, tick=hold(z_carry), give_up=GIVE_UP)
    rig.stop(0.2)
    zr = m['z_release'] + drel
    T_low = max(z_carry - zr, 0.0) / v_low
    t0 = task.t

    def lower(r):
        rig.arm.servo(site, z=z_carry + (zr - z_carry) * min(1.0, (task.t - t0) / max(T_low, 1e-6)), pitch=0.0)
        rig.base.cmd(float(np.clip(3.0 * (gx - float(task.pos('obj')[0])), -0.05, 0.05)), 0.0)
    rig.run(T_low + 0.3, lower)
    rig.base.cmd(0.0, 0.0)
    rig.run(0.4, hold(zr))
    rig.grip(g, -lim['grip_max'])
    rig.run(t_open, hold(zr))
    rig.drive_to(rig.pose2('core')[0] - back, reverse=True, cruise=v, tick=hold(zr), give_up=GIVE_UP)
    rig.stop(0.2)
    return dict(grip_N=round(F, 2))


# ------------------------------------------------------------------------------------------------- hook and pull (F2, F6 drawer)
def _tool(task, types, what):
    from forge.tasks.f06_mechanism import _tip
    try:
        return _tip(task, types)
    except StopIteration:
        raise Unbound(what) from None


class HookPull(Program):
    """kind 'F2': hook the object's staple through the aperture and drag it into the zone; 'drawer': hook the pull bar
    and reverse to the target travel."""
    mode = 'primary'
    #            z_hi   z_lo   dx     lead    (reference constants of hook_out / pull_drawer)
    REF = dict(F2=(0.085, 0.020, 0.030, 0.050), drawer=(0.085, 0.025, 0.028, 0.002))

    def __init__(self, family, kind):
        self.family, self.kind = family, kind

    def space(self, task):
        zh, zl, dx, lead = self.REF[self.kind]
        return [P('v', 0.05, 0.25, 0.10, log=True), P('z_lo', 0.0, 0.05, zl), P('dx', 0.0, 0.06, dx),
                P('lead', *((0.01, 0.20) if self.kind == 'F2' else (-0.008, 0.02)), lead)]

    def run(self, task, th):
        return _hook_pull(task, self.kind, th['v'], th['v'], self.REF[self.kind][0], th['z_lo'], th['dx'], th['lead'])


class HookPullX(HookPull):
    mode = 'specialist'

    def space(self, task):
        return HookPull.space(self, task) + [P('v_pull', 0.03, 0.30, 0.10, log=True), P('z_hi', 0.05, 0.14, self.REF[self.kind][0]),
                                             P('slack', 0.0, 0.03, 0.012), P('arm', 0.3, 2.0, 0.8, log=True), P('runup', 0.0, 0.02, 0.0)]

    def lift(self, task, th, info):
        return dict(th, v_pull=th['v'], z_hi=self.REF[self.kind][0], slack=0.012, arm=0.8, runup=0.0)

    def run(self, task, th):
        return _hook_pull(task, self.kind, th['v'], th['v_pull'], th['z_hi'], th['z_lo'], th['dx'], th['lead'], th['slack'], th['arm'], th['runup'])


def _hook_pull(task, kind, v, v_pull, z_hi, z_lo, dx, lead, slack=0.012, arm=0.8, runup=0.0):
    """Hold the hook z_hi above the bar, drive in until the tooth is dx past it, lower to z_lo, (optionally let the
    hook run `runup` forward to take slack for a moving start), reverse at v_pull until the pulled thing is `lead`
    from its target, slacken, lift the hook out, retreat (F2)."""
    from forge.tasks.core import Stop
    rig = Rig(task)
    m = task.meta
    site, _ = _tool(task, ('hook',), 'hook')
    zh, zl = m['bar_z'] + z_hi, m['bar_z'] + z_lo
    at = lambda z: (lambda r: rig.arm.servo(site, z=z))
    q = rig.solve_forward(site, z=zh)
    if q is None:
        task.notes.append('no IK solution above the bar'); raise Stop('controller')
    rig.arm.move(q, speed=arm)
    rig.servo_to(site, T=2.0, z=zh)
    tooth = lambda: float(rig.site(site)[0][0] + 0.052)
    rig.drive_to(rem=lambda: (m['bar_x'] + dx + runup) - tooth(), cruise=v, tick=at(zh), give_up=GIVE_UP)
    rig.stop(0.2)
    rig.servo_to(site, T=2.0, z=zl)
    if kind == 'F2':
        rem = lambda: float(task.pos('obj')[0]) - (m['zone'] - lead)
    else:
        rem = lambda: m['travel'] - float(task.d.sensor('drawer/pos').data[0]) - lead
    rig.drive_to(rem=rem, reverse=True, cruise=v_pull, tick=at(zl), give_up=GIVE_UP)
    rig.stop(0.3)
    if slack > 0.001:
        rig.drive_to(rig.pose2('core')[0] + slack, cruise=0.05, tick=at(zl), give_up=GIVE_UP)
    rig.stop(0.1)
    rig.servo_to(site, T=2.0, z=zh)
    if kind == 'F2':
        rig.drive_to(rig.pose2('core')[0] - 0.10, reverse=True, cruise=v, tick=at(zh), give_up=GIVE_UP)
    rig.stop(0.2)
    return {}


# ------------------------------------------------------------------------------------------------- F6 valve
class Valve(Program):
    family, mode = 'F6', 'primary'

    def space(self, task):
        return [P('v', 0.05, 0.25, 0.10, log=True), P('rate', 0.3, 2.5, 1.0, log=True), P('over', -0.05, 0.20, 0.05), P('grip', 0.3, 1.0, 1.0)]

    def run(self, task, th):
        return _valve(task, **th)


class ValveX(Valve):
    mode = 'specialist'

    def space(self, task):
        return Valve.space(self, task) + [P('dz', -0.02, 0.02, 0.0), P('dx', -0.02, 0.02, 0.0), P('rest', 0.0, 6.0, 0.0),
                                          P('arm', 0.3, 2.0, 0.8, log=True), P('t_open', 0.3, 1.5, 0.8)]

    def lift(self, task, th, info):
        return dict(th, dz=0.0, dx=0.0, rest=0.0, arm=0.8, t_open=0.8)


def _valve(task, v, rate, over, grip, dz=0.0, dx=0.0, rest=0.0, arm=0.8, t_open=0.8):
    """Level the arm at the stem height (+dz), drive the open gripper onto the grip block (+dx), clamp at grip x the
    rated maximum, turn the twist wrist at `rate` rad/s to the target (+over), resting `rest` s after every full turn
    (winding temperature), let go, back away."""
    from forge.tasks.core import Stop
    from forge.tasks.f06_mechanism import BLOCK
    rig = Rig(task)
    m = task.meta
    site, g = _tool(task, ('grip', 'gripS'), 'gripper')
    tw = _need((u for u, t in task.c.scene.morph.units.items() if t == 'JLt'), 'twist wrist')
    lim = dict(task.c.spec(g).limits)
    z = m['z'] + dz
    q = rig.solve_forward(site, z=z, pitch=0.0)
    if q is None:
        task.notes.append('no IK solution at the stem height'); raise Stop('controller')
    rig.arm.move(q, speed=arm)
    hold = lambda r: rig.arm.servo(site, z=z, pitch=0.0)
    rig.servo_to(site, T=2.0, z=z, pitch=0.0)
    pad = lambda: float(rig.site(site)[0][0] + 0.105)
    rig.drive_to(rem=lambda: m['block_x'] + dx - pad(), cruise=v, tick=hold, give_up=GIVE_UP)
    rig.stop(0.2)
    rig.close_on(g, BLOCK, float(np.clip(grip * lim['grip_max'], lim['grip_min'], lim['grip_max'])), hold)
    read = lambda: abs(float(task.d.sensor('valve/angle').data[0]))
    st = dict(a=0.0, rest_until=-1.0, turns=0)
    dt = task.c.model.opt.timestep * rig.every()

    def turn(r):
        if task.t >= st['rest_until']:
            st['a'] = min(m['target'] + over, st['a'] + rate * dt)
            if rest > 0.05 and st['a'] >= 2 * math.pi * (st['turns'] + 1):
                st['turns'] += 1; st['rest_until'] = task.t + rest
        rig.set_joint(tw, st['a'])
        hold(r)
    n_turns = m['target'] / (2 * math.pi)
    rig.run(m['target'] / rate + rest * n_turns + 3.0, turn, until=lambda r: read() >= m['target'] - 0.01)
    rig.grip(g, -lim['grip_max'])
    rig.run(t_open, hold)
    rig.drive_to(rig.pose2('core')[0] - 0.12, reverse=True, cruise=v, tick=hold, give_up=GIVE_UP)
    rig.stop(0.2)
    return {}


# ------------------------------------------------------------------------------------------------- sealed families
# Written for completeness; run ONLY through forge.control.label.sanity (one logged instance each, default point, no
# search: D0030 ruling 1).  Constants are those of forge.tasks.readiness, exposed as parameters, untuned.
class Wide(Program):
    """Specialist space of a sealed family: the primary's parameters with ranges widened by half about the default.
    Never searched on a sealed instance."""
    mode = 'specialist'

    def __init__(self, prim):
        self.prim, self.family = prim, prim.family

    def space(self, task):
        out = []
        for p in self.prim.space(task):
            if p.log:
                out.append(P(p.name, p.lo / 1.5, p.hi * 1.5, p.default, True))
            else:
                w = 0.25 * (p.hi - p.lo)
                out.append(P(p.name, p.lo - w, p.hi + w, p.default))
        return out

    def lift(self, task, th, info):
        return dict(th)

    def run(self, task, th):
        return self.prim.run(task, th)


class ForkLift(Program):
    family, mode = 'F7', 'primary'
    TINE = 0.25

    def space(self, task):
        return [P('v', 0.02, 0.12, 0.05, log=True), P('under', 0.005, 0.04, 0.020), P('insert', 0.04, 0.16, 0.08),
                P('rate', 0.01, 0.06, 0.025, log=True), P('over', 0.01, 0.08, 0.040)]

    def run(self, task, th):
        rig = Rig(task)
        m = task.meta
        site, _ = _tool(task, ('fork',), 'fork')
        kw = dict(pitch=0.0) if len(rig.arm.joints()) > 1 else {}
        tip = lambda: rig.site(site)[0] + self.TINE * rig.site(site)[1][:, 0]

        def hold(z_tip):
            return lambda r: rig.arm.servo(site, z=z_tip - self.TINE * float(rig.site(site)[1][2, 0]), **kw)
        z_in = max(m['c0'] - th['under'], 0.03)
        rig.run(3.0, hold(z_in))
        rig.drive_to(rem=lambda: m['x_edge'] + th['insert'] - float(tip()[0]), cruise=th['v'], tick=hold(z_in))
        rig.stop(0.2)
        z_up = m['c0'] + m['rise'] + th['over']
        T_up = (z_up - z_in) / th['rate']
        t0 = task.t
        rig.run(T_up + 0.5, lambda r: hold(z_in + (z_up - z_in) * min(1.0, (task.t - t0) / T_up))(r))
        rig.run(m['hold'] + 2.5, hold(z_up))
        return {}


class Door(Program):
    """Push-side door: a body with a yawing boom (a J-L bend joint about the vertical) opens the leaf to `ang` by
    driving, swings the boom to finish, and drives through; any other body drives straight through at v."""
    family, mode = 'F6', 'primary'

    def space(self, task):
        return [P('v', 0.04, 0.25, 0.10, log=True), P('ang', 25.0, 60.0, 45.0), P('T_swing', 1.5, 8.0, 4.0, log=True)]

    def run(self, task, th):
        from forge.tasks.common import extent
        rig = Rig(task)
        x0 = task.meta['x_door']
        boom = [u for u, t in task.c.scene.morph.units.items() if t == 'JLb'
                and abs(float(task.d.xaxis[task.c.model.joint(task.c.joints[(u, 0)][0]).id][2])) > 0.9]
        if not boom:
            rig.drive_to(x0 + 0.1 + task.meta.get('length', 0.45) + 0.1, cruise=th['v'])
            rig.stop(0.3)
            return dict(strategy='drive_through')
        j = boom[0]
        sg = -rig.bend_sign(j, about=(0.0, 0.0, 1.0))
        ang = lambda: math.degrees(float(task.d.sensor('door/angle').data[0]))
        rig.drive_to(x0 + 2.0, cruise=th['v'], until=lambda r: ang() >= th['ang'])
        rig.stop(0.3)
        t0, T = task.t, th['T_swing']
        rig.run(T + 0.5, lambda r: rig.set_joint(j, sg * (math.pi / 2 - 0.05) * min(1.0, (task.t - t0) / T)))
        rig.drive_to(rem=lambda: x0 + 0.13 + extent(task, (-1, 0, 0)), cruise=th['v'])
        rig.stop(0.3)
        return dict(strategy='boom_sweep')


class Hoist(Program):
    """F12 pit hoist with a jib crane (forge.tasks.readiness.hoist with its speeds and offsets as parameters)."""
    family, mode = 'F12', 'primary'

    def space(self, task):
        return [P('v', 0.04, 0.15, 0.08, log=True), P('creep', 0.01, 0.05, 0.02, log=True), P('reel', 0.03, 0.15, 0.08, log=True),
                P('carry', 0.03, 0.12, 0.06, log=True), P('beyond', 0.0, 0.05, 0.025), P('clear', 0.04, 0.15, 0.08)]

    def run(self, task, th):
        from forge.sim import ops
        rig = Rig(task)
        c, d = task.c, task.d
        units = c.scene.morph.units
        w = _need((u for u, t in units.items() if t == 'winch'), 'winch')
        hk = _need((u for u, t in units.items() if t == 'hook'), 'hook')
        st = dict(L=ops.hang_line(c, d, w, 0.15))
        hook = lambda: task.pos(f'{hk}/p0')
        obj = lambda: task.pos('obj')
        core_x = lambda: float(rig.pose2('core')[0])
        off = float(hook()[0]) - core_x()
        DZ = 0.083

        def line(to_z=None, rate=None):
            rate = th['reel'] if rate is None else rate

            def f(r=None):
                dt = task.c.model.opt.timestep * rig.every()
                if to_z is not None:
                    st['L'] += float(np.clip(15.0 * (hook()[2] - to_z), -1.0, 1.0)) * rate * dt
                c.ctrl(d, w, st['L'])
            return f
        bar_x = float(obj()[0])
        z_eng = float(obj()[2]) + DZ
        rig.drive_to(bar_x - 0.085 - off, cruise=th['v'], tick=line(z_eng + 0.05), ramp=1.5); rig.stop(0.2)
        rig.run(12.0, line(z_eng), until=lambda r: abs(hook()[2] - z_eng) < 0.0015)
        rig.run(1.0, line(z_eng))
        rig.drive_to(rem=lambda: bar_x - 0.020 - float(hook()[0]), cruise=th['creep'], tick=line(z_eng), taper=4.0); rig.stop(0.3)
        rig.drive_to(bar_x + th['beyond'] - off, cruise=th['creep'], tick=line(z_eng), taper=4.0, give_up=4.0); rig.stop(0.3)
        rig.run(4.0, line(z_eng + 0.06, rate=0.25 * th['reel']), until=lambda r: hook()[2] >= z_eng + 0.055)
        z_clear = task.meta['goal'][2] + th['clear'] + DZ
        rig.run(12.0, line(z_clear), until=lambda r: hook()[2] >= z_clear - 0.003)
        gx = float(task.meta['goal'][0])
        rig.drive_to(core_x() - (float(obj()[0]) - gx), reverse=True, cruise=th['carry'], tick=line(), ramp=2.0, taper=0.6); rig.stop(1.0)
        z_set = task.meta['goal'][2] + DZ - 0.006
        rig.run(6.0, line(z_set, rate=0.5 * th['reel']), until=lambda r: abs(hook()[2] - z_set) < 0.0015)
        rig.run(0.5, line(z_set))
        rig.drive_to(core_x() - 0.07, reverse=True, cruise=0.03, tick=line(z_set)); rig.stop(0.2)
        rig.run(3.0, line(z_set + 0.15), until=lambda r: hook()[2] >= z_set + 0.14)
        return {}


# ------------------------------------------------------------------------------------------------- registry
_door, _fork, _hoist = Door(), ForkLift(), Hoist()
PROGRAMS = {
    ('F1', None): (PickPlace('F1'), PickPlaceX('F1')),
    ('F2', None): (HookPull('F2', 'F2'), HookPullX('F2', 'F2')),
    ('F3', None): (F3Push(), F3PushX()),
    ('F4', None): (PickPlace('F4'), PickPlaceX('F4')),
    ('F5', 'step_up'): (Cross('F5', 0.5), CrossX('F5', 0.5)),
    ('F5', 'step_down'): (Cross('F5', 0.5), CrossX('F5', 0.5)),
    ('F5', 'slope'): (Cross('F5', 0.5), CrossX('F5', 0.5)),
    ('F6', 'drawer'): (HookPull('F6', 'drawer'), HookPullX('F6', 'drawer')),
    ('F6', 'valve'): (Valve(), ValveX()),
    ('F8', None): (F8Look(), F8LookX()),
    ('F11', None): (F11Tip(), F11TipX()),
    ('F13', None): (Cross('F13', 0.3), CrossX('F13', 0.3)),
    # sealed (H4s / H4t): forge.control.label.sanity only
    ('F5', 'gap'): (Cross('F5', 0.5), CrossX('F5', 0.5)),
    ('F6', 'door'): (_door, Wide(_door)),
    ('F7', None): (_fork, Wide(_fork)),
    ('F12', None): (_hoist, Wide(_hoist)),
}
SEALED = (('F5', 'gap'), ('F6', 'door'), ('F7', None), ('F12', None))
NOT_COVERED = dict(F10='precision insertion: waits for K-wrist compliance in the simulator (D0031)')


def get(family, mode, subtype=None):
    if (family, subtype) not in PROGRAMS:
        raise KeyError(f'no label program for {family}{"." + subtype if subtype else ""}: covered {sorted(k[0] + ("." + k[1] if k[1] else "") for k in PROGRAMS)}')
    return PROGRAMS[(family, subtype)][0 if mode == 'primary' else 1]
