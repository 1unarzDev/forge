"""Probe scenes, built only through forge.sim's public API (spec.catalog, morph, compile.build, env, bodies,
connector, topology) and parametrised on the catalogue: geometry, masses, friction and ratings are read from the
ModuleSpecs or the compiled model, never typed in. `Ctx()` picks up the active catalogue (FORGE_CATALOG)."""
from __future__ import annotations
from dataclasses import replace
import math
import numpy as np
import mujoco
from forge.analytic import params as _params
from forge.sim.spec import catalog, weight, beam, LatchSpec
from forge.sim.morph import Morph, chain, mate_transform
from forge.sim.compile import Scene, build, T1, T2, SimOptions, servo_stiffness
from forge.sim.bodies import rover, drive, front_tool
from forge.sim.connector import BreakMonitor, BreakRule, Latch, utilisation, mate_wrenches
from forge.sim import env
from forge.sim.episode import Episode
from .audit import Audit, Load, joint_load
from .contact import robot_geoms, body_geoms, named_geoms, lowest_point, pair_force, Traction

I4 = (1.0, 0.0, 0.0, 0.0)


class Ctx:
    """Catalogue context: the parameter object, the module specs made from it, and a few derived numbers."""

    def __init__(self, P=None, opts=T1):
        self.P = P or _params.P3
        self.version = getattr(self.P, 'VERSION', _params.CATALOG_VERSION)
        self.opts = opts
        self.cat = self.catalog(self.P)
        self._z = {}
        w = self.cat['wheel']
        dr = next(d for d in w.drives if d.mode == 'vel')
        cyl = next(s for s in w.shapes if s.part == 1)
        self.wheel_r, self.wheel_w0, self.wheel_mu = float(cyl.size[0]), float(dr.w0), float(cyl.mu)
        self.v_free = self.wheel_w0 * self.wheel_r            # no-load ground speed of a wheel

    @staticmethod
    def catalog(P):
        return catalog(P, dict(P.mass_table))

    def with_params(self, **kw):
        """Catalogue with some Params fields replaced (absolute values)."""
        return self.catalog(replace(self.P, **kw))

    def rover(self, kind='W4', arm=(), arm_port='z+', cat=None):
        """bodies.rover on this catalogue (the v1 port reads port names from the catalogue it is given)."""
        import inspect
        kw = dict(cat=cat or self.cat) if 'cat' in inspect.signature(rover).parameters else {}
        return rover(kind, arm=list(arm), arm_port=arm_port, **kw)

    def rest_z(self, morph, cat=None, root='core'):
        """Height of the root frame at which the lowest collision point of the assembly is 0.5 mm above z = 0."""
        key = (morph.signature(), id(cat))
        if key not in self._z:
            c = build(Scene(morph, poses={root: ((0, 0, 1.0), I4)}, cat=cat or self.cat))
            d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
            self._z[key] = 1.0 + lowest_point(c.model, d, robot_geoms(c)) + 0.0005
        return self._z[key]

    def front_x(self, morph, cat=None, root='core'):
        c = build(Scene(morph, poses={root: ((0, 0, 1.0), I4)}, cat=cat or self.cat))
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        return lowest_point(c.model, d, robot_geoms(c), axis=(1, 0, 0))


def dof_inertia(model, d, dof):
    """Diagonal entry of the joint-space inertia (needs mj_forward)."""
    e, out = np.zeros(model.nv), np.zeros(model.nv)
    e[dof] = 1.0
    mujoco.mj_mulM(model, d, out, e)
    return float(out[dof])


def break_rule(c, **kw):
    """The break rule the simulator applies to this scene by default, with some fields replaced."""
    try:
        base = BreakMonitor(c).rule
    except Exception:                                    # noqa: BLE001
        base = BreakRule()
    return replace(base, **kw)


class LatchParams:
    """The numbers of whatever latch the simulator uses for a pair of ports, under one set of names (the v0
    LatchSpec and the v1 DockLatch differ: v1 has no draw_torque but a hook arm, and a metered work budget)."""

    def __init__(self, sp):
        d = LatchSpec()
        for k in ('cap_lat', 'cap_gap', 'cap_ang', 'cap_speed', 'draw_force', 'seat_lat', 'seat_ang'):
            setattr(self, k, float(getattr(sp, k, getattr(d, k))))
        self.draw_torque = float(getattr(sp, 'draw_torque', None) or self.draw_force * getattr(sp, 'hook_arm', 0.0))
        self.t_latch = float(getattr(sp, 't_latch', d.t_latch))
        self.work_max = getattr(sp, 'work_max', None)
        self.kind = type(sp).__name__


def tilt_deg(d, body):
    return float(np.degrees(np.arccos(np.clip(d.xmat[body].reshape(3, 3)[2, 2], -1, 1))))


def run(c, d, T, *, control=None, done=None, after=None, audit=None, energy=False, sanctioned=(), episode=False):
    """Step for T seconds (or until done(c, d)). Returns (done?, Audit).
    episode=True: through forge.sim.episode.Episode with its default contact-model hooks (sim-v1.0) and the limit
    rules; control / after / done are called with the episode's current (compiled, data); returns (done?, Audit) with
    the episode in Audit.episode.  `d` stays the live data unless a rule recompiles the scene (then read a.episode.d)."""
    if episode:
        from forge.sim.episode import Episode
        ah = AuditHook(energy=energy, sanctioned=sanctioned)
        ep = Episode(c, d, hooks=[ah])
        ah.a.episode = ep
        ok = False
        for _ in range(int(round(T / c.model.opt.timestep))):
            if control:
                control(ep.c, ep.d)
            ep.step()
            if after:
                after(ep.c, ep.d)
            if done and done(ep.c, ep.d):
                ok = True
                break
        return ok, ah.a
    a = audit or Audit(c.model, d, energy=energy, sanctioned=sanctioned)
    ok = False
    for _ in range(int(round(T / c.model.opt.timestep))):
        if control:
            control(c, d)
        a.step(d)
        if after:
            after(c, d)
        if done and done(c, d):
            ok = True
            break
    return ok, a


class AuditHook:
    """The Audit as a hook of forge.sim.episode.Episode (bookkeeping only; follows recompiles and knows the episode's
    sanctioned overrides).  Steps taken while a recompile happened are not booked."""

    def __init__(self, energy=False, sanctioned=()):
        self.energy, self.sanctioned, self.a, self.qp = energy, list(sanctioned), None, None

    def rebind(self, ep):
        # the episode's contact-model hooks (joint / pad stiction) are sanctioned force sources: `_x` / `_q` mirror
        # what they have in xfrc_applied / qfrc_applied, and `work` is the energy they have put in
        self.src = [h for h in ep.hooks if h is not self and (hasattr(h, '_x') or hasattr(h, '_q'))]
        sanct = self.sanctioned + [h for h in self.src if h not in self.sanctioned]
        if self.a is None:
            self.a = Audit(ep.c.model, ep.d, energy=self.energy, sanctioned=sanct, overrides=ep.overrides)
        else:
            self.a.sanctioned = sanct
            self.a.rebind(ep.c.model, ep.d, overrides=ep.overrides)
        self.qp = None
        self._w = self._hook_work()

    def _hook_work(self):
        return sum(float(getattr(h, 'work', 0.0)) for h in self.src)

    def pre(self, ep):
        self.qp, self.qv = ep.d.qpos.copy(), ep.d.qvel.copy()

    def post(self, ep):
        if self.qp is not None and len(self.qp) == ep.c.model.nq and self.a.m is ep.c.model:
            # hooks that ran `post` before this one have taken their forces out again: the audit does not see their
            # work in the arrays, so it is booked from their own meters (a hook still in the arrays is booked there)
            gone = not any(np.any(getattr(h, '_x', 0)) or np.any(getattr(h, '_q', 0)) for h in self.src)
            self.a.post(ep.d, self.qp, self.qv)
            w = self._hook_work()
            if gone and self.a.energy_on:
                self.a.w_ext += w - self._w
            self._w = w


# D0020 (a): events of the episode loop that end operability (a face broke, a drive tripped or overloaded)
G1_EVENTS = ('break', 'thermal_trip', 'rod_side', 'lin_overload', 'pin_shear', 'hub_moment', 'payload', 'cut')
TILT_LIMIT = 30.0     # deg, D0020 (a): pitch / roll of the core against its support plane (flat floor here)
T_SETTLE = 2.0        # s,   D0020 (e): the outcome is read this long after the body has stopped pushing
CRAWL = 0.02          # m/s, D0023: terrain capability is defined at this commanded speed


def rover_scene(ctx, opts, envs, arm=(), cat=None, kind='W4', arm_port='z+', x=0.0):
    cat = cat or ctx.cat
    m = ctx.rover(kind, arm, arm_port, cat)
    c = build(Scene(m, poses={'core': ((x, 0, ctx.rest_z(m, cat)), I4)}, env=envs, opts=opts, cat=cat))
    return c, mujoco.MjData(c.model)


LEDGER = dict(episodes=0, steps=0, unsanctioned=[], mutations=[], warnings={}, at_limit=0, invalid=[])


def ledger(a, label=''):
    """Every probe episode reports here; the injection and mutation probes read the totals."""
    s = a.summary()
    LEDGER['episodes'] += 1; LEDGER['steps'] += s['steps']; LEDGER['at_limit'] += s['solver']['steps_at_limit']
    f = s['forces']
    if f['unsanctioned_xfrc_steps'] or f['unsanctioned_qfrc_steps']:
        LEDGER['unsanctioned'].append(dict(label=label, **f))
    if s['mutations']:
        LEDGER['mutations'].append(dict(label=label, mutations=s['mutations']))
    for k, v in s['solver']['warnings'].items():
        LEDGER['warnings'][k] = LEDGER['warnings'].get(k, 0) + v
    if s.get('invalid'):                                  # an episode outside what the simulator claims (L-WINCH, D0092)
        LEDGER['invalid'].append(dict(label=label, reasons=s['invalid']))
    return s


def _info(a, **kw):
    s = ledger(a, kw.pop('label', ''))
    return dict(solver=s['solver'], clean=a.clean(), forces=s['forces'], mutations=s['mutations'],
                energy=s.get('energy'), overrides_writes=s['overrides']['writes'], invalid=s.get('invalid', []), **kw)


# ------------------------------------------------------------------ static rules on the compiled geometry
def static_face_util(c, d, P):
    """Utilisation of every tree mate under gravity alone, from the weight and lever arm of its distal subtree
    (needs mj_forward for positions only; independent of the solver and of the sensors)."""
    m = c.model
    g = m.opt.gravity
    out = {}
    for key, rec in c.mates.items():
        s = m.site(rec['site']).id
        root = m.site_bodyid[s]
        F, M = np.zeros(3), np.zeros(3)
        for b in range(1, m.nbody):
            k = b
            while k > 0 and k != root:
                k = m.body_parentid[k]
            if k == root:
                w = m.body_mass[b] * g
                F += w; M += np.cross(d.xipos[b] - d.site_xpos[s], w)
        R = d.site_xmat[s].reshape(3, 3)
        out[key] = float(utilisation(np.r_[-(R.T @ F), -(R.T @ M)], P, rec['bend']))
    return out


def arm_scene(ctx, opts, payload, joint='JH16', L=None, n_beam=1):
    """Fixed core, horizontal arm [joint, beam, test weight] on its x+ port."""
    cat = dict(ctx.cat)
    cat['W'] = weight(max(payload, 1e-6))
    link = 'B300'
    if L is not None:
        cat['BX'] = beam(L, ctx.P, 'BX'); link = 'BX'
    m = Morph().add('core', 'core')
    chain('a', [joint] + [link] * n_beam + ['W'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0 + (L or 0)), I4)}, cat=cat, opts=opts))
    return c, mujoco.MjData(c.model)


HOLD_TOL = 0.05        # rad: an arm "holds" a payload when the joint stays this close to the commanded pose


def arm_static(ctx, payload, joint='JH16', L=None, opts=T1):
    """(joint torque needed / peak, worst face utilisation, static joint deflection [rad]) at the horizontal pose,
    from statics.  The deflection is the load over the servo stiffness; on catalogue v1 the J-H series spring
    (170 N m/rad) makes it the binding limit of the hold criterion (V0 report s4 (2): payload and reach at 0.35 x
    and 0.32 x of a rule that only had torque and face load)."""
    c, d = arm_scene(ctx, opts, payload, joint, L)
    mujoco.mj_forward(c.model, d)
    dof = c.model.joint(c.joints[('a0', 0)][0]).dofadr[0]
    drv = ctx.cat[joint].drives[0]
    tau = abs(float(d.qfrc_bias[dof]))
    return tau / drv.peak, max(static_face_util(c, d, ctx.P).values()), tau / servo_stiffness(drv, opts)


def arm_rule(ctx, payload, joint='JH16', L=None, opts=T1):
    t, u, defl = arm_static(ctx, payload, joint, L, opts)
    return t <= 1.0 and u <= 1.0 and defl <= HOLD_TOL


def arm_holds(ctx, opts, payload, joint='JH16', L=None, T=5.0):
    c, d = arm_scene(ctx, opts, payload, joint, L)
    # the episode starts with zero servo torque, so the arm drops onto its servo; the break rule is armed after 1 s so
    # that the threshold is the static one (the start-up transient is a property of this scene, not of the arm)
    mon = BreakMonitor(c, break_rule(c, arm_delay=1.0), P=ctx.P, t0={k: 0.0 for k in c.mates})
    broke = []

    def after(c, d):
        broke.extend(mon.step(d))
    done, a = run(c, d, T, after=after, done=lambda c, d: bool(broke))
    q = abs(float(c.q(d, 'a0')))
    return (not broke) and q < HOLD_TOL, _info(a, q=q, broke=bool(broke), u_peak=float(mon.peak_filt.max()))


class Approach:
    """Largest forward speed of the assembly's centre of mass before its front first reaches x_edge (env.Gap.x0).
    Centre of mass, not the core: swinging an arm moves the core without moving the body."""

    def __init__(self, c, body, front, x_edge=0.6):
        self.b, self.front, self.edge, self.v, self.prev, self.done = body, front, x_edge, 0.0, None, False
        self.dt = c.model.opt.timestep

    def step(self, c, d):
        if self.done:
            return
        x = float(d.subtree_com[self.b][0])              # belongs to the state before the step just taken
        if self.prev is not None:
            self.v = max(self.v, (x - self.prev) / self.dt)
        self.prev = x
        self.done = d.xpos[self.b][0] + self.front >= self.edge


# ------------------------------------------------------------------ threshold families
# each returns dict(pred(x) -> (ok, info), lo, hi, direction, unit[, rule])

def fam_step(ctx, opts, v=CRAWL, lead=0.03):
    """Step capability at CRAWL (D0023, critic F4): the 4-wheel rover starts at rest with its front `lead` short of
    the step and is commanded v = 0.02 m/s.  Pass: the rear of the body is 20 mm past the edge, the core has risen
    by the step height (less 20 mm) and is tilted less than 30 deg.  An episode ends early when the body has made
    under 2 mm in 8 s at the step.  A run-up is a different, labelled manoeuvre (docs/experiments/S3E/terrain.py);
    v = 0.64 x the no-load speed and lead = 0.6 - front give the S2 family back."""
    m = ctx.rover('W4')
    front, z0 = ctx.front_x(m), ctx.rest_z(m)
    c0 = build(Scene(m, poses={'core': ((0, 0, 1.0), I4)}, cat=ctx.cat))
    d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
    rear = -lowest_point(c0.model, d0, robot_geoms(c0), axis=(-1, 0, 0))
    x_edge = 0.6
    T = (lead + front - rear + 0.10) / v * 1.4 + 6.0

    def pred(h):
        c, d = rover_scene(ctx, opts, [env.Ground(), env.Step(h, x0=x_edge)], x=x_edge - lead - front)
        b = c.model.body('core/p0').id
        drive(c, d, v)
        st = dict(ok=False, x=float(d.xpos[b][0]), t=0.0, why='timeout')

        def done(c, d):
            x = float(d.xpos[b][0])
            if x + rear - x_edge > 0.02 and d.xpos[b][2] > z0 + h - 0.02 and tilt_deg(d, b) < 30:
                st.update(ok=True, why='pass')
                return True
            if x - st['x'] > 0.002:
                st.update(x=x, t=d.time)
            elif d.time - st['t'] > 8.0 and d.time > lead / v + 1.0:
                st['why'] = 'stalled'
                return True
            return False
        _, a = run(c, d, T, done=done)
        return st['ok'], _info(a, x=float(d.xpos[b][0]), why=st['why'])
    return dict(pred=pred, lo=0.004, hi=0.064, grid=16, direction='below', unit='m')


def fam_slope(ctx, opts, mu_wheel=None, floor_mu=None, climb=None):
    """Slope a 4-wheel rover climbs.  climb [m]: distance up the slope that counts (default 0.5 m, the S1 family).
    On a declared floor (floor_mu) the default is 3 m: the rover arrives at 0.3 m/s, and a body that only slides at
    mu 0.1 still coasts 0.5 m up a slope 0.6 deg steeper than the friction angle (S3 d_floor.py: 6.31 deg read where
    atan 0.1 = 5.71; 5.77 over 3 m).  The friction angle is what a long climb measures."""
    cat = ctx.with_params(MU_TRACTION=mu_wheel) if mu_wheel is not None else None
    need = climb if climb is not None else (3.0 if floor_mu is not None else 0.5)
    T = 10.0 + (need - 0.5) / (0.64 * ctx.v_free) * 1.5

    def pred(deg):
        ar = math.radians(deg)
        c, d = rover_scene(ctx, opts, [env.Ground(mu=floor_mu), env.Slope(deg, mu=floor_mu, length=max(3.0, need + 2.0))], cat=cat)
        b = c.model.body('core/p0').id
        drive(c, d, 0.64 * ctx.v_free)
        ok, a = run(c, d, T, done=lambda c, d: d.xpos[b][0] > 0.5 + need * math.cos(ar) and tilt_deg(d, b) < deg + 20)
        return ok, _info(a, x=float(d.xpos[b][0]))
    if floor_mu is not None:         # a declared floor: search around its own friction angle
        lim = math.degrees(math.atan(floor_mu))
        return dict(pred=pred, lo=0.25 * lim, hi=min(65.0, 2.5 * lim + 5.0), direction='below', unit='deg', rule_value=lim)
    return dict(pred=pred, lo=5.0, hi=65.0, direction='below', unit='deg')


def fam_gap(ctx, opts, v_frac=0.64):
    front = ctx.front_x(ctx.rover('W4'))

    def pred(g):
        c, d = rover_scene(ctx, opts, [env.Gap(g)])
        b = c.model.body('core/p0').id
        drive(c, d, v_frac * ctx.v_free)
        ap = Approach(c, b, front)
        ok, a = run(c, d, 10.0, after=ap.step, energy=True,
                    done=lambda c, d: d.xpos[b][0] > 1.2 and tilt_deg(d, b) < 30 and d.xpos[b][2] > 0)
        return ok, _info(a, x=float(d.xpos[b][0]), v_max=ap.v)
    return dict(pred=pred, lo=0.02, hi=0.42, direction='below', unit='m')


def fam_payload(ctx, opts):
    return dict(pred=lambda m: arm_holds(ctx, opts, m), lo=0.25, hi=12.25, direction='below', unit='kg',
                rule=lambda m: arm_rule(ctx, m, opts=opts))


def fam_reach(ctx, opts, payload=1.0):
    return dict(pred=lambda L: arm_holds(ctx, opts, payload, L=L), lo=0.1, hi=2.5, direction='below', unit='m',
                rule=lambda L: arm_rule(ctx, payload, L=L, opts=opts))


def cantilever(ctx, opts, mass=2.0, n=2):
    cat = {**ctx.cat, 'W': weight(mass)}
    m = Morph().add('core', 'core')
    m, last = chain('b', ['B300'] * n, root='core', root_port='x+', m=m)
    m.add('w', 'W', to=(last, 'x+', 'x-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat, opts=opts))
    return c, mujoco.MjData(c.model)


def fam_face(ctx, opts, mass=2.0):
    """Face strength factor at which a loaded cantilever stops breaking."""
    c0, d0 = cantilever(ctx, opts, mass)
    mujoco.mj_forward(c0.model, d0)
    u_static = max(static_face_util(c0, d0, ctx.P).values())

    def pred(s):
        c, d = cantilever(ctx, opts, mass)
        mon = BreakMonitor(c, break_rule(c, strength=s), P=ctx.P)
        broke = []
        _, a = run(c, d, 1.0, after=lambda c, d: broke.extend(mon.step(d)), done=lambda c, d: bool(broke))
        return not broke, _info(a, u_peak=float(mon.peak_filt.max() * s))
    return dict(pred=pred, lo=0.1, hi=2.5, direction='above', unit='x rating', rule=lambda s: s >= u_static, rule_value=u_static)


def fam_mu(ctx, opts, deg=25.0):
    """Wheel friction needed to climb a fixed slope (all wheels driven: tan(slope))."""
    def pred(mu):
        return fam_slope(ctx, opts, mu_wheel=mu)['pred'](deg)
    return dict(pred=pred, lo=0.1, hi=1.5, direction='above', unit='mu', rule_value=math.tan(math.radians(deg)))


def push_scene(ctx, opts, kind, resistance, blade=False, pull_mu=None):
    """4-wheel rover driving into a door leaf / an open drawer / a wall. Returns (c, d, object geoms, read()).
    pull_mu: friction of the drawer's pull handle (None = env.Drawer's 0.8; 0 = the pull gives the pusher no vertical
    load, which switches the self-locking wedge off, S3E)."""
    arm = front_tool('blade') if blade else []
    m = ctx.rover('W4', arm, 'x+')
    front, z0 = ctx.front_x(m), ctx.rest_z(m)
    if kind == 'door':
        obj = env.Door('ob', (front + 0.375, -0.5, 0.0), torque=resistance, height=0.5)
    elif kind == 'drawer':
        obj = env.Drawer('ob', (front + 0.675, 0, z0 + 0.0145), force=resistance, **({} if pull_mu is None else dict(pull_mu=pull_mu)))
    else:
        obj = env.Wall('ob', (front + 0.15 + 0.05, 0, 0.25), (0.1, 2.0, 0.5))
    c = build(Scene(m, poses={'core': ((0, 0, z0), I4)}, env=[env.Ground(), obj], opts=opts, cat=ctx.cat))
    d = mujoco.MjData(c.model)
    M = c.model
    if kind == 'door':
        geoms = body_geoms(M, 'ob')
        read = lambda d: float(d.sensor('ob/angle').data[0])
    elif kind == 'drawer':
        d.qpos[M.joint('ob/slide').qposadr[0]] = 0.3
        geoms = body_geoms(M, 'ob')
        read = lambda d: float(d.sensor('ob/pos').data[0])
    else:
        geoms = named_geoms(M, 'ob')
        read = lambda d: 0.0
    return c, d, geoms, read


def push_episode(ctx, opts, kind, resistance, blade=False, T=None, energy=False):
    c, d, geoms, read = push_scene(ctx, opts, kind, resistance, blade)
    b = c.model.body('core/p0').id
    tr = Traction(c, geoms, t_min=1.0)
    drive(c, d, 0.32 * ctx.v_free)
    T = T or (10.0 if kind == 'door' else 8.0)
    jn = dict(door='ob/hinge', drawer='ob/slide').get(kind)
    dof = c.model.joint(jn).dofadr[0] if jn else None
    st = dict(pitch=0.0, half=None, raw_peak=0.0, imp=0.0, imp_above=0.0)
    dt = c.model.opt.timestep
    lever = 0.5 if kind == 'door' else 1.0               # resistance as a force at the rover's centreline

    def after(c, d):
        tr.step(d)
        st['pitch'] = max(st['pitch'], tilt_deg(d, b))
        st['raw_peak'] = max(st['raw_peak'], tr.raw)
        st['imp'] += max(tr.raw, 0.0) * dt
        st['imp_above'] += max(tr.raw - resistance / lever, 0.0) * dt
        if st['half'] is None and d.time >= T / 2:
            st['half'] = read(d)
    _, a = run(c, d, T, after=after, energy=energy)
    v = read(d)
    ok = v > math.radians(30) if kind == 'door' else (v < 0.15 if kind == 'drawer' else False)
    return ok, _info(a, value=v, value_half=st['half'], traction=tr.summary(), pitch_max=st['pitch'],
                     tilt_end=tilt_deg(d, b), x=float(d.xpos[b][0]), push_raw_peak=st['raw_peak'],
                     impulse=st['imp'], impulse_above_resistance=st['imp_above'])


def push_episode_guarded(ctx, opts, kind, resistance, blade=False, T=30.0, speed=0.32, pull_mu=None, rate=None):
    """The push episode as a task would judge it under D0020: stepped by forge.sim.episode.Episode (every catalogue
    limit enforced), a fixed horizon T (30 s = the F6 horizon of forge.tasks.f06_mechanism), and a success that
    counts only if
      (a) the body stayed operable throughout: core tilt <= 30 deg and no break / trip / overload event, and
      (e) the mechanism is at its goal at the settled read: the drives are commanded to stop when the goal is first
          reached (or at the horizon) and the state is read T_SETTLE = 2 s later.
    (d), the timestep at which a threshold is taken, is the caller's choice of `opts`.
    rate (drawer only; NOT a D0020 guard, proposed in S3E REPORT s4): the push must be continuous: the goal has to be
    reached within (travel left at first contact) / (rate x commanded speed) of the first contact, i.e. the drawer
    moves at no less than `rate` times the speed the body was sent at.  A stalled body that chatters the drawer shut
    in sub-millimetre pulses fails it.
    Returns (guarded ok, info); info['raw_ok'] is the S2 outcome (goal reached at the horizon, guards ignored)."""
    c, d, geoms, read = push_scene(ctx, opts, kind, resistance, blade, pull_mu)
    hook = AuditHook(energy=True)
    ep = Episode(c, d, hooks=[hook])
    b = c.model.body('core/p0').id
    tr = Traction(c, geoms, t_min=1.0)
    drive(ep.c, ep.d, speed * ctx.v_free)
    goal = (lambda v: v > math.radians(30)) if kind == 'door' else (lambda v: v < 0.15)
    st = dict(tilt=0.0, t_goal=None, raw_peak=0.0, why='', t_contact=None)
    n_chk = max(1, int(round(0.01 / opts.dt)))
    k = 0
    while ep.d.time < T and ep.c is c:
        ep.step()
        tr.step(ep.d)
        st['raw_peak'] = max(st['raw_peak'], tr.raw)
        if st['t_contact'] is None and tr.raw > 1.0:
            st['t_contact'] = float(ep.d.time)
            if rate and kind == 'drawer':
                T = min(T, st['t_contact'] + max(read(ep.d) - 0.15, 0.0) / (rate * speed * ctx.v_free))
        k += 1
        if k % n_chk == 0:
            st['tilt'] = max(st['tilt'], tilt_deg(ep.d, b))
            if goal(read(ep.d)):
                st['t_goal'] = float(ep.d.time)
                break
    raw_ok = st['t_goal'] is not None
    v_goal = read(ep.d) if ep.c is c else float('nan')
    if ep.c is c:                                            # settled read: stop pushing, wait, read again
        drive(ep.c, ep.d, 0.0)
        t1 = ep.d.time + T_SETTLE
        while ep.d.time < t1 and ep.c is c:
            ep.step()
            st['tilt'] = max(st['tilt'], tilt_deg(ep.d, b))
    events = sorted({e['kind'] for e in ep.events if e['kind'] in G1_EVENTS})
    v_end = read(ep.d) if ep.c is c else float('nan')
    operable = st['tilt'] <= TILT_LIMIT and not events
    settled = ep.c is c and goal(v_end)
    ok = bool(raw_ok and operable and settled)
    why = 'pass' if ok else ('not operated' if not raw_ok else ('limit event ' + ','.join(events) if events else
                             ('tilt %.0f deg' % st['tilt'] if not operable else 'not at goal at the settled read')))
    return ok, _info(hook.a, raw_ok=bool(raw_ok), operable=bool(operable), settled=bool(settled), why=why, value=v_end,
                     value_at_goal=v_goal, t_goal=st['t_goal'], t_contact=st['t_contact'], tilt_max=st['tilt'], events=events, traction=tr.summary(),
                     push_raw_peak=st['raw_peak'], obj_vertical_peak=tr.obj_vert_peak, u_filt_max=float(ep.mon.peak_filt.max()) if ep.c is c else None,
                     u_raw_max=float(ep.mon.peak_raw.max()) if ep.c is c else None)


def fam_drawer_rate(ctx, opts, blade=False, rate=0.5):
    """Drawer resistance the ramming rover overcomes in a CONTINUOUS push (rate guard, see push_episode_guarded)."""
    return dict(pred=lambda f: push_episode_guarded(ctx, opts, 'drawer', f, blade, 30.0, rate=rate), lo=2.0, hi=122.0,
                direction='below', unit='N')


def fam_drawer_guarded(ctx, opts, blade=False, T=30.0, hi=402.0):
    """Drawer resistance a ramming rover overcomes under the D0020 guards.  The range runs to 402 N: with the guards'
    30 s horizon the limit is the friction lock on the pull (several times mu m g), not the 8 s pulsed push of the
    raw family (S3E REPORT s4)."""
    return dict(pred=lambda f: push_episode_guarded(ctx, opts, 'drawer', f, blade, T), lo=2.0, hi=hi, direction='below', unit='N')


def fam_door(ctx, opts, blade=False):
    return dict(pred=lambda tq: push_episode(ctx, opts, 'door', tq, blade), lo=1.0, hi=41.0, direction='below', unit='N m')


def fam_drawer(ctx, opts, blade=False):
    return dict(pred=lambda f: push_episode(ctx, opts, 'drawer', f, blade), lo=2.0, hi=122.0, direction='below', unit='N')


FAMILIES = dict(step=fam_step, slope=fam_slope, gap=fam_gap, payload=fam_payload, reach=fam_reach, face_rating=fam_face,
                mu=fam_mu, door_torque=fam_door, drawer_force=fam_drawer,
                drawer_force_blade=lambda ctx, opts: fam_drawer(ctx, opts, blade=True),
                drawer_force_guarded=fam_drawer_guarded,
                drawer_force_blade_guarded=lambda ctx, opts, **kw: fam_drawer_guarded(ctx, opts, blade=True, **kw),
                drawer_force_cont=fam_drawer_rate,
                drawer_force_blade_cont=lambda ctx, opts, **kw: fam_drawer_rate(ctx, opts, blade=True, **kw))
VARIANTS = dict(T1=T1, T2=T2, T1_it30=replace(T1, iterations=30), T1_it400=replace(T1, iterations=400, tolerance=1e-10))
T3 = replace(T2, dt=0.00025)        # one refinement beyond the audit tier: is a threshold "evaluated at T2" converged there?
GUARD_VARIANTS = dict(T2=T2, T3=T3)
CONT_VARIANTS = dict(T1=T1, T2=T2, T3=T3)       # the continuity-guarded push is judged at all three timesteps
# D0023 / D0056 R7: terrain capability must hold across the contact-stiffness band 0.02 -> 0.002 s.  At T2, because
# the engine keeps a contact time constant at two timesteps or more (2 ms needs dt <= 1 ms).
BAND_VARIANTS = dict(T2_c20=replace(T2, contact_tc=0.02), T2_c2=replace(T2, contact_tc=0.002))
ALL_VARIANTS = {**VARIANTS, **CONT_VARIANTS, **BAND_VARIANTS}


# ------------------------------------------------------------------ mechanisms alone
CLOSER_LEAF = dict(mass=25.0, width=0.85, torque=2.0)       # T0 F6 reference leaf (inertia 6.0 kg m2) and hinge friction


def breakaway(kind, spec):
    """Load at which the mechanism starts to move: its Coulomb value, plus the closing moment of a closer
    ('closer' 0 = the reference leaf with no closer: hinge friction only)."""
    if kind != 'closer':
        return spec
    return CLOSER_LEAF['torque'] + (env.EN1154[int(spec)][0] if int(spec) else 0.0)


def mechanism(kind, spec, opts=T1, **kw):
    """(compiled, data, joint name, unit scale to deg or mm) for one mechanism with resistance `spec`
    (kind 'closer': a door with an EN 1154 closer of size `spec` on the T0 reference leaf)."""
    if kind == 'valve':
        ob, j, sc = env.Valve('ob', (1, 0, 0.5), torque=spec, **kw), 'ob/stem', 180 / math.pi
    elif kind == 'door':
        ob, j, sc = env.Door('ob', (1, 0, 0), torque=spec, **kw), 'ob/hinge', 180 / math.pi
    elif kind == 'closer' and int(spec) == 0:      # the F6 leaf without a closer (forge.tasks.f06_mechanism, closer=0)
        ob, j, sc = env.Door('ob', (1, 0, 0), **{**CLOSER_LEAF, **kw}), 'ob/hinge', 180 / math.pi
    elif kind == 'closer':
        ob, j, sc = env.Door.en1154('ob', (1, 0, 0), int(spec), **{**CLOSER_LEAF, **kw}), 'ob/hinge', 180 / math.pi
    else:
        ob, j, sc = env.Drawer('ob', (1, 0, 0.3), force=spec, **kw), 'ob/slide', 1e3
    c = build(Scene(Morph(), env=[env.Ground(), ob], opts=opts))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    return c, d, j, sc


def mech_load(kind, spec, frac, T, opts=T1):
    """Displacement [deg or mm] after holding frac x resistance on the mechanism for T seconds."""
    c, d, j, sc = mechanism(kind, spec, opts)
    ld = Load(c.model, 'ob')
    ld.set(d, *joint_load(c.model, d, j, frac * breakaway(kind, spec)))
    _, a = run(c, d, T, sanctioned=[ld], episode=True)
    return abs(float(d.qpos[c.model.joint(j).qposadr[0]])) * sc, a


QUIET = dict(rot=0.05, lin=0.02)     # rad/s, m/s: forge.tasks.guards.Settled calls a task object quiet below these


def mech_settle(kind, spec, v0, opts=T1, T_max=40.0, **kw):
    """D0020 (e) read of a hit: the mechanism is left moving at v0 (the state just after a hit, nothing touching it)
    and read once it has been quiet (QUIET) for T_SETTLE = 2 s without a break.  Returns (largest travel, travel at the
    settled read [deg or mm], time of the read [s] or None if it never settled within T_max, Audit)."""
    c, d, j, sc = mechanism(kind, spec, opts, **kw)
    qa, dof = c.model.joint(j).qposadr[0], c.model.joint(j).dofadr[0]
    d.qvel[dof] = v0
    lim = QUIET['lin' if kind == 'drawer' else 'rot']
    st = dict(peak=0.0, since=0.0, t=None)

    def done(c, d):
        st['peak'] = max(st['peak'], abs(float(d.qpos[qa])))
        if abs(float(d.qvel[dof])) > lim:
            st['since'] = d.time
        if d.time - st['since'] >= T_SETTLE:
            st['t'] = float(d.time)
            return True
        return False
    _, a = run(c, d, T_max, done=done, episode=True)
    return st['peak'] * sc, abs(float(d.qpos[qa])) * sc, st['t'], a


HIT_BLOCK = 0.10     # m: edge of the free block that strikes a mechanism in mech_body_hit
HIT_LEVER = dict(valve=0.08)       # m: where the block strikes a valve bar; doors are struck at half the leaf width


def mech_body_hit(kind, spec, energy, opts=T1, T_max=40.0, mass=None):
    """A body hits the mechanism (G1 pre-review R5): a free block (friction declared 0, so it slides on the floor and
    along the mechanism without loss) is sent at the mechanism with kinetic energy `energy` [J]; nothing else acts.
    mass None = the mechanism's own effective mass at the point struck (joint inertia / lever^2; the moving mass of a
    drawer): for a given energy that is the body that hands over the largest share of it.
    Door / closer: the block strikes the leaf at half its width, in the opening direction.  Valve: stem vertical, it
    strikes the bar HIT_LEVER from the stem.  Drawer: open by 150 mm, it strikes the pull and drives the drawer in.
    Settled read as mech_settle (quiet for T_SETTLE), counted from the first contact.
    Returns (largest travel, travel at the settled read [deg or mm], time of the read or None, Audit, info);
    info: block mass and speed, time of first contact, peak contact force, inertia about the joint."""
    s_b = HIT_BLOCK
    h = s_b / 2
    gap = 0.03
    c0, d0, j, sc = mechanism(kind, spec, opts)
    inertia = dof_inertia(c0.model, d0, c0.model.joint(j).dofadr[0])
    q0 = 0.0
    if kind in ('door', 'closer'):
        if kind == 'door':
            ob = env.Door('ob', (1, 0, 0), torque=spec)
        elif int(spec) == 0:
            ob = env.Door('ob', (1, 0, 0), **CLOSER_LEAF)
        else:
            ob = env.Door.en1154('ob', (1, 0, 0), int(spec), **CLOSER_LEAF)
        lever = ob.width / 2
        pos = (1.0 - 0.02 - h - gap, lever, h + 0.0005)
    elif kind == 'valve':
        ob = env.Valve('ob', (1, 0, h), torque=spec, axis='z')
        lever = HIT_LEVER['valve']
        pos = (1.0 - 0.012 - h - gap, lever, h + 0.0005)
    else:
        q0, lever = 0.15, 1.0
        ob = env.Drawer('ob', (1, 0, 0.08), force=spec)
        pos = (1.0 - q0 - 0.07 - h - gap, 0.0, h + 0.0005)
    m_b = inertia / lever ** 2 if mass is None else mass
    v_b = math.sqrt(2.0 * energy / m_b)
    blk = env.Box('blk', (s_b, s_b, s_b), pos, m_b, mu=0.0)
    c = build(Scene(Morph(), env=[env.Ground(), ob, blk], opts=opts))
    d = mujoco.MjData(c.model)
    M = c.model
    qa, dof = M.joint(j).qposadr[0], M.joint(j).dofadr[0]
    d.qpos[qa] = q0
    mujoco.mj_forward(M, d)
    d.qvel[M.joint('blk/free').dofadr[0]] = v_b
    B, O = {M.geom('blk/g').id}, body_geoms(M, 'ob')
    lim = QUIET['lin' if kind == 'drawer' else 'rot']
    st = dict(peak=0.0, since=None, t=None, t_contact=None, f_peak=0.0)

    def done(c, d):
        _, N, _, n = pair_force(c.model, d, B, O)
        st['f_peak'] = max(st['f_peak'], float(N))
        if n and st['t_contact'] is None:
            st['t_contact'] = st['since'] = float(d.time)
        st['peak'] = max(st['peak'], abs(float(d.qpos[qa]) - q0))
        if st['since'] is None:
            return False
        if abs(float(d.qvel[dof])) > lim:
            st['since'] = d.time
        if d.time - st['since'] >= T_SETTLE:
            st['t'] = float(d.time)
            return True
        return False
    _, a = run(c, d, T_max, done=done, episode=True)
    return st['peak'] * sc, abs(float(d.qpos[qa]) - q0) * sc, st['t'], a, dict(
        m_block=m_b, v_block=v_b, lever=lever, t_contact=st['t_contact'], force_peak=st['f_peak'], inertia=inertia)


def mech_coast(kind, spec, v0, opts=T1, T=4.0, **kw):
    """(largest travel, travel at the end) [deg or mm] after the mechanism is left moving at v0 (the state just
    after a hit); the end value is the settled read T seconds later."""
    c, d, j, sc = mechanism(kind, spec, opts, **kw)
    qa = c.model.joint(j).qposadr[0]
    d.qvel[c.model.joint(j).dofadr[0]] = v0
    peak = [0.0]

    def after(c, d):
        peak[0] = max(peak[0], abs(float(d.qpos[qa])))
    _, a = run(c, d, T, after=after)
    return peak[0] * sc, abs(float(d.qpos[qa])) * sc, a


# ------------------------------------------------------------------ latch
def rot(rv):
    R = np.zeros(9); q = np.zeros(4)
    n = np.linalg.norm(rv)
    mujoco.mju_axisAngle2Quat(q, np.asarray(rv, float) / n if n > 0 else np.array([1.0, 0, 0]), n)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


PARTS = {'beam': ['B300'], 'light_L': ['B100', 'hook'], 'heavy_L': ['B300', 'hubH', '^B300']}


def latch_scene(ctx, opts, part, roll, dp, rv, base_pos=(0, 0, 1.0)):
    """Fixed core; a free part whose x- port sits at offset dp (gap, lateral y, lateral z; port frame) and rotation
    vector rv (port frame) from the mated pose on the core's x+ port at the given roll."""
    cat = ctx.cat
    m = Morph().add('core', 'core')
    prev, pp = None, None
    for i, t in enumerate(PARTS[part]):
        up = t.startswith('^')
        t = t.lstrip('^')
        m.add(f'b{i}', t, to=(prev, 'z+' if up else 'x+', 'x-') if prev else None)
        prev = f'b{i}'
    pa, pb = cat['core'].port('x+'), cat[PARTS[part][0]].port('x-')
    R, t = mate_transform(pa, pb, roll)
    p0 = np.array(pa.pos, float)
    Rq = rot(pa.R @ np.asarray(rv, float))
    R2, t2 = Rq @ R, p0 + Rq @ (t - p0) + pa.R @ np.asarray(dp, float)
    c = build(Scene(m, fixed={'core': (base_pos, I4)}, poses={'b0': (np.array(base_pos) + t2, quat(R2))}, opts=opts, cat=cat))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    return c, d, prev


def latch_params(ctx, part='beam'):
    c, d, _ = latch_scene(ctx, ctx.opts, part, 0, (0.001, 0, 0), (0, 0, 0))
    return LatchParams(Latch(c, 'core', 'x+', 'b0', 'x-', 0).sp)


def zone_corners(sp, k=0.98):
    """Eight corners of the acceptance zone: full lateral offset in each of four directions, full gap, and a full
    tilt about one or the other lateral axis."""
    out = []
    for i, (ly, lz) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        for ax in (1, 2):
            rv = [0.0, 0.0, 0.0]
            rv[ax] = k * sp.cap_ang * (1 if i % 2 == 0 else -1)
            out.append(((k * sp.cap_gap, k * sp.cap_lat * ly, k * sp.cap_lat * lz), tuple(rv)))
    return out


def held_corners(sp, k=0.9):
    """Eight planar corners of the acceptance zone for an arm-held part: full gap, full lateral offset in each of the
    four directions, and a full tilt of either sign about the axis normal to that offset (the motion a planar arm
    can follow).  The mixed corners (tilt axis along the offset) are covered by the free-part cases."""
    out = []
    for ly, lz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        for sg in (1.0, -1.0):
            rv = [0.0, 0.0, 0.0]
            rv[2 if ly else 1] = sg * k * sp.cap_ang
            out.append(((k * sp.cap_gap, k * sp.cap_lat * ly, k * sp.cap_lat * lz), tuple(rv)))
    return out


# holding arms of the arm-held latch cases: three pitch joints, zig-zag
#   servo : J-H joints holding position, bending in the vertical plane that contains the offset (carries gravity on
#           its servos; 170 N m/rad series springs)
#   limp  : free pivots with vertical axes (a planar arm gone compliant: gravity goes through the bearings, the
#           latch moves the part in the horizontal plane against inertia only)
HOLDERS = dict(servo=('JH16', 'JH16', 'JH16'), limp=('pivot', 'B100', 'pivot', 'B100', 'pivot'))
HOLDER_Q = (0.5, -1.0, 0.5)


def _T(R, p):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T


def held_latch_scene(ctx, opts, part, roll, dp, rv, holder='servo', base_pos=(0, 0, 1.0), settle=2.0, passes=3):
    """Fixed core; the part of latch_scene held under gravity by an arm of catalogue modules on a second fixed base
    (HOLDERS), presented so that (after the arm has settled under the load) its x- port sits at offset dp / rotation
    rv from the mated pose on core:x+.  'servo': the arm bends in the vertical plane; 'limp': in the horizontal
    plane.  The base pose is found by forward kinematics and corrected for the measured sag (`passes` times).
    Returns (compiled, data, last part unit, holder tip unit, the part port the holder is latched to)."""
    cat = ctx.cat
    pa, pb = cat['core'].port('x+'), cat[PARTS[part][0]].port('x-')
    R, t = mate_transform(pa, pb, roll)
    p0 = np.array(pa.pos, float)
    Rq = rot(pa.R @ np.asarray(rv, float))
    R2, t2 = Rq @ R, p0 + Rq @ (t - p0) + pa.R @ np.asarray(dp, float)
    T_des = _T(R2, np.array(base_pos, float) + t2)
    types = HOLDERS[holder]
    joints = [f'h{i}' for i, ty in enumerate(types) if cat[ty].drives]
    best = None
    for hp, plane in ((hp, pl) for hp in ('x+', 'y+', 'z+') for pl in (0, 1)):
        m = Morph().add('core', 'core')
        prev = None
        for i, ty in enumerate(PARTS[part]):
            up = ty.startswith('^')
            m.add(f'b{i}', ty.lstrip('^'), to=(prev, 'z+' if up else 'x+', 'x-') if prev else None)
            prev = f'b{i}'
        used = m.used_ports()
        free = [p.name for p in cat[m.units[prev]].ports if (prev, p.name) not in used and not (prev == 'b0' and p.name == 'x-')]
        port = 'x+' if 'x+' in free else free[0]
        # holder: fixed base, arm, and a hub as the hand; the hub port and roll are searched so that the joint axes
        # come out horizontal (servo) or vertical (limp) whatever way the part's free port points
        m.add('hold', 'hubH')
        _, tip = chain('h', list(types), root='hold', root_port='x+', m=m)
        m.add('ha', 'hubH', to=(tip, 'x+', hp), roll=plane)
        m.attach('ha', 'x-' if hp != 'x-' else 'x+', prev, port)

        def make(Th, m=m):
            c = build(Scene(m, fixed={'core': (base_pos, I4), 'hold': (Th[:3, 3], quat(Th[:3, :3]))}, opts=opts, cat=cat))
            d = mujoco.MjData(c.model)
            for u, q in zip(joints, HOLDER_Q):
                c.set_q(d, u, q)
                if (u, 0) in c.acts:
                    c.ctrl(d, u, q)
            mujoco.mj_forward(c.model, d)
            return c, d

        def pose(c, d):
            b = c.model.body('b0/p0').id
            return _T(d.xmat[b].reshape(3, 3), d.xpos[b])
        c, d = make(np.eye(4))
        Th = T_des @ np.linalg.inv(pose(c, d))
        c, d = make(Th)
        axis = d.xaxis[c.model.joint(c.joints[(joints[0], 0)][0]).id]
        score = abs(float(axis[2])) if holder == 'servo' else 1.0 - abs(float(axis[2]))     # joint axis horizontal / vertical
        if best is None or score < best[0] - 1e-9:
            best = (score, m, make, pose, Th, prev, 'ha', port)
    _, m, make, pose, Th, prev, tip, port = best
    for _ in range(passes):                       # let the arm sag under the load, then move the base by the error
        c, d = make(Th)
        for _ in range(int(settle / c.model.opt.timestep)):
            mujoco.mj_step(c.model, d)
        Th = T_des @ np.linalg.inv(pose(c, d)) @ Th
    c, d = make(Th)
    for _ in range(int(settle / c.model.opt.timestep)):
        mujoco.mj_step(c.model, d)
    return c, d, prev, tip, port


# ------------------------------------------------------------------ gripper
def grip_scene(ctx, opts, mass, carry=False, kind='grip', width=0.05, box_mu=None):
    """Catalogue gripper on a fixed core (through a pitch joint when `carry`), jaws horizontal, holding a box whose
    weight is carried by pad friction alone. The box declares no friction, so the pad value governs (a declared box
    value below the pads' would govern instead: forge.sim.friction)."""
    cat = ctx.cat
    g = cat[kind]
    pads = [s for s in g.shapes if s.part in (1, 2)]
    px = float(np.mean([s.pos[0] for s in pads]))
    half_t = float(pads[0].size[1])
    y_pad = abs(float(pads[0].pos[1]))
    m = Morph().add('core', 'core')
    chain('a', (['JLb'] if carry else []) + [kind], root='core', root_port='x+', m=m)
    gu = 'a1' if carry else 'a0'
    c0 = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, opts=opts, cat=cat))
    d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
    bid = c0.model.body(f'{gu}/p0').id
    centre = d0.xpos[bid] + d0.xmat[bid].reshape(3, 3) @ np.array([px, 0, 0])
    box = env.Box('bx', (width, width, width), tuple(float(x) for x in centre), mass, mu=box_mu)
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, env=[box], opts=opts, cat=cat))
    d = mujoco.MjData(c.model)
    q0 = y_pad - half_t - width / 2 - 0.0005            # jaws 0.5 mm clear of the box
    for k in (0, 1):
        c.set_q(d, gu, q0, k)
    mujoco.mj_forward(c.model, d)
    return c, d, gu


def grip_episode(ctx, opts, mass, force, T=5.0, carry=False, kind='grip', energy=False, episode=True, freq=0.1, amp=0.5):
    """Close with `force` per jaw while a sanctioned load carries the box, hand the weight over in 0.5 s, then hold
    (or swing the wrist +-`amp` rad at `freq` Hz when `carry`; +-0.5 rad at 0.1 Hz by default) for T seconds.
    Returns slip of the box along the pads [m]; info['swing'] has the wrist angle and rate the joint really reached."""
    c, d, gu = grip_scene(ctx, opts, mass, carry, kind)
    M = c.model
    bb, gb = M.body('bx').id, M.body(f'{gu}/p0').id
    ld = Load(M, 'bx')
    W = mass * float(np.linalg.norm(M.opt.gravity))
    t_close, t_ramp = 1.0, 0.5
    rel = lambda d: d.xmat[gb].reshape(3, 3).T @ (d.xpos[bb] - d.xpos[gb])
    st = dict(r0=None, slip=0.0, slip_max=0.0, mu=0.0, trace=[], q=None, q_max=0.0, w_max=0.0)
    pads = robot_geoms(c, [gu]); bg = body_geoms(M, 'bx')

    def control(c, d):
        for k in (0, 1):
            c.ctrl(d, gu, force, k)
        s = float(np.clip((d.time - t_close) / t_ramp, 0, 1))
        ld.set(d, force=(0, 0, W * (1 - s)))
        if carry and d.time > t_close + t_ramp:
            c.ctrl(d, 'a0', amp * math.sin(2 * math.pi * freq * (d.time - t_close - t_ramp)))

    def after(c, d):
        if d.time >= t_close + t_ramp:
            if st['r0'] is None:
                st['r0'] = rel(d)
                st['mu'] = max([float(k.friction[0]) for k in d.contact[:d.ncon]
                                if (k.geom1 in pads and k.geom2 in bg) or (k.geom2 in pads and k.geom1 in bg)] or [0.0])
            st['slip'] = float(np.linalg.norm((rel(d) - st['r0'])[[0, 2]]))
            st['slip_max'] = max(st['slip_max'], st['slip'])
            if carry:                                    # what the wrist really did (the servo may not follow a fast swing)
                q = float(c.q(d, 'a0'))
                if st['q'] is not None:
                    st['w_max'] = max(st['w_max'], abs(q - st['q']) / c.model.opt.timestep)
                st['q'], st['q_max'] = q, max(st['q_max'], abs(q))
            if len(st['trace']) < 13 and d.time >= t_close + t_ramp + len(st['trace']) * T / 12:
                st['trace'].append((round(float(d.time - t_close - t_ramp), 2), st['slip']))
    _, a = run(c, d, t_close + t_ramp + T, control=control, after=after, sanctioned=[ld], energy=energy,
               done=lambda c, d: st['slip'] > 0.03, episode=episode)
    return st['slip'], _info(a, slip=st['slip'], slip_max=st['slip_max'], mu=st['mu'], trace=st['trace'],
                             t=float(d.time - t_close - t_ramp), swing=dict(q_max=st['q_max'], w_max=st['w_max']),
                             cuts=dict(getattr(getattr(a, 'episode', None), 'cuts', {})))    # drives a limit rule took out


# real use of the gripper (D0056 R2): the attach of forge.sim.assembly.primitives.grip_attach as AS2 ran it
# (docs/experiments/AS2/run_gripper.py: same helper body, pedestal, targets and strategies; AS2 read 6-9 mm of in-hand
# drift per attach on these).  Only the strategies that never ease the grip: a relaxed grip is meant to slide.
ATTACH_STRATEGY = dict(hold=dict(), press=dict(press=0.005))


def grip_attach_episode(ctx, opts, part='B200', target='free', strategy='hold'):
    """One gripper attach: the helper (ballasted 4-wheel base, J-H16 + J-L + gripper) takes `part` by its end flange
    from a pedestal at 170 N, backs out, carries it (base turns and drives, arm servo), presents it to the target
    ('free': a 4-wheel body on its wheels; 'fixed': a rail plate bolted to the world) and latches it.
    Returns dict(ok, cause, slip_mm = in-hand displacement of the part in the gripper frame between 'backed out with
    the part' and 'docked' (norm of x, y, z), slip_xyz_mm, t, t_carry, mass, w_max / v_max = largest angular and
    linear speed of the gripper palm while it carried, plus the audit summary).  slip_mm is None when the attach
    ended before the carry (nothing was measured)."""
    from forge.sim.assembly.sim import Sim
    from forge.sim.assembly.depot import Depot, DATUM_Z
    from forge.sim.assembly.base import Base
    from forge.sim.assembly.arm import Arm
    from forge.sim.assembly import primitives as pr
    h = pr.helper_morph('h_', arm=('JH16', 'JLb', 'grip'))
    D = Depot(opts=opts); D.body(h, 'h_core', (0, 0, 0.1005))
    if target == 'free':
        D.body(rover('W4', hub='hubH', p='t_'), 't_core', (1.7, 0.0, 0.1005), yaw=math.pi); tgt = ('t_core', 'x+')
    else:
        D.plate('t_plate', (1.65, 0.0, DATUM_Z), (-1, 0, 0)); tgt = ('t_plate', 'x-')
    s0 = D.slot('s0', part, 'x-', (0.0, 1.0, DATUM_Z), (0, -1, 0), uid='new', narrow=True)
    sim = Sim(D.scene()); sim.run(1.0)
    hb, ha = Base(sim, 'h_core'), Arm(sim, 'h_core')
    st = dict(w=0.0, v=0.0, n=0)
    vel = np.zeros(6)

    def watch(ep):                       # read-only: speeds of the gripper palm (every 5th step)
        st['n'] += 1
        if st['n'] % 5:
            return
        try:
            b = ep.c.model.body('h_a2/p0').id
        except KeyError:
            return
        mujoco.mj_objectVelocity(ep.c.model, ep.d, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 0)
        st['w'], st['v'] = max(st['w'], float(np.linalg.norm(vel[:3]))), max(st['v'], float(np.linalg.norm(vel[3:])))
    sim.ep.hooks.append(watch)
    r = pr.grip_attach(sim, hb, ha, 'h_a2', 'new', s0, tgt, **ATTACH_STRATEGY[strategy])
    M = sim.meters()
    s = ledger(sim.audit, f'attach {target} {strategy} {part}')
    slip = r.get('slip')
    return dict(part=part, target=target, strategy=strategy, mass=float(sim.c.spec('new').mass), ok=bool(r['ok']), cause=r['cause'],
                phase=r.get('phase'), slip_mm=None if slip is None else 1e3 * float(np.linalg.norm(slip[:3])),
                slip_xyz_mm=None if slip is None else [1e3 * float(x) for x in slip[:3]], pitch_deg=None if slip is None else math.degrees(slip[3]),
                t=float(r['t']), t_pick=r.get('t_pick'), t_place=r.get('t_place'), w_max=st['w'], v_max=st['v'],
                unsanctioned=M['unsanctioned'], mutations=M['mutations'], breaks=M['breaks'], trips=M['trips'],
                residual_max=M['residual_max'], gain_max=M['gain_max'], solver=s['solver'])


GRIP_FAMILY_MASS = 4.0


def fam_grip(ctx, opts, mass=GRIP_FAMILY_MASS, T=5.0):
    """Jaw force at which the catalogue gripper holds a box (analytic: m g / (2 mu)).
    4 kg since S3E: the episodes run through the Episode loop, which keeps the command inside the gripper's force
    band (v1: 15-170 N), so the 9.8 N threshold of a 1 kg box cannot be commanded any more (every grid point held);
    4 kg puts the threshold (39 N at mu 0.5) inside the band and under the 5 kg payload rating."""
    mu = [None]

    def pred(F):
        slip, info = grip_episode(ctx, opts, mass, F, T)
        mu[0] = info['mu'] or mu[0]
        return slip < 0.005, info
    return dict(pred=pred, lo=4.0 * mass, hi=4.0 * mass + 40.0, direction='above', unit='N', mu=mu,
                rule_of=lambda mu_: mass * float(np.linalg.norm(opts.gravity)) / (2 * mu_))


FAMILIES['grip_force'] = fam_grip
