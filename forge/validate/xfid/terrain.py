"""Terrain rows of the cross-fidelity table (E9 wheel and track steps, E15 gap), re-simulated at the pin.

Ported from docs/experiments/S1/a_terrain.py (c64e876): same bodies, same scenes, same approach speeds (0.3 m/s
wheels, 0.2 m/s tracks; the W4 mu 0.6 case from 0.485 m before the step), same success test, same bisection ranges
and contiguity check.  Only what the E9 / E15 rows of c_crossfid.py read is run (stats, step, and gap for W4); the
slope bisection, the approach-speed sweep and the renders of a_terrain.py are not.  rule@sim as in c_crossfid.py,
evaluated on the stats of the simulated body (taken at T1, as S1 did)."""
from .common import *
from forge.sim.spec import catalog
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build
from forge.sim.bodies import rover, drive, ride_height
from forge.sim import env
from forge.analytic import mech
from forge.analytic.params import P3 as P
from .registry import row, skip

VCMD = dict(W=0.3, T=0.2)


def body(kind):
    base = kind[:2]
    m = rover(base)
    if kind.endswith('h'):
        chain('m', ['B200', 'hubB'], root='core', root_port='z+', m=m)
    return m


def make(kind, terrain, opts=T1, v=None):
    cat = catalog()
    c = build(Scene(body(kind), poses={'core': ((0, 0, ride_height()), I4)}, env=terrain, opts=opts, cat=cat))
    d = mujoco.MjData(c.model)
    drive(c, d, VCMD[kind[0]] if v is None else v)
    return c, d


_ST = {}


def stats(kind):
    """Mass, CoM (x from the rear ground contact, height), load split of the standing vehicle (at T1, as in S1)."""
    if kind in _ST:
        return _ST[kind]
    c, d = make(kind, [env.Ground()], v=0.0)
    run_steps(c, d, 1000)
    M = c.model
    b = M.body('core/p0').id
    mass = float(M.body_subtreemass[b])
    com = d.subtree_com[b].copy()
    f6 = np.zeros(6); loads = {}
    for i in range(d.ncon):
        mujoco.mj_contactForce(M, d, i, f6)
        g = d.contact[i].geom1 if M.geom_bodyid[d.contact[i].geom1] != 0 else d.contact[i].geom2
        u = M.body(M.geom_bodyid[g]).name.split('/')[0]
        loads[u] = loads.get(u, 0.0) + float(f6[0])
    xs = [float(d.contact[i].pos[0]) for i in range(d.ncon)]
    _ST[kind] = dict(mass=mass, com_x=float(com[0]), com_z=float(com[2]), contact_x=(min(xs), max(xs)),
                     load_share={u: v / (mass * G) for u, v in loads.items()})
    return _ST[kind]


def passes(kind, terrain, opts=T1, T=14.0, x_done=1.0, tilt=35.0, v=None, x_start=0.0):
    c, d = make(kind, terrain, opts, v=v)
    if x_start:
        d.qpos[0] += x_start
    b = c.model.body('core/p0').id
    for i in range(int(T / opts.dt)):
        mujoco.mj_step(c.model, d)
        if d.xpos[b][0] > x_done and tilt_deg(d, b) < tilt and d.xpos[b][2] > 0:
            return True
        if tilt_deg(d, b) > 80:
            return False
    return False


def st(kind):
    s_ = stats(kind)
    return s_['com_x'] - s_['contact_x'][0], s_['com_z'], s_['load_share']


def step_mm(kind):
    def f(o):
        thr, bad = bisect_checked(lambda h: passes(kind, [env.Ground(), env.Step(float(h))], o), 0.004, 0.16, 8)
        s_ = stats(kind)
        return 1e3 * thr, dict(step_noncontig=bad, mass=round(s_['mass'], 3), com_x=round(s_['com_x'], 3), com_z=round(s_['com_z'], 3))
    return f


def gap_mm(kind):
    def f(o):
        thr, bad = bisect_checked(lambda g: passes(kind, [env.Gap(float(g))], o, x_done=1.2), 0.02, 0.40, 8)
        return 1e3 * thr, dict(gap_noncontig=bad, wheel_drop_mm=round(75 - (75 ** 2 - (500 * thr) ** 2) ** 0.5, 1))
    return f


def _cat6():
    c6 = catalog()
    return {**c6, 'wheel': c6['wheelO']}      # the catalogue's mu 0.6 tyre (omni variant: same drive, rollers not modelled)


def passes6(h, opts=T1, v=0.3):
    cat6 = _cat6()
    c = build(Scene(rover('W4', cat=cat6), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground(), env.Step(float(h))], opts=opts, cat=cat6))
    d = mujoco.MjData(c.model); drive(c, d, v)
    d.qpos[0] += 0.485
    b = c.model.body('core/p0').id
    for _ in range(int((1.0 / v + 10.0) / opts.dt)):
        mujoco.mj_step(c.model, d)
        if d.xpos[b][0] > 1.085 and tilt_deg(d, b) < 35:
            return True
    return False


def step6_mm(o):
    return 1e3 * bisect(lambda h: passes6(h, o), 0.004, 0.12, 8), ''


def _r4(mu, kind='W4'):
    def r(info):
        lc, cz, _ = st(kind)
        return 1e3 * float(mech.step_4wd(P.WHEEL_R, mu, P.W4_BASE, lc, cz))
    return r


def _r2(info):
    return 1e3 * float(mech.step_2wd(P.WHEEL_R, 0.9, st('W2')[2]['cs'], P.CASTER_R))


def _rt(kind):
    def r(info):
        lc, cz, _ = st(kind)
        return 1e3 * float(mech.step_track(lc + 0.03, cz, 1.0, P.TRACK_NOSE))
    return r


def _rgap(info):
    h = mech.step_4wd(P.WHEEL_R, 0.9, P.W4_BASE, st('W4')[0], st('W4')[1])
    return 2e3 * float(np.sqrt(h * (2 * P.WHEEL_R - h)))


row('wheel step', 'E9', 'wheel step, 4WD 0.20 m wheelbase', step_mm('W4'), 'mm', rule=_r4(0.9), group='terrain_W4')
row('gap', 'E15', 'wheel gap limit', gap_mm('W4'), 'mm', rule=_rgap, group='terrain_W4')
row('wheel step', 'E9', 'wheel step, 4WD, CoM mid at 0.20 m', step_mm('W4h'), 'mm', rule=_r4(0.9, 'W4h'), group='terrain_W4h')
row('wheel step', 'E9', 'wheel step, 4WD, mu 0.6', step6_mm, 'mm', rule=_r4(0.6), group='terrain_W4mu06')
row('wheel step', 'E9', 'wheel step, 2 wheels + caster (20 %', step_mm('W2'), 'mm', rule=_r2, group='terrain_W2',
    note='simulated caster share in the stats of W2')
skip('E9', 'wheel step, 2 wheels + caster (45 %', 'one caster share simulated (22 %)', group='terrain_W2')
row('track step', 'E9', 'track step, bare pair', step_mm('T2'), 'mm', rule=_rt('T2'), group='terrain_T2')
row('track step', 'E9', 'track step, body CoM at 0.15 m', step_mm('T2h'), 'mm', rule=_rt('T2h'), group='terrain_T2h')
skip('E9', 'track step, flipper forward', 'flipper body (track on a J-H) not built in S1', group='terrain_T2h')
