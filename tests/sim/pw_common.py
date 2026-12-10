"""PW1 power / sense scenes shared by tests/sim (test_power_sense, test_power_wiring, test_episode_s3).
Moved from docs/experiments/PW1/pw_common.py.  No environment changes here: the tests pin forge.sim.spec.DEFAULT."""
import numpy as np
import mujoco
from forge.sim.spec import catalog, weight
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build, SimOptions
from forge.sim.bodies import rover, drive, ride_height
from forge.sim import env
from forge.sim.power import PowerModel, PowerParams, run
from forge.sim.sense import SenseModel, patch_grid

I4 = (1, 0, 0, 0)
ZERO_G = SimOptions(gravity=(0.0, 0.0, 0.0))
SIX = ('x+', 'x-', 'y+', 'y-', 'z+', 'z-')


def stall_star(pack='packP', two_face=False, n=5, every=5, core=True, **kw):
    """n J-H r16 joints per hub, each locked to the world at its tip (zero g) and commanded 1.2 rad away: every joint
    sits at stall (38 N m, 108 W).  one face : pack - core - hub(n joints): everything crosses the core-hub face.
    two_face : hub(n) - pack - hub(n), core on the pack's third port: the pack is loaded through two faces.
    Returns (compiled, data, power model, joint uids)."""
    cat = {**catalog(), 'W': weight(0.2)}
    m = Morph()
    if two_face:
        m.add('pk', pack)
        if core:
            m.add('core', 'core', to=('pk', 'z+', 'z-'))
        hubs = [('hA', 'x+', 'x-'), ('hB', 'x-', 'x+')]
        for h, pp, hp in hubs:
            m.add(h, 'hubH', to=('pk', pp, hp))
        root = 'pk'
    else:
        m.add('core', 'core').add('pk', pack, to=('core', 'x-', 'x+')).add('hA', 'hubH', to=('core', 'x+', 'x-'))
        hubs, root = [('hA', None, 'x-')], 'core'
    arms, welds = [], ''
    for h, _, hp in hubs:
        for i, port in enumerate([q for q in SIX if q != hp][:n]):
            a = f'{h}{i}'
            m.add(a, 'JH16', to=(h, port, 'x-')).add(a + 'w', 'W', to=(a, 'x+', 'x-'))
            arms.append(a)
            welds += f'<weld body1="{a}w/p0" solref="0.004 1"/>'
    c = build(Scene(m, fixed={root: ((0, 0, 2.0), I4)}, cat=cat, opts=ZERO_G, env=[env.Raw(equality=welds)]))
    d = mujoco.MjData(c.model)
    P = PowerModel(every=every, **kw).attach(c)
    for a in arms:
        c.ctrl(d, a, 1.2)
    return c, d, P, arms


def torques(c, d, arms):
    return np.array([abs(d.actuator_force[c.acts[(a, 0)][0]]) for a in arms])


def headless_rover():
    """The critic's p07 (a) body: hub, two wheels, caster on a beam, J-H arm.  No core, no pack."""
    m = Morph().add('hub', 'hubH')
    wp = catalog()['wheel'].ports[0].name
    m.add('wl', 'wheel', to=('hub', 'y+', wp)).add('wr', 'wheel', to=('hub', 'y-', wp))
    m.add('b', 'B100', to=('hub', 'x-', 'x+')).add('cs', 'caster', to=('b', 'x-', 'x-'))
    m.add('j', 'JH16', to=('hub', 'z+', 'x-')).add('arm', 'B300', to=('j', 'x+', 'x-'))
    return m


def p07_arm(pack, payload=0.0, types=('JH16', 'B300', 'JH16', 'B300')):
    """The critic's p07 (d) body: fixed core, `pack` on x-, arm JH16-B300-JH16-B300 on x+ (+ a payload at the tip)."""
    cat = {**catalog(), 'W': weight(max(payload, 1e-6))}
    mm = Morph().add('core', 'core').add('pk', pack, to=('core', 'x-', 'x+'))
    chain('a', list(types) + (['W'] if payload > 0 else []), root='core', root_port='x+', m=mm)
    return build(Scene(mm, fixed={'core': ((0, 0, 1), I4)}, cat=cat))


def lift(pack, payload, target=-0.8, T=6.0, types=('JH16', 'B300', 'JH16', 'B300'), tol=0.15, **kw):
    """Raise the p07 arm with a tip payload from horizontal to `target` rad at the shoulder (elbow held straight).
    ok = within `tol` of the target at the end (0.15 rad: the J-H series spring alone sags 0.14 rad at 24 N m).
    Returns dict(ok, t = time to come within tol, q = final angle, lam_min, J = electrical energy used)."""
    c = p07_arm(pack, payload, types)
    d = mujoco.MjData(c.model)
    P = PowerModel(**kw).attach(c)
    c.ctrl(d, 'a0', target)
    t, lam = None, 1.0
    for k in range(int(T / c.model.opt.timestep)):
        run(c, d, 1, [P])
        lam = min(lam, P.derating('core'))
        if t is None and abs(c.q(d, 'a0') - target) < tol:
            t = d.time
    q = float(c.q(d, 'a0'))
    return dict(ok=abs(q - target) < tol, t=t, q=q, lam_min=lam, J=P.used_J, sag=float(c.q(d, 'a2')) if ('a2', 0) in c.acts else 0.0)


def models(c, d=None, **kw):
    """(data, PowerModel, SenseModel) attached to a compiled scene, forward kinematics done."""
    d = d or mujoco.MjData(c.model)
    mujoco.mj_forward(c.model, d)
    P = PowerModel(**kw).attach(c)
    S = SenseModel(power=P).attach(c)
    S.step(c.model, d)
    return d, P, S


def dock_scene(where='front', cam=False, core=True, wall=False):
    """A base (core + E pack on x-, fixed, core centre on the 100 mm datum) and a loose B300 `part` held 4 mm off one
    of its faces, as on a rack cradle.  where: 'front' (core x+), 'side' (core y+), 'rear' (pack x-).
    cam: a V-sense camera on a J-L bend joint (`pan`) on the core's top port.  core=False swaps the core for a hub.
    Returns (compiled, (a, pa, b, pb))."""
    m = Morph().add('core', 'core' if core else 'hubH').add('pk', 'packE', to=('core', 'x-', 'x+'))
    if cam:
        m.add('pan', 'JLb', to=('core', 'z+', 'x-')).add('eye', 'cam', to=('pan', 'x+', 'x-'))
    m.add('part', 'B300')
    g = 0.004
    pose = {'front': ((0.05 + g + 0.15, 0, 0.1), I4),
            'side': ((0, 0.05 + g + 0.15, 0.1), (0.7071068, 0, 0, 0.7071068)),
            'rear': ((-0.15 - g - 0.15, 0, 0.1), I4)}[where]
    mate = {'front': ('core', 'x+', 'part', 'x-'), 'side': ('core', 'y+', 'part', 'x-'),
            'rear': ('pk', 'x-', 'part', 'x+')}[where]
    c = build(Scene(m, fixed={'core': ((0, 0, 0.1), I4), 'part': pose}))
    return c, mate


def mast_scene(beams=1, sensor='cam', wall_h=0.4, wall_x=0.30, patch_x=0.85, patch=0.10, rolls=(0, 0), target='floor',
               head=True):
    """Viewpoint scene (task family F8): a core on the datum, a mast of `beams` B400 on its top port, a hub `head`
    on the mast, a J-L bend joint `tilt` on the hub's forward side port and the sensor `eye` on the joint: at tilt 0
    the sensor looks forward (+x), and the joint pitches it up or down.  A wall of height wall_h (50 mm thick, near
    face at wall_x) hides a square patch of half-size `patch`: on the floor centred at patch_x ('floor'), or upright
    on the far side at patch_x facing the robot, centred 0.15 m up ('upright').
    head=False puts the sensor straight on the mast top (it then points up: a lidar scans horizontally).
    wall_h=0: no wall.  Returns (compiled, patch points, normal)."""
    m = Morph().add('core', 'core').add('pk', 'packE', to=('core', 'x-', 'x+'))
    prev = ('core', 'z+')
    for i in range(beams):
        m.add(f'm{i}', 'B400', to=(prev[0], prev[1], 'x-')); prev = (f'm{i}', 'x+')
    if head:
        m.add('head', 'hubH', to=(prev[0], prev[1], 'z-'), roll=rolls[0])
        m.add('tilt', 'JLb', to=('head', 'x+', 'x-'), roll=rolls[1])
        prev = ('tilt', 'x+')
    m.add('eye', sensor, to=(prev[0], prev[1], 'x-'))
    e = [env.Ground()] + ([env.Wall('wall', (wall_x + 0.025, 0, wall_h / 2), (0.05, 2.0, wall_h))] if wall_h > 0 else [])
    c = build(Scene(m, fixed={'core': ((0, 0, 0.1), I4)}, env=e))
    if target == 'floor':
        pts, n = patch_grid((patch_x, 0, 0.0), (patch, 0, 0), (0, patch, 0), 5, 5)
    else:
        pts, n = patch_grid((patch_x, 0, 0.15), (0, 0, patch), (0, patch, 0), 5, 5)
    return c, pts, n


def best_view(c, pts, n, S, d, joint='tilt', qs=None, sensors=None):
    """(coverage, joint angle) of the best pitch of the sensor head (a kinematic scan; no dynamics)."""
    best = (-1.0, 0.0)
    for q in (np.linspace(-1.5, 1.5, 31) if qs is None else qs):
        c.set_q(d, joint, q); mujoco.mj_forward(c.model, d)
        f = S.coverage(pts, n, sensors=sensors)['frac']
        if f > best[0] + 1e-9:
            best = (f, float(q))
    c.set_q(d, joint, best[1]); mujoco.mj_forward(c.model, d)
    return best
