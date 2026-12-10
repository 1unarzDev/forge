"""S2: ratings are enforced by the episode loop (forge.sim.episode), loop welds break and share load, the winch line
conserves momentum, friction follows the lower declared value.  Every test checks the CONSEQUENCE on the model
(torque gone, load dropped, part separated), not the read-out that precedes it.  All pinned to catalogue v1."""
import math
import numpy as np
import mujoco
import pytest
from forge.analytic.params import PARAMS_V1
from forge.spec import catalog_v1 as C1
from forge.sim import spec as S
from forge.sim.spec import catalog, weight
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build, SimOptions, THERMAL_TRIP
from forge.sim.connector import BreakMonitor, loop_wrenches, utilisation, face_loads
from forge.sim.episode import Episode, THERMAL_RESET
from forge.sim.topology import set_power
from forge.sim import env, ops, limits

P = PARAMS_V1
CAT = C1.CATALOG
G = P.g
I4 = (1, 0, 0, 0)
UP = (0.7071068, 0.0, -0.7071068, 0.0)       # module +x pointing up
ZG = dict(gravity=(0, 0, 0))


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


def kinds(ep):
    return [e['kind'] for e in ep.events]


def zpos(ep, body):
    return float(ep.d.xpos[ep.c.model.body(body).id][2])


def arm(types, payload, **o):
    cat = {**catalog(), 'W': weight(max(payload, 1e-6))}
    m = Morph().add('core', 'core')
    chain('a', list(types) + ['W'], root='core', root_port='x+', m=m)
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat, opts=SimOptions(**o), env=[env.Ground()]))


def jl_payload(tau):
    """Tip weight that loads the J-L of arm(['JLb','B200']) with `tau` N m when horizontal."""
    def hold(mass):
        ep = Episode(arm(['JLb', 'B200'], mass)); ep.step(400)
        return abs(ep.d.actuator_force[0])
    t0 = hold(0.0)
    return (tau - t0) / (hold(1.0) - t0)


# ------------------------------------------------------------------------------------------- F1 thermal
def test_thermal_trip_cuts_torque_and_stays_latched_until_cool():
    """J-L held at its 20 s rating: at 20 s the winding reaches the trip rise, the drive goes torque-off and the arm
    falls.  Power back on is refused while the winding is above THERMAL_RESET; cooling follows tau = 200 s
    (0.8 of the trip rise after 200 ln(1/0.8) = 44.6 s), after which the drive can be powered again, still warm."""
    ep = Episode(arm(['JLb', 'B200'], jl_payload(P.JL_DUTY)))
    ep.run(19.0)
    assert not ep.events and abs(ep.c.q(ep.d, 'a0')) < 0.05           # holding, 1 s before the trip
    ep.run(1.2)
    assert kinds(ep) == ['thermal_trip', 'cut'] and ep.events[0]['t'] == pytest.approx(20.0, abs=0.05)
    assert ep.c.acts[('a0', 0)][0] is None and ep.c.model.nu == 0      # the actuator is gone, not flagged
    assert abs(ep.c.q(ep.d, 'a0')) > 0.25                             # consequence: 0.19 s later the arm is dropping
    ep.run(21.0 - ep.d.time)
    assert set(kinds(ep)[2:]) <= {'break'}                            # (swinging into its end stop it breaks a face)
    T_trip = ep.c.heat(ep.d)[('a0', 0)]
    assert T_trip == pytest.approx(THERMAL_TRIP * math.exp(-1.0 / P.TAU_TH), rel=0.01)   # state survived the cut
    assert ep.power('a0', True) is False and ep.c.acts[('a0', 0)][0] is None             # latched
    ep.run(40.0)
    assert ep.power('a0', True) is False                              # 41 s: still above the reset temperature
    ep.run(5.0)
    assert ep.c.heat(ep.d)[('a0', 0)] < THERMAL_RESET
    assert ep.power('a0', True) is True and ep.c.acts[('a0', 0)][0] is not None
    assert ep.c.heat(ep.d)[('a0', 0)] == pytest.approx(THERMAL_TRIP * math.exp(-46.0 / P.TAU_TH), rel=0.01)  # not reset


def test_power_cycling_does_not_reset_the_winding():
    """The critic's exploit (p01): torque-off then on at the same instant used to clear the thermal state."""
    c = arm(['JLb', 'B200'], jl_payload(P.JL_DUTY))
    d = mujoco.MjData(c.model)
    for _ in range(5000):
        mujoco.mj_step(c.model, d)
    T0 = c.heat(d)[('a0', 0)]
    assert T0 == pytest.approx(THERMAL_TRIP * (P.JL_DUTY / P.JL_CT) ** 2 * (1 - math.exp(-10 / P.TAU_TH)), rel=0.01)
    c1, d1 = set_power(c, d, 'a0', on=False)
    assert c1.heat(d1)[('a0', 0)] == pytest.approx(T0, rel=1e-9)
    c2, d2 = set_power(c1, d1, 'a0', on=True)
    assert c2.heat(d2)[('a0', 0)] == pytest.approx(T0, rel=1e-9)
    # cycling 15 s on / 0.2 s off at the 20 s rating: trips at the same heat input as holding (off time cools 0.1 %)
    ep = Episode(arm(['JLb', 'B200'], jl_payload(P.JL_DUTY)))
    while not ep.events and ep.d.time < 40:
        ep.run(15.0)
        if not ep.events:
            assert ep.power('a0', False) and ep.power('a0', True)
    assert kinds(ep)[0] == 'thermal_trip' and ep.events[0]['t'] == pytest.approx(20.0, abs=1.0)


def winch_scene(mass, line=0.5, wall=None, jib=True, **o):
    cat = {**catalog(), 'W': weight(mass)}
    m = Morph().add('core', 'core').add('b', 'B300', to=('core', 'x+', 'x-')).add('w', 'winch', to=('b', 'x+', 'x-'))
    if not jib:
        m = Morph().add('w', 'winch')
    m.add('load', 'W', to=('w', 'line', 'x-'))
    c = build(Scene(m, fixed={('core' if jib else 'w'): ((0, 0, 3.0), I4)}, cat=cat, line0={'w': line}, opts=SimOptions(**o),
                    env=[wall] if wall else []))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    ops.hang_line(c, d, 'w')
    return c, d


def test_winch_has_a_thermal_state_and_drops_its_load_when_it_trips():
    """Winch continuous line force 73 N, tau 200 s. Holding 15 kg (147.6 N incl. the bob) is 2.02 x continuous: trip
    at -200 ln(1 - 1/2.02^2) = 56.4 s; then the drum is torque-off and the load runs out to the end of the line."""
    cont = catalog()['winch'].drives[0].cont
    assert cont == pytest.approx(73.0)
    c, d = winch_scene(15.0, jib=False)
    ep = Episode(c, d)
    ep.run(5.0)
    x = (15.05 * G / cont) ** 2
    assert ep.c.heat(ep.d)[('w', 0)] == pytest.approx(THERMAL_TRIP * x * (1 - math.exp(-5.0 / P.TAU_TH)), rel=0.03)
    z0 = zpos(ep, 'load/p0')
    t_trip = -P.TAU_TH * math.log(1 - 1 / x)
    ep.run(t_trip - 5.0 - 2.0)
    assert not ep.events and zpos(ep, 'load/p0') == pytest.approx(z0, abs=0.01)
    ep.run(4.0)
    assert kinds(ep)[:2] == ['thermal_trip', 'cut'] and ep.events[0]['t'] == pytest.approx(t_trip, rel=0.03)
    ep.run(1.0)
    assert zpos(ep, 'load/p0') < z0 - 0.5                 # (the snatch at the end of the line may break the hook face)


def test_track_rollers_have_a_thermal_state():
    from forge.sim.bodies import rover, drive
    m = rover('T2')
    c = build(Scene(m, poses={'core': ((0, 0, 0.12), I4)}, env=[env.Ground(), env.Wall('wall', (0.45, 0, 0.2), (0.02, 1.0, 0.2))]))
    ep = Episode(c)
    ep.run(0.5)
    hot = {k for k in ep.c.heat(ep.d) if k[0] in ('tl', 'tr')}
    assert hot, 'no thermal state on the track drives'
    drive(ep.c, ep.d, 0.3)
    ep.run(4.0)                                           # pushing a wall: slipping or stalled, either way current flows
    assert max(ep.c.heat(ep.d)[k] for k in hot) > 0.05


# ------------------------------------------------------------------------------------------- F1 L-lin
def lin_up(load, q0=0.08, powered=True, dt=0.002):
    m = Morph().add('L', 'lin')
    c = build(Scene(m, fixed={'L': ((0, 0, 1), UP)}, opts=SimOptions(dt=dt, **ZG),
                    off=frozenset() if powered else frozenset({'L'})))
    d = mujoco.MjData(c.model)
    c.set_q(d, 'L', q0); c.ctrl(d, 'L', q0)
    d.xfrc_applied[c.model.body('L/p1').id, 2] = -load
    return c, d


@pytest.mark.parametrize('powered', [True, False])
@pytest.mark.parametrize('frac,slips', [(0.97, False), (1.03, True)])
def test_lin_slips_at_1330N_whatever_the_power_state(powered, frac, slips):
    """Static hold 1330 N is the screw's, not the screw's plus the motor's: powered and holding position, 3 % under
    the rating holds and 3 % over pushes the rod back (it used to take 3325 N, critic p03)."""
    hold = CAT.variant('lin').limit('static_hold')
    assert hold == 1330.0
    c, d = lin_up(frac * hold, powered=powered)
    ep = Episode(c, d)
    ep.run(2.0)
    moved = 0.08 - ep.c.q(ep.d, 'L')
    assert (moved > 0.005) == slips, moved
    if not slips:
        assert moved < 2e-4 and not ep.events
    elif powered:
        assert kinds(ep) == ['lin_overload', 'cut'] and ep.c.acts[('L', 0)][0] is None
        # the trip is immediate: 30 ms filter, so the rod has not been held above the rating for longer than that
        assert ep.events[0]['t'] < 0.2


def test_lin_rod_side_moment_fails_the_rod():
    """Side load on a weight at the rod end, 0.11 m beyond the rod bearing: 65 N (7.15 N m) holds, 80 N (8.8 N m)
    is over the 8 N m rating: the rod fails, its face lets go of what it carried and the drive is off for good."""
    cat = {**catalog(), 'W': weight(0.5)}
    for F, fails in ((65.0, False), (80.0, True)):
        m = Morph().add('L', 'lin').add('w', 'W', to=('L', 'x+', 'x-'))
        ep = Episode(build(Scene(m, fixed={'L': ((0, 0, 1), UP)}, cat=cat, opts=SimOptions(**ZG))))
        ep.run(1.0, control=lambda e: e.d.xfrc_applied.__setitem__((e.c.model.body('w/p0').id, 1), F * min(1.0, e.d.time / 0.3)))
        if not fails:
            assert not ep.events
            assert limits.lin_loads(ep.c, ep.d)[('L', 0)]['side'] == pytest.approx(F * 0.11, rel=0.01)
        else:
            assert kinds(ep)[:2] == ['rod_side', 'cut'] and ep.events[0]['moment'] == pytest.approx(P.LIN_SIDE_M, rel=0.02)
            assert not ep.c.scene.morph.mates and abs(ep.d.xpos[ep.c.model.body('w/p0').id][1]) > 0.05   # it flew off
            assert ep.power('L', True) is False and ep.c.acts[('L', 0)][0] is None


# ------------------------------------------------------------------------------------------- F1 pivot, hub, gripper
@pytest.mark.parametrize('F,fails', [(930.0, False), (1070.0, True)])
def test_pivot_pin_shears_at_1000N(F, fails):
    """A pivot pushed along its chain axis carries the load across the pin (faces in compression, rated 3000 N).
    Above 1000 N the pin fails and the face on the moving part lets go."""
    cat = {**catalog(), 'W': weight(0.5)}
    m = Morph().add('core', 'core').add('pv', 'pivot', to=('core', 'x+', 'x-')).add('w', 'W', to=('pv', 'x+', 'x-'))
    ep = Episode(build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, cat=cat, opts=SimOptions(**ZG))))
    assert CAT.variant('pivot').limit('pin_shear') == 1000.0
    ep.run(0.5, control=lambda e: e.d.xfrc_applied.__setitem__((e.c.model.body('w/p0').id, 0), -F * min(1.0, e.d.time / 0.2)))
    if fails:
        assert kinds(ep) == ['pin_shear'] and ep.events[0]['shear'] == pytest.approx(1000.0, rel=0.02)
        assert len(ep.c.scene.morph.mates) == 1 and 'w' in ep.c.roots
    else:
        assert not ep.events and limits.pin_loads(ep.c, ep.d)[('pv', 0)] == pytest.approx(F, rel=0.01)


@pytest.mark.parametrize('F,fails', [(62.0, False), (72.0, True)])
def test_hub_body_moment_lets_the_face_go(F, fails):
    """Cantilever on a hub: the face sees F x 0.33 m, the hub body F x 0.38 m about its centre.  At 72 N the face is
    at 0.95 of its rating and the hub at 27.4 N m > 25: the hub rule, not the face rule, drops the beam."""
    cat = {**catalog(), 'W': weight(0.2)}
    m = Morph().add('h', 'hubH').add('b', 'B300', to=('h', 'x+', 'x-')).add('w', 'W', to=('b', 'x+', 'x-'))
    ep = Episode(build(Scene(m, fixed={'h': ((0, 0, 1), I4)}, cat=cat, opts=SimOptions(**ZG))))
    ep.run(1.0, control=lambda e: e.d.xfrc_applied.__setitem__((e.c.model.body('w/p0').id, 2), -F * min(1.0, e.d.time / 0.3))
           if 'w/p0' in [e.c.model.body(i).name for i in range(e.c.model.nbody)] else None)
    if fails:
        assert kinds(ep) == ['hub_moment'] and ep.events[0]['moment'] == pytest.approx(25.0, rel=0.02)
        assert ep.mon.peak_filt.max() < 1.0 and 'b' in ep.c.roots       # no face was over its own rating
    else:
        assert not ep.events and limits.hub_moments(ep.c, ep.d)['h'] == pytest.approx(F * 0.38, rel=0.01)


def grip_hold(mass, force=170.0, kind='grip', mu=None, close=True):
    g = catalog()[kind]
    pads = [s for s in g.shapes if s.part in (1, 2)]
    px, half_t, y_pad = pads[0].pos[0], pads[0].size[1], abs(pads[0].pos[1])
    m = Morph().add('core', 'core').add('g', kind, to=('core', 'x+', 'x-'))
    w = 0.05
    box = env.Box('bx', (w, w, w), (0.05 + 0.05 + px, 0.0, 1.0), mass, mu=mu)   # gripper frame origin is 0.10 m out
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, env=[box]))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    gb = c.model.body('g/p0').id
    d.qpos[c.model.joint(c.model.body_jntadr[c.model.body('bx').id]).qposadr[0]:][:3] = \
        d.xpos[gb] + d.xmat[gb].reshape(3, 3) @ np.array([px, 0, 0])
    for k in (0, 1):
        c.set_q(d, 'g', y_pad - half_t - w / 2 - 0.0005, k)
    ep = Episode(c, d)
    ep.ctrl('g', force, 0); ep.ctrl('g', force, 1)
    if close:                                   # jaws close at mm/s: the part is weightless until they have it
        g0 = c.model.opt.gravity.copy(); c.model.opt.gravity[:] = 0
        ep.run(0.4)
        c.model.opt.gravity[:] = g0
    return ep


@pytest.mark.parametrize('mass,drops', [(4.5, False), (5.6, True)])
def test_gripper_payload_limit_drops_the_part(mass, drops):
    """Pad friction (2 x 170 N x 0.5 = 170 N) would hold 17 kg; the catalogue payload is 5 kg.  Over it the gripper
    is cut and the part falls."""
    ep = grip_hold(mass)
    z0 = zpos(ep, 'bx')
    ep.run(1.5)
    assert abs(ep.c.q(ep.d, 'g', 0) - ep.c.q(ep.d, 'g', 1)) < 1e-3
    if drops:
        assert kinds(ep) == ['payload', 'cut'] and ep.c.acts[('g', 0)][0] is None
        assert zpos(ep, 'bx') < z0 - 0.3
    else:
        assert not ep.events and z0 - zpos(ep, 'bx') < 0.002


def test_gripper_force_command_is_clamped_to_the_catalogue_band():
    """15..170 N: a 5 N command grips with 15 N, a 500 N command with 170 N (measured on the part, zero g)."""
    for cmd, want in ((5.0, 15.0), (500.0, 170.0), (60.0, 60.0)):
        ep = grip_hold(0.5, force=cmd, close=False)
        ep.c.model.opt.gravity[:] = 0
        ep.run(1.0)
        f, n = np.zeros(6), 0.0
        for i in range(ep.d.ncon):
            mujoco.mj_contactForce(ep.c.model, ep.d, i, f); n += f[0]
        assert n / 2 == pytest.approx(want, rel=0.02), cmd


def test_object_friction_below_the_pads_governs_the_grip():
    """V0-5 / F5: 2 kg at 30 N per jaw holds on mu 0.5 pads (2 x 30 x 0.5 = 30 N > 19.6 N); the same part declaring
    mu 0.2 (2 x 30 x 0.2 = 12 N) slides out. Before S2 the larger value governed and both held."""
    for mu, slides in ((None, False), (0.2, True)):
        ep = grip_hold(2.0, force=30.0, mu=mu)
        z0 = zpos(ep, 'bx')
        ep.run(1.0)
        assert (z0 - zpos(ep, 'bx') > 0.05) == slides, mu
        if not slides:
            assert z0 - zpos(ep, 'bx') < 0.001


# ------------------------------------------------------------------------------------------- F2 winch line
def free_winch(dt=0.002, off=frozenset()):
    cat = {**catalog(), 'W': weight(1.0)}
    m = Morph().add('core', 'core').add('w', 'winch', to=('core', 'x+', 'x-')).add('load', 'W', to=('w', 'line', 'x-'))
    c = build(Scene(m, poses={'core': ((0, 0, 3), I4)}, cat=cat, line0={'w': 1.0}, opts=SimOptions(dt=dt, **ZG), off=off))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    return c, d


def lin_vel(M, d, bodies):
    p, mt = np.zeros(3), 0.0
    mujoco.mj_forward(M, d)
    for b in bodies:
        o = np.zeros(6); mujoco.mj_objectVelocity(M, d, mujoco.mjtObj.mjOBJ_BODY, b, o, 0)
        p += M.body_mass[b] * o[3:]; mt += M.body_mass[b]
    return p, mt


@pytest.mark.parametrize('dt', [0.002, 0.0005])
@pytest.mark.parametrize('off', [frozenset(), frozenset({'w'})])
def test_winch_line_conserves_momentum(dt, off):
    """Free winch base and a load on a 1 m line, zero g; 10 N on the base for 0.2 s away from the load, so the line
    goes taut and drags the load.  Total momentum = the 2 N s impulse (S1: -1.74 / -1.14 N s, critic p02c)."""
    c, d = free_winch(dt, off); M = c.model
    if not off:
        c.ctrl(d, 'w', 1.0)
    d.xfrc_applied[M.body('core/p0').id, 0] = -10.0
    for _ in range(int(round(0.2 / dt))):
        mujoco.mj_step(M, d)
    d.xfrc_applied[:] = 0
    p, _ = lin_vel(M, d, range(1, M.nbody))
    assert p[0] == pytest.approx(-2.0, rel=2e-3) and abs(p[1]) < 1e-6 and abs(p[2]) < 1e-6
    for _ in range(int(round(0.3 / dt))):        # and it stays there with no external force
        mujoco.mj_step(M, d)
    assert lin_vel(M, d, range(1, M.nbody))[0][0] == pytest.approx(-2.0, rel=2e-3)


@pytest.mark.parametrize('ax', [0, 1])
def test_winch_line_adds_no_inertia(ax):
    """Both ends pushed at 1 m/s^2 (force = mass x 1), slack line: each end gains 0.2 m/s in 0.2 s, along and across
    the line (S1: 0.154 and 0.135 m/s along it, i.e. 0.5 kg of phantom mass per end, critic p02e)."""
    c, d = free_winch(); M = c.model
    c.ctrl(d, 'w', 1.5)                         # setpoint longer than the line: slack
    base = [M.body(n).id for n in ('core/p0', 'w/p0')]; load = [M.body(n).id for n in ('w/p1', 'load/p0')]
    for b in base + load:
        d.xfrc_applied[b, ax] = M.body_mass[b]
    for _ in range(100):
        mujoco.mj_step(M, d)
    for grp in (base, load):
        p, mt = lin_vel(M, d, grp)
        assert p[ax] / mt == pytest.approx(0.2, rel=2e-3)


def test_winch_stops_when_the_line_would_pass_through_a_wall():
    """The line is a straight tendon and ignores geometry.  The loop refuses the state it cannot represent: when a
    body other than the hook's own load crosses the line, the winch is cut (S1: the load was hauled against the far
    side of a wall at the full 365 N, critic p02)."""
    c, d = winch_scene(2.0, line=1.0)
    ep = Episode(c, d); ep.run(0.5)
    assert not ep.events                                             # free line: nothing
    z_hook = zpos(ep, 'load/p0')
    wall = env.Wall('wall', (0.40, 0.0, 0.5 * (3.0 + z_hook)), (0.2, 0.2, 0.01))    # a shelf across the line
    c, d = winch_scene(2.0, line=1.0, wall=wall)
    ep = Episode(c, d)
    ep.ctrl('w', 0.3)
    ep.run(0.5)
    assert kinds(ep) == ['line_blocked', 'cut'] and ep.events[0]['t'] < 0.01
    assert ep.c.acts[('w', 0)][0] is None and ep.power('w', True) is True
    ep.step()
    assert 'line_blocked' in kinds(ep)[2:] and ep.c.acts[('w', 0)][0] is None      # trips again at once


# ------------------------------------------------------------------------------------------- F3 loops
def frame(closed=True):
    m = Morph()
    for i in range(4):
        m.add(f'h{i}', 'hubH')
    m.add('b0', 'B100', to=('h0', 'x+', 'x-')); m.attach('b0', 'x+', 'h1', 'x-')
    m.add('b1', 'B100', to=('h1', 'y+', 'x-')); m.attach('b1', 'x+', 'h2', 'y-')
    m.add('b2', 'B100', to=('h2', 'x-', 'x-')); m.attach('b2', 'x+', 'h3', 'x+')
    m.add('b3', 'B100', to=('h3', 'y-', 'x-'))
    if closed:
        m.attach('b3', 'x+', 'h0', 'y+')
    return m


WELD = (('b3', 'x+'), ('h0', 'y+'))


def load_frame(closed, F, T=3.0, strength=None, dt=0.002):
    c = build(Scene(frame(closed), fixed={'h0': ((0, 0, 1), I4)}, opts=SimOptions(dt=dt, **ZG)))
    d = mujoco.MjData(c.model); b = c.model.body('h2/p0').id
    mon = BreakMonitor(c, strength=strength)
    while d.time < T:
        d.xfrc_applied[b, 2] = -F * min(1.0, d.time)
        mujoco.mj_step(c.model, d)
        br = mon.step(d)
        if br:
            return c, d, mon, br
    return c, d, mon, []


def test_closed_frame_shares_load_and_carries_more_than_the_open_one():
    """Square frame, h0 fixed, load at the far corner.  Open (no closing mate) it is an L cantilever that breaks at
    its root face at 51 N.  Closed, the second path through the loop weld takes about half: the root face sees less
    than 0.6 of the open-frame utilisation, the weld carries 40-60 % of the shear, and the frame holds 2 x 51 N."""
    co, do, mo, _ = load_frame(False, 40.0)
    cc, dc, mc, _ = load_frame(True, 40.0)
    root = (('b0', 'x-'), ('h0', 'x+'))
    uo = dict(zip(mo.keys, mo.u)); uc = dict(zip(mc.keys, mc.u))
    assert WELD in uc and WELD not in uo                      # the weld is a monitored face
    assert uo[root] == pytest.approx(40.0 * (0.15 / 25.0 + 0.20 / 15.0), rel=1e-3)    # bending F x 0.15 + torsion F x 0.20
    assert uc[root] < 0.6 * uo[root]
    w = loop_wrenches(cc, dc)[WELD]
    assert 0.4 * 40.0 < face_loads(w)[2] < 0.6 * 40.0
    assert uc[WELD] > 0.5 * uc[root]
    assert load_frame(False, 49.0)[3] == [] and load_frame(False, 54.0)[3] == [root]    # open: 51.5 N at the root
    assert load_frame(True, 100.0)[3] == []                                              # closed: 2 x that holds
    assert load_frame(True, 100.0, dt=0.0005)[3] == []                                   # at both tiers
    assert load_frame(True, 140.0)[3] != []


def test_loop_weld_breaks_at_its_rating_and_the_frame_falls_back_to_the_open_one():
    """The weld face judged by the same interaction rule: with its strength factor at 0.5 it is the first to go, at
    the load where its own utilisation crosses 0.5; in an Episode the mate is then deleted and the root face carries
    the open-frame load (and breaks in turn if that is over its rating)."""
    _, _, mon, _ = load_frame(True, 40.0)
    u40 = dict(zip(mon.keys, mon.u))[WELD]                    # linear structure: u scales with F
    F_half = 40.0 * 0.5 / u40
    assert load_frame(True, 0.93 * F_half, strength={WELD: 0.5})[3] == []
    assert load_frame(True, 1.07 * F_half, strength={WELD: 0.5})[3] == [WELD]
    # consequence, in the loop: 45 N is under the open-frame limit, so the frame survives the weld letting go ...
    for F, survives in ((45.0, True), (75.0, False)):
        ep = Episode(build(Scene(frame(), fixed={'h0': ((0, 0, 1), I4)}, opts=SimOptions(**ZG))), strength={WELD: 0.2})
        ep.run(4.0, control=lambda e: e.d.xfrc_applied.__setitem__((e.c.model.body('h2/p0').id, 2), -F * min(1.0, e.d.time)))
        assert ep.events[0]['kind'] == 'break' and ep.events[0]['key'] == WELD and ep.events[0]['loop']
        assert not ep.c.loops and WELD not in {mt.key() for mt in ep.c.scene.morph.mates}
        assert (len(ep.events) == 1) == survives, F          # ... and 75 N then breaks the root face of the open frame
        if not survives:
            assert ep.events[1]['key'] == (('b0', 'x-'), ('h0', 'x+'))


def test_release_of_a_loaded_loop_mate_is_refused():
    c, d, _, _ = load_frame(True, 100.0)
    assert ops.release(c, d, 'b3', 'h0')[2] is False          # weld face at ~0.57 > 0.5 of its rating
    c, d, _, _ = load_frame(True, 20.0)
    c2, d2, ok = ops.release(c, d, 'b3', 'h0')
    assert ok and not c2.loops


# ------------------------------------------------------------------------------------------- hooks
def test_hooks_run_every_step_survive_recompiles_and_can_cut_power():
    class Budget:                               # a stand-in for forge.sim.power: cut everything after 0.2 s
        def __init__(self):
            self.n_pre = self.n_post = self.n_bind = 0

        def rebind(self, ep):
            self.n_bind += 1

        def pre(self, ep):
            self.n_pre += 1

        def post(self, ep):
            self.n_post += 1
            if ep.d.time >= 0.2 and 'a0' not in ep.cuts:
                ep.cut('a0', 'brownout')
    h, calls = Budget(), []
    ep = Episode(arm(['JLb', 'B200'], 0.2), hooks=[h, lambda e: calls.append(e.d.time)])
    ep.run(1.0)
    assert h.n_pre == h.n_post == len(calls) == 500 and h.n_bind == 2      # construction + the recompile of the cut
    assert ep.cuts == {'a0': 'brownout'} and kinds(ep) == ['cut']
    assert abs(ep.c.q(ep.d, 'a0')) > 0.5                                    # torque really gone: the arm fell
    assert ep.power('a0', True) and ep.c.acts[('a0', 0)][0] is not None


# ------------------------------------------------------------------------------------------- hook vetoes, latch energy
class _Bus:
    """Stand-in for forge.sim.power.PowerModel: units in `live` are on a powered bus."""

    def __init__(self, live):
        self.live, self.bills = set(live), []

    def can_latch(self, a, pa, b, pb):
        return a in self.live or b in self.live

    def can_release(self, a, b):
        return a in self.live or b in self.live

    def charge(self, uid, joules):
        if uid in self.live:
            self.bills.append((uid, joules))
        return uid in self.live


def two_beams(live):
    m = Morph().add('b0', 'B300').add('b1', 'B300')
    c = build(Scene(m, poses={'b0': ((0, 0, 1), I4), 'b1': ((0.303, 0.002, 1), I4)}, opts=SimOptions(**ZG)))
    h = _Bus(live)
    return Episode(c, hooks=[h]), h


def test_latch_and_release_ask_the_hooks_and_bill_the_energy():
    """Critic p07 (b, c): two loose unpowered beams latched, and release was instant and free.  Through the loop a
    hook can refuse both; a permitted latch is billed 1 J + the draw-in work, a release takes 2 s and 1 J."""
    ep, h = two_beams(live=())
    info = ep.latch('b0', 'x+', 'b1', 'x-')
    assert info['state'] == 'refused' and not ep.c.scene.morph.mates and kinds(ep) == ['latch_refused'] and not h.bills
    ep, h = two_beams(live={'b1'})
    info = ep.latch('b0', 'x+', 'b1', 'x-')
    assert info['state'] == 'seated' and len(ep.c.scene.morph.mates) == 1
    assert h.bills == [('b1', pytest.approx(1.0 + info['work']))] and 0 < info['work'] <= 0.21
    t0 = ep.d.time
    assert ep.release('b0', 'b1') is True and not ep.c.scene.morph.mates
    assert ep.d.time - t0 == pytest.approx(C1.CATALOG.dock.t_release, abs=0.003) and h.bills[-1] == ('b1', 1.0)
    ep, h = two_beams(live={'b1'})
    ep.latch('b0', 'x+', 'b1', 'x-')
    h.live.clear()                                         # the bus dies: the face stays shut
    assert ep.release('b0', 'b1') is False and len(ep.c.scene.morph.mates) == 1 and kinds(ep)[-1] == 'release_refused'


def test_drives_carry_the_catalogue_electrical_data_and_core_sensors_their_limits():
    cat = catalog()
    for key in ('JH16', 'JLb', 'lin', 'wheel', 'track', 'grip', 'winch'):
        a = CAT.variant(key).act[0]
        d0 = cat[key].drives[0]
        assert (d0.peak_w, d0.native_v, d0.backdrivable) == (a.peak_w, a.native_v, a.backdrivable), key
        assert sum(d.peak_w for d in cat[key].drives) == a.peak_w          # slaved drives carry none of it
    assert cat['trackR'].drives[0].peak_w == CAT.variant('track').act[0].peak_w
    for key in ('core', 'cam', 'lidar'):
        assert dict(cat[key].limits) == {n: v for n, v, *_ in CAT.variant(key).limits} and cat[key].limits, key


# ------------------------------------------------------------------------------------------- F5 friction rule
@pytest.mark.parametrize('box_mu,floor_mu,mu', [(0.6, 0.1, 0.1), (0.1, 0.9, 0.1), (None, 0.05, 0.05), (None, None, 0.3), (0.6, None, 0.6)])
def test_the_lower_declared_friction_governs_a_contact(box_mu, floor_mu, mu):
    """V0-5 / critic F5: a block on a ramp slides when tan(slope) exceeds the friction of the contact.  The contact
    takes the lower of the two declared values (undeclared: the other's; neither: SimOptions.env_mu), so a mu 0.6
    block on a mu 0.1 floor lets go at atan(0.1) = 5.7 deg, within 10 % (before S2: at atan(0.6) = 31 deg)."""
    for k, slides in ((0.9, False), (1.1, True)):
        a = math.atan(k * mu)
        s0, h = 1.0, 0.05
        pos = (0.5 + s0 * math.cos(a) - (h / 2 + 0.0005) * math.sin(a), 0.0, s0 * math.sin(a) + (h / 2 + 0.0005) * math.cos(a))
        box = env.Box('bx', (0.1, 0.1, h), pos, 1.0, mu=box_mu, quat=(math.cos(a / 2), 0.0, -math.sin(a / 2), 0.0))
        c = build(Scene(Morph(), env=[env.Slope(math.degrees(a), mu=floor_mu), box]))
        d = mujoco.MjData(c.model)
        for _ in range(100):
            mujoco.mj_step(c.model, d)
        p0 = d.xpos[c.model.body('bx').id].copy()
        for _ in range(650):
            mujoco.mj_step(c.model, d)
        moved = float(np.linalg.norm(d.xpos[c.model.body('bx').id] - p0))
        if slides:      # a = g cos(a) (tan(a) - mu) = 0.1 mu g cos(a), from rest at t = 0; travel between 0.2 and 1.5 s
            assert moved == pytest.approx(0.5 * 9.81 * math.cos(a) * 0.1 * mu * (1.5 ** 2 - 0.2 ** 2), rel=0.1), (k, moved)
        else:
            assert moved < 1e-4, (k, moved)


def test_no_test_module_forces_the_catalogue_through_the_environment():
    """Importing a test helper must not set FORGE_CATALOG: the default run would silently stop testing v0."""
    import os, re
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    bad = []
    for rel in ('tests/sim/test_power_sense.py', 'tests/sim/pw_common.py', 'tests/sim/test_sim_s2.py',
                'tests/sim/test_sim_v1.py', 'tests/sim/conftest.py', 'tests/conftest.py'):
        src = open(os.path.join(root, rel)).read()
        if re.search(r"environ(\.setdefault\(|\[)\s*'FORGE_CATALOG'", src):
            bad.append(rel)
    assert not bad
