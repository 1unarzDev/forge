"""S3: targeted stick / slip models (forge.sim.stiction, forge.sim.grasp), the LatchV1 stiffness lag, the wheel's
back-drive friction, and the checks that none of it costs traction.  Every test measures a consequence on the
model and, where a defect is being closed, shows the defect without the hook first.  Pinned to catalogue v1."""
import math
import numpy as np
import mujoco
import pytest
from forge.spec import catalog_v1 as C1
from forge.sim import spec as S
from forge.sim.spec import catalog, WHEEL_BACKDRIVE, with_wheel_backdrive
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build, SimOptions, T1, T2
from forge.sim.connector import Latch, LatchV1
from forge.sim.episode import Episode
from forge.sim.stiction import JointStiction, default_hooks, T_REL
from forge.sim.grasp import PadStiction, GraspMonitor, jaw_force_needed, holds, patch_radius, rock_limit
from forge.sim.bodies import rover, drive, ride_height
from forge.sim.topology import dock_error
from forge.sim import env

G = 9.81
I4 = (1, 0, 0, 0)


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


# ------------------------------------------------------------------------------------------- Coulomb joints
def mech(kind, spec, opts=T1, hook=True, **kw):
    if kind == 'valve':
        ob, j, sc = env.Valve('ob', (1, 0, 0.5), torque=spec, **kw), 'ob/stem', 180 / math.pi
    else:
        ob, j, sc = env.Drawer('ob', (1, 0, 0.3), force=spec, **kw), 'ob/slide', 1e3
    c = build(Scene(Morph(), env=[env.Ground(), ob], opts=opts))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    js = JointStiction()
    ep = Episode(c, d, hooks=[js] if hook else [], contact=False)
    jid = c.model.joint(j).id
    return ep, js, jid, sc


def push(ep, jid, value):
    """Generalised force `value` on a mechanism joint, as an external wrench on its body (what a robot would do)."""
    m, d = ep.c.model, ep.d
    b = m.jnt_bodyid[jid]
    d.xfrc_applied[b] = 0
    ax = d.xaxis[jid] * value
    if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_HINGE:
        d.xfrc_applied[b, 3:] = ax
    else:
        d.xfrc_applied[b, :3] = ax


def travel(kind, spec, frac, T, opts=T1, hook=True):
    ep, js, jid, sc = mech(kind, spec, opts, hook)
    qa = ep.c.model.jnt_qposadr[jid]
    while ep.d.time < T - 1e-9:
        push(ep, jid, frac * spec)
        ep.step()
    return abs(float(ep.d.qpos[qa])) * sc, js


@pytest.mark.parametrize('kind,spec', [('valve', 35.0), ('drawer', 60.0)])
def test_coulomb_joint_does_not_creep_below_breakaway_and_slips_above(kind, spec):
    """V0-3: 60 s at 0.9 x the resistance.  The engine's friction row alone creeps over the 0.5 deg / mm limit
    (2.18 deg, 0.61 mm); with the stick state the joint moves L T_REL / c once and stops.  1.1 x moves it at once,
    and as far as the native joint."""
    native, _ = travel(kind, spec, 0.9, 60.0, hook=False)
    held, js = travel(kind, spec, 0.9, 60.0)
    assert native > 0.5                                   # the defect
    assert held < 0.005
    st = js.state()[next(iter(js.state()))]
    assert held == pytest.approx(0.9 * spec * T_REL / st['c'] * (180 / math.pi if kind == 'valve' else 1e3), rel=0.05)
    assert st['h'] == pytest.approx(-0.9 * spec, rel=1e-3) and abs(st['f_c']) < 1e-3 * spec      # the load sits on the stick state
    assert js.work <= 1e-9
    slip, js = travel(kind, spec, 1.1, 2.0)
    slip0, _ = travel(kind, spec, 1.1, 2.0, hook=False)
    assert slip > 3.0 and slip == pytest.approx(slip0, rel=1e-3)
    assert max(js.peak_sum.values()) <= 1.0 + 1e-9        # friction never above the joint's own limit


def test_coulomb_joint_stick_is_the_same_at_both_timesteps():
    """T1 (2 ms) against T2 (0.5 ms): same hold travel, same slip."""
    a1, _ = travel('valve', 35.0, 0.9, 10.0, T1)
    a2, _ = travel('valve', 35.0, 0.9, 10.0, T2)
    assert a1 < 0.005 and a2 == pytest.approx(a1, rel=0.02)
    s1, _ = travel('drawer', 60.0, 1.2, 1.0, T1)
    s2, _ = travel('drawer', 60.0, 1.2, 1.0, T2)
    assert s2 == pytest.approx(s1, rel=0.01)


@pytest.mark.parametrize('opts', [T1, T2], ids=['T1', 'T2'])
def test_stick_state_does_not_push_a_coasting_mechanism(opts):
    """Regression: a position-anchored spring fought the friction row of a light joint that stops inside one step and
    pumped 13 W into a coasting 35 N m valve at 0.5 ms.  The force form travels what the native joint travels and
    does no positive work."""
    out = {}
    for hook in (False, True):
        ep, js, jid, sc = mech('valve', 35.0, opts, hook)
        ep.d.qvel[ep.c.model.jnt_dofadr[jid]] = 2.0
        ep.run(2.0)
        out[hook] = abs(float(ep.d.qpos[ep.c.model.jnt_qposadr[jid]])) * sc
    assert out[True] == pytest.approx(out[False], rel=0.01)
    assert js.work <= 1e-9 and abs(float(ep.d.qvel[ep.c.model.jnt_dofadr[jid]])) < 1e-6


def test_pulsed_load_travel_is_coulomb():
    """The rocking-body mechanism (V0-1): 1.5 x for 50 ms, 0.5 x for 200 ms.  Travel per cycle = a t^2 with
    a = 0.5 F / m.  The stick state is loaded when each pulse starts, which is where its one-step-old read of the
    friction row could add friction; the returned debt keeps the travel within 1 % of exact Coulomb."""
    spec, t_hi, t_lo, ncyc = 20.0, 0.05, 0.20, 6
    ep, js, jid, sc = mech('drawer', spec, damping=0.0)
    m, d = ep.c.model, ep.d
    dof = m.jnt_dofadr[jid]
    e, out = np.zeros(m.nv), np.zeros(m.nv)
    e[dof] = 1.0
    mujoco.mj_mulM(m, d, out, e)
    while d.time < ncyc * (t_hi + t_lo) - 1e-9:
        push(ep, jid, (1.5 if d.time % (t_hi + t_lo) < t_hi - 1e-9 else 0.5) * spec)
        ep.step()
    exact = ncyc * (0.5 * spec / out[dof]) * t_hi ** 2
    assert abs(float(d.qpos[m.jnt_qposadr[jid]])) == pytest.approx(exact, rel=0.01)
    assert max(js.peak_sum.values()) > 1.2                # the one-step excess is real, and it was handed back


def test_stick_state_survives_a_recompile_and_leaves_no_force_behind():
    """A valve held at 0.9 x while an unrelated drive is powered off (the scene recompiles under the live wrench)."""
    m = Morph().add('core', 'core')
    chain('a', ['JLb', 'B200'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, env=[env.Ground(), env.Valve('ob', (2, 0, 0.5), torque=35.0)]))
    js = JointStiction()
    ep = Episode(c, hooks=[js], contact=False)
    jid = c.model.joint('ob/stem').id
    for _ in range(1000):
        push(ep, jid, 31.5); ep.step()
    q0 = float(ep.d.qpos[ep.c.model.jnt_qposadr[jid]])
    assert js.hold['ob/stem'] == pytest.approx(-31.5, rel=1e-3)
    assert ep.power('a0', False) and ep.c is not c
    jid = ep.c.model.joint('ob/stem').id
    b = ep.c.model.jnt_bodyid[jid]
    for _ in range(500):
        push(ep, jid, 31.5); ep.step()
    assert abs(float(ep.d.qpos[ep.c.model.jnt_qposadr[jid]]) - q0) < 2e-5
    assert not np.any(ep.d.qfrc_applied) and not np.any(js._q)            # the hook's force is gone between steps
    assert np.allclose(ep.d.xfrc_applied[b, 3:], ep.d.xaxis[jid] * 31.5)  # only the test load is on the body


def test_held_load_stays_visible_to_the_bearing_sensor():
    """The stick force is a joint force, so the L-lin's axial reading (the input of its overload rule) is the load
    it holds.  As an external pair of wrenches it read 0.2 N for 1000 N."""
    from forge.sim import limits
    m = Morph().add('L', 'lin')
    c = build(Scene(m, fixed={'L': ((0, 0, 1), (0.7071068, 0.0, -0.7071068, 0.0))}, opts=SimOptions(gravity=(0, 0, 0))))
    d = mujoco.MjData(c.model)
    c.set_q(d, 'L', 0.08); c.ctrl(d, 'L', 0.08)
    d.xfrc_applied[c.model.body('L/p1').id, 2] = -1000.0
    js = JointStiction()
    ep = Episode(c, d, hooks=[js], contact=False)
    ep.run(1.0)
    assert abs(js.h[0]) > 900.0                                           # the stick state holds it
    assert limits.joint_loads(ep.c, ep.d)[('L', 0)]['axial'] == pytest.approx(1000.0, rel=1e-3)
    ep.d.xfrc_applied[c.model.body('L/p1').id, 2] = -1.05 * 1330.0
    ep.run(1.0)
    assert [e['kind'] for e in ep.events] == ['lin_overload', 'cut']


@pytest.mark.parametrize('frac,slips', [(0.97, False), (1.03, True)])
def test_lin_still_slips_at_its_static_hold_with_the_stick_state(frac, slips):
    """The L-lin screw is a Coulomb joint too (1330 N): the stick state must not add to its hold."""
    hold = C1.CATALOG.variant('lin').limit('static_hold')
    m = Morph().add('L', 'lin')
    c = build(Scene(m, fixed={'L': ((0, 0, 1), (0.7071068, 0.0, -0.7071068, 0.0))}, opts=SimOptions(gravity=(0, 0, 0)),
                    off=frozenset({'L'})))
    d = mujoco.MjData(c.model)
    c.set_q(d, 'L', 0.08)
    d.xfrc_applied[c.model.body('L/p1').id, 2] = -frac * hold
    ep = Episode(c, d, hooks=default_hooks())
    ep.run(2.0)
    moved = 0.08 - ep.c.q(ep.d, 'L')
    assert (moved > 0.005) == slips, moved
    if not slips:
        assert moved < 2e-5


# ------------------------------------------------------------------------------------------- gripper pads
def held(mass, force, size=(0.05, 0.05, 0.05), lever=0.0, kind='grip', box_mu=None, crush=None, hook=True, opts=T1, roll=0):
    """Catalogue gripper on a fixed core, jaws horizontal, a box between the pads with its centre of mass `lever`
    beyond the pad centre.  Returns (episode, step(T) -> (slip of the pad-centre point [m], rotation [rad]))."""
    cat = catalog()
    g = cat[kind]
    pads = [s for s in g.shapes if s.part in (1, 2)]
    px, half_t, y_pad = pads[0].pos[0], pads[0].size[1], abs(pads[0].pos[1])
    m = Morph().add('core', 'core').add('g', kind, to=('core', 'x+', 'x-'), roll=roll)
    c0 = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, opts=opts))
    d0 = mujoco.MjData(c0.model); mujoco.mj_forward(c0.model, d0)
    gb = c0.model.body('g/p0').id
    centre = d0.xpos[gb] + d0.xmat[gb].reshape(3, 3) @ np.array([px + lever, 0, 0])
    sz = size if roll == 0 else (size[0], size[2], size[1])
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, opts=opts,
                    env=[env.Box('bx', sz, tuple(map(float, centre)), mass, mu=box_mu, crush=crush)]))
    d = mujoco.MjData(c.model)
    for k in (0, 1):
        c.set_q(d, 'g', y_pad - half_t - size[1] / 2 - 0.0005, k)
    ps = PadStiction()
    mon = GraspMonitor(stiction=ps if hook else None)
    ep = Episode(c, d, hooks=([ps] if hook else []) + [mon], contact=False)
    M = c.model
    bb, gb = M.body('bx').id, M.body('g/p0').id
    W = mass * G
    ref = []

    def pose(d):
        Rg = d.xmat[gb].reshape(3, 3)
        return Rg.T @ (d.xpos[bb] - d.xpos[gb]), Rg.T @ d.xmat[bb].reshape(3, 3)

    def run(T, t_close=0.6, t_ramp=0.4):
        """Close while a test load carries the box, hand the weight over, then hold for T."""
        slip = rot = 0.0
        t_end = t_close + t_ramp + T
        while ep.d.time < t_end and ep.c is c and slip < 0.02 and rot < 0.3:
            d = ep.d
            ep.ctrl('g', force, 0); ep.ctrl('g', force, 1)
            s = min(1.0, max(0.0, (d.time - t_close) / t_ramp))
            d.xfrc_applied[bb] = 0
            d.xfrc_applied[bb, 2] = W * (1 - s)
            ep.step()
            if ep.c is c and d.time >= t_close + t_ramp:
                p, R = pose(d)
                if not ref:
                    ref.extend([p, R])
                q = ref[1].T @ (np.array([px, 0, 0]) - ref[0])
                slip = float(np.linalg.norm(p + R @ q - np.array([px, 0, 0])))
                Rr = ref[1].T @ R
                rot = math.acos(max(-1.0, min(1.0, (np.trace(Rr) - 1) / 2)))
        return slip, rot
    return ep, run, ps, mon


def test_gripped_box_does_not_creep():
    """V0-4: 1 kg at 19.8 N per jaw (twice the holding force).  The contact rows alone let it slide 1.6 mm in 20 s
    (4.9 mm a minute); with the stick state it moves 4 um once."""
    _, run, _, _ = held(1.0, 19.8, hook=False)
    assert run(20.0)[0] > 1e-3
    ep, run, ps, mon = held(1.0, 19.8)
    slip, rot = run(20.0)
    assert slip < 2e-5 and rot < 1e-4
    assert mon.grips['g']['N'] == pytest.approx(19.8, rel=0.01) and mon.grips['g']['util'] == pytest.approx(0.495, abs=0.01)
    h = ps.last[('g/p1', 'bx')]
    assert h['Fh'] == pytest.approx(G / 2, rel=0.01) and h['native'] < 0.01          # the pads' stick state carries the weight
    assert ps.work <= 1e-9 and not np.any(ep.d.xfrc_applied) and not np.any(ps._x)


@pytest.mark.parametrize('opts', [T1, T2], ids=['T1', 'T2'])
def test_grip_holds_at_0p9_of_the_friction_limit_and_slips_at_1p1(opts):
    """2 mu N = m g at N = 20 N, mu = 0.5: 2.04 kg.  The stick state must not move that limit."""
    mlim = 2 * 0.5 * 20.0 / G
    _, run, _, mon = held(0.9 * mlim, 20.0, opts=opts)
    assert run(4.0)[0] < 5e-5 and mon.util_peak['g'] < 1.0
    ep, run, _, _ = held(1.1 * mlim, 20.0, opts=opts)
    assert run(2.0)[0] >= 0.02 and ep.d.time < 2.0                 # out of the pads within a second


def test_grip_capability_is_monotone_in_mass_friction_and_force():
    """Pass sets are contiguous and the thresholds sit where 2 mu N = m g puts them."""
    def ok(mass, force, mu=None):
        _, run, _, _ = held(mass, force, box_mu=mu)
        return run(2.0)[0] < 1e-3
    assert [ok(m_, 20.0) for m_ in (1.0, 1.8, 2.3, 3.0)] == [True, True, False, False]               # 2.04 kg
    assert [ok(1.0, 20.0, mu) for mu in (0.15, 0.22, 0.27, 0.4)] == [False, False, True, True]       # mu = 0.245
    assert [ok(2.5, F) for F in (18.0, 22.0, 27.0, 40.0)] == [False, False, True, True]              # N = 24.5 N


def test_cantilevered_part_is_held_by_pad_torsion_up_to_the_elliptic_limit():
    """AS1 request 8.  A 0.28 m bar whose centre of mass is 0.1 m beyond the pads twists them about their normal.
    Limit per pad: (W/2)^2 + (W l / 2 r_p)^2 <= (mu N)^2 with r_p from the contact patch.  At 0.9 x the contact rows
    alone let the bar turn (16 deg in 6 s); with the stick state it stays; at 1.1 x it falls out of the jaws."""
    size, lever, N = (0.28, 0.05, 0.05), 0.10, 60.0     # rear end 40 mm behind the pad centre: clear of the palm
    _, run, _, mon = held(0.3, N, size=size, lever=lever)
    run(0.5)
    rp = mon.grips['g']['r']
    assert rp == pytest.approx(patch_radius(0.09, 0.04), rel=0.05)      # pad 90 x 40 mm, corner contacts
    mrule = 2 * 0.5 * N / G / math.hypot(1.0, lever / rp)
    assert jaw_force_needed(mrule, 0.5, rp, lever) == pytest.approx(N) and holds(0.9 * mrule, 0.5, N, rp, lever)[0]
    _, run, _, _ = held(0.9 * mrule, N, size=size, lever=lever, hook=False)
    assert run(4.0)[1] > math.radians(2.0)                              # the defect: it turns in the jaws
    _, run, ps, mon = held(0.9 * mrule, N, size=size, lever=lever)
    slip, rot = run(4.0)
    assert rot < math.radians(0.02) and slip < 5e-5 and 0.85 < mon.util_peak['g'] <= 1.0
    _, run, _, _ = held(1.1 * mrule, N, size=size, lever=lever)
    assert run(3.0)[1] >= 0.3


def test_fragile_object_soft_pads_hold_it_rigid_pads_crush_it():
    """0.3 kg with a 10 N crush limit.  Soft gripper at 4 N: held (needs m g / 2 mu = 1.2 N), intact.  Rigid gripper:
    its smallest grip force is 15 N, so the same command crushes it; the flag is raised, nothing else changes."""
    ep, run, _, mon = held(0.3, 4.0, kind='gripS', crush=10.0)
    assert run(2.0)[0] < 1e-4 and not mon.crushed and mon.peak['bx'] < 6.0 and not ep.events
    ep, run, _, mon = held(0.3, 5.0, kind='grip', crush=10.0)
    slip, _ = run(2.0)
    assert 'bx' in mon.crushed and mon.crushed['bx']['by'].startswith('g/') and mon.crushed['bx']['force'] > 10.0
    assert [e['kind'] for e in ep.events] == ['crush'] and slip < 1e-4       # one event; the part is still in the jaws
    ep, run, _, mon = held(0.3, 20.0, kind='gripS', crush=10.0)
    run(1.0)
    assert 'bx' in mon.crushed                                              # the soft gripper crushes too if told to


def test_payload_rule_is_still_the_episodes_with_the_stick_state():
    """Pad friction would hold 17 kg; the 5 kg payload rule cuts the gripper, stick state or not."""
    ep, run, _, _ = held(5.6, 170.0)
    run(1.5)
    assert [e['kind'] for e in ep.events] == ['payload', 'cut'] and ep.c.acts[('g', 0)][0] is None
    ep.d.xfrc_applied[:] = 0                  # whatever was left of the hand-over load
    ep.run(1.0)
    assert float(ep.d.xpos[ep.c.model.body('bx').id][2]) < 0.7
    ep, run, _, _ = held(4.5, 170.0)
    assert run(1.5)[0] < 1e-4 and not ep.events


def test_rocking_rule_and_patch_radius():
    assert patch_radius(0.09, 0.04) == pytest.approx(0.0492, abs=1e-4)
    assert 0.5 * patch_radius(0.09, 0.04) < patch_radius(0.09, 0.04, n=0) < patch_radius(0.09, 0.04)
    assert rock_limit(1.0, 60.0, 0.045, 0.1) == pytest.approx(G * 0.1 / 2 / (60 * 0.045))
    assert jaw_force_needed(1.0, 0.5, 0.03) == pytest.approx(G) and jaw_force_needed(1.0, 0.5, 0.0, lever=0.1) == math.inf


# ------------------------------------------------------------------------------------------- latch (AS1 request 1)
def light_latch(dt, drop=0.002, part='B100'):
    """A light part held 2 mm below a fixed port by a soft holder (zero-g carrier would hide the sag): it hangs from
    nothing, so the latch has to lift it against gravity and hold it inside the 0.5 mm seat tolerance."""
    m = Morph().add('core', 'core').add('b', part)
    L = catalog()[part].envelope[0]
    rest = env.Raw(world=f'<geom name="rest" type="box" pos="{0.05 + 0.003 + L / 2} 0 {1.0 - drop - 0.0485 - 0.01}" size="{L / 2 + 0.02} 0.06 0.01" '
                         f'friction="0.05 0.005 0.0001" priority="5000"/>')
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, poses={'b': ((0.05 + 0.003 + L / 2, 0, 1.0 - drop + 0.0003), I4)},
                    env=[rest], opts=SimOptions(dt=dt)))
    d = mujoco.MjData(c.model)
    for _ in range(int(0.5 / dt)):
        mujoco.mj_step(c.model, d)
    return c, d


@pytest.mark.parametrize('dt', [0.002, 0.0005])
def test_latch_lifts_a_light_part_into_the_seat_tolerance(dt):
    """AS1 request 1.  A 0.29 kg beam lying 2 mm low on a slippery rest.  The explicit draw-in spring is capped at
    m_eff (0.4/dt)^2, so at 2 ms the part used to hang g m / K = 0.59 mm low, outside the 0.5 mm seat tolerance.  With
    the catalogue stiffness restored through the lag it seats, with force <= 35 N and work <= 0.21 J."""
    c, d = light_latch(dt)
    lat0, gap0, ang0 = dock_error(c, d, 'core', 'x+', 'b', 'x-')
    assert 0.0015 < lat0 < 0.0025
    L = Latch(c, 'core', 'x+', 'b', 'x-')
    assert isinstance(L, LatchV1)
    while True:
        st = L.step(d)
        if st in ('seated', 'failed', 'out'):
            break
        mujoco.mj_step(c.model, d)
    lat, gap, ang = dock_error(c, d, 'core', 'x+', 'b', 'x-')
    assert st == 'seated', (st, lat, gap, ang)
    assert lat <= 0.0005 and L.peak_f <= 35.0 + 1e-9 and L.work <= 0.21
    # quasi-static residual = weight over the catalogue stiffness (0.29 kg x g / 35 N/mm = 0.08 mm), not over the cap
    assert lat < 0.0003


# ------------------------------------------------------------------------------------------- wheel (AS1 request 6)
def carried_wheel(angle):
    """A wheel held by its cap blank on a fixed core, unpowered: the bracket with the F-100 face hangs on the axle."""
    m = Morph().add('core', 'core').add('w', 'wheel', to=('core', 'x+', 'cap'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, off=frozenset({'w'}), cat=with_wheel_backdrive()))
    d = mujoco.MjData(c.model)
    c.set_q(d, 'w', angle)
    mujoco.mj_forward(c.model, d)
    return c, d


def test_carried_wheel_hub_is_held_by_backdrive_friction():
    """AS1 request 6.  Assumed back-drive friction: 2 % of stall (0.146 N m).  A torque of half that on the bracket
    (a cable, a nudge, an off-axis face load) no longer turns the port: 60 deg/s before S3 (free hub), a slow creep
    with the friction row alone, nothing with the stick state.  Twice the friction turns it."""
    assert catalog()['wheel'].drives[0].frictionloss == pytest.approx(WHEEL_BACKDRIVE * 7.3)   # default catalogue since sim-v1.0 (S3E)
    sp = with_wheel_backdrive()['wheel']
    tf = sp.drives[0].frictionloss
    assert tf == pytest.approx(WHEEL_BACKDRIVE * 7.3)

    def turned(torque, hooks, T):
        c, d = carried_wheel(0.3)
        ep = Episode(c, d, hooks=hooks, contact=False)
        jid = c.model.joint(c.joints[('w', 0)][0]).id
        d.xfrc_applied[c.model.body('w/p0').id, 3:] = d.xaxis[jid] * torque
        q0 = ep.c.q(ep.d, 'w')
        ep.run(T)
        return abs(ep.c.q(ep.d, 'w') - q0)
    assert turned(0.0, default_hooks(), 2.0) < 1e-6                     # hangs where it was put
    creep = turned(0.5 * tf, [], 10.0)
    held = turned(0.5 * tf, default_hooks(), 10.0)
    assert held < math.radians(0.15) and held < 0.02 * creep     # settle L T_REL / c = 0.08 deg, then nothing
    assert turned(2.0 * tf, default_hooks(), 1.0) > 1.0


# ------------------------------------------------------------------------------------------- traction is untouched
def drawbar(hooks, floor_mu=None, T=6.0, opts=T1):
    """Pull [N] of a 4-wheel rover against a spring on its core, mean over the last 2 s, and its weight."""
    cat = catalog()
    m = rover('W4', cat=cat)
    c = build(Scene(m, poses={'core': ((0, 0, ride_height(cat) + 0.002), I4)}, env=[env.Ground(mu=floor_mu)], opts=opts, cat=cat))
    ep = Episode(c, hooks=hooks, contact=False)
    b = c.model.body('core/p0').id
    v_free = cat['wheel'].drives[0].w0 * cat['wheel'].drives[0].radius
    drive(ep.c, ep.d, 0.64 * v_free)
    pulls = []
    while ep.d.time < T:
        f = -1000.0 * max(0.0, float(ep.d.xpos[b][0]))
        ep.d.xfrc_applied[b, 0] = f
        ep.step()
        if ep.d.time > T - 2.0:
            pulls.append(-f)
    return float(np.mean(pulls)), float(c.model.body_subtreemass[b]) * G, ep


def test_wheel_drawbar_stays_at_mu_m_g_with_the_s3_hooks():
    """Task 6: the noslip pass cut the drawbar pull to 0.65 mu m g.  The S3 models act on Coulomb joints and gripper
    pads only: the pull with every hook on is the pull without, 0.90-1.02 of mu m g, and noslip is still off."""
    assert T1.noslip == 0 and T2.noslip == 0
    p0, W, _ = drawbar([])
    p1, _, ep = drawbar(default_hooks())
    assert 0.90 <= p1 / (0.9 * W) <= 1.02, p1 / (0.9 * W)
    assert 0.90 <= p0 / (0.9 * W) <= 1.02
    assert p1 == pytest.approx(p0, rel=0.03)
    js = ep.hooks[0]
    assert np.all(np.abs(js.h) < 1e-9)             # no stick state on a wheel axle (none has frictionloss by default)
    assert not np.any(ep.d.qfrc_applied)


def test_declared_floor_friction_limits_the_drawbar_within_10_percent():
    """Task 5 (friction_floor): floor mu 0.1 under mu 0.9 wheels.  Sustained pull = 0.1 m g within 10 %."""
    p, W, _ = drawbar(default_hooks(), floor_mu=0.1)
    assert p / (0.1 * W) == pytest.approx(1.0, abs=0.10), p / (0.1 * W)
