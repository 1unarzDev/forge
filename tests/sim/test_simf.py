"""SIM-F: the simulator defects the random-body canary found (docs/experiments/S3E/SIMF.md; SIM-D tickets T1, T2, T4, T5
and the swing of a winch line end).  Each test shows the defect with the fix switched off where a switch exists.
All pinned to catalogue v1."""
import dataclasses
import math

import numpy as np
import mujoco
import pytest

from forge.sim import spec as S
from forge.sim import compile as C
from forge.sim.morph import Morph
from forge.sim.compile import Scene, build, SimOptions
from forge.sim.episode import Episode
from forge.sim.topology import retopo
from forge.sim import env
from forge.validate.audit import energy

I4 = (1, 0, 0, 0)
G = 9.81


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


def com_velocities(c, d):
    m, out = c.model, {}
    for b in range(1, m.nbody):
        v = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        out[m.body(b).name] = v.copy()
    return out


# ------------------------------------------------------------------------------------------- T1: energy at a recompile
def test_a_turning_free_assembly_keeps_its_velocity_and_energy_across_a_recompile():
    """The root (a pivot) has its centre of mass 25 mm off its frame origin.  transfer() used to put the velocity of
    the centre of mass into the free joint, whose linear velocity is that of the frame origin: every body of the
    assembly gained w x 25 mm at each recompile (canary body 292: +1.01, +1.68, +2.20 J at three breaks)."""
    m = Morph().add('a', 'pivot').add('b', 'B300', to=('a', 'x+', 'x-')).add('c', 'B200', to=('b', 'x+', 'x-'))
    c = build(Scene(m, poses={'a': ((0, 0, 2.0), I4)}, opts=SimOptions(gravity=(0, 0, 0))))
    M = c.model
    assert np.linalg.norm(M.body_ipos[M.body('a/p0').id]) > 0.02          # the case: root centre of mass off the origin
    d = mujoco.MjData(M)
    d.qvel[:6] = (0.3, -0.2, 0.1, 1.0, -8.0, 2.0)                       # drifting and turning at 8 rad/s
    mujoco.mj_forward(M, d)
    e0, v0 = sum(energy(M, d)), com_velocities(c, d)
    c1, d1 = retopo(c, d, lambda mo: None, consistent=True)              # a recompile that changes nothing (a power cut)
    assert sum(energy(c1.model, d1)) == pytest.approx(e0, abs=1e-9)
    v1 = com_velocities(c1, d1)
    assert all(np.allclose(v1[n], v0[n], atol=1e-9) for n in v0)
    c2, d2 = retopo(c1, d1, lambda mo: mo.detach('b', 'c'), consistent=True)     # and a break: two free assemblies
    assert len(c2.roots) == 2
    assert sum(energy(c2.model, d2)) == pytest.approx(e0, abs=1e-9)
    v2 = com_velocities(c2, d2)
    assert all(np.allclose(v2[n], v0[n], atol=1e-9) for n in v0)


# ------------------------------------------------------------------------------- T2: modules collide across joints
def swing_body(**opts):
    """Canary body 220: a pack and a J-H on a J-L on top of the core, a track on each side of the core."""
    m = Morph().add('core', 'core').add('u1', 'JLb', to=('core', 'z+', 'x-'), roll=1).add('u2', 'packP', to=('u1', 'x+', 'x-'), roll=2)
    m.add('u3', 'trackR', to=('core', 'y+', 'y+')).add('u4', 'track', to=('core', 'y-', 'y-')).add('u5', 'JH9', to=('u2', 'z+', 'x-'))
    return build(Scene(m, poses={'core': ((0, 0, 0.3), I4)}, env=[env.Ground()], opts=SimOptions(**opts)))


def deepest(c, d, a, b):
    """Deepest overlap [m, negative = inside] of the collision geoms of bodies a and b, whatever the contact filter."""
    m = c.model
    ga = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == a and m.geom_conaffinity[g]]
    gb = [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == b and m.geom_conaffinity[g]]
    return min(mujoco.mj_geomDistance(m, d, x, y, 1.0, None) for x in ga for y in gb)


@pytest.mark.parametrize('on', [False, True])
def test_a_link_on_a_joint_does_not_pass_through_a_module_fixed_below_the_joint(on):
    """The J-L swings the pack and the J-H down onto the track that is bolted to the same core.  With the engine's
    parent-child filter they passed through it (38 mm in the canary, seen only when a face broke and the overlap
    became a contact at depth); catalogue v1 assemblies now collide across joints."""
    c = swing_body(joint_collide=on)                  # SimOptions.joint_collide (SIM-EPISODE, T11)
    ep = Episode(c, enforce=False)                    # no limit rule: the geometry is the subject, not what breaks
    d0 = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d0)
    assert deepest(c, d0, 'u5/p0', 'u3/p0') > 0.005 and deepest(c, d0, 'u5/p0', 'u4/p0') > 0.005     # clear at the zero pose
    worst = 1.0
    for q in (math.radians(89), -math.radians(89)):
        ep.ctrl('u1', q)
        for _ in range(750):
            ep.step()
            worst = min(worst, deepest(ep.c, ep.d, 'u5/p0', 'u3/p0'), deepest(ep.c, ep.d, 'u5/p0', 'u4/p0'),
                        deepest(ep.c, ep.d, 'u2/p0', 'u3/p0'), deepest(ep.c, ep.d, 'u2/p0', 'u4/p0'))
    if on:
        assert worst > -0.003, worst                  # contact, at the depth of a soft contact under a stalled J-L
    else:
        assert worst < -0.010, worst                  # before: through the track (19 mm here)


def test_self_collision_leaves_mated_modules_and_the_parts_of_one_module_alone():
    """Only pairs with a joint between them and no mate are new; at the zero pose the body has no contact of its own."""
    c = swing_body()
    m = c.model
    assert m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT)                    # the engine filter is off
    d = mujoco.MjData(m)
    d.qpos[2] = 1.0                                   # clear of the ground
    mujoco.mj_forward(m, d)
    assert d.ncon == 0


# ------------------------------------------------------------------------------------------------- T4, T5: the winch
def lone_winch(height, quat=I4, **scene):
    c = build(Scene(Morph().add('w', 'winch'), fixed={'w': ((0, 0, height), quat)}, env=[env.Ground()], **scene))
    d = mujoco.MjData(c.model)
    mujoco.mj_forward(c.model, d)
    c.ctrl(d, 'w', c.line(d, 'w'))                    # hold the line that is paid out (0.10 m)
    return c, d


def bob_depth(c, d):
    return float(d.xpos[c.model.body('w/p1').id][2]) - 0.02       # lowest point of the 20 mm line end above the floor


@pytest.mark.parametrize('drum', [False, True])
def test_a_swinging_line_end_pulls_its_own_weight_on_the_line(monkeypatch, drum):
    """A 50 g line end let go with 0.10 m of line level: a pendulum, line force at most 3 m g = 1.47 N.  With the drive
    on the line itself the implicit integrator gave the end 1.9 kg along the line (servo rate gain x time step) and
    the line pulled up to 38 N on the housing in a canary body; on a world-fixed housing the same term braked the
    swing instead (0.3 m/s where 1.4 m/s belongs)."""
    monkeypatch.setattr(C, 'WINCH_DRUM_MODEL', drum)
    c, d = lone_winch(1.0)
    m = c.model
    aid, bob = c.acts[('w', 0)][0], m.body('w/p1').id
    z0, fmax, vmax = d.xpos[bob][2], 0.0, 0.0
    for _ in range(70):                               # the first quarter swing (0.14 s)
        mujoco.mj_step(m, d)
        fmax = max(fmax, abs(float(d.actuator_force[aid])))
    v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bob, v, 0)
    speed, fall = float(np.linalg.norm(v[3:])), z0 - d.xpos[bob][2]
    if drum:
        assert speed == pytest.approx(math.sqrt(2 * G * fall), rel=0.03)      # energy of a pendulum
        assert fmax < 3 * 0.05 * G * 1.15
    else:
        assert speed < 0.6 * math.sqrt(2 * G * fall)


@pytest.mark.parametrize('drum', [False, True])
@pytest.mark.parametrize('end_contact', [False, True])
def test_a_line_end_on_the_ground_stays_on_the_ground_and_a_slack_line_does_not_heat_the_winding(monkeypatch, drum, end_contact):
    """Fairlead 0.10 m above the floor, 0.10 m of line: the end swings down, lands and lies under the fairlead on a
    slack line (0.08 m of distance, 0.10 m paid out).  T4: it must rest on the floor (the canary had it 39 to 42 mm
    inside).  T5: a slack line carries no force, so the drum does not turn and the winding stays cold; the drive on
    the line read the slack as a position error, stalled against nothing and heated at 9 K/s.
    With SimOptions.winch_end_contact the same holds, and no rule cuts the drive: the end slides up to 67 mm behind
    the fairlead face under the housing and brushes its underside once on the rebound, which is not a blocked line
    (limits.line_blocked asks for the end to bear on the housing for OWN_HELD = 0.1 s with the line through it; the
    option as first built cut the drive here at 0.23 s and the drum paid out to 0.14 m).
    The old drive on the line (drum False, not the default, kept as the contrast) is another matter: it reels the end
    in on a line that passes 23 mm inside the housing, lifts it 12 mm off the floor and holds it against the underside
    of the housing with 0.4 to 1.7 N (the end weighs 0.49 N) from 0.94 s on.  That is a line run through its own
    housing, and with the option it is cut as one 0.1 s later; without the option the stall goes on."""
    monkeypatch.setattr(C, 'WINCH_DRUM_MODEL', drum)
    c, d = lone_winch(0.10, opts=dataclasses.replace(SimOptions(), winch_end_contact=end_contact))
    ep = Episode(c, d)
    low, held = 0.0, None
    for _ in range(1500):
        ep.step()
        if ('w', 0) in ep.c.tendons:
            low = min(low, bob_depth(ep.c, ep.d))
        if held is None and any(e['kind'] == 'cut' for e in ep.events):
            held = bob_depth(ep.c, ep.d)
    heat = ep.c.heat(ep.d)[('w', 0)]
    cuts = [(e['t'], e['reason']) for e in ep.events if e['kind'] == 'cut']
    if drum:
        assert not [e for e in ep.events if e['kind'] in ('thermal_trip', 'cut', 'line_blocked')]
        assert heat < 0.05                                                       # K
        assert low > -0.004                                                      # landing transient of a soft contact
        assert abs(bob_depth(ep.c, ep.d)) < 0.0005                               # at rest on the floor
        assert ep.c.paid(ep.d, 'w') == pytest.approx(0.10, abs=1e-3) and ep.c.line(ep.d, 'w') < 0.095      # slack
    elif not end_contact:
        assert not cuts and heat > 10.0                                          # 3 s of stall current on a slack line
    else:
        assert len(cuts) == 1 and cuts[0][1] == 'line_blocked' and 0.9 < cuts[0][0] < 1.2
        assert held > 0.010                                # hung on the line, its top at the underside of the housing (52 mm)


def test_a_falling_line_end_on_a_slack_line_is_not_drum_speed():
    """T5 as recorded: the end fell 0.1 m on a slack line at 1.3 m/s, twelve times the no-load line speed, and the
    motor model made 280 V of back-EMF of it (48 K in 0.14 s, tripped at 0.148 s).  Here: 1 m of line paid out, the end
    dropped from the fairlead, 0.4 s of free fall."""
    c, d = lone_winch(3.0, line0={'w': 1.0})
    m = c.model
    from forge.sim.topology import place_tether
    ex = d.site_xpos[m.site('w/exit0').id]
    place_tether(m, d, 'w/tether0', ex + np.array([0.03, 0.0, 0.0]), I4)
    mujoco.mj_forward(m, d)
    c.ctrl(d, 'w', 1.0)
    ep = Episode(c, d)
    ep.step(200)
    v = np.zeros(6); mujoco.mj_objectVelocity(ep.c.model, ep.d, mujoco.mjtObj.mjOBJ_BODY, ep.c.model.body('w/p1').id, v, 0)
    assert abs(v[5]) > 3.5                                                       # it fell freely (g t = 3.9 m/s)
    assert ep.c.heat(ep.d)[('w', 0)] < 0.05 and not ep.events
    assert ep.c.paid(ep.d, 'w') == pytest.approx(1.0, abs=1e-3)


def test_the_swing_of_a_line_end_decays_with_the_stated_damping_ratio():
    """WINCH_SWAY_ZETA = 0.005 (0.1 to 0.5 % of critical measured on crane loads): log decrement over 10 swings."""
    q = (0.7071068, 0, 0.7071068, 0)                                             # fairlead down
    c, d = lone_winch(1.0, quat=q, line0={'w': 0.25})
    m = c.model
    from forge.sim.topology import place_tether
    ex = d.site_xpos[m.site('w/exit0').id].copy()
    a0 = 0.15                                                                    # rad
    place_tether(m, d, 'w/tether0', ex + 0.25 * np.array([math.sin(a0), 0.0, -math.cos(a0)]), I4)
    mujoco.mj_forward(m, d)
    bob = m.body('w/p1').id
    T = 2 * math.pi * math.sqrt(0.25 / G)
    peaks, prev, rising = [], None, False
    for _ in range(int(11.5 * T / m.opt.timestep)):
        mujoco.mj_step(m, d)
        x = float(d.xpos[bob][0] - ex[0])
        if prev is not None:
            if rising and x < prev and prev > 0:
                peaks.append(prev)
            rising = x > prev
        prev = x
    assert len(peaks) >= 10
    zeta = math.log(peaks[0] / peaks[9]) / (2 * math.pi * 9)
    assert 0.001 <= zeta <= 0.0075, zeta
    assert zeta == pytest.approx(C.WINCH_SWAY_ZETA, rel=0.35)


def test_the_drum_keeps_what_it_paid_out_across_a_recompile_and_holds_a_load_after_it():
    """The paid-out length is state of the drum joint: a power cycle of another unit (a recompile) must not change it,
    whether the line is taut or slack."""
    from forge.sim.spec import catalog, weight
    cat = {**catalog(), 'W': weight(2.0)}
    mo = Morph().add('w', 'winch').add('load', 'W', to=('w', 'line', 'x-')).add('j', 'JLb')
    q = (0.7071068, 0, 0.7071068, 0)
    c = build(Scene(mo, fixed={'w': ((0, 0, 2.0), q)}, poses={'j': ((1.0, 0, 0.2), I4)}, cat=cat, line0={'w': 0.5}, env=[env.Ground()]))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    c.ctrl(d, 'w', 0.5)
    ep = Episode(c, d)
    ep.run(1.0)
    p0, l0 = ep.c.paid(ep.d, 'w'), ep.c.line(ep.d, 'w')
    assert p0 == pytest.approx(0.5, abs=0.002) and l0 == pytest.approx(p0, abs=0.002)        # taut: 2 kg on the line
    ep.power('j', False)
    assert ep.c.paid(ep.d, 'w') == pytest.approx(p0, abs=1e-12) and ep.c.line(ep.d, 'w') == pytest.approx(l0, abs=1e-9)
    ep.run(0.5)
    assert ep.c.line(ep.d, 'w') == pytest.approx(l0, abs=0.002) and not [e for e in ep.events if e['kind'] != 'override']


def test_swing_damping_follows_the_hanging_mass_and_the_line_length():
    """b = 2 zeta m sqrt(g / L) on the three sliding coordinates of the line end; m includes what is latched to it."""
    def b(morph, line):
        c = build(Scene(morph, fixed={'w': ((0, 0, 1.0), I4)}, line0={'w': line}))
        m = c.model
        return [float(m.dof_damping[m.joint(f'w/tether0:{a}').dofadr[0]]) for a in 'xyz'], c
    bare, c = b(Morph().add('w', 'winch'), 0.10)
    assert bare == pytest.approx([2 * C.WINCH_SWAY_ZETA * 0.05 * math.sqrt(G / 0.10)] * 3, rel=1e-5)
    hook = float(c.cat['hook'].mass)
    loaded, _ = b(Morph().add('w', 'winch').add('h', 'hook', to=('w', 'line', 'x-')), 0.40)
    assert loaded == pytest.approx([2 * C.WINCH_SWAY_ZETA * (0.05 + hook) * math.sqrt(G / 0.40)] * 3, rel=1e-5)


# -------------------------------------------- T2: a contact is as deep as the geometry (multi-contact pass of convex pairs)
EDGE_POSES = [      # a roller or wheel (cylinder: radius, half length) against a 97 mm box housing, in the box frame: canary bodies 190, 185
    ((0.04, 0.0385), (0.08608319657081454, -0.02685540633500609, -0.056559544711024444),
     (-0.2598620168087999, 0.7087791128794799, -0.3230847140195495, 0.5707189929665445)),
    ((0.03, 0.0385), (0.08526008733553125, -0.050449917071101046, -0.059760963200922015),
     (0.1188092029644025, -0.5879349138261001, -0.08694192613671942, 0.7953980210403448)),
    ((0.03, 0.0385), (0.08499500586056973, 0.02942804103327241, -0.059554418807362244),
     (0.11175840117512935, -0.5865271318743633, -0.08240526282413223, 0.7979381905892825)),
]


@pytest.mark.parametrize('size, pos, quat', EDGE_POSES)
def test_a_cylinder_touching_a_box_near_an_edge_is_as_deep_as_the_geometry(size, pos, quat):
    """KNOWN ENGINE DEFECT (MuJoCo 4.1.0), kept as a reproducer: the multi-contact pass reports these sub-millimetre
    overlaps as contacts 9 to 62 mm deep along another face of the box; with the pass off (SimOptions.multi_contact =
    False) the contact has the depth of the engine's distance query.  The pass stays on by default (SimOptions)."""
    def contacts(flag):
        m = mujoco.MjModel.from_xml_string(f'''<mujoco><option><flag multiccd="{flag}"/></option><worldbody>
            <geom type="box" size="0.0485 0.0485 0.0485"/>
            <body pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}"><freejoint/>
            <geom type="cylinder" size="{size[0]} {size[1]}"/></body></worldbody></mujoco>''')
        d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        return [float(d.contact[k].dist) for k in range(d.ncon)], mujoco.mj_geomDistance(m, d, 0, 1, 1.0, None)
    on, geo = contacts('enable')
    off, _ = contacts('disable')
    assert -0.001 < geo < 0.0                                       # less than a millimetre of overlap
    assert len(off) == 1 and abs(off[0] - geo) < 1e-4               # one contact at that depth
    assert min(on) < -0.008                                         # the engine's default: 9 mm and more (documents the defect)


def _box_and(geoms, pos, quat):
    m = mujoco.MjModel.from_xml_string(f'''<mujoco><worldbody><geom type="box" size="0.0485 0.0485 0.0485"/>
        <body pos="{pos[0]} {pos[1]} {pos[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}"><freejoint/>{geoms}</body></worldbody></mujoco>''')
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    return m, d


@pytest.mark.parametrize('size, pos, quat', EDGE_POSES)
def test_the_capsule_proxy_of_a_roller_meets_the_box_at_the_geometric_depth(size, pos, quat):
    """D0075: against robot parts a roller collides through the proxy the compiler draws inside it (compile._roll_proxy).
    At the three poses where the cylinder reads 28 to 62 mm, the proxy gives no contact deeper than its own geometry,
    and never deeper than 3 mm."""
    from forge.sim.spec import Shape
    rows = C._roll_proxy(Shape('cylinder', size, axis='z'))
    m, d = _box_and(''.join(f'<geom type="{t}" size="{sz}" {where}/>' for t, sz, where in rows), pos, quat)
    for k in range(d.ncon):
        con = d.contact[k]
        geo = mujoco.mj_geomDistance(m, d, int(con.geom1), int(con.geom2), 1.0, None)
        assert abs(con.dist - geo) < 1e-4 and con.dist > -0.003


def test_proxies_lie_inside_their_cylinders():
    """A proxy never reaches outside the cylinder it stands in for (so it makes no contact the cylinder would not),
    and falls short of the tread by under 1 mm for the wheel, 1.5 mm for the nose roller, 0 for the plain roller."""
    from forge.sim.spec import Shape
    for r, h, short in ((0.03, 0.0385, 0.0), (0.035, 0.0385, 0.0), (0.04, 0.0385, 0.0015), (0.075, 0.0285, 0.0009)):
        rows = C._roll_proxy(Shape('cylinder', (r, h), axis='z'))
        m = mujoco.MjModel.from_xml_string('<mujoco><worldbody>' + ''.join(f'<geom type="{t}" size="{sz}" {w}/>' for t, sz, w in rows) + '</worldbody></mujoco>')
        d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        reach_r = reach_z = 0.0
        for g in range(m.ngeom):
            R = d.geom_xmat[g].reshape(3, 3); hl = m.geom_size[g][1] if m.geom_type[g] == 3 else 0.0
            for e in (d.geom_xpos[g] + hl * R[:, 2], d.geom_xpos[g] - hl * R[:, 2]):
                reach_r = max(reach_r, float(np.hypot(e[0], e[1])) + m.geom_size[g][0]); reach_z = max(reach_z, abs(float(e[2])) + m.geom_size[g][0])
        assert reach_r <= r + 1e-7 and reach_z <= h + 1e-7            # (sizes are written with 7 digits)
        mid = max(float(np.hypot(*(0.5 * (d.geom_xpos[g] * 2))[:2])) + m.geom_size[g][0] for g in range(m.ngeom))    # tread at a capsule's middle
        assert r - mid <= short + 1e-4, (r, h, r - mid)


def test_rolling_cylinders_meet_the_environment_as_cylinders_and_robot_parts_through_proxies():
    """Contact bits of a catalogue v1 scene (compile._BITS): on the ground a rover stands on its wheel cylinders,
    with the same contacts as without proxies; a robot part meets a wheel through the proxy only."""
    from forge.sim.bodies import rover, ride_height
    def scene(**o):
        c = build(Scene(rover('W4'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()], opts=SimOptions(**o)))
        d = mujoco.MjData(c.model)
        for _ in range(300):                                  # settle onto the ground (0.6 s)
            mujoco.mj_step(c.model, d)
        return c, d
    (c, d), (c0, d0) = scene(), scene(roll_proxy=False)
    typ = lambda cc, dd: sorted((int(cc.model.geom_type[k.geom1]), int(cc.model.geom_type[k.geom2])) for k in dd.contact[:dd.ncon])
    assert d.ncon == d0.ncon > 0 and typ(c, d) == typ(c0, d0)                       # wheel cylinders on the plane, nothing else
    assert np.allclose(sorted(d.contact.dist[:d.ncon]), sorted(d0.contact.dist[:d0.ncon]), atol=1e-9)
    assert np.allclose(d.qpos, d0.qpos, atol=1e-9)                                  # the same motion, to rounding
    m = c.model
    cyl = [g for g in range(m.ngeom) if m.geom_type[g] == 5 and m.body(int(m.geom_bodyid[g])).name.startswith('wl/')]
    prox = [g for g in range(m.ngeom) if m.geom_type[g] == 3 and m.body(int(m.geom_bodyid[g])).name == 'wl/p1']
    part = next(g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name == 'pk/p0' and m.geom_contype[g])
    ground = next(g for g in range(m.ngeom) if m.geom_type[g] == 0)
    hit = lambda a, b: bool(m.geom_contype[a] & m.geom_conaffinity[b] or m.geom_contype[b] & m.geom_conaffinity[a])
    assert len(cyl) == 1 and len(prox) == C.ROLL_RING
    assert hit(cyl[0], ground) and not hit(cyl[0], part)                           # cylinder: environment only
    assert all(hit(g, part) and not hit(g, ground) for g in prox)                  # proxy: robot parts only
    assert hit(part, ground) and m.body_mass.sum() == pytest.approx(c0.model.body_mass.sum(), abs=1e-12)   # proxies weigh nothing
    assert c0.model.ngeom == m.ngeom - 4 * C.ROLL_RING                              # without the switch: no proxy geoms


def test_the_multi_contact_pass_is_the_engine_default_and_can_be_switched_off_per_scene():
    D = mujoco.mjtDisableBit
    c = swing_body()
    assert not c.model.opt.disableflags & int(D.mjDSBL_MULTICCD) and c.model.opt.disableflags & int(D.mjDSBL_FILTERPARENT)
    off = swing_body(multi_contact=False)
    assert off.model.opt.disableflags & int(D.mjDSBL_MULTICCD) and off.model.opt.disableflags & int(D.mjDSBL_FILTERPARENT)


# ------------------------------------------------------------- D0069: modules drawn inside each other at the zero pose
def test_a_body_with_an_undeclared_overlap_is_refused_and_the_blade_rover_on_its_standoff_has_none():
    from forge.sim.bodies import rover, front_tool
    from forge.sim.compile import Unbuildable, zero_pose_overlaps
    pose = {'core': ((0, 0, 1.0), I4)}
    drawn = rover('W4', ['blade'], 'x+')                      # the blade bolted straight to the core's front face
    with pytest.raises(Unbuildable) as e:
        build(Scene(drawn, poses=pose))
    assert sorted((r['a'], r['b']) for r in e.value.pairs) == [('a0', 'wl'), ('a0', 'wr')]      # the plate inside both front wheels
    assert all(r['depth'] == pytest.approx(0.025, abs=1e-4) and not r['mated'] and not r['declared'] for r in e.value.pairs)
    c = build(Scene(drawn, poses=pose), overlaps='flag')      # told to flag: built, listed, and the pair collides (not hidden)
    assert [(a, b) for a, b, _ in c.overlaps] == [('a0', 'wl'), ('a0', 'wr')] and c.fitted == ()
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    assert min(d.contact.dist[:d.ncon]) < -0.02
    c2, _ = retopo(c, d, lambda m: None)[:2]                  # a recompile of a running body flags, it does not raise
    assert [(a, b) for a, b, _ in c2.overlaps] == [('a0', 'wl'), ('a0', 'wr')]
    for drive in ('W4', 'W2', 'T2'):                          # the library definition: on a standoff beam
        c = build(Scene(rover(drive, front_tool('blade', drive), 'x+'), poses=pose))
        assert c.overlaps == () and c.fitted == ()
        assert zero_pose_overlaps(c.model, c.scene, c.cat, limit=0.0) == []            # not even touching
        d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
        assert d.ncon == 0
    c = build(Scene(rover('T2', front_tool('fork', 'T2'), 'x+'), poses=pose))
    assert c.overlaps == ()
    with pytest.raises(Unbuildable):
        build(Scene(rover('T2', ['fork'], 'x+'), poses=pose))


def test_the_task_bodies_with_a_blade_are_buildable():
    from forge.tasks import bodies as TB
    from forge.sim.compile import zero_pose_overlaps
    cat = S.catalog()
    for name in ('B2c+blade', 'B4+blade', 'BT+blade', 'B2c+fork', 'B4+fork', 'BT+fork', 'B4+hook', 'B4+foot', 'B4+hiblade', 'B4+loblade'):
        mo = TB.morph(name, cat)
        c = build(Scene(mo, poses={'core': ((0, 0, 1.0), I4)}, cat=cat))
        assert c.overlaps == () and zero_pose_overlaps(c.model, c.scene, cat, limit=0.0) == [], name
        assert ('fs' in mo.units) == (name.endswith('+blade') or name == 'BT+fork'), name


def test_a_nesting_the_catalogue_declares_is_listed_with_its_reference_and_only_that():
    from forge.spec import catalog_v1 as K
    from forge.sim.compile import Unbuildable
    # the declared depth is the catalogue's own geometry: the 'back' blank of the blade against the plate's half height
    v = next(x for x in K.CATALOG.variants if x.key == 'blade')
    back = next(p for p in v.ports if p.name == 'back')
    assert K.NESTING[('blade', 'back')][0] == pytest.approx(v.envelope[2] / 2 - back.pos[2])
    m = Morph().add('core', 'core').add('bm', 'B200', to=('core', 'x+', 'x-')).add('bl', 'blade', to=('bm', 'x+', 'back'))
    c = build(Scene(m, poses={'core': ((0, 0, 1.0), I4)}))
    assert c.overlaps == () and len(c.fitted) == 1
    a, b, depth, ref = c.fitted[0]
    assert (a, b) == ('bl', 'bm') and 0.020 < depth <= 0.025 + 1e-9 and "'blade'" in ref and "'back'" in ref
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    assert d.ncon == 0                                        # a mated pair: out of collision, as before
    # the declaration covers the mate through that port and nothing else: the same beam drawn into the plate from the
    # side, with no mate between them, is refused
    m2 = Morph().add('core', 'core').add('bl', 'blade', to=('core', 'x+', 'x-')).add('h', 'hubH', to=('core', 'z+', 'z-'))
    m2.add('bm', 'B200', to=('h', 'x+', 'x-'))
    try:
        c2 = build(Scene(m2, poses={'core': ((0, 0, 1.0), I4)}))
        assert c2.fitted == ()                                # clear of the plate: nothing to declare
    except Unbuildable as e:
        assert all(not r['declared'] for r in e.pairs)


# ---------------------------------------------------------------- T14: friction reference per contact class (prototype)

def _w2(opts):
    from forge.validate.scenes import Ctx
    ctx = Ctx()
    mo = ctx.rover('W2')
    return ctx, build(Scene(mo, poses={'core': ((0, 0, ctx.rest_z(mo)), I4)}, env=[env.Ground()], opts=opts, cat=ctx.cat))


def test_the_friction_reference_option_is_off_by_default_and_emits_engine_mixed_pairs_when_set():
    from dataclasses import replace
    ctx, c0 = _w2(C.T1)
    assert C.T1.friction_pair_ref == () and C.T2.friction_pair_ref == () and 'solreffriction=' not in c0.xml.split('<contact>')[1]
    ctx, c = _w2(replace(C.T1, friction_pair_ref=(('roll', 0.4), ('glide', 0.2))))
    m, m0 = c.model, c0.model
    assert m.ngeom == m0.ngeom and m.nv == m0.nv and m.nu == m0.nu and m.nsensor == m0.nsensor
    rows = C.friction_pairs(m0, c.scene, ctx.cat)
    assert sorted(k for *_, k, _ in rows) == ['glide', 'roll', 'roll'] and m.npair == m0.npair + 3
    ground = m.geom('ground').id
    for g, e, k, tc in rows:
        assert e == ground
        i = next(i for i in range(m.npair) if {int(m.pair_geom1[i]), int(m.pair_geom2[i])} == {g, e})
        mu = dict(roll=0.9, glide=0.03)[k]                      # the declared, lower friction governs, as without the pair
        assert m.pair_friction[i][0] == pytest.approx(mu) and m.pair_friction[i][1] == pytest.approx(mu)
        assert m.pair_solreffriction[i][0] == pytest.approx(tc) and m.pair_solref[i][0] == pytest.approx(C.T1.contact_tc)
        assert m.pair_dim[i] == 3
    # the same model again from the stored MJCF
    m2 = mujoco.MjModel.from_xml_string(c.xml)
    assert m2.npair == m.npair and np.allclose(m2.pair_solreffriction, m.pair_solreffriction) and np.allclose(m2.geom_pos, m.geom_pos)


def test_with_a_long_friction_reference_a_rover_turning_in_place_keeps_its_wheels_on_the_ground():
    """T14 reproducer, short: yaw at 0.8 of the no-load wheel speed.  As compiled the wheels leave the ground on most
    steps; with the friction rows of the wheel and caster contacts on a 400 ms reference they do not, and the scrub
    moment on a wheel is the Coulomb value of its two rim points, mu N w / 2."""
    from dataclasses import replace
    out = {}
    for label, opts in (('as compiled', C.T1), ('long', replace(C.T1, friction_pair_ref=(('roll', 0.4), ('glide', 0.4))))):
        ctx, c = _w2(opts)
        m = c.model; d = mujoco.MjData(m)
        w0 = float(ctx.cat['wheel'].drives[0].w0)
        ground, wl = m.geom('ground').id, m.body('wl/p1').id
        off, n, scrub, N, f = 0, 0, 0.0, 0.0, np.zeros(6)
        for k in range(1500):
            s = 0.8 * w0 * min(d.time / 1.5, 1.0)
            c.ctrl(d, 'wl', -s); c.ctrl(d, 'wr', s)
            mujoco.mj_step(m, d)
            if d.time < 2.0:
                continue
            pts = [i for i in range(d.ncon) if ground in (d.contact[i].geom1, d.contact[i].geom2)
                   and wl in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])]
            n += 1; off += not pts
            for i in pts:
                con = d.contact[i]
                mujoco.mj_contactForce(m, d, i, f)
                sign = 1.0 if con.geom1 == ground else -1.0
                N += f[0]; scrub += sign * float(np.cross(con.pos - d.xpos[wl], con.frame.reshape(3, 3).T @ f[:3])[2])
        out[label] = (off / n, abs(scrub) / n, N / n)
    assert out['as compiled'][0] > 0.5                          # the defect, as found by SIM-D (T14)
    air, scrub, N = out['long']
    width = 2 * next(s.size[1] for s in ctx.cat['wheel'].shapes if s.kind == 'cylinder')
    assert air == 0.0 and scrub == pytest.approx(0.9 * N * width / 2, rel=0.05)


# ---------------------------------------------------------------- T14 / D0097: friction reference limited at the cone

def _sphere(mu, dt=0.002, impratio=10.0):
    """One point contact: a 1 kg sphere that cannot rotate on a plane, driven along x by a velocity servo."""
    return mujoco.MjModel.from_xml_string(f'''<mujoco><option timestep="{dt}" cone="elliptic" impratio="{impratio}" integrator="implicitfast"/>
      <default><geom friction="{mu} 0.005 0.0001" condim="3" solref="0.008 1"/></default>
      <worldbody><geom name="g" type="plane" size="50 5 .1"/>
      <body pos="0 0 0.04"><joint name="x" type="slide" axis="1 0 0"/><joint name="z" type="slide" axis="0 0 1"/>
        <geom name="s" type="sphere" size="0.04" mass="1"/></body></worldbody>
      <actuator><general joint="x" gainprm="2000" biasprm="0 0 -2000" biastype="affine"/></actuator></mujoco>''')


def _sphere_step(m, d, sat):
    """One step; `sat`: False, or True for the limited friction reference (one FrictionSat per data, kept here)."""
    from forge.sim.episode import FrictionSat
    if not sat:
        return mujoco.mj_step(m, d)
    fs = _FS.setdefault(id(d), FrictionSat())
    mujoco.mj_step1(m, d)
    fs.mid(m, d)
    mujoco.mj_step2(m, d)
    fs.post(m, d)


_FS = {}


def _slide(mu, v, sat, dt=0.002, impratio=10.0):
    m = _sphere(mu, dt, impratio); d = mujoco.MjData(m)
    N, F, f = [], [], np.zeros(6)
    for _ in range(int(round(1.5 / dt))):
        d.ctrl[0] = v * min(d.time / 0.5, 1.0)
        _sphere_step(m, d, sat)
        if d.time > 0.8:
            if d.ncon:
                mujoco.mj_contactForce(m, d, 0, f); N.append(f[0]); F.append(float(np.hypot(f[1], f[2])))
            else:
                N.append(0.0); F.append(0.0)
    return np.array(N) / G, np.array(F) / (mu * G)


def test_the_limited_friction_reference_is_off_by_default():
    assert C.T1.friction_sat is False and C.T2.friction_sat is False and SimOptions().friction_sat is False


@pytest.mark.parametrize('mu, v', [(0.9, 0.075), (0.9, 0.33), (0.9, 1.0), (0.3, 0.33), (0.03, 1.0)])
@pytest.mark.parametrize('dt, impratio', [(0.002, 10.0), (0.0005, 100.0)])
def test_one_sliding_contact_stays_closed_at_any_speed_with_the_limited_reference(mu, v, dt, impratio):
    """SIMF.md 6.2: as the engine sets the friction reference, a contact sliding faster than v* (5 mm/s at mu 0.9,
    138 mm/s at 0.03) leaves the ground and falls back.  With the reference limited at the cone the normal force is
    the weight on every step and the friction force is mu m g, at speeds 7 to 200 times v*."""
    N0, _ = _slide(mu, v, False, dt, impratio)
    assert (N0 == 0.0).mean() > 0.1 and N0.max() > 1.4                # the defect
    N, F = _slide(mu, v, True, dt, impratio)
    assert N.min() > 0.99 and N.max() < 1.01
    assert F.min() > 0.98 and F.max() < 1.02


@pytest.mark.parametrize('dt, impratio', [(0.002, 10.0), (0.0005, 100.0)])
def test_the_limited_reference_leaves_a_contact_that_holds_a_load_alone(dt, impratio):
    """Creep under half the friction limit (v_reg / 2, SIMF.md 6.2) is the same speed with and without the option:
    the reference of a contact inside its limit is not touched.  (The position differs by under a micrometre: while
    the load comes on, a few steps with the normal row momentarily unloaded are limited.)"""
    out = []
    for sat in (False, True):
        m = _sphere(0.9, dt, impratio); d = mujoco.MjData(m)
        m.actuator_gainprm[0, 0] = 0.0; m.actuator_biasprm[0, 2] = 0.0
        for _ in range(int(round(1.0 / dt))):
            d.qfrc_applied[0] = 0.45 * G * min(d.time / 0.3, 1.0)
            _sphere_step(m, d, sat)
        out.append((float(d.qvel[0]), float(d.qpos[0])))
    assert out[1][0] == pytest.approx(out[0][0], rel=1e-9)
    assert abs(out[1][1] - out[0][1]) < 1e-6
    assert 0 < out[0][0] < 2.5e-4


@pytest.mark.parametrize('dt, impratio', [(0.002, 10.0), (0.0005, 100.0)])
@pytest.mark.parametrize('v', [0.33, 1.0])
def test_a_released_sliding_body_stops_in_the_coulomb_distance_with_the_limited_reference(v, dt, impratio):
    """Pushed at a held speed, then let go: v^2 / (2 mu g), 6.2 mm from 0.33 m/s at mu 0.9.  (As the engine sets the
    reference the same release gives 3.7 mm at T1 and 7.7 mm at T2: the contact is chattering when it is let go.)"""
    m = _sphere(0.9, dt, impratio); d = mujoco.MjData(m)
    x0 = None
    for _ in range(int(round(1.8 / dt))):
        if d.time < 1.0:
            d.ctrl[0] = v * min(d.time / 0.5, 1.0)
        elif x0 is None:
            x0 = float(d.qpos[0]); m.actuator_gainprm[0, 0] = 0.0; m.actuator_biasprm[0, 2] = 0.0
        _sphere_step(m, d, True)
    assert abs(d.qvel[0]) < 1e-6
    # the integrator takes the new velocity for the whole step: sum of v - k a dt over the stop = v^2 / (2 a) - v dt / 2
    assert float(d.qpos[0]) - x0 == pytest.approx(v * v / (2 * 0.9 * G) - v * dt / 2, rel=0.05)


def _turn(opts, steps=1500):
    ctx, c = _w2(opts)
    m = c.model; d = mujoco.MjData(m)
    ep = Episode(c, d, enforce=False)
    w0 = float(ctx.cat['wheel'].drives[0].w0)
    ground, wl = m.geom('ground').id, m.body('wl/p1').id
    off, n, scrub, N, f = 0, 0, 0.0, 0.0, np.zeros(6)
    for k in range(steps):
        s = 0.8 * w0 * min(d.time / 1.5, 1.0)
        c.ctrl(d, 'wl', -s); c.ctrl(d, 'wr', s)
        ep.step()
        if d.time < 2.0:
            continue
        pts = [i for i in range(d.ncon) if ground in (d.contact[i].geom1, d.contact[i].geom2)
               and wl in (m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2])]
        n += 1; off += not pts
        for i in pts:
            con = d.contact[i]
            mujoco.mj_contactForce(m, d, i, f)
            sign = 1.0 if con.geom1 == ground else -1.0
            N += f[0]; scrub += sign * float(np.cross(con.pos - d.xpos[wl], con.frame.reshape(3, 3).T @ f[:3])[2])
    width = 2 * next(s.size[1] for s in ctx.cat['wheel'].shapes if s.kind == 'cylinder')
    return ep, off / n, abs(scrub) / n, N / n, width


def test_with_the_limited_reference_a_rover_turning_in_place_keeps_its_wheels_on_the_ground():
    """T14 reproducer through Episode.step, friction reference and impratio as compiled.  D0081 (v): the scrub moment
    on a wheel within 10 % of the two-rim-point value mu N w / 2."""
    from dataclasses import replace
    ep0, air0, *_ = _turn(C.T1)
    assert air0 > 0.5 and ep0.fsat.rows == 0                     # the defect; the option does nothing when off
    ep, air, scrub, N, width = _turn(replace(C.T1, friction_sat=True))
    assert air == 0.0 and ep.fsat.rows > 0
    assert scrub == pytest.approx(0.9 * N * width / 2, rel=0.10)
    assert not [e for e in ep.events if e.get('kind', '').startswith('audit')]


def test_a_rover_parked_on_a_slope_moves_the_same_with_and_without_the_limited_reference():
    """Slope parking (D0077 (i), SIMF.md 6.4): wheels held at zero speed on 10 degrees.  Once the rover has settled
    (the scene starts with the slope's gravity switched on at once) no contact is limited and the rover moves the
    same distance with and without the option.  The settling itself differs by about 0.1 mm: contacts that take
    load while sliding reach mu N over some steps (FRICTION_SAT_TOL)."""
    from dataclasses import replace
    from forge.validate.scenes import Ctx
    th = math.radians(10.0)
    out = []
    for sat in (False, True):
        ctx = Ctx(); mo = ctx.rover('W2')
        o = replace(C.T1, gravity=(-G * math.sin(th), 0.0, -G * math.cos(th)), friction_sat=sat)
        c = build(Scene(mo, poses={'core': ((0, 0, ctx.rest_z(mo)), I4)}, env=[env.Ground()], opts=o, cat=ctx.cat))
        d = mujoco.MjData(c.model); ep = Episode(c, d, enforce=False)
        core = c.model.body('core/p0').id
        for k in range(1500):
            c.ctrl(d, 'wl', 0.0); c.ctrl(d, 'wr', 0.0)
            ep.step()
            if k == 249:
                x0, r0 = d.xpos[core].copy(), ep.fsat.rows
        out.append((d.xpos[core] - x0, ep.fsat.rows - r0, x0))
    assert out[0][1] == 0 and out[1][1] == 0
    assert np.abs(out[1][0] - out[0][0]).max() < 1e-6
    assert np.abs(out[1][2] - out[0][2]).max() < 2e-4
    assert abs(out[0][0][0]) < 0.01                             # it is parked, not rolling away


# ---------------------------------------------------------------- T10b: the line end held inside what it touches

def _end_on_the_back_of_its_housing(**opts):
    """A winch fixed with its fairlead pointing down; the line end is put on the top (back) face of the housing,
    which the straight line from the fairlead reaches only through the housing."""
    L0 = 0.13
    c = build(Scene(Morph().add('w', 'winch'), fixed={'w': ((0, 0, 1.0), (math.sqrt(0.5), 0, math.sqrt(0.5), 0))}, line0={'w': L0},
                    opts=SimOptions(**opts)))
    m = c.model; d = mujoco.MjData(m)
    H = float(c.cat['winch'].drives[0].anchor[0])
    d.qpos[m.joint('w/tether0:x').qposadr[0]] = -(2 * H + 0.02 + L0)          # from H + L0 ahead of the fairlead to the back face
    mujoco.mj_forward(m, d)
    c.ctrl(d, 'w', c.line(d, 'w'))
    return c, d, H


def _end_depth(c, d):
    eb = c.model.body('w/p1').id
    return max([0.0] + [-float(k.dist) for k in d.contact[:d.ncon] if eb in (c.model.geom_bodyid[k.geom1], c.model.geom_bodyid[k.geom2])])


def test_a_load_on_the_line_end_presses_it_in_by_the_weight_of_the_end_and_the_option_removes_that():
    """T10b, cause 1: the stiffness of the engine's contact is proportional to the effective mass of the pair, so the
    50 g line end gives way 1.3 mm per 20 N.  With SimOptions.winch_end_contact its contacts have the stiffness of a
    contact loaded by the drum."""
    depth = {}
    for on in (False, True):
        c, d, H = _end_on_the_back_of_its_housing(winch_end_contact=on)
        c.ctrl(d, 'w', 0.30)                                  # slack line: only the load presses
        eb = c.model.body('w/p1').id
        for k in range(600):
            d.xfrc_applied[eb][2] = -100.0 * min(d.time / 0.4, 1.0)
            mujoco.mj_step(c.model, d)
        depth[on] = _end_depth(c, d)
        assert d.ncon >= 1
    assert depth[False] > 0.005                               # 6.4 mm under 100 N as compiled
    assert depth[True] < 0.0002
    assert C.line_end_impedance(0.05, 5.0) == pytest.approx(1900.0 / 1901.0)


def test_reeling_in_a_line_that_runs_through_its_own_housing_is_a_blocked_line_with_the_option():
    """T10b, cause 2 (canary v2 body 236, seed 20261216: 22.6 mm for 2.6 s): the line end behind the fairlead face, the
    winch told to reel in.  The straight line pulls the end into the back of the housing with the drive force.  With
    the option the episode reads the line as blocked and switches the winch off; the end stays on the surface."""
    out = {}
    for on in (False, True):
        c, d, H = _end_on_the_back_of_its_housing(winch_end_contact=on)
        ep = Episode(c, d)
        deep = 0.0
        for k in range(1000):
            if ('w', 0) in ep.c.acts and 'w' not in ep.c.scene.off:
                ep.c.ctrl(ep.d, 'w', 0.05)                    # reel in to 50 mm of line
            ep.step()
            if ep.d.time > 0.3:
                deep = max(deep, _end_depth(ep.c, ep.d))
        from forge.sim import limits as L
        out[on] = (deep, [e['kind'] for e in ep.events], L.winch_cuts(ep))
    assert out[False][0] > 0.010 and 'line_blocked' not in out[False][1] and out[False][2]['n'] == 0
    assert out[True][0] < 0.0015 and 'line_blocked' in out[True][1]
    wc = out[True][2]                                         # the cut is counted with its reason (D0093)
    assert wc['n'] == 1 and wc['by_reason'] == {'own_housing': 1} and wc['cuts'][0]['unit'] == 'w'


def test_the_line_end_option_is_on_by_default_and_adds_pairs_only_for_the_line_end():
    assert C.T1.winch_end_contact is True and C.T2.winch_end_contact is True      # candidate pin s3e-pin1 (D0100)
    c0, d0, _ = _end_on_the_back_of_its_housing(winch_end_contact=False)
    c, d, _ = _end_on_the_back_of_its_housing(winch_end_contact=True)
    m = c.model; eb = m.body('w/p1').id
    assert c0.model.npair == 1 and m.npair == 1               # alone, a line end meets only its own housing (the stop pair)
    assert c0.model.pair_solimp[0][0] == pytest.approx(0.9)
    for i in range(m.npair):
        assert eb in (m.geom_bodyid[m.pair_geom1[i]], m.geom_bodyid[m.pair_geom2[i]])
        assert m.pair_solimp[i][0] == pytest.approx(1900.0 / 1901.0) and m.pair_solref[i][0] == pytest.approx(C.T1.contact_tc)
        assert m.pair_friction[i][0] == pytest.approx(C.T1.env_mu)


def test_the_dev_hoist_probe_reads_a_pinned_line_end_and_uses_no_task_code():
    """winch_hoist (D0094), its shortest case: a 5 kg block resting on the line end is a held excursion as compiled
    and none with the option; the probe module imports nothing of forge.tasks."""
    import forge.validate.probes_winch as W, inspect
    assert 'forge.tasks' not in inspect.getsource(W).replace('forge/tasks', '') and 'f12' not in inspect.getsource(W).lower().replace('f7 or f12', '')
    off, on = W.pinned('T1', 'off', 5), W.pinned('T1', 'on', 5)
    assert off['held'] and off['held'][0]['depth_mm'] > 1.5 and not on['held'] and on['deepest_mm'] < 1.5
    assert on['finite'] and not on['warnings'] and on['cut']['n'] == 0


# ---------------------------------------------------------------- T16: momentum across a merge

def _momenta(c, d):
    """(linear momentum, angular momentum about the origin, kinetic energy) of the state qpos / qvel."""
    m = c.model
    ds = mujoco.MjData(m); ds.qpos[:], ds.qvel[:] = d.qpos, d.qvel
    mujoco.mj_forward(m, ds)
    P, Lo, v = np.zeros(3), np.zeros(3), np.zeros(6)
    for b in range(1, m.nbody):
        mujoco.mj_objectVelocity(m, ds, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        R = ds.ximat[b].reshape(3, 3)
        P += m.body_mass[b] * v[3:]
        Lo += np.cross(ds.xipos[b], m.body_mass[b] * v[3:]) + R @ (m.body_inertia[b] * (R.T @ v[:3]))
    return P, Lo, 0.5 * float(ds.qvel @ _mulM(m, ds))


def _mulM(m, d):
    out = np.zeros(m.nv); mujoco.mj_mulM(m, d, out, d.qvel); return out


def _seated_pair(spin, **opts):
    """A free B300 at its seated pose on the x+ port of a free core, zero gravity, the pair drifting and turning; the
    beam turns at `spin` [rad/s] relative to the core ABOUT ITS PORT, so the relative speed at the port is zero (inside
    the latch's seat line of 5 mm/s) while its centre of mass, 0.15 m out, moves at 0.15 x spin against the core."""
    m = Morph().add('core', 'core').add('b', 'B300')
    c = build(Scene(m, poses={'core': ((0, 0, 1.0), I4), 'b': ((0.05 + 0.15, 0, 1.0), I4)}, opts=SimOptions(gravity=(0, 0, 0), **opts)))
    M = c.model; d = mujoco.MjData(M); mujoco.mj_forward(M, d)
    assert np.allclose(d.site_xpos[M.site('core:x+').id], d.site_xpos[M.site('b:x-').id], atol=1e-9)
    port = d.site_xpos[M.site('b:x-').id].copy()
    w0, v0 = np.array([0.02, -0.03, 0.05]), np.array([0.01, 0.02, -0.01])          # common motion of the pair (about the origin)
    for u, w in (('core', w0), ('b', w0 + np.array(spin))):
        b = M.body(f'{u}/p0').id; a = M.jnt_dofadr[M.body_jntadr[b]]
        vp = v0 + np.cross(w0, port)                                              # both share the velocity of the port point
        d.qvel[a:a + 3] = vp + np.cross(w, d.xpos[b] - port)
        d.qvel[a + 3:a + 6] = d.xmat[b].reshape(3, 3).T @ w
    mujoco.mj_forward(M, d)
    return c, d


def test_a_merge_discards_the_spin_of_the_mated_part_and_changes_the_momentum():
    """T16 (NEED-B's topology probe, sequence 1): the seat test of the latch bounds the relative speed at the port, not
    the relative angular rate, and transfer() gives a newly mated part the motion of its root.  A B300 turning at
    0.086 rad/s about its seated port against the core has zero relative speed at the port; the merge changes the
    total momentum by the beam's mass x 0.15 m x 0.086 rad/s, more than the line m_part x 5 mm/s.
    s3e-pin1 (D0100): merge_momentum is on by default, so the defect is shown with the option switched off by name."""
    c, d = _seated_pair((0.0, 0.0, 0.086), merge_momentum=False)
    mb = float(c.model.body_subtreemass[c.model.body('b/p0').id])
    P0, L0, E0 = _momenta(c, d)
    c2, d2 = retopo(c, d, lambda mo: mo.attach('core', 'x+', 'b', 'x-'), consistent=True)
    assert len(c2.roots) == 1
    P1, L1, E1 = _momenta(c2, d2)
    dP = float(np.linalg.norm(P1 - P0))
    assert dP > mb * 0.005                                      # the defect: over the pre-registered line
    assert dP == pytest.approx(mb * 0.15 * 0.086, rel=0.05)     # ... by the lever of the centre of mass times the spin
    assert E1 < E0                                              # a loss, never a gain


@pytest.mark.parametrize('spin', [(0.0, 0.0, 0.086), (0.0, 0.05, 0.026), (0.3, -0.2, 0.5)])
def test_with_the_momentum_option_a_merge_keeps_linear_and_angular_momentum_and_loses_only_relative_energy(spin):
    c, d = _seated_pair(spin, merge_momentum=True)
    M = c.model
    mb = float(M.body_subtreemass[M.body('b/p0').id])
    P0, L0, E0 = _momenta(c, d)
    c2, d2 = retopo(c, d, lambda mo: mo.attach('core', 'x+', 'b', 'x-'), consistent=True)
    P1, L1, E1 = _momenta(c2, d2)
    assert np.linalg.norm(P1 - P0) < 1e-9 and np.linalg.norm(P1 - P0) < 1e-3 * mb * 0.005
    assert np.linalg.norm(L1 - L0) < 1e-9
    assert E1 <= E0 + 1e-12 and E1 < E0                         # the relative motion is what is lost
    # the loss is the kinetic energy of the relative motion in the reduced inertia: bounded by that of the beam's own relative motion
    w = np.array(spin)
    I = M.body_inertia[M.body('b/p0').id]
    assert E0 - E1 <= 0.5 * (mb * 0.15 ** 2 + I.max()) * float(w @ w) * 1.05


def test_the_momentum_option_is_on_by_default_and_changes_nothing_where_the_motion_stays_possible():
    """Default on from the candidate pin s3e-pin1 (D0100); with it on, a recompile that changes nothing and a break reproduce the old velocities."""
    assert SimOptions().merge_momentum is True and C.T1.merge_momentum is True and C.T2.merge_momentum is True
    assert SimOptions().friction_sat is False and C.T1.friction_sat is False and C.T2.friction_sat is False      # not adopted (D0100)
    m = Morph().add('a', 'pivot').add('b', 'B300', to=('a', 'x+', 'x-')).add('c', 'B200', to=('b', 'x+', 'x-'))
    c = build(Scene(m, poses={'a': ((0, 0, 2.0), I4)}, opts=SimOptions(gravity=(0, 0, 0), merge_momentum=True)))
    d = mujoco.MjData(c.model)
    d.qvel[:6] = (0.3, -0.2, 0.1, 1.0, -8.0, 2.0)
    d.qvel[6:] = 0.4
    mujoco.mj_forward(c.model, d)
    v0, e0 = com_velocities(c, d), sum(energy(c.model, d))
    c1, d1 = retopo(c, d, lambda mo: None, consistent=True)
    v1 = com_velocities(c1, d1)
    assert all(np.allclose(v1[n], v0[n], atol=1e-9) for n in v0) and sum(energy(c1.model, d1)) == pytest.approx(e0, abs=1e-9)
    c2, d2 = retopo(c1, d1, lambda mo: mo.detach('b', 'c'), consistent=True)
    v2 = com_velocities(c2, d2)
    assert len(c2.roots) == 2 and all(np.allclose(v2[n], v0[n], atol=1e-9) for n in v0)
    assert sum(energy(c2.model, d2)) == pytest.approx(e0, abs=1e-9)
