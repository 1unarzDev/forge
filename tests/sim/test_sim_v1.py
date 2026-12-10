"""Catalogue v1 in the simulator (study 14, phase 4 / S1): one test group per item of module_catalog.md s10.
Every test pins the simulator default to v1, so the file passes under FORGE_CATALOG=v0 and =v1 alike.
Closed forms are written out next to each assertion; nothing here is hardware validation."""
import math
import os
import numpy as np
import mujoco
import pytest
from forge.analytic.params import PARAMS_V0, PARAMS_V1, CATALOG_VERSION
from forge.spec import catalog_v1 as C1
from forge.sim import spec as S
from forge.sim.spec import catalog, weight, beam, dock_latch, latch_spec, LatchSpec
from forge.sim.morph import Morph, chain
from forge.sim.compile import Scene, build, SimOptions, THERMAL_TRIP
from forge.sim.bodies import rover, drive, ride_height, boom_rig
from forge.sim.connector import (mate_wrenches, utilisation, face_loads, BreakMonitor, BreakRule, Latch, LatchV1)
from forge.sim.topology import retopo, dock_error, set_power
from forge.sim import env, ops, limits

P = PARAMS_V1
CAT = C1.CATALOG
G = P.g
I4 = (1, 0, 0, 0)
DOWN = (0.7071068, 0.0, 0.7071068, 0.0)      # module +x pointing down
UP = (0.7071068, 0.0, -0.7071068, 0.0)       # module +x pointing up


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


def run(c, n, d=None):
    d = d or mujoco.MjData(c.model)
    for _ in range(n):
        mujoco.mj_step(c.model, d)
    return d


def quat_y(a):
    return (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)


def arm(types, payload=0.0, opts=None, port='x+', extra=None):
    cat = {**catalog(), 'W': weight(max(payload, 1e-6)), **(extra or {})}
    m = Morph().add('core', 'core')
    chain('a', list(types) + ['W'], root='core', root_port=port, m=m)
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat, opts=opts or SimOptions()))


# ------------------------------------------------------------------------------------------- 1. import and default
def test_default_follows_FORGE_CATALOG(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', None)
    assert S.default_version() == CATALOG_VERSION
    want = (PARAMS_V1 if CATALOG_VERSION == 'v1' else PARAMS_V0).mass('JH16')
    assert catalog()['JH16'].mass == pytest.approx(want)
    assert bool(catalog()['core'].v) == (CATALOG_VERSION == 'v1')


def test_catalog_signature_is_backward_compatible():
    v1 = catalog(P=PARAMS_V1, mass=C1.masses())          # the call module_catalog.md s10 item 1 prescribes
    v0 = catalog(PARAMS_V0, PARAMS_V0.mass_table)
    assert v1['JH16'].v == 1 and v0['JH16'].v == 0
    assert v0['JH16'].port('x+').pos[0] == pytest.approx(0.05) and v1['JH16'].port('x+').pos[0] == pytest.approx(0.10)
    assert catalog(P.scaled(JL_CT=0.5))['JLb'].drives[0].cont == pytest.approx(1.06)      # limits follow the Params
    assert catalog(P, {'core': 2.0})['core'].mass == 2.0                                  # masses follow the dict


@pytest.mark.parametrize('key', [v.key for v in CAT.variants])
def test_every_v1_variant_compiles_with_catalogue_mass_ports_com(key):
    var, sp = CAT.variant(key), catalog()[key]
    assert sp.v == 1 and sp.mass == pytest.approx(var.mass, abs=1e-9)
    assert abs(sum(s.mass for s in sp.shapes) - sp.mass) < 1e-9
    for p in var.ports:                                   # ports: position, normal, part, kind straight from the catalogue
        q = sp.port(p.name)
        assert np.allclose(q.pos, p.pos) and np.allclose(q.out, p.out) and q.part == p.part and q.kind == p.kind
    c = build(Scene(Morph().add('u', key), fixed={'u': ((0, 0, 0), I4)}, line0={'u': 0.0}))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    M = c.model
    assert M.body_mass.sum() == pytest.approx(var.mass, abs=1e-6)      # geom masses are written with 6 digits
    com = (M.body_mass[:, None] * d.xipos).sum(0) / M.body_mass.sum()
    if key == 'lin':      # catalogue inconsistency (S1 REPORT): Variant.com = -20 mm, its own part budget gives +27 mm
        assert com[0] == pytest.approx((P.LIN_BODY_M * -0.02 + P.LIN_ROD_M * 0.12) / var.mass, abs=1e-6)
    else:
        assert np.allclose(com, var.com, atol=1e-6), key
    if len(sp.drives) == 0:                               # single rigid part: the catalogue inertia tensor exactly
        assert np.allclose(np.sort(M.body_inertia[1]), np.sort(var.inertia), rtol=1e-6)
    elif key != 'lin':                                    # every multi-part type: composite tensor about the centre of
        I = np.zeros((3, 3))                              # mass = catalogue (S2; wheel was 0.72, gripper 0.63-1.20 of it)
        for b in range(1, M.nbody):
            R, r = d.ximat[b].reshape(3, 3), d.xipos[b] - com
            I += R @ np.diag(M.body_inertia[b]) @ R.T + M.body_mass[b] * ((r @ r) * np.eye(3) - np.outer(r, r))
        assert np.allclose(np.diag(I), var.inertia, rtol=1e-5), key
        off = np.abs(I - np.diag(np.diag(I))).max()
        assert off < (1e-3 if key == 'track' else 1e-9), key      # track: roller layout is not symmetric fore-aft
    else:
        # OPEN (catalogue, not simulator): Variant.com says -20 mm, the variant's own part budget gives +27 mm, and no
        # physical base part reproduces the catalogue tensor.  The simulator follows the part budget; this is the gap.
        I = sum(M.body_inertia[b] + M.body_mass[b] * ((d.xipos[b] - com) @ (d.xipos[b] - com) - (d.xipos[b] - com) ** 2) for b in (1, 2))
        assert not np.allclose(I, var.inertia, rtol=0.1)


def test_geometry_changes_of_v1():
    cat = catalog()
    assert cat['JH16'].port('x-').pos[0] == -0.10 and cat['JH16'].drives[0].anchor == (0.0, 0.0, 0.0)
    c = build(Scene(Morph().add('L', 'lin'), fixed={'L': ((0, 0, 1), I4)}, opts=SimOptions(gravity=(0, 0, 0))))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    span = lambda: d.site_xpos[c.model.site('L:x+').id][0] - d.site_xpos[c.model.site('L:x-').id][0]
    assert span() == pytest.approx(0.300)
    c.set_q(d, 'L', 0.1); mujoco.mj_forward(c.model, d)
    assert span() == pytest.approx(0.400)
    assert cat['wheel'].port('y-').pos[2] == pytest.approx(C1.DATUM - P.WHEEL_R)       # port 25 mm above the axle
    tr = cat['track']
    nose = max(tr.drives, key=lambda dr: dr.anchor[0])
    assert nose.anchor[2] + tr.envelope[2] / 2 == pytest.approx(C1.DATUM)               # nose idler axle on the datum
    assert tr.envelope == (0.300, 0.080, 0.150)


@pytest.mark.parametrize('kind', ['W4', 'W2', 'W2f', 'T2'])
def test_ground_datum_core_centre_at_100mm(kind):
    """Wheels, tracks, caster and pad foot all put the core centre on the 100 mm datum, level."""
    c = build(Scene(rover(kind), poses={'core': ((0, 0, 0.11), I4)}, env=[env.Ground()]))
    d = run(c, 1000)
    b = c.model.body('core/p0').id
    assert d.xpos[b][2] == pytest.approx(0.100, abs=0.0015)
    assert abs(math.degrees(math.asin(-d.xmat[b].reshape(3, 3)[2, 0]))) < 0.6
    if kind == 'T2':      # 50 mm belly clearance under the core
        g = [i for i in range(c.model.ngeom) if c.model.geom_bodyid[i] == b]
        assert min(d.geom_xpos[i][2] - c.model.geom_size[i][2] for i in g) == pytest.approx(0.050, abs=0.003)


# ------------------------------------------------------------------------------------------- 2. new module types
def test_pivot_is_a_free_hinge():
    """A beam on a pivot swings as a physical pendulum: no actuator, no holding torque."""
    m = Morph().add('core', 'core'); chain('a', ['pivot', 'B300'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}))
    assert c.model.nu == 0 and ('a0', 0) not in c.acts
    d = run(c, 150)
    assert c.q(d, 'a0') > 0.5                 # falls (pitch-down positive about +y)
    assert abs(c.q(run(c, 3000, d), 'a0')) < math.pi / 2 + 0.02     # range +-90 deg next to a cube


def test_torque_off_joint_is_a_free_hinge_and_keeps_state():
    c = arm(['JLb', 'B300'], 0.2)
    d = run(c, 500)
    assert abs(c.q(d, 'a0')) < 0.02           # powered: holds
    c2, d2 = set_power(c, d, 'a0', on=False)
    assert c2.acts[('a0', 0)][0] is None and c2.model.nu == 0 and c2.q(d2, 'a0') == pytest.approx(c.q(d, 'a0'))
    c2.ctrl(d2, 'a0', 1.0)                    # a command to a torque-off drive is ignored, not an error
    run(c2, 150, d2)
    assert c2.q(d2, 'a0') > 0.5
    c3, d3 = set_power(c2, d2, 'a0', on=True)
    assert c3.model.nu == 1


@pytest.mark.parametrize('backdrive', [0.0, None])
def test_caster_rolls_at_3_percent_drag(backdrive):
    """Rolling resistance 0.03: a free 2-wheel + caster base coasting on torque-off wheels decelerates by
    0.03 g x (caster load share) when the axles are free (backdrive 0: the catalogue before sim-v1.0), plus the
    back-drive friction of the two unpowered wheel drives, 2 tau_f / R, with the default catalogue (S3E: 0.146 N m
    per wheel; measured 0.837 m/s2 against 0.843).  The caster's friction wins over the floor's (priority)."""
    from forge.sim.spec import with_wheel_backdrive, WHEEL_BACKDRIVE
    cat = with_wheel_backdrive(frac=0.0) if backdrive == 0.0 else None
    tf = 0.0 if backdrive == 0.0 else WHEEL_BACKDRIVE * P.WHEEL_PK
    assert (cat or catalog())['wheel'].drives[0].frictionloss == pytest.approx(tf)
    c = build(Scene(rover('W2'), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()], off=frozenset({'wl', 'wr'}), cat=cat))
    d = run(c, 500)
    M = c.model
    f6, N, Nc = np.zeros(6), 0.0, 0.0
    cs = M.body('cs/p0').id
    for i in range(d.ncon):
        mujoco.mj_contactForce(M, d, i, f6)
        N += f6[0]
        if cs in (M.geom_bodyid[d.contact[i].geom1], M.geom_bodyid[d.contact[i].geom2]):
            Nc += f6[0]
            assert d.contact[i].friction[0] == pytest.approx(0.03)
    assert N == pytest.approx(M.body_subtreemass[M.body('core/p0').id] * G, rel=1e-3)
    d.qvel[0] = 0.5
    n0, n1 = (250, 250) if tf == 0 else (50, 125)      # with back-drive friction it stops within 0.5 s
    run(c, n0, d)                              # the free wheels spin up
    v0 = d.qvel[0]; run(c, n1, d)
    assert d.qvel[0] > 0.02                    # still rolling: the window measures kinetic drag
    dec = (v0 - d.qvel[0]) / (n1 * M.opt.timestep)
    m_eff = M.body_subtreemass[M.body('core/p0').id] + 2 * (0.35 / 2 + 0.002 / P.WHEEL_R ** 2)   # wheels spin up too
    assert dec == pytest.approx((0.03 * Nc + 2 * tf / P.WHEEL_R) / m_eff, rel=0.1)
    assert 0.1 < Nc / N < 0.45


def winch_scene(mass, line=0.5, opts=None):
    cat = {**catalog(), 'W': weight(mass)}
    m = Morph().add('core', 'core').add('b', 'B300', to=('core', 'x+', 'x-')).add('w', 'winch', to=('b', 'x+', 'x-'))
    m.add('load', 'W', to=('w', 'line', 'x-'))                      # an active face latched onto the line's blank
    c = build(Scene(m, fixed={'core': ((0, 0, 3.0), I4)}, cat=cat, line0={'w': line}, opts=opts or SimOptions()))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    ops.hang_line(c, d, 'w')
    return c, d


def test_winch_line_holds_hoists_on_the_speed_line_and_cannot_push():
    c, d = winch_scene(5.0)
    aid = c.acts[('w', 0)][0]
    run(c, 1500, d)
    m_hang = 5.0 + 0.05
    assert -d.actuator_force[aid] == pytest.approx(m_hang * G, rel=2e-3)       # line tension = hanging weight
    assert c.line(d, 'w') == pytest.approx(0.5, abs=0.004)
    w = mate_wrenches(c, d)[(('b', 'x-'), ('core', 'x+'))]                     # jib root: (beam + winch + load) moments
    an = G * (P.beam_m(0.3) * 0.15 + (0.575 - 0.05) * 0.35 + m_hang * 0.40)
    assert face_loads(w)[4] == pytest.approx(an, rel=2e-3)
    c.ctrl(d, 'w', 0.2)                                                        # hoist: speed on the catalogue line
    run(c, 500, d); L0 = c.line(d, 'w'); run(c, 500, d)
    act = CAT.variant('winch').act[0]
    assert (L0 - c.line(d, 'w')) / 1.0 == pytest.approx(act.speed(m_hang * G), rel=0.02)
    assert act.speed(5 * G) == pytest.approx(0.0961, abs=1e-4)                 # E18: 96 mm/s at 5 kg
    # a line cannot push: weightless load, setpoint 0.5 m longer than the line -> no force, nothing moves
    c2, d2 = winch_scene(1.0, opts=SimOptions(gravity=(0, 0, 0)))
    c2.ctrl(d2, 'w', 1.0)
    z0 = d2.xpos[c2.model.body('load/p0').id][2]
    run(c2, 500, d2)
    assert d2.actuator_force[c2.acts[('w', 0)][0]] == 0.0 and d2.xpos[c2.model.body('load/p0').id][2] == pytest.approx(z0, abs=1e-9)
    assert c2.paid(d2, 'w') == pytest.approx(0.5 + act.w0 * 1.0, abs=0.005) and c2.line(d2, 'w') == pytest.approx(0.5, abs=1e-9)
    c2.ctrl(d2, 'w', 0.3)                                                      # and it can pull, once the drum has taken
    run(c2, 1500, d2)                                                          # the slack it paid out back in (SIM-F)
    assert d2.xpos[c2.model.body('load/p0').id][2] > z0 + 0.05


def test_winch_stalls_above_its_line_force():
    """365 N stall: 30 kg (294 N) is hoisted slowly, 45 kg (441 N) runs the line out against the motor."""
    out = {}
    for mass in (30.0, 45.0):
        c, d = winch_scene(mass, line=1.0)
        c.ctrl(d, 'w', 0.5)
        run(c, 1500, d)
        out[mass] = c.line(d, 'w')
    assert out[30.0] < 0.98 and out[45.0] > 1.05


def test_blank_ports_are_passive():
    cat = catalog()
    assert {t for t, s in cat.items() if any(p.kind == 'blank' for p in s.ports)} >= {
        'wheel', 'grip', 'gripS', 'cam', 'lidar', 'foot', 'caster', 'hook', 'fork', 'blade', 'winch'}
    m = Morph().add('f', 'fork').add('h', 'hook', to=('f', 'back', 'back'))
    with pytest.raises(AssertionError, match='blank'):
        build(Scene(m, fixed={'f': ((0, 0, 1), I4)}))
    m = Morph().add('core', 'core').add('f', 'fork', to=('core', 'z+', 'back'))      # carried by its blank: fine
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}))
    w = mate_wrenches(c, run(c, 20))[(('core', 'z+'), ('f', 'back'))]
    assert face_loads(w)[1] == pytest.approx(0.45 * G, rel=1e-6)                    # compression = its weight


def test_b100_and_face_plates():
    b = catalog()['B100']
    assert b.mass == pytest.approx(0.29) and b.port('x+').pos[0] == 0.05
    assert sum(s.kind == 'box' for s in b.shapes) == 2        # the two F-100 faces stand 30 mm proud of the 40 mm tube
    assert beam(0.25).mass == pytest.approx(P.beam_m(0.25)) and beam(0.25).v == 1


def test_track_pair_needs_a_mirrored_unit():
    """The v1 track has a raised nose and a single inboard port (y-): mated to the right side of a core it points
    backwards. The simulator's 'trackR' (inboard port y+) is NOT a catalogue part; see S1 REPORT."""
    m = Morph().add('core', 'core').add('tl', 'track', to=('core', 'y+', 'y-')).add('tr', 'track', to=('core', 'y-', 'y-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    fwd = lambda u: d.xmat[c.model.body(f'{u}/p0').id].reshape(3, 3)[0, 0]
    assert fwd('tl') == pytest.approx(1.0) and fwd('tr') == pytest.approx(-1.0)
    c = build(Scene(rover('T2'), fixed={'core': ((0, 0, 1), I4)}))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    fwd = lambda u: d.xmat[c.model.body(f'{u}/p0').id].reshape(3, 3)[0, 0]
    assert fwd('tl') == pytest.approx(1.0) and fwd('tr') == pytest.approx(1.0)


@pytest.mark.parametrize('kind,v', [('W4', 0.3), ('W2', 0.3), ('T2', 0.2)])
def test_v1_rovers_drive_straight_at_commanded_speed(kind, v):
    c = build(Scene(rover(kind), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground()]))
    d = mujoco.MjData(c.model); drive(c, d, v)
    run(c, 1500, d); x0 = d.qpos[0]
    run(c, 1000, d)
    assert (d.qpos[0] - x0) / 2.0 == pytest.approx(v, rel=0.03) and abs(d.qpos[1]) < 0.01


# ------------------------------------------------------------------------------------------- 3. latch
def free_chain(off, ang=0.0, types=('B400', 'B400'), grav=(0, 0, 0), dt=0.002, cat=None):
    """Fixed core; a chain floating with its x- port `off` (gap, lateral y, lateral z) and pitch `ang` from core:x+."""
    m = Morph().add('core', 'core')
    m, last = chain('b', list(types), m=m)
    L = (cat or catalog())[types[0]].port('x+').pos[0]
    pose = ((0.05 + L * math.cos(ang) + off[0], off[1], 1.0 - L * math.sin(ang) + off[2]), quat_y(ang))
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, poses={'b0': pose}, opts=SimOptions(gravity=grav, dt=dt), cat=cat))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    return c, d, last


def test_v1_latch_parameters_come_from_the_dock_spec():
    sp, dk = dock_latch(), CAT.dock
    assert (sp.draw_force, sp.stroke, sp.k) == (35.0, 0.006, 35000.0) == (dk.drawin_force, dk.drawin_stroke, dk.drawin_k)
    assert sp.work_max == pytest.approx(0.21) and sp.release_util == 0.5 and sp.break_tau == 0.030
    assert (sp.t_capture, sp.t_draw) == (0.5, 1.5) and sp.seat_lat == 0.0005 and math.degrees(sp.seat_ang) == pytest.approx(0.5)
    assert isinstance(latch_spec(), type(sp)) and isinstance(latch_spec('v0'), LatchSpec)
    c, d, _ = free_chain((0.003, 0, 0))
    assert isinstance(Latch(c, 'core', 'x+', 'b0', 'x-'), LatchV1)                      # v1 modules get the v1 latch
    assert not isinstance(Latch(c, 'core', 'x+', 'b0', 'x-', spec=LatchSpec()), LatchV1)


def test_ops_latch_takes_the_catalogue_spec_and_refuses_another_unless_diagnostic():
    """T18: the loop-less latch path cannot be given more draw force or work than the catalogue either."""
    import dataclasses
    from forge.sim.spec import dock_latch
    cat = dock_latch()
    big = dataclasses.replace(cat, draw_force=10 * cat.draw_force, work_max=10 * cat.work_max)
    c, d, _ = free_chain((0.003, 0, 0))
    assert ops.catalogue_latch_spec(c, 'core', 'b0') == cat
    n0 = len(c.scene.morph.mates)
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-', spec=big)
    assert info['state'] == 'refused' and info['by'] == 'latch_spec' and sorted(info['spec_diff']) == ['draw_force', 'work_max']
    assert c2 is c and d2 is d and d.time == 0 and info['work'] == 0.0 and len(c.scene.morph.mates) == n0
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-', spec=LatchSpec())             # another catalogue version
    assert info['state'] == 'refused' and info['spec_diff'] == dict(type=('DockLatch', 'LatchSpec'))
    c, d, _ = free_chain((0.003, 0, 0))
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-', spec=big, diagnostic=True)    # used, and marked
    assert info['state'] in ('seated', 'failed', 'out') and sorted(info['spec_override']) == ['draw_force', 'work_max']
    c, d, _ = free_chain((0.003, 0, 0))
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-', spec=dock_latch())            # equal to the catalogue: as if none
    assert info['state'] == 'seated' and 'spec_override' not in info
    assert info['peak_f'] <= cat.draw_force * (1 + 1e-9) and info['work'] <= cat.work_max * (1 + 1e-9)


@pytest.mark.parametrize('off,ang', [((0.002, 0.0055, 0.0), 0.0), ((0.0065, 0.0, 0.0), 0.0), ((0.003, 0.0, 0.0), math.radians(5.5))])
def test_v1_latch_refuses_outside_the_acceptance_zone(off, ang):
    c, d, _ = free_chain(off, ang)
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-')
    assert info['state'] == 'out' and len(c2.scene.morph.mates) == 1 and d2.time == 0       # only the chain's own mate


def test_v1_latch_capture_then_draw_in_then_weld():
    """0.5 s capture with no force, a draw-in within 35 N, and a rigid merge only from inside the seat tolerance."""
    c, d, _ = free_chain((0.004, 0.003, 0.0), types=('B300',))
    L = Latch(c, 'core', 'x+', 'b0', 'x-')
    states, f_cap = [], 0.0
    while L.state not in ('seated', 'failed'):
        st = L.step(d)
        states.append(st)
        if st == 'capturing':
            f_cap = max(f_cap, float(np.abs(d.xfrc_applied).max()))
        mujoco.mj_step(c.model, d)
    assert L.state == 'seated' and f_cap == 0.0
    assert states.count('capturing') * 0.002 == pytest.approx(0.5, abs=0.004)
    assert 0.5 < d.time < 2.0 and L.peak_f <= 35.0 + 1e-9 and L.peak_t <= 35.0 * 0.028 + 1e-9
    lat, gap, ang = dock_error(c, d, 'core', 'x+', 'b0', 'x-')
    assert lat <= 0.0005 and abs(gap) <= 0.0005 and ang <= math.radians(0.5)
    c, d, _ = free_chain((0.004, 0.003, 0.0), types=('B300',))
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-')
    assert info['state'] == 'seated' and len(c2.scene.morph.mates) == 1 and c2.model.nv == 0
    assert d2.xpos[c2.model.body('b0/p0').id][0] == pytest.approx(0.20, abs=1e-9)         # nominal mated pose


def test_v1_latch_drops_a_part_that_leaves_during_capture():
    c, d, _ = free_chain((0.004, 0.0, 0.0), types=('B300',), grav=(0, 0, -9.81))          # nothing holds the beam
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-')
    assert info['state'] == 'out' and not c2.scene.morph.mates and 0 < d2.time < 0.5


CORNERS = [((0.0059, 0.0049, 0.0), 0.0), ((0.0059, 0.0034, 0.0034), math.radians(4.9)),
           ((0.0059, 0.0, 0.0049), math.radians(-4.9)), ((0.0059, 0.0, -0.0049), math.radians(4.9))]


@pytest.mark.parametrize('dt', [0.002, 0.0005])
@pytest.mark.parametrize('off,ang', CORNERS)
def test_latch_exploit_edge_of_zone_cannot_fling_a_chain(off, ang, dt):
    """M0 item 6 / module_catalog s10 item 4.  Closing from the edge of the acceptance zone on a free 0.8 m chain:
    (a) the latch never pulls harder than 35 N (torque <= 35 N x 28 mm),
    (b) it costs at most 35 N x 6 mm = 0.21 J, and the chain never holds more kinetic energy than it was given,
    (c) the chain tip travels to its seated position and overshoots it by no more than 15 mm."""
    c, d, last = free_chain(off, ang, dt=dt)
    M = c.model
    tip = M.site(f'{last}:x+').id
    p0 = d.site_xpos[tip].copy()
    L = Latch(c, 'core', 'x+', 'b0', 'x-')
    ke, moved, t_draw = 0.0, 0.0, 0.0
    while True:
        st = L.step(d)
        if st in ('seated', 'failed', 'out'):
            break
        mujoco.mj_step(M, d)
        mujoco.mj_energyVel(M, d)
        ke = max(ke, d.energy[1])
        moved = max(moved, float(np.linalg.norm(d.site_xpos[tip] - p0)))
        t_draw += dt * (st == 'drawing')
    assert st == 'seated'
    assert L.peak_f <= 35.0 + 1e-9 and L.peak_t <= 0.98 + 1e-9
    assert L.work <= 0.21 and ke <= L.work * 1.01 + 1e-6
    # (c) the tip goes to where the seated chain puts it and no further: its largest excursion is the distance to its
    # seated position (7 to 73 mm for these corners) plus a bounded overshoot.  (S1 compared against a 35 N
    # free-push bound of 0.4 to 1.4 m, which could not fail: critic F7.)
    need = float(np.linalg.norm(np.array([0.05 + 0.8, 0.0, 1.0]) - p0))
    seat = dock_latch().seat_lat + 0.8 * dock_latch().seat_ang          # seat tolerance seen at the tip: 7.5 mm
    assert float(np.linalg.norm(d.site_xpos[tip] - [0.85, 0.0, 1.0])) <= seat
    # measured overshoot 0 to 13.3 mm (1 deg of swing past alignment: the 0.98 N m aligning torque against a 0.8 m
    # chain is lightly damped); 15 mm is the bound, 20 % of the travel
    assert need - seat <= moved <= need + 0.015, (moved, need)


def test_latch_exploit_cannot_lift_what_35N_cannot():
    """A chain whose port carries more than 35 N is not seated and is not moved: a 5 kg weight on the far end of a
    0.8 m chain propped at mid-span needs 5 g x 0.4 / 0.4 = 49 N at the port. The latch fails within its 2 s."""
    cat = {**catalog(), 'W': weight(5.0)}
    m = Morph().add('core', 'core')
    m, last = chain('b', ['B400', 'B400', 'W'], m=m)
    prop = env.Raw(world='<geom name="prop" type="cylinder" pos="0.45 0 0.9645" size="0.004 0.01" friction="0.3 0.005 0.0001"/>'
                         '<geom name="rest" type="box" pos="0.07 0 0.96 " size="0.015 0.05 0.015" />')
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, poses={'b0': ((0.252, 0, 1.0), I4)}, env=[prop], cat=cat))
    d = run(c, 1500)                                  # settles: tail down on the prop, port end up against nothing
    port0 = d.site_xpos[c.model.site('b0:x-').id].copy()
    lat, gap, ang = dock_error(c, d, 'core', 'x+', 'b0', 'x-')
    L = Latch(c, 'core', 'x+', 'b0', 'x-')
    assert L.in_zone(d), (lat, gap, ang)
    moved = 0.0
    while True:
        st = L.step(d)
        if st in ('seated', 'failed', 'out'):
            break
        mujoco.mj_step(c.model, d)
        moved = max(moved, float(np.linalg.norm(d.site_xpos[c.model.site('b0:x-').id] - port0)))
    # 49 N is needed at the port; the latch pulled with all the spring gives at this offset (32.5 N, cap 35 N)
    assert st == 'failed' and 30.0 < L.peak_f <= 35.0 + 1e-9 and L.work <= 0.21
    # the port gives by the compliance of the two props (1.38 mm before S2); lifting the chain would be the 5 mm
    # zone offset
    assert moved < 0.002


def test_latch_onto_a_blank_and_blank_blank_refused():
    """An active face closes onto a passive blank (the line end of the winch); two blanks have no hooks."""
    cat = {**catalog(), 'W': weight(0.5)}
    m = Morph().add('core', 'core').add('w', 'winch', to=('core', 'x+', 'x-')).add('p', 'W')
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, poses={'p': ((0.05 + 0.1 + 0.20 + 0.02 + 0.003 + 0.03, 0.002, 1.0), I4)},
                    line0={'w': 0.20}, opts=SimOptions(gravity=(0, 0, 0)), cat=cat))
    d = mujoco.MjData(c.model)
    c.ctrl(d, 'w', 0.20)                                             # hold the line at its length (ctrl 0 = reel in)
    mujoco.mj_forward(c.model, d)
    c2, d2, info = ops.latch(c, d, 'w', 'line', 'p', 'x-')
    assert info['state'] == 'seated' and c2.model.nv == 6 + 1        # the weight now rides on the bob (+ the drum, SIM-F)
    m = Morph().add('f', 'fork').add('h', 'hook')
    c = build(Scene(m, fixed={'f': ((0, 0, 1), I4)}, poses={'h': ((0, 0, 1.2), I4)}))
    with pytest.raises(AssertionError, match='blank'):
        Latch(c, 'f', 'back', 'h', 'back')


# ------------------------------------------------------------------------------------------- 4. release, break, contact
def cantilever(mass, n=2, L='B300'):
    cat = {**catalog(), 'W': weight(mass)}
    m = Morph().add('core', 'core')
    m, last = chain('b', [L] * n, root='core', root_port='x+', m=m)
    m.add('w', 'W', to=(last, 'x+', 'x-'))
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat))


def test_release_only_below_half_the_combined_rating():
    """Root face of 2 x B300 + weight: u = M / 25. 1.3 kg -> u = 0.41: v1 releases (limit 0.5), v0 would not (0.25);
    2.2 kg -> u = 0.63: refused, the face must be unloaded first."""
    key = (('b0', 'x-'), ('core', 'x+'))
    for mass, ok in ((1.3, True), (2.2, False)):
        c = cantilever(mass); d = run(c, 50)
        u = float(utilisation(mate_wrenches(c, d)[key]))
        an = G * (P.beam_m(0.3) * (0.15 + 0.45) + mass * 0.63) / 25.0
        assert u == pytest.approx(an, rel=1e-6) and (u < 0.5) == ok
        c2, d2, done = ops.release(c, d, 'core', 'b0')
        assert done == ok and (len(c2.scene.morph.mates) == 2) == ok
        if ok:
            assert not ops.release(c, d, 'core', 'b0', spec=LatchSpec(), diagnostic=True)[2]         # the v0 rule is stricter
            # T18: the threshold is the catalogue's; a caller's spec is refused unless diagnostic, forced or not
            import dataclasses
            cat = ops.catalogue_latch_spec(c, 'core', 'b0')
            assert ops.release_allowed(c, d, 'core', 'b0') and ops.release_allowed(c, d, 'core', 'b0', spec=dataclasses.replace(cat))
            for sp in (LatchSpec(), dataclasses.replace(cat, release_util=0.01), dataclasses.replace(cat, release_util=100.0)):
                assert not ops.release_allowed(c, d, 'core', 'b0', spec=sp)
                for force in (False, True):
                    c3, d3, done3 = ops.release(c, d, 'core', 'b0', spec=sp, force=force)
                    assert not done3 and c3 is c and d3 is d
        else:
            import dataclasses
            loose = dataclasses.replace(ops.catalogue_latch_spec(c, 'core', 'b0'), release_util=100.0)
            assert not ops.release_allowed(c, d, 'core', 'b0', spec=loose) and not ops.release(c, d, 'core', 'b0', spec=loose)[2]
            assert ops.release_allowed(c, d, 'core', 'b0', spec=loose, diagnostic=True)      # used only when asked for by name
            assert ops.release(c, d, 'core', 'b0', spec=loose, diagnostic=True)[2]


def test_break_judged_on_30ms_low_pass():
    """A 10 ms shock of 2.5x the rating does not break a v1 face; the same load held for 100 ms does.
    (First-order filter, tau 30 ms: 2.5 (1 - exp(-10/30)) = 0.71 < 1; 2.5 (1 - exp(-100/30)) = 2.4 > 1.)"""
    c = cantilever(0.2)
    assert BreakMonitor(c).rule.tau == pytest.approx(0.030)
    key = (('b0', 'x-'), ('core', 'x+'))
    b = c.model.body('w/p0').id
    u0 = float(utilisation(mate_wrenches(c, run(c, 50))[key]))
    F = (2.5 - u0) * 25.0 / 0.63
    out = {}
    for ms in (10, 100):
        d = run(c, 50); mon = BreakMonitor(c)
        for _ in range(100):                      # let the filter reach the static load
            mujoco.mj_step(c.model, d); mon.step(d)
        broke = []
        for i in range(150):
            d.xfrc_applied[b, 2] = -F if i * 0.002 < ms / 1000 else 0.0
            mujoco.mj_step(c.model, d)
            broke += mon.step(d)
        out[ms] = (key in broke, mon.peak_raw[mon.keys.index(key)], mon.peak_filt[mon.keys.index(key)])
    assert out[10][1] == pytest.approx(2.5, rel=1e-3) and not out[10][0] and out[10][2] == pytest.approx(u0 + (2.5 - u0) * (1 - math.exp(-10 / 30)), rel=0.08)
    assert out[100][0]


def test_break_moment_reference_is_the_pad_centre_and_bending_is_a_vector_sum():
    """Load with a vertical and a sideways component on an L-shaped arm: the face wrench is the moment of every
    force about the pad centre (the port position on the face plane), bending = hypot of the two in-plane axes,
    torsion about the normal."""
    cat = {**catalog(), 'W': weight(1.5)}
    m = Morph().add('core', 'core').add('b0', 'B300', to=('core', 'x+', 'x-')).add('h', 'hubH', to=('b0', 'x+', 'x-'))
    m.add('b1', 'B200', to=('h', 'y+', 'x-')).add('w', 'W', to=('b1', 'x+', 'x-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat))
    d = mujoco.MjData(c.model)
    d.xfrc_applied[c.model.body('w/p0').id, :3] = (2.0, 9.0, 0.0)     # a pull along the arm and a sideways push
    run(c, 30, d)
    pad = np.array([0.05, 0.0, 1.0])                       # pad centre of core:x+
    Mo, Fo = np.zeros(3), np.zeros(3)
    for b in range(2, c.model.nbody):                      # everything distal of the face (body 1 is the fixed core)
        f = np.array([0, 0, -c.model.body_mass[b] * G]) + d.xfrc_applied[b, :3]
        Mo += np.cross(d.xipos[b] - pad, f); Fo += f
    ten, comp, sh, tor, ben = face_loads(mate_wrenches(c, d)[(('b0', 'x-'), ('core', 'x+'))])
    assert tor == pytest.approx(abs(Mo[0]), rel=1e-6) and ben == pytest.approx(math.hypot(Mo[1], Mo[2]), rel=1e-6)
    assert ten == pytest.approx(Fo[0], rel=1e-6) and sh == pytest.approx(math.hypot(Fo[1], Fo[2]), rel=1e-6)
    assert tor > 1.0 and min(abs(Mo[1]), abs(Mo[2])) > 1.0  # the case really has all three components


def test_mated_modules_do_not_collide_but_others_do():
    """J-L bent 90 deg next to a cube: its moving half and the module mated to it swing through the neighbours'
    envelopes without contact (catalogue: contact excluded between mated modules, hulls recessed 1.5 mm).
    A module further down the chain is not mated to the core and does collide with it."""
    m = Morph().add('core', 'core')
    chain('a', ['JLb', 'hubH', 'JLb', 'B300'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, opts=SimOptions(gravity=(0, 0, 0))))
    d = mujoco.MjData(c.model)
    c.ctrl(d, 'a0', -math.pi / 2)
    run(c, 2000, d)
    assert c.q(d, 'a0') == pytest.approx(-math.pi / 2, abs=0.01) and d.ncon == 0
    mated = {frozenset((mm.a, mm.b)) for mm in m.mates}
    c.ctrl(d, 'a2', -math.pi / 2)
    run(c, 2000, d)
    assert d.ncon == 0
    # not mated: a free beam dropped on a fixed core rests on it
    m2 = Morph().add('core', 'core').add('b', 'B300')
    c2 = build(Scene(m2, fixed={'core': ((0, 0, 1), I4)}, poses={'b': ((0, 0, 1.2), I4)}))
    d2 = run(c2, 600)
    names = {frozenset((c2.model.body(c2.model.geom_bodyid[k.geom1]).name.split('/')[0],
                        c2.model.body(c2.model.geom_bodyid[k.geom2]).name.split('/')[0])) for k in d2.contact[:d2.ncon]}
    assert names == {frozenset(('core', 'b'))} and d2.xpos[c2.model.body('b/p0').id][2] > 1.05
    assert mated == {frozenset(p) for p in (('core', 'a0'), ('a0', 'a1'), ('a1', 'a2'), ('a2', 'a3'))}


# ------------------------------------------------------------------------------------------- 5. actuators
def test_thermal_state_200s_on_the_light_joint():
    """First-order winding model, tau 200 s: holding the 20 s rating (6.87 N m) from cold reaches the trip rise at
    20 s; holding the continuous 2.12 N m gives 75 (1 - exp(-t/200)) K and never trips."""
    c0, c1 = arm(['JLb', 'B200'], 0.0), arm(['JLb', 'B200'], 1.0)
    t0 = abs(run(c0, 400).actuator_force[0]); lever = (abs(run(c1, 400).actuator_force[0]) - t0) / G
    for tau, T in ((P.JL_DUTY, 20.0), (P.JL_CT, 100.0)):
        c = arm(['JLb', 'B200'], (tau - t0) / (G * lever))
        d = run(c, int(T / 0.002))
        assert abs(d.actuator_force[0]) == pytest.approx(tau, rel=2e-3)
        rise = limits.thermal(c, d)[('a0', 0)]
        an = THERMAL_TRIP * (tau / P.JL_CT) ** 2 * (1 - math.exp(-T / P.TAU_TH))
        assert rise == pytest.approx(an, rel=0.01)
        if tau == P.JL_DUTY:
            assert rise == pytest.approx(THERMAL_TRIP, abs=1.0)
            assert limits.tripped(c, run(c, 500, d)) == [('a0', 0)]
        else:
            assert not limits.tripped(c, d)


def test_thermal_state_on_the_wheel():
    """A stalled wheel pushing with its continuous torque 1.46 N m (19 N of thrust) follows the same 200 s model;
    at the 44 N traction limit of a 5 kg pusher split over 4 wheels it stays far below the trip in a 62 s push."""
    cat = catalog()
    dr = cat['wheel'].drives[0]
    assert (dr.cont, dr.tau_th) == (P.WHEEL_CT, 200.0)
    m = Morph().add('core', 'core').add('w', 'wheel', to=('core', 'y+', 'y-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, opts=SimOptions(gravity=(0, 0, 0))))
    M = c.model
    M.dof_damping[0] = 1e4                        # a brake stalls the wheel: the motor works against it
    kd = 4 * dr.peak / dr.w0                      # velocity loop gain: a speed error u asks for kd * u of torque
    for tau, T in ((1.46, 50.0), (44.0 / 4 * P.WHEEL_R, 62.0)):
        d = mujoco.MjData(M)
        c.ctrl(d, 'w', tau / kd)
        run(c, int(T / 0.002), d)
        assert abs(d.actuator_force[0]) == pytest.approx(tau, rel=0.02)
        an = THERMAL_TRIP * (abs(d.actuator_force[0]) / P.WHEEL_CT) ** 2 * (1 - math.exp(-T / 200.0))
        assert limits.thermal(c, d)[('w', 0)] == pytest.approx(an, rel=0.02)
        assert limits.thermal(c, d)[('w', 0)] < THERMAL_TRIP


def lin_up(load, q0=0.0, powered=True, dt=0.002):
    """A vertical L-lin, rod up, with `load` N pressing down on the rod end (zero gravity: the load is the only force)."""
    m = Morph().add('L', 'lin')
    c = build(Scene(m, fixed={'L': ((0, 0, 1), UP)}, opts=SimOptions(gravity=(0, 0, 0), dt=dt),
                    off=frozenset() if powered else frozenset({'L'})))
    d = mujoco.MjData(c.model)
    c.set_q(d, 'L', q0)
    d.xfrc_applied[c.model.body('L/p1').id, 2] = -load
    return c, d


@pytest.mark.parametrize('dt', [0.002, 0.0005])
def test_lin_force_speed_line(dt):
    """One curve (catalogue v1): 9.4 mm/s at no load falling linearly to 7.0 mm/s at 667 N, zero above 667 N."""
    act = CAT.variant('lin').act[0]
    for load in (0.0, 300.0, 660.0, 700.0, 1200.0):
        c, d = lin_up(load, dt=dt)
        c.ctrl(d, 'L', 0.1)
        n = int(2.0 / dt)
        run(c, n, d); q0 = c.q(d, 'L'); run(c, n, d)
        v = (c.q(d, 'L') - q0) / 2.0
        assert v == pytest.approx(act.speed(load), abs=1e-5 + 2e-3 * act.speed(load)), load
    assert act.speed(660.0) == pytest.approx(0.0070, abs=5e-5) and act.speed(700.0) == 0.0


def test_lin_is_self_locking():
    """Power off, the screw holds up to the static rating (1330 N) and slips above it; with power it does not extend
    against more than 667 N, but it is not pushed back either. limits.lin_loads reports the screw load."""
    hold = CAT.variant('lin').limit('static_hold')
    for load, slips in ((0.95 * hold, False), (1.10 * hold, True)):
        c, d = lin_up(load, q0=0.08, powered=False)
        run(c, 1000, d)
        assert (0.08 - c.q(d, 'L') > 0.005) == slips, load
        if not slips:
            assert 0.08 - c.q(d, 'L') < 1e-4
            assert limits.lin_loads(c, d)[('L', 0)]['axial'] == pytest.approx(load, rel=1e-3)
            assert limits.lin_loads(c, d)[('L', 0)]['u'] == pytest.approx(0.95, rel=1e-3)
    c, d = lin_up(1000.0, q0=0.05)
    c.ctrl(d, 'L', 0.1); run(c, 1000, d)
    assert abs(c.q(d, 'L') - 0.05) < 1e-4


def test_lin_rod_side_moment_at_the_bearing():
    """Horizontal L-lin at full stroke with a tip weight: the rod side moment is the moment of the rod and the load
    about the rod bearing (0.22 m from the root), wherever the stroke is."""
    cat = {**catalog(), 'W': weight(1.5)}
    m = Morph().add('core', 'core').add('L', 'lin', to=('core', 'x+', 'x-')).add('w', 'W', to=('L', 'x+', 'x-'))
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, cat=cat))
    for q in (0.0, 0.1):
        d = mujoco.MjData(c.model); c.set_q(d, 'L', q); c.ctrl(d, 'L', q)
        run(c, 300, d)
        xb = 0.05 + P.LIN_BEARING
        an = G * (P.LIN_ROD_M * (0.05 + 0.27 + q - xb) + 1.5 * (0.05 + 0.30 + q + 0.03 - xb))
        r = limits.lin_loads(c, d)[('L', 0)]
        assert r['side'] == pytest.approx(an, rel=1e-4) and abs(r['axial']) < 1e-6
        assert r['u'] == pytest.approx(an / P.LIN_SIDE_M, rel=1e-4)


def test_jh_series_spring_170():
    """J-H output stiffness = position loop (40/rad x 38 N m) in series with the 170 N m/rad spring; the deflection the
    spring alone adds at the continuous 16 N m is 16/170 rad = 75 mm at 0.8 m (the sag the analytic tier omits)."""
    dr = catalog()['JH16'].drives[0]
    assert dr.spring == 170.0
    k = 1.0 / (1.0 / (40.0 * dr.peak) + 1.0 / 170.0)
    c = arm(['JH16', 'B400', 'B200'], 2.0)
    d = run(c, 3000)
    tau = abs(d.actuator_force[0])
    assert tau / abs(c.q(d, 'a0')) == pytest.approx(k, rel=1e-3) and 8.0 < tau < 38.0
    assert 16.0 / 170.0 * 0.8 == pytest.approx(0.075, abs=0.001)
    c0 = arm(['JH16', 'B400', 'B200'], 2.0, extra={'JH16': S.replace(catalog()['JH16'], drives=(S.replace(dr, spring=0.0),))})
    sag = run(c0, 3000).xpos[c0.model.body('a3/p0').id][2] - d.xpos[c.model.body('a3/p0').id][2]
    assert sag == pytest.approx(tau / 170.0 * 0.73, rel=0.02)          # extra tip sag from the spring alone, 0.73 m out


def test_jl_20s_rating_and_stall_line():
    cat = catalog()
    dr = cat['JLb'].drives[0]
    assert (dr.peak, dr.cont, dr.duty20) == (10.6, 2.12, 6.87)
    assert cat['JLt'].port('x+').bend == 20.0 and cat['wrist'].port('x+').bend == 10.0


# ------------------------------------------------------------------------------------------- 6. boom (closed loop)
def boom_scene(payload, opts=None):
    cat = {**catalog(), 'W': weight(max(payload, 1e-6))}
    m, h = boom_rig()
    m.add('b', 'B300', to=(h, 'x+', 'x-')).add('f', 'fork', to=('b', 'x+', 'x-')).add('w', 'W', to=('f', 'back', 'x-'))
    return build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, cat=cat, opts=opts or SimOptions())), m


def test_boom_is_a_closed_loop_closed_at_the_strut_pin():
    """Hinge, hub, and a strut pivot - L-lin - pivot back to the base: one weld equality, at the last mate attached
    (pivot C to the anchor), every other mate rigid in the tree. 4 DoF: three pivots and the screw."""
    c, m = boom_scene(2.0)
    assert list(c.loops) == [(('bmC', 'x-'), ('t4', 'z+'))] and c.model.nv == 4 and len(c.mates) == len(m.mates) - 1
    d = run(c, 2000)
    lat, gap, ang = dock_error(c, d, 'bmC', 'x-', 't4', 'z+')
    assert lat < 1e-4 and abs(gap) < 5e-4 and ang < 1e-3
    assert abs(c.q(d, 'bmA')) < 0.004                           # locked screw: the boom does not sag


def test_boom_statics_and_kinematics():
    """Strut force rises by m g x / 0.10 m per payload m at x from the hinge; the hub body carries the moment of what
    is distal of it; extending the screw raises the boom by the loop kinematics (0.183 rad for 20 mm, not 0.200)."""
    ax = {}
    for pay in (1.0, 3.0):
        c, m = boom_scene(pay)
        d = run(c, 2000)
        ax[pay] = abs(limits.lin_loads(c, d)[('bmL', 0)]['axial'])
        xw = d.xipos[c.model.body('w/p0').id][0] - d.xanchor[c.model.joint('bmA/j0').id][0]
    assert xw == pytest.approx(0.575, abs=0.003)
    assert (ax[3.0] - ax[1.0]) / 2.0 == pytest.approx(G * xw / 0.10, rel=0.01)       # 56.4 N of strut force per kg
    assert limits.hub_moments(c, d)['bmH'] == pytest.approx(G * (3.0 * 0.475 + 0.45 * 0.475 + 0.35 * 0.20), rel=0.02)
    M = c.model
    q0 = c.q(d, 'bmA')
    c.ctrl(d, 'bmL', 0.02)
    run(c, 2500, d)
    assert c.q(d, 'bmL') == pytest.approx(0.02, abs=5e-4)
    # exact loop kinematics: pivot B sits 0.10 m out and 0.10 m below the hinge, so the lever is 0.10 (cos th + sin th)
    L = lambda th: math.hypot(0.1 * (math.cos(th) + math.sin(th)) - 0.1, 0.1 * (math.sin(th) - math.cos(th)) + 0.5)
    lo, hi = 0.0, 0.4
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if L(mid) - 0.4 < 0.02 else (lo, mid)
    assert abs(c.q(d, 'bmA') - q0) == pytest.approx(lo, rel=0.02) and lo == pytest.approx(0.183, abs=0.002)
    assert d.xpos[M.body('w/p0').id][2] > 1.08 + 0.08          # the payload went up


def test_v1_loops_close_at_the_last_mate_attached():
    """v1 spanning tree = mates in order of creation: the caller decides where a loop is cut (at a pin)."""
    m = Morph()
    for i in range(4):
        m.add(f'h{i}', 'hubH')
    m.add('b0', 'B100', to=('h0', 'x+', 'x-')); m.attach('b0', 'x+', 'h1', 'x-')
    m.add('b1', 'B100', to=('h1', 'y+', 'x-')); m.attach('b1', 'x+', 'h2', 'y-')
    m.add('b2', 'B100', to=('h2', 'x-', 'x-')); m.attach('b2', 'x+', 'h3', 'x+')
    m.add('b3', 'B100', to=('h3', 'y-', 'x-')); m.attach('b3', 'x+', 'h0', 'y+')
    c = build(Scene(m, fixed={'h0': ((0, 0, 1), I4)}))
    assert list(c.loops) == [(('b3', 'x+'), ('h0', 'y+'))] and len(c.mates) == 7
    d = run(c, 500)
    lat, gap, ang = dock_error(c, d, 'b3', 'x+', 'h0', 'y+')
    assert lat < 1e-3 and abs(gap) < 1e-3 and ang < 0.02


# ------------------------------------------------------------------------------------------- 7. step limits (E9 pair)
@pytest.mark.parametrize('kind,h,ok', [('W4', 0.039, True), ('W4', 0.048, False), ('T2', 0.044, True), ('T2', 0.055, False)])
def test_v1_step_feasible_and_infeasible(kind, h, ok):
    """Approached at 0.2 m/s. Brackets are +-10 % around the measured thresholds (W4 43.6 mm, T2 49.4 mm; S2
    dev_f7.py), so a 10 % shift of either fails here.  S1's brackets (20/75 and 30/110 mm) could not (critic F7)."""
    c = build(Scene(rover(kind), poses={'core': ((0, 0, ride_height()), I4)}, env=[env.Ground(), env.Step(h)]))
    d = mujoco.MjData(c.model); drive(c, d, 0.2)
    run(c, 6000, d)
    assert (d.qpos[0] > 1.0) == ok


def test_result_hash_separates_catalogues_and_power_state():
    m = rover('W2')
    a = build(Scene(m, poses={'core': ((0, 0, 0.1), I4)}))
    b = build(Scene(m, poses={'core': ((0, 0, 0.1), I4)}, off=frozenset({'wl'})))
    assert a.hash != b.hash and a.v1


# ------------------------------------------------------------------------------------------- 8. guards from S1
def test_v0_mjcf_is_pinned(monkeypatch):
    """Guard against unintended changes to what catalogue v0 compiles to.  Re-pinned in S2, which changed every
    scene on purpose: contact reference 8 ms, friction reference 4 ms on Coulomb joints, friction priority by declared
    mu (docs/experiments/S2).  W4 / W2 re-pinned in S3E: wheel back-drive friction 0.146 N m in the default catalogue.  The S3E pins with the 4 ms
    pad damping default were taken back with that default (SIM-C, D0056 R2): these are the pins before it."""
    import hashlib
    monkeypatch.setattr(S, 'DEFAULT', 'v0')
    out = {}
    for k in ('W4', 'W2', 'T2', 'T2t'):
        c = build(Scene(rover(k, arm=['JH16', 'B300', 'JLb', 'B200', 'JLt', 'wrist', 'grip']), poses={'core': ((0, 0, .08), I4)}, env=[env.Ground()]))
        out[k] = hashlib.sha1(c.xml.encode()).hexdigest()[:12]
    m = Morph().add('core', 'core')
    for i, t in enumerate(['lin', 'hubB', 'packP', 'cam', 'foot', 'hook', 'fork', 'blade', 'gripS', 'JH9', 'JH3', 'B100', 'B400']):
        m.add(f'u{i}', t)
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, poses={f'u{i}': ((i, 1, 1), I4) for i in range(13)}, cat={**catalog(), 'W': weight(1.0)}, pool=2))
    out['parts'] = hashlib.sha1(c.xml.encode()).hexdigest()[:12]
    assert out == {'W4': '5542e404cf33', 'W2': 'a8b6f4697a10', 'T2': '9e545d1103cf', 'T2t': '5ad3133de9c2', 'parts': '9e9d97e75dbe'}


@pytest.mark.parametrize('h,ok', [(0.029, True), (0.039, False)])
def test_v1_wheel_step_at_crawl_brackets_the_static_rule(h, ok):
    """S1 cross-fidelity: approached at 0.02 m/s the 4-wheel body climbs what the quasi-static rule allows (33.75 mm
    for the example body, 36 mm with this body's CoM) and no more; at 0.3 m/s it climbs 58 mm on momentum."""
    from forge.analytic import mech
    assert 0.029 < float(mech.step_4wd(P.WHEEL_R, 0.9, P.W4_BASE, 0.103, 0.089)) < 0.039
    c = build(Scene(rover('W4'), poses={'core': ((0.485, 0, ride_height()), I4)}, env=[env.Ground(), env.Step(h)]))
    d = mujoco.MjData(c.model); drive(c, d, 0.02)
    run(c, 28000, d)
    assert (d.qpos[0] > 0.485 + 0.40) == ok


def test_v1_joint_root_face_carries_more_than_the_joint_axis():
    """S1 calibration item: the pad centre of a J-H module's root face is 0.10 m nearer the base than its axis, so with
    2 kg at the gripper point it carries 18.6 N m while the joint holds 14.8 N m (the analytic tier checks both faces
    at the axis)."""
    m = Morph().add('core', 'core'); chain('a', ['JH16', 'B300', 'grip'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    s = c.model.site('a2:x-').id; b = c.model.site_bodyid[s]
    F = np.array([0, 0, -2.0 * G])
    for _ in range(750):
        p = d.site_xpos[s] - 0.135 * d.site_xmat[s].reshape(3, 3)[:, 0]
        d.xfrc_applied[b, :3] = F; d.xfrc_applied[b, 3:] = np.cross(p - d.xipos[b], F)
        mujoco.mj_step(c.model, d)
    tau = abs(d.actuator_force[c.acts[('a0', 0)][0]])
    root = face_loads(mate_wrenches(c, d)[(('a0', 'x-'), ('core', 'x+'))])[4]
    lever = (d.site_xpos[s] - 0.135 * d.site_xmat[s].reshape(3, 3)[:, 0])[0] - 0.05
    assert tau == pytest.approx(14.8, abs=0.2) and root == pytest.approx(18.6, abs=0.2)
    assert root - tau == pytest.approx(0.10 * G * (2.0 + 0.35 + 0.72 + 1.05 / 2) - 0.0, rel=0.08) and lever > 0.6


def test_drawer_pull_friction_is_a_parameter():
    """The pull declares its friction; in a contact the lower declared value governs (forge.sim.friction), so a
    frictionless pull (pull_mu 0) gives a pusher no vertical load whatever the pusher is made of."""
    from forge.sim import friction
    a = env.Drawer('dw', (1, 0, 0.3)).xml(None)['world']
    b = env.Drawer('dw', (1, 0, 0.3), pull_mu=0.0).xml(None)['world']
    assert f'friction="0.8 0.005 0.0001" priority="{friction.priority(0.8)}"/>' in a
    assert f'friction="0.0 0.005 0.0001" priority="{friction.priority(0.0)}"/>' in b
    assert friction.priority(0.0) > friction.priority(0.8) > friction.priority(1.2) > friction.priority(None) == 0
    assert friction.pair_mu(0.0, 1.2, 0.3) == 0.0 and friction.pair_mu(None, 0.9, 0.3) == 0.9 and friction.pair_mu(None, None, 0.3) == 0.3
