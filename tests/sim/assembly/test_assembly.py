"""Fast tests of forge.sim.assembly (AS1): one feasible / infeasible pair per primitive, the stability check, the
exploit meters and the plan <-> analytic charge.  Simulation only.

Catalogue v1 throughout.  The analytic tier picks its catalogue at import (FORGE_CATALOG), so this module is skipped
unless the process was started with FORGE_CATALOG=v1; test_assembly_v1.py runs it in a v1 subprocess from the default
(v0) suite.  Nothing here changes the environment or a module default at import."""
import math
import numpy as np
import pytest
import forge.sim.spec as spec
from forge.analytic.params import CATALOG_VERSION

pytestmark = pytest.mark.skipif(CATALOG_VERSION != 'v1', reason='needs FORGE_CATALOG=v1 (run by test_assembly_v1.py in a subprocess)')
from forge.sim.morph import Morph
from forge.sim.bodies import rover
from forge.sim.assembly.sim import Sim, unpowered
from forge.sim.assembly.depot import Depot, ring, DATUM_Z, cradle_xml, Slot
from forge.sim.assembly.base import Base
from forge.sim.assembly.arm import Arm
from forge.sim.assembly import primitives as pr
from forge.sim.assembly.stability import settle_check


@pytest.fixture(autouse=True)
def _v1(monkeypatch):
    monkeypatch.setattr(spec, 'DEFAULT', 'v1')


def depot(body, slots, plates=()):
    D = Depot(); D.body(body, 'core', (0, 0, 0.1005))
    S = {}
    for k, (name, typ, port, uid) in enumerate(slots):
        p, n = ring(k, 6)
        S[name] = D.slot(name, typ, port, (p[0], p[1], DATUM_Z), n, uid=uid)
    for uid, pos, n in plates:
        D.plate(uid, pos, n)
    sim = Sim(D.scene()); sim.run(0.5)
    return sim, S


def test_rack_stock_is_unpowered_and_rests_in_its_cradle():
    sim, S = depot(rover('W2'), [('s0', 'JLb', 'x-', 'j'), ('s1', 'B300', 'x-', 'b')])
    assert {'j', 'b'} <= set(sim.c.scene.off) and 'core' not in sim.c.scene.off
    assert sim.c.acts[('j', 0)][0] is None                       # a joint module on the rack has no actuator
    assert pr.in_cradle(sim, S['s0'])['ok'] and pr.in_cradle(sim, S['s1'])['ok']


def test_cradle_is_the_same_at_any_yaw():
    from forge.sim.spec import catalog
    cat = catalog()
    a = Slot('a', 'B300', 'x-', (1.0, 0.0, 0.1), (-1.0, 0.0, 0.0)); cradle_xml(a, cat)
    b = Slot('b', 'B300', 'x-', (0.5, 0.866, 0.1), (-0.5, -0.866, 0.0)); cradle_xml(b, cat)
    assert abs(a.depth - b.depth) < 1e-3 and abs(a.depth - 0.296) < 0.01


def test_drive_dock_then_park_front():
    sim, S = depot(rover('W2'), [('s0', 'B300', 'x-', 'beam'), ('s1', 'B300', 'x-', None)])
    b = Base(sim)
    r = pr.drive_dock(sim, b, ('core', 'x+'), ('beam', 'x-'), S['s0'].pos, S['s0'].n, pre=pr.PRE + S['s0'].depth)
    assert r['ok'] and r['latch']['state'] == 'seated' and sim.comp['beam'] == sim.comp['core']
    assert r['latch']['work'] <= 0.21 and r['latch']['peak_f'] <= 35.0 + 1e-9 and r['latch']['moved'] < 0.008
    assert 8.0 < r['t_dock'] < 16.0                              # catalogue: 10 s nominal, 15.6 s expected
    assert settle_check(sim)['ok']
    r = pr.park(sim, b, 'beam', 'core', S['s1'])
    assert r['ok'] and sim.comp['beam'] != sim.comp['core'] and 'beam' in sim.c.scene.off
    M = sim.meters()
    assert M['unsanctioned'] == 0 and M['mutations'] == 0 and not M['breaks']
    assert max(M['ghost'].values(), default=0.0) < 0.005 and M['gain_max'] < 0.21


def test_dock_fails_when_the_cradle_is_at_the_wrong_height():
    D = Depot(); D.body(rover('W2'), 'core', (0, 0, 0.1005))
    p, n = ring(0, 6)
    s = D.slot('s0', 'B300', 'x-', (p[0], p[1], DATUM_Z + 0.012), n, uid='beam')        # 12 mm high: outside the zone
    sim = Sim(D.scene()); sim.run(0.5)
    r = pr.drive_dock(sim, Base(sim), ('core', 'x+'), ('beam', 'x-'), s.pos, s.n, pre=pr.PRE + s.depth)
    assert not r['ok'] and r['cause'].startswith('no capture') and sim.comp['beam'] != sim.comp['core']


def test_latch_does_nothing_outside_the_zone():
    sim, S = depot(rover('W2'), [('s0', 'B300', 'x-', 'beam')])
    info = sim.latch('core', 'x+', 'beam', 'x-')
    assert info['state'] == 'out' and sim.comp['beam'] != sim.comp['core']


def test_two_wheel_body_without_caster_fails_the_settle_check_and_a_complete_one_passes():
    m = Morph(); m.add('core', 'core'); m.add('wl', 'wheel', to=('core', 'y+', 'y-')); m.add('wr', 'wheel', to=('core', 'y-', 'y-'))
    sim, _ = depot(m, [])
    st = settle_check(sim)
    assert not st['ok'] and 'tip' in st['why']
    sim, _ = depot(rover('W2'), [])
    st = settle_check(sim)
    assert st['ok'] and st['tip_deg'] < 1.0


def test_heavy_part_on_the_front_of_a_two_wheel_body_tips_it():
    sim, S = depot(rover('W2'), [('s0', 'hubB', 'x-', 'hb')])
    r = pr.drive_dock(sim, Base(sim), ('core', 'x+'), ('hb', 'x-'), S['s0'].pos, S['s0'].n, pre=pr.PRE + S['s0'].depth)
    assert r['ok']
    st = settle_check(sim)
    assert not st['ok'] and 'tip' in st['why']


def test_tip_pick_and_stow_on_a_four_wheel_body():
    m = rover('W4', hub='hubB'); m.add('a0', 'JH16', to=('core', 'x+', 'x-'))
    sim, S = depot(m, [('s0', 'B200', 'x-', 'b'), ('s1', 'B200', 'x-', None)])
    b, arm = Base(sim), Arm(sim)
    r = pr.tip_pick(sim, b, arm, ('a0', 'x+'), 'b', S['s0'])
    assert r['ok'] and sim.comp['b'] == sim.comp['core']
    st = settle_check(sim)
    assert st['ok'] and st['hold'] < 1.0                         # the J-H holds the beam inside its continuous rating
    r = pr.tip_stow(sim, b, arm, 'b', 'a0', S['s1'])
    assert r['ok'] and sim.comp['b'] != sim.comp['core']


def test_release_is_refused_above_half_the_face_rating():
    from forge.validate.audit import Load
    m = rover('W4', hub='hubB'); m.add('b', 'B300', to=('core', 'x+', 'x-'))
    sim, _ = depot(m, [])
    sim.run(0.5)
    u0 = sim.util('core', 'b')
    la, lb = Load(sim.c.model, 'b/p0'), Load(sim.c.model, 'core/p0')         # equal and opposite: only the mate carries it
    sim.sanct += [la, lb]
    for T in (5.0, 10.0, 15.0, 20.0, 25.0):
        la.set(sim.d, torque=(0, T, 0)); lb.set(sim.d, torque=(0, -T, 0)); sim.run(0.3)
        if sim.util('core', 'b') > 0.5:
            break
    ok, u = sim.release('core', 'b')
    assert u0 < 0.1 and not ok and 0.5 < u < 1.0 and sim.comp['b'] == sim.comp['core'] and not sim.breaks
    la.set(sim.d); lb.set(sim.d); sim.run(0.3)
    sim.sanct.remove(la); sim.sanct.remove(lb)
    assert sim.audit.summary(sim.d)['forces']['unsanctioned_xfrc_steps'] == 0
    ok, u = sim.release('core', 'b')
    assert ok and u < 0.1 and sim.comp['b'] != sim.comp['core']
    assert sim.audit.summary(sim.d)['forces']['unsanctioned_xfrc_steps'] == 0


def test_ghost_meter_sees_a_part_in_free_flight():
    D = Depot(); D.body(rover('W2'), 'core', (0, 0, 0.1005))
    D.morph.add('fly', 'B200'); D.poses['fly'] = ((1.0, 0.0, 0.5), (1.0, 0.0, 0.0, 0.0))
    sim = Sim(D.scene()); sim.run(0.25)
    assert sim.meters()['ghost'].get('fly', 0.0) > 0.05


def test_rail_park_and_leave():
    sim, _ = depot(rover('W2'), [], plates=[('rail', (0.9, 0.0, DATUM_Z), (-1, 0, 0))])
    b = Base(sim)
    r = pr.rail_park(sim, b, ('core', 'x+'), 'rail')
    assert r['ok'] and sim.comp['rail'] == sim.comp['core']
    u = sim.util('core', 'rail')
    assert 0.0 <= u < 0.5                                         # read by statics: the tree is bolted to the world
    r = pr.rail_leave(sim, b, 'core', 'rail')
    assert r['ok'] and sim.comp['rail'] != sim.comp['core'] and settle_check(sim)['ok']
    # AS2: the undefined reading of the bolted tree must not survive in the break filter and drop the wheels
    assert not sim.breaks and {'wl', 'wr'} <= set(sim.members('core')) and Base(sim).mobile


def test_hanging_body_loads_the_plate_as_the_catalogue_rule_says():
    """Park rule: m g x <= 25 N m.  A wheel-less core + pack bolted to the plate by the core front face."""
    D = Depot()
    m = Morph(); m.add('core', 'core'); m.add('pk', 'packE', to=('core', 'x-', 'x+'))
    D.plate('rail', (0.0, 0.0, 0.3), (-1, 0, 0))
    D.morph = D.morph.merged(m); D.morph.attach('rail', 'x-', 'core', 'x+')
    sim = Sim(D.scene()); sim.run(0.2)
    w = sim.static_wrench(next(k for k in sim.static_keys if 'rail' in (k[0][0], k[1][0])))
    mass = 1.16 + 1.14
    x_cm = (1.16 * 0.05 + 1.14 * 0.15) / mass
    assert abs(np.hypot(w[4], w[5]) - mass * 9.81 * x_cm) < 0.05 * mass * 9.81 * x_cm
    assert abs(np.hypot(w[1], w[2]) - mass * 9.81) < 0.02 * mass * 9.81


# ---------------------------------------------------------------------------------------------- AS2: the hooked loop
def test_every_step_is_an_episode_step_with_the_contact_hooks():
    from forge.sim.episode import Episode
    from forge.sim.stiction import JointStiction
    from forge.sim.grasp import PadStiction, GraspMonitor
    m = rover('W4', hub='hubB'); m.add('a0', 'JH16', to=('core', 'x+', 'x-'))
    sim, _ = depot(m, [])
    assert isinstance(sim.ep, Episode) and sim in sim.ep.hooks and sim.c is sim.ep.c and sim.d is sim.ep.d
    assert [type(h) for h in sim.ep.contact_hooks] == [JointStiction, PadStiction, GraspMonitor]
    assert sim.ep.joint_stiction.names and len(sim.ep.joint_stiction.h) == len(sim.ep.joint_stiction.names)   # Coulomb joints have a stick state
    n0 = sim.audit.n
    sim.run(0.2)
    M = sim.meters()
    assert sim.audit.n - n0 == 100 and M['hooks']['on'] and M['unsanctioned'] == 0 and M['mutations'] == 0
    assert M['overrides']['writes'] == 0 and not M['breaks'] and not M['trips']
    bare = Sim(Depot().body(m, 'core', (0, 0, 0.1005)).scene(), contact=False)
    assert bare.ep.contact_hooks == [] and not bare.meters()['hooks']['on']


def test_no_assembly_file_writes_the_model_or_an_applied_force():
    import glob, os
    import forge.sim.assembly as pkg
    from forge.validate.scan import scan_file
    files = sorted(glob.glob(os.path.join(os.path.dirname(pkg.__file__), '*.py')))
    assert len(files) >= 8
    assert {os.path.basename(f): scan_file(f) for f in files if scan_file(f)} == {}


def test_a_setting_goes_through_the_episode_api_and_a_raw_write_is_a_mutation():
    sim, _ = depot(rover('W2'), [])
    assert sim.ep.set_authority('wl', 0, -0.2, 0.2, by='test')               # sanctioned: journalled, reversible
    sim.run(0.1)
    M = sim.meters()
    assert M['mutations'] == 0 and M['overrides']['writes'] >= 1 and M['overrides']['active'] >= 1
    sim.ep.restore_overrides()
    sim.run(0.05)
    assert sim.meters()['mutations'] == 0 and sim.meters()['overrides']['active'] == 0
    sim.c.model.geom_friction[0, 0] *= 0.5                                   # what the audit is there to catch
    sim.run(0.05)
    assert sim.meters()['mutations'] == 1


def test_release_takes_the_catalogue_time_and_leaves_the_part_unpowered():
    m = rover('W4', hub='hubB'); m.add('j', 'JLb', to=('core', 'x+', 'x-'))
    sim, _ = depot(m, [])
    assert sim.c.acts[('j', 0)][0] is not None
    t0 = sim.d.time
    ok, u = sim.release('core', 'j')
    assert ok and abs((sim.d.time - t0) - 2.0) < 0.05                        # DockSpec.t_release
    assert 'j' in sim.c.scene.off and sim.c.acts[('j', 0)][0] is None and sim.comp['j'] != sim.comp['core']
    assert sim.meters()['unsanctioned'] == 0


def test_a_face_the_episode_breaks_is_reported_and_the_part_loses_its_bus():
    from forge.validate.audit import Load
    m = rover('W4', hub='hubB'); m.add('j', 'JLb', to=('core', 'x+', 'x-'))
    sim, _ = depot(m, [])
    la, lb = Load(sim.c.model, 'j/p0'), Load(sim.c.model, 'core/p0')
    sim.sanct += [la, lb]
    model = sim.c.model
    la.set(sim.d, torque=(0, 60.0, 0)); lb.set(sim.d, torque=(0, -60.0, 0))       # 2.4 x the 25 N m face rating
    sim.run(0.5)
    assert sim.breaks and sim.breaks[0]['kind'] == 'break' and sim.comp['j'] != sim.comp['core']
    assert 'j' in sim.c.scene.off and sim.c.model is not model and sim.c.acts[('j', 0)][0] is None
    M = sim.meters()
    assert M['breaks'] and M['mutations'] == 0


def test_pad_stiction_holds_a_cantilevered_beam_that_the_bare_loop_lets_creep():
    """AS1 request 8 / S3: a B300 held by its end flange at 170 N turns in the jaws at about 0.5 deg/s without the hook."""
    out = {}
    for hooks in (True, False):
        m = Morph(); m.add('core', 'core'); m.add('g', 'grip', to=('core', 'x+', 'x-'))
        D = Depot(); D.morph = m; D.fixed['core'] = ((0.0, 0.0, DATUM_Z), (1.0, 0.0, 0.0, 0.0))
        s = D.slot('s0', 'B300', 'x-', (0.05 + pr.GRIP_REACH, 0.0, DATUM_Z), (-1, 0, 0), uid='b', narrow=True)
        sim = Sim(D.scene(), energy=False, contact=hooks)
        pr._grip(sim, 'g', -15.0); sim.run(0.3)
        pr._grip(sim, 'g', 170.0); sim.run(1.0)
        z0 = float(sim.d.xpos[sim.body('b')][2])
        h0 = pr._in_hand(sim, 'g', 'b')
        out[hooks] = (sim, h0, z0)
    # the core is fixed, so the beam is not lifted: its pedestal is switched off through the sanctioned contact API
    for hooks, (sim, h0, z0) in out.items():
        floor = [i for i in range(sim.c.model.ngeom) if (sim.c.model.geom(i).name or '').startswith('s0/')]
        assert floor and sim.ep.set_contact(floor, False, by='test')
        sim.run(6.0)
        h1 = pr._in_hand(sim, 'g', 'b')
        out[hooks] = (math.degrees(abs(h1[3] - h0[3])), 1e3 * float(np.linalg.norm((h1 - h0)[:3])), sim.meters())
    assert out[True][0] < 0.2 and out[True][1] < 0.5, out[True][:2]
    assert out[False][0] > 5 * max(out[True][0], 0.1), (out[False][:2], out[True][:2])
    assert out[True][2]['mutations'] == 0 and out[True][2]['unsanctioned'] == 0 and out[True][2]['overrides']['writes'] >= 1


