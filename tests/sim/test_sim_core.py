"""Analytic acceptance tests of the prototype multibody tier (S0). Each compares the simulation with a closed form."""
import math
import numpy as np
import mujoco
import pytest
from forge.analytic.params import PARAMS_V0 as P3      # these are the S0 (catalogue v0) regression tests
from forge.sim import spec as _spec
from forge.sim.spec import catalog, weight, LatchSpec
from forge.sim.morph import Morph, chain, mate_transform
from forge.sim.compile import Scene, build, T1, SimOptions
from forge.sim.connector import mate_wrenches, utilisation, face_loads, BreakMonitor, Latch
from forge.sim.topology import retopo, dock_error
from forge.sim import env, ops

MASS = P3.mass_table
G = P3.g
I4 = (1, 0, 0, 0)


@pytest.fixture(autouse=True)
def _catalogue_v0(monkeypatch):
    """Pin the simulator default to catalogue v0 whatever FORGE_CATALOG says (v1 tests: test_sim_v1*.py)."""
    monkeypatch.setattr(_spec, 'DEFAULT', 'v0')


def settle(c, n=1500):
    d = mujoco.MjData(c.model)
    for _ in range(n):
        mujoco.mj_step(c.model, d)
    return d


def cantilever(mass=1.0, L='B300', root_port='x+', n=1):
    cat = {**catalog(), 'W': weight(mass)}
    m = Morph().add('core', 'core')
    m, last = chain('b', [L] * n, root='core', root_port=root_port, m=m)
    m.add('w', 'W', to=(last, 'x+', 'x-'))
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat))


def test_catalog_masses_match_analytic_source():
    cat = catalog()
    for t, spec in cat.items():
        assert abs(sum(s.mass for s in spec.shapes) - spec.mass) < 1e-9, t
        if t in MASS:
            assert abs(spec.mass - MASS[t]) < 1e-9, t


def test_catalog_takes_an_injected_source():
    cat = catalog(P3.scaled(JL_CT=2.12 / 3.5), mass={**MASS, 'core': 0.9})
    assert cat['core'].mass == 0.9 and abs(cat['JLb'].drives[0].cont - 2.12) < 1e-9


def test_lattice_closes():
    """Four hubs joined by four 100 mm beams close a square exactly: the loop weld has zero residual at rest."""
    m = Morph()
    for i in range(4):
        m.add(f'h{i}', 'hubH')
    for i, (pa, pb) in enumerate([('x+', 'y-'), ('y+', 'x+'), ('x-', 'y+'), ('y-', 'x-')]):
        m.add(f'b{i}', 'B100', to=(f'h{i}', pa, 'x-'))
    R, t = np.eye(3), np.zeros(3)
    cat = catalog()
    for i, pa in enumerate(['x+', 'y+', 'x-', 'y-']):
        R1, t1 = mate_transform(cat['hubH'].port(pa), cat['B100'].port('x-'))
        R2, t2 = mate_transform(cat['B100'].port('x+'), cat['hubH'].port(['x-', 'y-', 'x+', 'y+'][i]))
        R, t = R @ R1 @ R2, t + R @ (t1 + R1 @ t2)
    assert np.allclose(t, 0, atol=1e-12)


def test_cantilever_wrench_in_connector_frame():
    """Root face of a horizontal beam + 1 kg: shear = weight, bending = sum m g r, no tension or torsion."""
    c = cantilever(1.0)
    d = settle(c, 50)
    w = mate_wrenches(c, d)[(('b0', 'x-'), ('core', 'x+'))]
    ten, comp, sh, tor, ben = face_loads(w)
    mb = P3.beam_m(0.3)
    assert sh == pytest.approx((mb + 1.0) * G, rel=1e-6)
    assert ben == pytest.approx(G * (mb * 0.15 + 1.0 * 0.33), rel=1e-6)
    assert ten < 1e-6 and comp < 1e-6 and tor < 1e-6


def test_tension_and_compression_sign():
    for port, sign in (('z-', +1), ('z+', -1)):
        c = cantilever(2.0, root_port=port)
        w = mate_wrenches(c, settle(c, 50))[(('b0', 'x-'), ('core', port))]
        ten, comp, sh, tor, ben = face_loads(w)
        load = (P3.beam_m(0.3) + 2.0) * G
        assert (ten if sign > 0 else comp) == pytest.approx(load, rel=1e-6)
        assert (comp if sign > 0 else ten) < 1e-9 and sh < 1e-6


def test_static_break_threshold_matches_rating():
    """Tip mass that brings the root face to utilisation 1 equals the analytic (25 N m - self moment) / (g r)."""
    us = []
    for mass in (1.0, 2.0):
        c = cantilever(mass, n=2)
        d = settle(c, 50)
        us.append(float(utilisation(mate_wrenches(c, d)[(('b0', 'x-'), ('core', 'x+'))])))
    m_star = 1.0 + (1.0 - us[0]) / (us[1] - us[0])
    mb = P3.beam_m(0.3)
    an = (P3.CONN_M - G * mb * (0.15 + 0.45)) / (G * 0.63)
    assert m_star == pytest.approx(an, rel=1e-4)


def arm(payload=0.0, joint='JH16'):
    cat = {**catalog(), 'W': weight(max(payload, 1e-6))}
    m = Morph().add('core', 'core')
    chain('a', [joint, 'B300', 'W'], root='core', root_port='x+', m=m)
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, cat=cat))


def test_holding_torque():
    c = arm(2.0)
    d = settle(c)
    an = G * (MASS['JH16'] / 2 * 0.025 + P3.beam_m(0.3) * 0.20 + 2.0 * 0.38)
    assert abs(d.actuator_force[0]) == pytest.approx(an, rel=1e-4)


def test_peak_torque_feasible_infeasible():
    """Known feasible / infeasible pair: the JH16 holds a payload needing 0.95 x 38 N m and drops one needing 1.05 x."""
    self_m = G * (MASS['JH16'] / 2 * 0.025 + P3.beam_m(0.3) * 0.20)
    m_star = (P3.JH_PK16 - self_m) / (G * 0.38)
    out = {}
    for k in (0.95, 1.05):
        c = arm(k * m_star)
        d = settle(c, 2500)
        out[k] = abs(c.q(d, 'a0'))
    assert out[0.95] < 0.05 and out[1.05] > 0.15      # back-driven at 38 (1 + w/w0): a slow sink, not a free fall


def test_torque_speed_line():
    """Speed while slewing against a constant opposing torque lies on tau = tau_pk (1 - w / w0)."""
    c = arm(0.0, 'JLb')
    M = c.model
    M.opt.gravity[:] = 0
    for load in (2.0, 5.0, 8.0):
        d = mujoco.MjData(M)
        d.qpos[0] = -1.6
        d.ctrl[0] = 1.7
        d.qfrc_applied[0] = -load
        while d.qpos[0] < 0:
            mujoco.mj_step(M, d)
        assert d.qvel[0] == pytest.approx(P3.JL_W0 * (1 - load / P3.JL_PK), rel=2e-3)


def test_thermal_state_reaches_trip_at_continuous_rating():
    """Holding exactly the continuous torque heats the winding to the trip rise (75 K over ambient) and no further."""
    from forge.sim.compile import THERMAL_TRIP
    self_m = G * (MASS['JH16'] / 2 * 0.025 + P3.beam_m(0.3) * 0.20)
    a = arm((P3.JH_CT16 - self_m) / (G * 0.38))
    c = build(Scene(a.scene.morph, fixed={'core': ((0, 0, 1.0), I4)}, cat=a.scene.cat, opts=SimOptions(thermal_tc=1.0)))
    d = settle(c, 5000)
    assert d.act[0] == pytest.approx(THERMAL_TRIP, abs=0.5)


def base_with_part():
    m = Morph().add('core', 'core')
    chain('a', ['JH16', 'B300'], root='core', root_port='z+', m=m)
    m.add('b', 'B200')
    return m


def test_detach_keeps_pose_and_velocity():
    """Splitting a moving assembly: the freed subtree continues with the velocity it had."""
    m = Morph().add('core', 'core')
    chain('a', ['JH16', 'B300', 'B200'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}))
    d = mujoco.MjData(c.model)
    c.ctrl(d, 'a0', -1.5)
    for _ in range(150):
        mujoco.mj_step(c.model, d)
    b = c.model.body('a2/p0').id
    p0, v0 = d.xpos[b].copy(), np.zeros(6)
    mujoco.mj_objectVelocity(c.model, d, mujoco.mjtObj.mjOBJ_BODY, b, v0, 0)
    c2, d2 = retopo(c, d, lambda mo: mo.detach('a1', 'a2'))
    b2 = c2.model.body('a2/p0').id
    v1 = np.zeros(6)
    mujoco.mj_objectVelocity(c2.model, d2, mujoco.mjtObj.mjOBJ_BODY, b2, v1, 0)
    assert np.allclose(d2.xpos[b2], p0, atol=1e-9) and np.allclose(v1, v0, atol=1e-9)
    assert np.linalg.norm(v0[3:]) > 0.3
    assert c2.q(d2, 'a0') == pytest.approx(c.q(d, 'a0'), abs=1e-12)


def two_bodies(offset, tail=0):
    """Fixed core with a free beam chain floating `offset` away from its x+ port, in zero gravity."""
    m = Morph().add('core', 'core')
    m, last = chain('b', ['B300'] * (1 + tail), m=m)
    return build(Scene(m, fixed={'core': ((0, 0, 1.0), I4)}, poses={'b0': ((0.05 + 0.15 + offset[0], offset[1], 1.0 + offset[2]), I4)},
                       opts=SimOptions(gravity=(0, 0, 0))))


def test_latch_refuses_outside_capture_zone():
    c = two_bodies((0.002, 0.008, 0.0))
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-')
    assert info['state'] == 'out' and not c2.scene.morph.mates


def test_latch_draw_in_seats_and_work_is_bounded():
    """Snap exploit guard: closing from the edge of the zone does at most draw_force x distance of work, and the
    rigid merge moves the part by no more than the seat tolerance."""
    sp = LatchSpec()
    off = (0.004, 0.003, 0.0)
    c = two_bodies(off)
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    c2, d2, info = ops.latch(c, d, 'core', 'x+', 'b0', 'x-')
    assert info['state'] == 'seated' and len(c2.scene.morph.mates) == 1
    assert info['peak_f'] <= sp.draw_force + 1e-9
    assert info['work'] <= sp.draw_force * np.linalg.norm(off) * 1.05
    assert abs(d2.xpos[c2.model.body('b0/p0').id][0] - 0.20) < 1e-9       # nominal mated pose after the merge


def test_latch_cannot_fling_a_distal_chain():
    """A 0.9 m chain latched from 5 mm off must not gain more kinetic energy than the bounded latch work."""
    c = two_bodies((0.0, 0.0049, 0.0), tail=2)
    d = mujoco.MjData(c.model); mujoco.mj_forward(c.model, d)
    L = Latch(c, 'core', 'x+', 'b0', 'x-')
    ke = 0.0
    for _ in range(1000):
        if L.step(d) in ('seated', 'failed'):
            break
        mujoco.mj_step(c.model, d)
        mujoco.mj_energyVel(c.model, d)
        ke = max(ke, d.energy[1])
    assert L.state == 'seated'
    assert ke <= LatchSpec().draw_force * 0.0049
