"""Scene-level tests of the S0 prototype: topology mechanisms, locomotion, mechanisms, batch path, render."""
import os
import numpy as np
import mujoco
import pytest
from forge.analytic.params import PARAMS_V0 as P3      # these are the S0 (catalogue v0) regression tests
from forge.sim import spec as _spec
from forge.sim.spec import catalog, weight
from forge.sim.morph import Morph, Mate, chain
from forge.sim.compile import Scene, build, T1, SimOptions, ASSETS
from forge.sim.bodies import rover, drive
from forge.sim.connector import mate_wrenches, weld_wrench, face_loads, utilisation, BreakMonitor
from forge.sim.topology import retopo, WeldPool, dock_error, best_roll
from forge.sim import env, batch, render

I4 = (1, 0, 0, 0)


@pytest.fixture(autouse=True)
def _catalogue_v0(monkeypatch):
    """Pin the simulator default to catalogue v0 whatever FORGE_CATALOG says (v1 tests: test_sim_v1*.py)."""
    monkeypatch.setattr(_spec, 'DEFAULT', 'v0')


def run(c, n, d=None):
    d = d or mujoco.MjData(c.model)
    for _ in range(n):
        mujoco.mj_step(c.model, d)
    return d


def test_closed_frame_compiles_to_tree_plus_one_loop_weld_and_holds():
    m = Morph()
    for i in range(4):
        m.add(f'h{i}', 'hubH')
    m.add('b0', 'B100', to=('h0', 'x+', 'x-')); m.attach('b0', 'x+', 'h1', 'x-')
    m.add('b1', 'B100', to=('h1', 'y+', 'x-')); m.attach('b1', 'x+', 'h2', 'y-')
    m.add('b2', 'B100', to=('h2', 'x-', 'x-')); m.attach('b2', 'x+', 'h3', 'x+')
    m.add('b3', 'B100', to=('h3', 'y-', 'x-')); m.attach('b3', 'x+', 'h0', 'y+')
    c = build(Scene(m, fixed={'h0': ((0, 0, 1), I4)}))
    assert len(c.loops) == 1 and len(c.mates) == 7
    d = run(c, 500)
    key = next(iter(c.loops))
    (a, pa), (b, pb) = key
    mt = next(x for x in m.mates if x.key() == key)
    lat, gap, ang = dock_error(c, d, mt.a, mt.pa, mt.b, mt.pb, mt.roll)
    assert lat < 1e-3 and abs(gap) < 1e-3 and ang < 0.02


def test_rerooted_joint_keeps_canonical_angle_sign():
    """The same two-beam elbow entered from either end reports the same joint angle for the same shape."""
    m1 = Morph().add('b0', 'B300'); m1.add('j', 'JLb', to=('b0', 'x+', 'x-')); m1.add('b1', 'B300', to=('j', 'x+', 'x-'))
    c1 = build(Scene(m1, fixed={'b0': ((0, 0, 1), I4)}, opts=SimOptions(gravity=(0, 0, 0))))
    d1 = mujoco.MjData(c1.model); c1.ctrl(d1, 'j', 0.7); run(c1, 1500, d1)
    c2 = build(Scene(m1, fixed={'b1': ((0, 0, 1), I4)}, opts=SimOptions(gravity=(0, 0, 0))))     # rooted at the far beam
    d2 = mujoco.MjData(c2.model); c2.ctrl(d2, 'j', 0.7); run(c2, 1500, d2)
    assert c1.q(d1, 'j') == pytest.approx(0.7, abs=1e-3) and c2.q(d2, 'j') == pytest.approx(0.7, abs=1e-3)

    def rel(c, d):
        Ra = d.xmat[c.model.body('b0/p0').id].reshape(3, 3); Rb = d.xmat[c.model.body('b1/p0').id].reshape(3, 3)
        return Ra.T @ Rb
    assert np.allclose(rel(c1, d1), rel(c2, d2), atol=2e-3)


def test_weld_pool_holds_and_releases():
    m = Morph().add('core', 'core').add('b', 'B300')
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, poses={'b': ((0.2, 0, 1), I4)}, pool=2, opts=SimOptions(weld_solref=(0.005, 1))))
    d = mujoco.MjData(c.model)
    pool = WeldPool(c)
    i = pool.latch(d, 'core', 'x+', 'b', 'x-')
    run(c, 500, d)
    w = weld_wrench(c.model, d, i, c.model.site('core:x+').id)
    mb = P3.beam_m(0.3)
    assert face_loads(w)[2] == pytest.approx(mb * P3.g, rel=1e-3)
    assert face_loads(w)[4] == pytest.approx(mb * P3.g * 0.15, rel=1e-2)
    z0 = d.xpos[c.model.body('b/p0').id][2]
    pool.release(d, 'core', 'x+', 'b', 'x-')
    run(c, 100, d)
    assert d.xpos[c.model.body('b/p0').id][2] < z0 - 0.1


def test_overload_breaks_and_distal_subtree_falls():
    cat = {**catalog(), 'W': weight(6.0)}
    m = Morph().add('core', 'core'); chain('b', ['B300', 'B300', 'W'], root='core', root_port='x+', m=m)
    c = build(Scene(m, fixed={'core': ((0, 0, 1), I4)}, cat=cat))
    d = mujoco.MjData(c.model)
    mon = BreakMonitor(c)
    broke = []
    for _ in range(200):
        mujoco.mj_step(c.model, d)
        broke = mon.step(d)
        if broke:
            break
    assert (('b0', 'x-'), ('core', 'x+')) in broke
    (a, _), (b, _) = broke[0]
    c2, d2 = retopo(c, d, lambda mo: mo.detach(a, b))
    z0 = d2.xpos[c2.model.body('b0/p0').id][2]
    run(c2, 150, d2)
    assert d2.xpos[c2.model.body('b0/p0').id][2] < z0 - 0.2


@pytest.mark.parametrize('kind,v', [('W4', 0.3), ('T2', 0.25)])
def test_drive_forward_at_commanded_speed(kind, v):
    c = build(Scene(rover(kind), poses={'core': ((0, 0, 0.0755 if kind == 'W4' else 0.0505), I4)}, env=[env.Ground()]))
    d = mujoco.MjData(c.model); drive(c, d, v)
    run(c, 1500, d); x0 = d.qpos[0]
    run(c, 1000, d)
    assert (d.qpos[0] - x0) / 2.0 == pytest.approx(v, rel=0.03) and abs(d.qpos[1]) < 0.01


def test_wheel_step_feasible_and_infeasible():
    for h, ok in ((0.03, True), (0.09, False)):
        c = build(Scene(rover('W4'), poses={'core': ((0, 0, 0.0755), I4)}, env=[env.Ground(), env.Step(h)]))
        d = mujoco.MjData(c.model); drive(c, d, 0.3)
        run(c, 5000, d)
        assert (d.qpos[0] > 1.0) == ok


@pytest.mark.parametrize('mk,joint', [(lambda s: env.Valve('v', (1, 0, 0.5), torque=s), 'v/stem'),
                                       (lambda s: env.Door('dr', (1, 0, 0), torque=s), 'dr/hinge'),
                                       (lambda s: env.Drawer('dw', (1, 0, 0.3), force=s), 'dw/slide')])
def test_mechanism_holds_below_threshold_and_moves_above(mk, joint):
    out = {}
    for frac in (0.9, 1.2):
        c = build(Scene(Morph(), env=[mk(6.0)]))
        d = mujoco.MjData(c.model)
        j = c.model.joint(joint)
        d.qfrc_applied[j.dofadr[0]] = frac * 6.0
        run(c, 1500, d)
        out[frac] = abs(d.qpos[j.qposadr[0]])
    assert out[0.9] < 1e-3 and out[1.2] > 0.05


def test_rollout_batch_matches_python_loop_and_is_repeatable():
    c = build(Scene(rover('W4', arm=['JH16', 'B300', 'JLb']), poses={'core': ((0, 0, 0.0755), I4)}, env=[env.Ground(), env.Step(0.03)]))
    u = np.zeros((400, c.model.nu)); u[:, :] = 1.0
    st, sd = batch.run_one(c.model, u)
    st2, _ = batch.run_one(c.model, u)
    d = mujoco.MjData(c.model)
    for i in range(400):
        d.ctrl[:] = u[i]; mujoco.mj_step(c.model, d)
    s = np.zeros(mujoco.mj_stateSize(c.model, batch.FULL)); mujoco.mj_getState(c.model, d, s, batch.FULL)
    assert np.array_equal(st, st2) and np.allclose(st[-1], s, atol=1e-9)
    assert max(batch.filtered_utilisation(c, sd).values()) < 1.0


def _offscreen_gl():
    """True when this machine can make an offscreen GL context (EGL); the cluster boxes cannot."""
    if os.environ.get('MUJOCO_GL', '').lower() in ('disabled', 'disable', 'off', 'false', '0'):
        return False
    try:
        ctx = mujoco.GLContext(8, 8)
        ctx.free()
        return True
    except Exception:                                    # noqa: BLE001
        return False


def test_render_png(tmp_path):
    if not _offscreen_gl():
        pytest.skip('no offscreen GL context (EGL) on this machine')
    c = build(Scene(rover('W4', arm=['JH16', 'B300', 'grip']), poses={'core': ((0, 0, 0.0755), I4)}, env=[env.Ground()],
                    opts=SimOptions(visual=os.path.exists(os.path.join(ASSETS, 'core_p0.stl')))))
    d = run(c, 10)
    img = render.frame(c.model, d, str(tmp_path / 'r.png'), size=(320, 240))
    assert img.shape == (240, 320, 3) and img.std() > 5 and os.path.getsize(tmp_path / 'r.png') > 2000
