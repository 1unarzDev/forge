"""CRANE articulated-contact engine: dynamics against MuJoCo, contact statics, kinematics, merge/transfer, latch logic."""
import math

import mujoco
import numpy as np
import pytest

from forge.crane_ac import engine as En
from forge.crane_ac import kernel as K
from forge.crane_ac import mjcf
from forge.crane_ac import model as Md
from forge.crane_ac import modules as Mo
from forge.crane_ac import params as P
from forge.crane_ac.latch import ARMED, CAPTURED, MATE, SEATED, BreakMonitor, DockLatch, utilisation
from forge.crane_ac.validate.common import group_wheels, mecanum_ik


def _tree():
    asm = Md.Assembly()
    asm.add(Mo.mbase('A'), pose=(np.eye(3), (0, 0, P.BASE_Z)))
    asm.add(Mo.lifter('L', q0=0.04))
    asm.add(Mo.arm2('R', q_sh=0.3, q_el=0.5))
    asm.latch('A', 'z+', 'L', 'x-')
    asm.latch('L', 'x+', 'R', 'x-')
    return asm


def test_mass_matrix_and_bias_match_mujoco():
    asm = _tree()
    comp = Md.compile_assembly(asm)
    mj = mjcf.build(comp, asm)
    rng = np.random.default_rng(0)
    q = comp.q0.copy()
    for i, L in enumerate(comp.links):
        if L.joint is not None:
            q[comp.arrays['qadr'][0, i]] += rng.uniform(-0.5, 0.5) * (0.05 if L.joint.kind == Md.SLIDE else 1.0)
    v = rng.normal(size=comp.nv) * 0.5
    v[:6] = 0.0                                   # root twist conventions differ (MuJoCo: body-frame omega)
    mjcf.set_state_from_crane(mj, comp, q)
    idx = []
    for i, L in enumerate(comp.links):
        a, va = mj.dadr_of_link[i], comp.arrays['vadr'][0, i]
        n = 6 if L.joint is None else 1
        idx += list(range(a, a + n))
        mj.data.qvel[a:a + n] = v[va:va + n]
    mujoco.mj_forward(mj.model, mj.data)
    MA = Md.pad_arrays([comp.arrays])
    Mm, C = np.zeros((comp.nv, comp.nv)), np.zeros(comp.nv)
    K.mass_matrix_one(MA, 0, q, v, np.array([0, 0, -P.G]), np.zeros((len(comp.links), 6)), Mm, C)
    for i, L in enumerate(comp.links):
        if L.joint is not None:
            d = comp.arrays['vadr'][0, i]
            Mm[d, d] += L.joint.armature
    Mf = np.zeros((mj.model.nv, mj.model.nv))
    mujoco.mj_fullM(mj.model, mj.data, Mf)
    Ms = Mf[np.ix_(idx, idx)]
    assert np.abs(Mm - Ms).max() < 1e-8 * np.abs(Ms).max()
    assert np.abs(C - mj.data.qfrc_bias[idx]).max() < 1e-8 * np.abs(C).max()


def _single(**kw):
    asm = Md.Assembly()
    asm.add(Mo.mbase('A', **kw), pose=(np.eye(3), (0, 0, P.BASE_Z)))
    return Md.compile_assembly(asm)


def test_rest_wheel_loads_are_quarter_weight():
    comp = _single()
    b = En.Batch([comp], E=1)
    b.step(500)
    tyres = [k for k, n in enumerate(comp.geom_names) if n.endswith('tyre')]
    W = sum(L.mass for L in comp.links) * P.G
    assert len(tyres) == 4
    assert np.allclose(b.gfn[0, tyres], W / 4, rtol=1e-3)


def test_mecanum_ik_rank_and_strafe():
    comp = _single()
    wh = group_wheels(comp, 0)
    J = np.array([[mecanum_ik(comp, wh, *tw)[w[0]] for w in wh] for tw in np.eye(3)])
    assert np.linalg.matrix_rank(J) == 3
    b = En.Batch([comp], E=1)
    b.step(100)
    p0 = b.q[0, :3].copy()
    for li, w in mecanum_ik(comp, wh, 0.0, 0.2, 0.0).items():
        b.ctrl[0, li] = w
    b.step(500)                                   # 1 s at 0.2 m/s sideways
    d = b.q[0, :3] - p0
    assert 0.17 < d[1] < 0.21 and abs(d[0]) < 0.01


def test_batch_envs_are_independent_and_identical():
    comp = _single()
    b = En.Batch([comp], E=8)
    wh = group_wheels(comp, 0)
    for li, w in mecanum_ik(comp, wh, 0.2, 0.0, 0.0).items():
        b.ctrl[:4, li] = w                        # half the envs drive, half stay
    b.step(300)
    assert np.allclose(b.q[:4], b.q[0], atol=1e-12) and np.allclose(b.q[4:], b.q[4], atol=1e-12)
    assert b.q[0, 0] - b.q[4, 0] > 0.05


def _pair(welded):
    asm = Md.Assembly()
    asm.add(Mo.mbase('A'), pose=(np.eye(3), (0, 0, P.BASE_Z)))
    asm.add(Mo.mbase('B'), pose=(np.eye(3), (0, -P.BASE_W, P.BASE_Z)))
    asm.latch('A', 'y-', 'B', 'y+', state='welded' if welded else 'open')
    return asm


def _momentum(comp, asm, q, v):
    poses, tws = Md.part_poses(comp, q), Md.part_twists(comp, q, v)
    Pl = np.zeros(3)
    for mn, mod in asm.modules.items():
        for part in mod.parts:
            R, p = poses[(mn, part.name)]
            V = tws[(mn, part.name)]
            c = R @ np.asarray(part.com, float) + p
            Pl += part.mass * (V[3:] + np.cross(V[:3], c))
    return Pl


def test_merge_conserves_linear_momentum():
    sep_asm, mer_asm = _pair(False), _pair(True)
    sep, mer = Md.compile_assembly(sep_asm), Md.compile_assembly(mer_asm)
    assert mer.nv == sep.nv - 6                   # one free root removed
    q = sep.q0.copy()
    v = np.zeros(sep.nv)
    roots = [i for i, L in enumerate(sep.links) if L.joint is None]
    v[sep.arrays['vadr'][0, roots[0]]:][:3] = (0.10, 0.00, 0.0)
    v[sep.arrays['vadr'][0, roots[1]]:][:3] = (0.00, 0.20, 0.0)
    qn, vn = Md.transfer(sep, q, v, mer, mer_asm)
    assert np.allclose(_momentum(sep, sep_asm, q, v), _momentum(mer, mer_asm, qn, vn), atol=1e-9)
    assert mer.recompile_us > 0


def test_box_on_box_rest_force():
    from forge.crane_ac.validate.s3_stack import BOX_M, make_box
    asm, pairs = make_box()
    comp = Md.compile_assembly(asm, pairs=pairs)
    b = En.Batch([comp], E=1)
    b.step(500)
    gx = comp.geom_index['X/body/box']
    assert b.gfn[0, gx] == pytest.approx(BOX_M * P.G, rel=0.01)
    R, p = Md.part_poses(comp, b.q[0, :comp.nq])[('X', 'body')]
    assert abs(p[2] - (P.BASE_Z + P.BASE_H / 2 + 0.075)) < 0.003   # rests on the face, not through it


def test_break_monitor():
    z3 = np.zeros(3)
    m = BreakMonitor()
    for _ in range(100):
        m.update(np.array([500.0, 0, 0]), z3)
    assert not m.broken and m.u == pytest.approx(500 / P.FACE_TENSION, rel=1e-3)
    m = BreakMonitor()
    m.update(np.array([0.0, 0, 0]), z3)
    m.update(np.array([2000.0, 0, 0]), z3)      # one 2 ms spike is filtered (30 ms low-pass)
    assert not m.broken
    for _ in range(100):
        m.update(np.array([400.0, 0, 0]), np.array([0.0, 12.0, 0.0]))   # 400/720 + 12/25 > 1
    assert m.broken
    assert utilisation(0.0, 0.0, 15.0, 0.0) == pytest.approx(1.0)


def _ports(axial, lateral, ang):
    Ra, pa = np.eye(3), np.zeros(3)
    Rb = Ra @ MATE @ Md.rot((0, 0, 1), ang)
    pb = pa + np.array([axial, lateral, 0.0])
    return Ra, pa, Rb, pb


@pytest.mark.parametrize('axial,lateral,ang,captured', [
    (0.005, 0.000, 0.0, True), (0.005, 0.004, math.radians(4.0), True),
    (0.005, 0.007, 0.0, False), (0.005, 0.000, math.radians(7.0), False), (0.010, 0.000, 0.0, False)])
def test_dock_capture_zone(axial, lateral, ang, captured):
    L = DockLatch(P.MODULE_M)
    zero = lambda x: np.zeros(3)
    f = L.update(0.0, *_ports(axial, lateral, ang), zero, zero)
    assert (L.state == CAPTURED) == captured
    if captured:
        assert len(f) == 4 and all(np.linalg.norm(fi) <= P.DRAWIN_F / 4 + 1e-9 for _, fi in f)
        Fsum = sum(fi for _, fi in f)
        assert Fsum[0] < 0                        # pulls b toward a (b sits at +axial)
    else:
        assert L.state == ARMED and f == []


def test_dock_seats_only_after_hold():
    L = DockLatch(P.MODULE_M)
    zero = lambda x: np.zeros(3)
    L.update(0.0, *_ports(0.004, 0.0, 0.0), zero, zero)
    assert L.state == CAPTURED
    n = int(round(P.SEAT_HOLD / P.DT))
    for k in range(1, n):
        L.update(k * P.DT, *_ports(0.0002, 0.0, 0.0), zero, zero)
        assert L.state == CAPTURED
    L.update(n * P.DT, *_ports(0.0002, 0.0, 0.0), zero, zero)
    assert L.state == SEATED


# ---------------------------------------------------------------------------------------------------- catalogue v2
def _v2_batch(asm, gap=None, pairs=()):
    from forge.crane_ac.model import set_gap
    comp = Md.compile_assembly(asm, pairs=pairs)
    if gap is not None:
        set_gap(comp, *gap)
    return comp, En.Batch([comp], E=1, k=P.V2_CONTACT_K, c=P.V2_CONTACT_C)


def test_dc_motor_runs_on_its_line_and_rolling_resistance():
    from forge.crane_ac import v2
    from forge.spec.catalog_v2 import BASES
    b2 = BASES['Bm312']
    for crr in (0.0, b2.wheel.c_rr):
        comp, b = _v2_batch(v2.row(1, crr=crr))
        wl = v2.wheel_links(comp)
        b.ctrl[0, wl] = v2.FULL
        b.step(1000)
        x0 = b.q[0, 0]
        b.step(250)
        v = (b.q[0, 0] - x0) / (250 * P.DT)
        F = crr * b2.mass * P.G                     # rolling resistance is the only load on the flat
        v_line = b2.wheel.radius * b2.motor.w_nl * (1 - F * b2.wheel.radius / (4 * b2.motor.tau_stall))
        assert v == pytest.approx(v_line, rel=0.01)


def test_gap_edge_contact_bridges_small_gaps_and_drops_wide_ones():
    from forge.crane_ac import v2
    for gap, drops in ((0.04, False), (0.14, True)):
        asm = v2.row(1, x0=0.0)
        comp, b = _v2_batch(asm, gap=(0.2, 0.2 + gap))
        wl = v2.wheel_links(comp)
        b.ctrl[0, wl] = 0.2 / 0.05
        zmin = 1.0
        for _ in range(60):
            b.step(25)
            zmin = min(zmin, v2.wheel_xy(comp, b.q[0, :comp.nq])[:, 2].min())
        assert (zmin < 0.025) == drops


def test_box_on_box_edge_face_support():
    """A plank whose end lies over the middle of a deck is carried on an edge-face patch (face clipping)."""
    from forge.crane_ac import v2
    from forge.crane_ac.validate.cap_check import plank
    zc, hz = v2.box_z()
    asm = Md.Assembly()
    asm.add(v2.vbase('A'), pose=(np.eye(3), (-0.85, 0, zc)))
    asm.add(v2.vbase('C'), pose=(np.eye(3), (0.85, 0, zc)))
    asm.add(plank('X'), pose=(np.eye(3), (0.15, 0, 0.12 + 0.025)))
    pairs = [('X', 'body', 'box', 'A', 'chassis', 'box', 0.5), ('X', 'body', 'box', 'C', 'chassis', 'box', 0.5)]
    comp, b = _v2_batch(asm, pairs=pairs)
    b.step(300)
    ga, gc = comp.geom_index['A/chassis/box'], comp.geom_index['C/chassis/box']
    assert b.gfn[0, ga] + b.gfn[0, gc] == pytest.approx(80 * P.G, rel=1e-3)
    assert 300 < b.gfn[0, ga] < 360
    tyres = [k for k, n in enumerate(comp.geom_names) if n.startswith('A/') and n.endswith('tyre')]
    assert b.gfn[0, tyres].min() > 20.0           # A does not pitch onto its front wheels


def test_gpu_mass_matrix_matches_cpu():
    wp = pytest.importorskip('warp')
    if not wp.get_cuda_devices():
        pytest.skip('no CUDA device')
    from forge.crane_ac import v2
    from forge.crane_ac.gpu.warp_dyn import WarpDynamics
    comps = [Md.compile_assembly(_tree()), Md.compile_assembly(v2.row(3, payload=20.0))]
    MA = Md.pad_arrays([c.arrays for c in comps])
    E = 6
    midx = np.array([e % 2 for e in range(E)])
    NV, NB = MA.dof_body.shape[1], MA.parent.shape[1]
    rng = np.random.default_rng(1)
    q = np.zeros((E, NV + NB))
    v = np.zeros((E, NV))
    for e in range(E):
        c = comps[midx[e]]
        q[e, :c.nq] = c.q0
        v[e, :c.nv] = rng.normal(size=c.nv)
        q[e, 3:7] = np.array([0.9, 0.1, -0.2, 0.3]) / np.linalg.norm([0.9, 0.1, -0.2, 0.3])
    grav = np.tile([0.0, 0.0, -P.G], (E, 1))
    xfrc = rng.normal(size=(E, NB, 6))
    wd = WarpDynamics(MA, E)
    Mg, Cg = wd.mass_matrix(midx, q, v, grav, xfrc)
    for e in range(E):
        c = comps[midx[e]]
        Mm, C = np.zeros((c.nv, c.nv)), np.zeros(c.nv)
        K.mass_matrix_one(MA, midx[e], q[e, :c.nq], v[e, :c.nv], grav[e], xfrc[e], Mm, C)
        assert np.allclose(Mg[e, :c.nv, :c.nv], Mm, atol=1e-10 * np.abs(Mm).max())
        assert np.allclose(Cg[e, :c.nv], C, atol=1e-10 * np.abs(C).max())


def _gpu_or_skip():
    wp = pytest.importorskip('warp')
    if not wp.get_cuda_devices():
        pytest.skip('no CUDA device')
    from forge.crane_ac.gpu.warp_step import GpuBatch
    return wp, GpuBatch


def test_gpu_step_matches_cpu_on_a_mixed_batch():
    """Full GPU step (contacts incl. box-box, DC motors, rolling resistance, Newton passes) in float64 against the CPU
    kernel, two distinct assemblies in one launch."""
    wp, GpuBatch = _gpu_or_skip()
    from forge.crane_ac import v2
    from forge.crane_ac.validate.s3_stack import make_box
    asm, pairs = make_box()
    comps = [Md.compile_assembly(v2.row(2, payload=20.0)), Md.compile_assembly(asm, pairs=pairs)]
    midx = np.array([0, 1, 0])
    cb = En.Batch(comps, E=3, midx=midx)
    gb = GpuBatch(comps, E=3, midx=midx, real=wp.float64)
    for b in (cb, gb):
        b.ctrl[0, v2.wheel_links(comps[0])] = v2.FULL
        b.ctrl[2, v2.wheel_links(comps[0])] = -0.5 * v2.FULL
    gb.push()
    cb.step(400)
    gb.step(400)
    gb.pull()
    assert np.abs(cb.q[0, 0]) > 0.1                     # it drove
    assert np.allclose(gb.q, cb.q, atol=1e-9)
    assert np.allclose(gb.gfn, cb.gfn, atol=1e-6)
    for b in (cb, gb):
        b.ctrl[0, v2.wheel_links(comps[0])] = 0.0           # command change mid-run, device state kept
    gb.push_ctrl()
    cb.step(200)
    gb.step(200)
    gb.pull()
    assert np.allclose(gb.q, cb.q, atol=1e-9)


def test_gpu_merge_and_split_inside_a_batch():
    """Topology events between launches: env 1 merges (latch welds) then splits; envs 0 and 2 keep running.  The GPU
    batch follows the CPU batch through the same events."""
    wp, GpuBatch = _gpu_or_skip()
    sep_asm, mer_asm = _pair(False), _pair(True)
    sep, mer = Md.compile_assembly(sep_asm), Md.compile_assembly(mer_asm)
    cb = En.Batch([sep], E=3)
    gb = GpuBatch([sep], E=3, real=wp.float64)
    wl = [i for i, L in enumerate(sep.links) if L.joint is not None and L.joint.act is not None]
    for b in (cb, gb):
        b.ctrl[:, wl] = 2.0
    gb.push()

    def both(n):
        cb.step(n)
        gb.step(n)
        gb.pull()
        assert np.allclose(gb.q, cb.q, atol=1e-9) and np.allclose(gb.v, cb.v, atol=1e-8)
    both(150)
    qn, vn = Md.transfer(sep, cb.q[1, :sep.nq], cb.v[1, :sep.nv], mer, mer_asm)
    cb.recompile(1, mer, qn, vn)
    gb.recompile(1, mer, qn, vn)
    assert gb.midx[1] == 1 and gb.midx[0] == 0
    both(150)
    qs, vs = Md.transfer(mer, cb.q[1, :mer.nq], cb.v[1, :mer.nv], sep, sep_asm)
    cb.recompile(1, sep, qs, vs, row=0)
    gb.recompile(1, sep, qs, vs, row=0)
    both(150)


def test_rollout_harness_against_forge_cap():
    """Rollout harness (Warp CPU device): a nominal base on flat ground runs at the commanded speed forge/cap
    predicts and draws the energy of mech.power's duty-aware operating point; a cantilevered item loads the latch as
    the min-norm wheel loads and mech.face_loads say; a gap wider than gap_ok allows drops a wheel."""
    pytest.importorskip('warp')
    from forge.cap import mech
    from forge.cap.body import Body, Item
    from forge.crane_ac import rollout as RO
    from forge.spec.catalog_v2 import G
    cant = Body({(0, 0): 'Bm312', (1, 0): 'Bm312'},
                items=[Item(30.0, None, 0.1, length=0.2, width=0.2, pos=(0.45, 0.0))])
    jobs = [RO.Job([Body.row(1)], [RO.Segment(1.0, 0.0, 0.6)], v_cmd=0.5),
            RO.Job([cant], [RO.Segment(0.8, 0.0, 0.6)], v_cmd=0.15),
            RO.Job([Body.row(1)], [RO.Segment(1.2, 0.0, 0.6, gap=0.3, gap_at=0.4)], v_cmd=0.3)]
    for j in jobs:
        RO.nominal_variance(j)
    obs = RO.simulate([RO.Prepared(j) for j in jobs], device='cpu')
    pr = [RO.predict(j) for j in jobs]
    o, p = obs[0][0], pr[0][0]
    assert o['obs_ok'] and o['obs_time'] == pytest.approx(p['pred_time'], rel=0.02)
    assert o['obs_energy'] == pytest.approx(p['pred_energy'], rel=0.03)
    N = mech.normal_loads(cant)
    Mg = sum(m * (x - 0.15) for m, x, y, z in cant.masses() if x > 0.15) * G
    Mw = sum(n * (x - 0.15) for n, (x, y, k) in zip(N, cant.wheel_contacts()) if x > 0.15)
    assert obs[1][0]['obs_latch_u'] == pytest.approx(abs(Mg - Mw) / P.FACE_BENDING, rel=0.08)   # max over the run
    assert pr[1][0]['pred_face_u'] == pytest.approx(abs(Mg - Mw) / P.FACE_BENDING, rel=1e-6)
    assert not pr[2][0]['pred_gap_ok'] and obs[2][0]['obs_fail'] == 'wheel_drop'


def test_unit_variance_draw():
    from forge.cap.body import Body
    from forge.crane_ac import rollout as RO
    vs = []
    for s in range(200):
        j = RO.Job([Body.row(2)], [RO.Segment(1.0)], 0.5, seed=s)
        vs += list(RO.draw_variance(j)[0].values())
    m = np.array([v['mass'] for v in vs])
    mu = np.array([v['tread'] - v['wear'] for v in vs])
    worn = np.array([w for v in vs for w in v['worn']])
    assert m.min() >= 0.97 and m.max() <= 1.03
    assert mu.min() >= -0.35 and mu.max() <= 0.1
    assert 0.06 < worn.mean() < 0.14


def test_face_loads_and_descent():
    """mech.face_loads: a 2-row with an item on its outer edge carries the hand cantilever moment in its face; a coalition
    (two unlatched rows) is cut per row; the closed form R8 reproduces the numeric loads; a slippery descent is
    infeasible (braking traction) and duty-aware power falls with speed at a fixed load."""
    import math
    from forge.cap import mech, rules
    from forge.cap.body import Body, Item
    from forge.spec.catalog_v2 import G
    b = Body({(0, 0): 'Bm312', (1, 0): 'Bm312'}, items=[Item(30.0, None, 0.1, length=0.05, width=0.05, pos=(0.45, 0.0))])
    N = mech.normal_loads(b)
    Mg = sum(m * (x - 0.15) for m, x, y, z in b.masses() if x > 0.15) * G
    Mw = sum(n * (x - 0.15) for n, (x, y, k) in zip(N, b.wheel_contacts()) if x > 0.15)
    f = mech.face_loads(b, 0.0, (1, 0), 0.0)
    assert len(f) == 1 and f[0][4]['bending'] == pytest.approx(abs(Mg - Mw), rel=1e-9)
    assert mech.face_u(b, conn='hotdock') < mech.face_u(b) < mech.face_u(b, conn='smores_ep')
    for n, place in ((3, 'centre'), (4, 'end')):
        body = rules._row_item(n, 25.0, place)
        assert rules.face_row_u(n, rules.row_pieces(n, 25.0, place), math.radians(8), -0.5) == pytest.approx(
            mech.face_u(body, math.radians(8), (1, 0), -0.5), rel=1e-9)
    coal = Body({(0, 0): 'Bm312', (1, 0): 'Bm312', (4, 0): 'Bm312', (5, 0): 'Bm312'},
                items=[Item(40.0, None, 0.1, length=1.8, width=0.5)])
    assert len(mech.face_loads(coal)) == 2 and all(math.isfinite(x[3]) for x in mech.face_loads(coal))
    one = Body.row(1)
    assert mech.speed(one, math.radians(-12), mu=0.3) == 0.0 and mech.speed(one, math.radians(-3), mu=0.6) > 0
    assert mech.power(one, 0.2) < mech.power(one, 0.6)
