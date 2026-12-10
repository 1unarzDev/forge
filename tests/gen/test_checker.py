"""GEN-REP: the V1 static screen.  Closed forms beside each number; the forward kinematics and the mass model are
compared with the compiled MuJoCo model (kinematics only, no dynamics, no result)."""
import os
os.environ.setdefault('FORGE_CATALOG', 'v1')

import math

import copy

import numpy as np
import pytest

from forge.gen import bodyspec as B, canon, checker as C, grammar as Gm
from forge.gen.bodyspec import BodySpec

T = B.default_types()
W2 = ('W2', 1, 0, 0, 0.0, 0.0, (), 0)
g = 9.81


def test_default_mode_never_prunes():
    """D0048: the screen is a rule; it may prune only under a decision that reports its held-out false-infeasible rate."""
    assert C.ANNOTATE.mode == 'annotate' and C.Screen().mode == 'annotate'
    tippy = B.from_library_key((('JH16', 'B400', 'B400'), 'G', 'F'), W2)
    r = C.check(tippy)
    assert r['valid'] and not r['screen']['ok'] and r['reasons'] and r['prune'] is False and r['mode'] == 'annotate'
    with pytest.raises(PermissionError):
        C.Screen(mode='prune')
    with pytest.raises(AssertionError):
        C.Screen(mode='filter')
    lic = C.Screen(mode='prune', licence='D9999-test')
    r2 = C.check(tippy, lic)
    assert r2['prune'] is True and r2['licence'] == 'D9999-test'
    ok = C.check(B.from_library_key(None, W2), lic)
    assert ok['valid'] and ok['screen']['ok'] and ok['prune'] is False


def test_invalid_body_has_no_screen():
    r = C.check(BodySpec(('core', 'wheel', 'wheel'), ((0, 'y+', 'y-', 0), (0, 'y-', 'y-', 0))))
    assert not r['valid'] and r['screen'] is None and not r['prune'] and all(w.startswith('complete') for w in r['reasons'])
    with pytest.raises(B.NotRealizable):
        C.scene(B.from_library_key((('TWh', 'B300'), 'G', 'F'), W2, abstract=True))


def test_cantilever_face_load_closed_form():
    """B400 + gripper straight ahead of the core: bending at the core's front face
    = g (0.38 kg x 0.20 m + 0.72 kg x 0.46 m) = 3.995 N m; shear 1.10 kg g; over 25 N m and the 0.8 working limit."""
    s = B.from_library_key((('B400',), 'G', 'F'), W2)
    st = C.statics(s)
    beam = s.types.index('B400')
    util = next(u for a, b, u in st['faces'] if (a, b) == (0, beam))
    M = g * (0.38 * 0.20 + 0.72 * (0.40 + 0.075 - 0.015))
    assert util == pytest.approx(M / 25.0 / 0.8, rel=1e-3)
    assert st['mass'] == pytest.approx(1.16 + 1.14 + 2 * 0.65 + 0.26 + 0.38 + 0.72)
    assert not st['joints'] and not st['ground']


def test_joint_torque_closed_form_and_pose():
    """J-H16 + B300 on the core front: distal = half the joint (0.525 kg, 0.05 m from the axis) + beam (0.35 kg at
    0.25 m): 1.116 N m at zero pose; cos(60 deg) of it with the joint at 60 deg; zero pointing straight up."""
    s = B.from_library_key((('JH16', 'B300'), 'NONE', 'F'), W2)
    j = s.types.index('JH16')
    tau0 = g * (0.525 * 0.05 + 0.35 * 0.25)
    row = lambda q: next(x for x in C.statics(s, q)['joints'] if x[0] == j)
    assert row({})[3] == pytest.approx(tau0, rel=1e-3) and row({})[4] == 16.0 and row({})[5] == pytest.approx(38.0)
    assert row({(j, 0): -math.pi / 3})[3] == pytest.approx(tau0 * 0.5, rel=1e-3)
    assert row({(j, 0): -math.pi / 2})[3] == pytest.approx(0.0, abs=1e-6)
    assert C.joints(s) == [(j, 0)]
    names = [n for n, _ in C.pose_set(s)]
    assert names == ['zero', '+50', '-50', '+100', '-100', 'alt+', 'alt-'] and len(C.pose_set(s, max_poses=3)) == 3
    assert C.statics(s, dict(C.pose_set(s))['+100'])['ground']             # the arm folded down goes through the floor
    assert not C.statics(s, dict(C.pose_set(s))['-100'])['ground']


def test_linear_actuator_axial_and_side_loads():
    up = B.from_library_key((('LIN',), 'G', 'T'), W2)                      # a mast: the rod carries the gripper's weight
    j = up.types.index('lin')
    rows = {x[2]: x for x in C.statics(up)['joints'] if x[0] == j}
    rod = 0.42 * 1.24 / 1.24
    assert rows['slide'][3] == pytest.approx(g * (rod + 0.72), rel=2e-2) and rows['slide'][4] == 1330.0
    assert rows['side'][3] == pytest.approx(0.0, abs=1e-6)
    flat = B.from_library_key((('LIN',), 'G', 'F'), W2)                    # horizontal: no axial load, a side moment
    rows = {x[2]: x for x in C.statics(flat)['joints'] if x[0] == flat.types.index('lin')}
    assert rows['slide'][3] == pytest.approx(0.0, abs=1e-6) and rows['side'][3] > 0.5 and rows['side'][4] == 8.0


def test_tipping_margin_sign_and_polygon():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert C._inside(sq, np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert C._inside(sq, np.array([0.9, 0.5])) == pytest.approx(0.1)
    assert C._inside(sq, np.array([1.3, 0.5])) == pytest.approx(-0.3)
    assert C._inside(sq, np.array([2.0, 2.0])) == pytest.approx(-math.sqrt(2))
    assert C._inside(sq[:2], np.array([0.5, 0.0])) == -math.inf
    base = B.from_library_key(None, W2)
    st = C.statics(base)
    assert len(st['support']) == 3 and st['tip'] > 0.03                    # two wheels and the caster
    x = st['com'][0]
    assert -0.2 < x < 0 and abs(st['com'][1]) < 1e-9                       # behind the axle, on the centre line
    long_arm = C.screen(B.from_library_key((('B400', 'B400'), 'G', 'F'), W2))
    assert long_arm['tip_zero'] < 0 and not long_arm['ok'] and any(w.startswith('tip') for w in long_arm['reasons'])
    out = C.screen(B.from_library_key((('B400',), 'G', 'T'), ('W4h', 2, 0, 1, 0.0, 0.0, (), 0)))
    assert out['ok'] and out['tip_zero'] > 0.005 and out['n_poses'] == 1 and out['reasons'] == []
    f = C.features(out)
    assert f.shape == (len(C.FEATURES),) and np.isfinite(f).all() and f[0] == 1.0
    assert np.isfinite(C.features(long_arm)).all()
    nopoly = C.screen(BodySpec(('core', 'packE', 'wheel', 'wheel'), ((0, 'x-', 'x+', 0), (0, 'y+', 'y-', 0), (0, 'y-', 'y-', 0))))
    assert nopoly['tip_zero'] == -1.0 and not nopoly['ok']


def test_free_pivot_and_loop_flags():
    s = BodySpec.from_morph(B.from_library_key(None, W2).to_morph().add('pv', 'pivot', to=('core', 'x+', 'x-'))
                            .add('bm', 'B300', to=('pv', 'x+', 'x-')))
    sc = C.screen(s)
    assert sc['free_zero'] == pytest.approx(g * (0.365 / 2 * 0.025 + 0.35 * 0.20), rel=2e-2)
    assert any(w.startswith('free') for w in sc['reasons']) and not sc['indeterminate']
    gm = Gm.Grammar(stock=Gm.inventory('large'))
    st = gm.reset()
    for u, port, typ in [(0, 'z+', 'hubH'), (0, 'x-', 'packE'), (2, 'z+', 'hubB')]:
        gm.step(st, next(a for a in gm.actions(st) if a[:4] == ('attach', u, port, typ)))
    gm.step(st, gm.closures(st)[0])
    for u, port in [(0, 'y+'), (0, 'y-')]:
        gm.step(st, next(a for a in gm.actions(st) if a[:4] == ('attach', u, port, 'wheel')))
    gm.step(st, next(a for a in gm.actions(st) if a[:5] == ('attach', 2, 'x+', 'caster', 'x-')       # the roll that puts it on the ground
              and gm.legal(gm.step(copy.deepcopy(st), a))[2]))
    r = C.check(gm.spec(st))
    assert r['valid'] and r['screen']['indeterminate']


def test_fk_and_mass_model_match_the_compiled_model():
    """Kinematics only: the analytic frames, total mass and centre of mass against MuJoCo's mj_forward at random
    joint positions.  No dynamics are run; nothing here is a result."""
    mujoco = pytest.importorskip('mujoco')
    from forge.sim.compile import Scene, build, SimOptions
    stock = dict(Gm.inventory('large'), winch=0)                 # the checker draws a line end in to the fairlead
    bodies = [b for b in canon.sample(60, seed=21, grammar=Gm.Grammar(stock=stock, loops=False))[0] if C.joints(b)][:25]
    assert len(bodies) >= 15
    rng = np.random.default_rng(0)
    for b in bodies:
        c = build(Scene(b.to_morph(), fixed={'core': ((0, 0, 0), (1, 0, 0, 0))}, cat=B.catalogue(), opts=SimOptions(sensors=False)))
        m = c.model
        q = {}
        for (u, i) in C.joints(b):
            d = T[b.types[u]].spec.drives[i]
            lo, hi = (d.lo, d.hi) if d.hi > d.lo else (-math.pi, math.pi)
            q[(u, i)] = float(rng.uniform(lo, hi))
        dat = mujoco.MjData(m)
        for (u, i), v in q.items():
            c.set_q(dat, b.uid(u), v, i)
        mujoco.mj_forward(m, dat)
        F = C.fk(b, q)
        for u in range(b.n):
            for k in range(T[b.types[u]].spec.nparts):
                bid = m.body(f'{b.uid(u)}/p{k}').id
                Rk, tk = F[u][k]
                off = np.array(T[b.types[u]].off[k])
                assert np.allclose(dat.xpos[bid], Rk @ off + tk, atol=1e-6), (b.types, u, k)
                assert np.allclose(dat.xmat[bid].reshape(3, 3), Rk, atol=1e-6)
        st = C.statics(b, q)
        mass = m.body_mass[1:].sum()
        com = (m.body_mass[1:, None] * dat.xipos[1:]).sum(0) / mass
        assert st['mass'] == pytest.approx(mass, rel=1e-6)
        assert np.allclose(st['com'], com, atol=1e-5), b.types


def test_screen_runs_on_every_sampled_body():
    bodies = canon.sample(60, seed=33, grammar=Gm.Grammar(stock=Gm.inventory('large')))[0]
    n_ok = 0
    for b in bodies:
        r = C.check(b, stock=Gm.inventory('large'))
        assert r['valid'] and r['prune'] is False and r['screen']['n_poses'] <= 8
        assert np.isfinite(C.features(r['screen'])).all()
        n_ok += r['screen']['ok']
    assert 0 < n_ok < 60                                         # it does discriminate; no claim about how well
