"""Speed paths in forge/cap/mech.py give the reference answers bit for bit: the compiled step sweep (STEP_NB,
forge/cap/_stepnb.py) against the Python path, _cross3 against np.cross, and faces_ok's vectorised face check
(_faces_over / _side_u) against face_loads, _lstsq3 against np.linalg.lstsq,
and the exact-points hull memo against fresh qhull."""
import random

import numpy as np
import pytest

from forge.cap import mech
from forge.cap.body import Item
from forge.exec.fleet import BASE_ORDER, Unit, compose
from forge.mission.world import MU


def _bodies(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        k = rng.randint(1, 10)
        us = [Unit(i, rng.choice(BASE_ORDER), [rng.choice(['lifter', 'camera', 'arm', 'gripper'])]
                   if rng.random() < 0.3 else []) for i in range(k)]
        b = compose(us, rng.choice(['row', 'block']) if k > 1 else 'row')
        if rng.random() < 0.5:
            cells = list(b.cells)
            for j in range(rng.randint(1, 6)):
                b.items.append(Item(rng.uniform(0.5, 20), cells[j % len(cells)], 0.15, 0.3, 0.2))
        out.append((b, rng.uniform(0.002, 0.016), rng.choice(list(MU.values()))))
    return out


def test_compiled_step_sweep_equals_python_path():
    pytest.importorskip('numba')
    seen = set()
    keep = mech.STEP_NB
    try:
        for b, h, mu in _bodies(60, 3):
            for d in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0)):
                for tr, fc in ((True, True), (False, True), (True, False)):
                    res = []
                    for nb in (True, False):
                        mech.STEP_NB = nb
                        mech._STEPFACE.clear()
                        mech._FACEOK.clear()
                        res.append(mech.step_climb_ok(b, h, np.array(d), mu, tr, fc))
                    assert res[0] == res[1], (h, mu, d, tr, fc)
                    seen.add((tr, fc, res[0]))
    finally:
        mech.STEP_NB = keep
    assert {(True, True, True), (True, True, False), (False, True, True), (False, True, False)} <= seen


def test_cross3_is_np_cross_bitwise():
    rng = np.random.default_rng(0)
    for n in (0, 1, 5, 40):
        a = rng.normal(size=(n, 3)) * rng.choice([1e-8, 1.0, 1e6], size=(n, 1))
        b = rng.normal(size=(n, 3))
        assert mech._cross3(a, b).tobytes() == np.cross(a, b).tobytes()


def test_vectorised_face_check_equals_face_loads():
    from forge.spec.catalog_v2 import CONNECTORS
    rng = random.Random(5)
    n_over = n_under = 0
    for b, _, _ in _bodies(120, 7):
        if rng.random() < 0.3 and len(b.cells) >= 1:
            sb = compose([Unit(100 + i, rng.choice(BASE_ORDER)) for i in range(rng.randint(1, 3))], 'row')
            b.stack[next(iter(b.cells))] = (sb, rng.uniform(0.0, 0.2))
        nw = len(b.wheel_contacts())
        for _ in range(4):
            conn = rng.choice(sorted(CONNECTORS))
            sl = rng.choice([0.0, 0.15, -0.2])
            d = rng.choice([(1, 0), (0, -1), (0.6, 0.8)])
            acc = rng.choice([mech.A_BRAKE, -mech.A_BRAKE, 0.0])
            act = None if rng.random() < 0.4 else np.array([rng.random() < 0.7 for _ in range(nw)])
            fl = mech.face_loads(b, sl, d, acc, act, conn)
            c = mech.connector(conn)
            for cf, X in mech._group_wrenches(b, sl, d, acc, act, c)[1]:
                if X is not None:                     # per face: the same utilisation (== ignores the sign of 0)
                    ref = [float(mech._wrench_u(x[:3], x[3:], mech._EYE3[f[2]], c)[0]) for f, x in zip(cf, X)]
                    assert list(mech._side_u(cf, X, c)) == ref
            for thr in (mech.FACE_LOAD_FRAC + 1e-12, 0.05, 1.0):
                over = any(f[3] > thr for f in fl)
                assert mech._faces_over(b, sl, d, acc, act, conn, thr) == over
                n_over += over
                n_under += not over
    assert n_over > 50 and n_under > 50


def test_lstsq3_is_numpy_lstsq_bitwise():
    rng = np.random.default_rng(1)
    for it in range(3000):
        k = int(rng.integers(1, 12))
        P = rng.normal(size=(k, 2)) * rng.choice([0.01, 0.1, 1.0])
        if it % 4 == 0:
            P[:, 1] = P[0, 1]                         # collinear wheels: rank-deficient normal matrix
        A = np.vstack([np.ones(k), P[:, 0], P[:, 1]])
        b = np.array([1.0, rng.normal() * 0.1, rng.normal() * 0.1])
        assert mech._lstsq3(A @ A.T, b).tobytes() == np.linalg.lstsq(A @ A.T, b, rcond=None)[0].tobytes()
    with pytest.raises(np.linalg.LinAlgError):
        mech._lstsq3(np.full((3, 3), np.nan), np.ones(3))


def test_hull_memo_gives_fresh_qhull_answers():
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(2)
    pts = [rng.normal(size=(int(rng.integers(3, 10)), 2)).round(2) for _ in range(200)]
    pts.append(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]))            # collinear: qhull fails
    for _ in range(2):
        for p in pts:
            h = mech._hull_of(p)
            try:
                ref = ConvexHull(p).equations
            except Exception:
                ref = None
            assert (h is None) == (ref is None)
            if ref is not None:
                assert h.equations.tobytes() == ref.tobytes()
