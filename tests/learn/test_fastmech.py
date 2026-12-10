import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.exec import fleet
from forge.exec.fleet import Fleet
from forge.learn import fastmech
from forge.learn.qvalue import GREEDY
from forge.mission.world import generate


def test_cross_bitwise():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        a, b = rng.normal(size=3) * 10 ** rng.uniform(-3, 3), rng.normal(size=3)
        assert np.array_equal(fastmech._cross(a, b), np.cross(a, b))
    A, B = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    assert np.array_equal(fastmech._cross(A, B), np.cross(A, B))


def _bodies():
    out = []
    for n in (2, 3, 4):
        b = Body.row(n)
        b.items.append(Item(30.0, None, 0.15, 1.2, 0.8))
        out.append(b)
    out.append(Body.block(2, 2))
    return out


def test_face_loads_identical():
    ref = [mech.face_loads(b, 0.1, (1, 0), 0.5) for b in _bodies()]
    gap = [mech.gap_ok(b, 0.3) for b in _bodies()]
    fastmech.install()
    try:
        new = [mech.face_loads(b, 0.1, (1, 0), 0.5) for b in _bodies()]
        gap2 = [mech.gap_ok(b, 0.3) for b in _bodies()]
    finally:
        fastmech.uninstall()
    assert gap == gap2
    for r, n in zip(ref, new):
        assert len(r) == len(n)
        for x, y in zip(r, n):
            assert x[:4] == y[:4]


def test_fleet_run_identical():
    w = generate(1006, n_bases=6, n_tasks=10, load=4, scale=3)
    saved = (dict(fleet.EDGE_CAP), dict(fleet.TOTES), dict(fleet.REACH))
    for d in (fleet.EDGE_CAP, fleet.TOTES, fleet.REACH, fleet.ROUTERS):
        d.clear()
    a = Fleet(w, 'splitmerge', 0, **GREEDY)
    ra = a.run()
    for d in (fleet.EDGE_CAP, fleet.TOTES, fleet.REACH, fleet.ROUTERS):
        d.clear()
    fastmech.install()
    try:
        b = Fleet(w, 'splitmerge', 0, **GREEDY)
        rb = b.run()
    finally:
        fastmech.uninstall()
        fleet.EDGE_CAP.update(saved[0]); fleet.TOTES.update(saved[1]); fleet.REACH.update(saved[2])
    assert ra == rb and a.log == b.log


def test_r_identical():
    r = fastmech._R()
    a, b = np.array([1.5, 2.0]), np.array([3, 4])
    for got, ref in ((r[a, 0.0], np.r_[a, 0.0]), (r[a, b], np.r_[a, b]), (r[b, 0.0], np.r_[b, 0.0]),
                     (r[0:3], np.r_[0:3])):
        assert np.array_equal(got, ref) and got.dtype == ref.dtype
