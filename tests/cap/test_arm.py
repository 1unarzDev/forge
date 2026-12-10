import math

import pytest

from forge.cap import arm, mech
from forge.cap.body import Body
from forge.spec.catalog_v2 import ATTACH


def _row(n, key='Bm312', arm_at=None):
    cells = {(k, 0): key for k in range(n)}
    return Body(cells, {(n - 1 if arm_at is None else arm_at, 0): ['arm']})


def test_catalogue_arm_matches_the_chain_spec():
    assert ATTACH['arm'].mass == pytest.approx(arm.ARM.mass)
    assert ATTACH['arm'].grip_payload == arm.ARM.grip_payload == ATTACH['gripper'].grip_payload
    b0, b1 = Body({(0, 0): 'Bm312'}), _row(1)
    assert b1.mass - b0.mass == pytest.approx(arm.ARM.mass)


def test_tip_closed_form_matches_numeric_mech():
    rows = arm.check()
    assert len(rows) > 200
    bad = [r for r in rows if not r[4]]
    assert not bad, bad[:5]


def test_merged_bodies_hold_heavier_picks_until_the_chain_binds():
    so = [0.05, 0.15, 0.25, 0.35, 0.45]
    c1 = [arm.capacity(_row(1), s, 0.5) for s in so]
    c2 = [arm.capacity(_row(2), s, 0.5) for s in so]
    c3 = [arm.capacity(_row(3), s, 0.5) for s in so]
    assert all(a <= b + 1e-9 for a, b in zip(c1, c2)) and all(b <= c + 1e-9 for b, c in zip(c2, c3))
    assert c1[2] < 0.5 * c2[2]                         # one base tips at 0.25 m standoff; two hold ~4 kg
    assert all(x <= arm.ARM.grip_payload + 1e-9 for x in c3)
    assert all(a >= b - 1e-9 for a, b in zip(c3, c3[1:]))  # farther is never easier
    # the single base is tip-limited, the row of 3 chain-limited (root bending / joints)
    _, d1 = arm.capacity(_row(1), 0.25, 0.5, detail=True)
    _, d3 = arm.capacity(_row(3), 0.25, 0.5, detail=True)
    assert d1[4] < d1[3] and d3[3] <= d3[4]


def test_arm_in_the_middle_of_a_row_reaches_across_not_along():
    b = _row(3, arm_at=1)
    P, (c, d, x, _, _) = arm.capacity(b, 0.3, 0.5, detail=True)
    assert c == (1, 0) and d in ((0, 1), (0, -1))       # sideways: the edge is 0.15 m away, not 0.45 m
    assert x == pytest.approx(0.3 + 0.15)


def test_root_bending_follows_the_connector_class():
    b = _row(2)
    old = mech.CONNECTOR
    try:
        mech.CONNECTOR = 'smores_ep'                    # 1.8 N·m face: the arm cannot even hold itself out
        assert arm.capacity(b, 0.2, 0.5) == 0.0
    finally:
        mech.CONNECTOR = old
    assert arm.root_limit() == min(25.0 * mech.FACE_LOAD_FRAC, arm.ARM.root_bend)


def test_out_of_reach_and_no_arm():
    assert arm.capacity(Body({(0, 0): 'Bm312'}), 0.1, 0.5) == 0.0
    assert arm.capacity(_row(2), 1.2, 0.5) == 0.0      # beyond L1 + L2
    assert arm.pose(arm.ARM.L1 + arm.ARM.L2 + 0.01, 0.0) is None
    P, used = arm.chain_payload(0.4, arm.ARM.z_s)
    assert 0 < P <= 5.0 and used is not None
