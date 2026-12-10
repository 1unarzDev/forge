import math

import numpy as np
import pytest

from forge.cap import mech
from forge.cap.body import Body, Item


def test_loads_balance_and_symmetry():
    b = Body.block(2, 2)
    N = mech.normal_loads(b)
    assert N.sum() == pytest.approx(b.mass * mech.G)
    assert np.allclose(N, N.mean())


def test_loads_shift_downhill_and_lift_off():
    b = Body.row(1)
    N = mech.normal_loads(b, math.radians(15), (1, 0))
    xs = np.array([x for x, _, _ in b.wheel_contacts()])
    assert N[xs < 0].sum() > N[xs > 0].sum()          # climbing +x loads the rear wheels
    b.items.append(Item(20, (0, 0), 0.6))
    N = mech.normal_loads(b, math.radians(40), (1, 0))
    assert (N >= 0).all()


def test_more_bases_climb_steeper_with_payload():
    def climb(n):
        b = Body.row(n)
        b.items.append(Item(30, None, 0.1))
        return max(s for s in range(0, 30) if mech.speed(b, math.radians(s)) > 0)
    c = [climb(n) for n in (1, 2, 3)]
    assert c[0] < c[1] < c[2]


def test_mecanum_traction_is_mu_over_root2():
    b = Body.row(1)
    assert mech.traction_cap(b) == pytest.approx(0.6 / math.sqrt(2) * b.mass * mech.G)


def test_gap_needs_length():
    assert not mech.gap_ok(Body.row(1), 0.2)
    assert mech.gap_ok(Body.row(3), 0.2)
    assert mech.gap_ok(Body.row(4), 0.4, faces=False) and not mech.gap_ok(Body.row(2), 0.4, faces=False)
    # the two leading bases cantilevered over 0.4 m bend the F-100 face past 25 N·m; a HOTDOCK face holds them
    assert not mech.gap_ok(Body.row(4), 0.4) and mech.gap_ok(Body.row(4), 0.4, conn='hotdock')


def test_fits_prefers_narrow_side():
    assert mech.fits(Body.row(3), 0.4, 0.5)
    assert not mech.fits(Body.block(2, 2), 0.4, 0.5)


def test_dock_ops_spanning_tree():
    assert Body.block(2, 2).n_dock_ops() == 3 and Body.block(2, 2).n_mated() == 4


def test_corner_len_matches_ladder_closed_forms():
    import math
    c, w = 0.45, 0.3
    assert mech.corner_len(c, c, math.pi / 2, w) == pytest.approx(2 * (math.sqrt(2) * c - w), rel=1e-4)
    phi = math.radians(56)
    assert mech.corner_len(c, c, phi, w) == pytest.approx(2 * (c / math.cos(phi / 2) - w) / math.tan(phi / 2), rel=1e-4)
    assert mech.corner_len(c, c, 0.0, w) == math.inf
    # a 0.9 m row cannot turn 90 deg in a 0.45 m corridor; a 0.6 m row turns a 56 deg dog-leg but not 90 deg
    assert not mech.turn_ok((0.9, 0.3, 0.12), 0.45, 0.45, math.radians(56))
    assert mech.turn_ok((0.6, 0.3, 0.12), 0.45, 0.45, math.radians(56))
    assert not mech.turn_ok((0.6, 0.3, 0.12), 0.45, 0.45, math.pi / 2)
    assert mech.turn_ok((0.3, 0.3, 0.12), 0.45, 0.45, math.pi / 2)
