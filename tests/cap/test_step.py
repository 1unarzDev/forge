"""R14 step climbing (NIST E2802 hurdles / E2828 step fields): numeric layer, closed form, router and world option.
The full closed-form vs numeric table is in rules.check() (tests/cap/test_rules.py)."""
import math

import numpy as np
import pytest

from forge.cap import mech, rules
from forge.cap.body import Body, Item


def hmax(b, mu=None, faces=True):
    lo, hi = 0.0, 0.12
    for _ in range(20):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if mech.step_ok(b, m, mu=mu, faces=faces) else (lo, m)
    return lo


def test_trivial_and_wall_cases():
    b = Body.row(1)
    assert mech.step_ok(b, 0.0)
    assert not mech.step_ok(b, 0.05)                    # at the axle: a wheel does not climb a wall
    assert mech.step_ok(b, 0.005)                       # 5 mm: every mecanum body on a dry floor


def test_lone_wheel_and_partner_formulas():
    # a lone wheel climbs to tan(alpha) = mu_c; a partner carrying half the weight doubles the angle
    r, mc = 0.05, 0.6 / math.sqrt(2)
    assert rules.wheel_step(r, mc) == pytest.approx(r * (1 - math.cos(math.atan(mc))))
    assert rules.alpha_star(mc, mc, 0.5) == pytest.approx(2 * math.atan(mc))
    # a conventional wheel (mu) beats a roller line (mu / sqrt2)
    assert rules.wheel_step(r, 0.6) > rules.wheel_step(r, mc)


def test_merged_row_climbs_higher_than_a_single_base():
    # the single base is bound by its rear phase (the front line must pull the rear wheel up from a short lever);
    # a latched row carries its rear line over the corner and only its front line climbs
    h1, h2, h3 = hmax(Body.row(1)), hmax(Body.row(2)), hmax(Body.row(3))
    assert 0.009 < h1 < 0.012
    assert h2 > h1 + 0.004 and h3 > h1 + 0.004
    assert rules.step_max(Body.row(2)) == pytest.approx(h2, abs=5e-4)


def test_friction_and_big_wheels():
    assert hmax(Body.row(2), mu=0.25) < hmax(Body.row(2), mu=0.45) < hmax(Body.row(2))
    big = hmax(Body.row(1, 'Bbig'), faces=False)
    lead = hmax(Body({(0, 0): 'Bbig', (-1, 0): 'Bm312'}), faces=False)
    assert big > 0.02 and lead > big                   # a Bbig pulls a mecanum base up a step it cannot climb alone


def test_tall_body_tips_while_straddling():
    b = Body.row(1)
    b.items.append(Item(30.0, (0, 0), 2.0))             # CoM 1.76 m up on a 0.21 m wheelbase
    pitch_tip = min(p['tip'] for p in mech.step_poses(b, 0.009))
    assert pitch_tip < mech.TIP_MARGIN and not mech.step_ok(b, 0.009)
    assert all(ok for _, _, ok in rules.step_phases(Body.row(1), 0.009))
    assert not all(ok for _, _, ok in rules.step_phases(b, 0.009))


def test_router_needs_a_merged_body_for_a_step_and_keeps_old_cache_keys():
    from forge.exec import fleet as F
    from forge.mission.world import Edge, World
    w = World(np.array([[0.0, 0.0], [10.0, 0.0]]), [Edge(0, 1, 10.0, step=0.014)], 0, [], horizon=1e4,
              inventory={'Bm312': 2, 'lifter': 0, 'camera': 0})
    R = F.Router(w)
    u = [F.Unit(0, 'Bm312'), F.Unit(1, 'Bm312')]
    e = w.edges[0]
    assert math.isinf(R.edge_time(F.compose(u[:1]), e, +1))
    assert math.isfinite(R.edge_time(F.compose(u), e, +1))
    assert math.isinf(R.edge_time(F.compose(u), e, +1, members=[F.compose(u[:1]), F.compose(u[1:])]))
    flat = Edge(0, 1, 10.0)
    assert R._ekey('s', flat, 1, 0.0, 1.0) == ('s', 0.0, 'dry', 0.0, 5.0, 5.0, 0.0, 1.0)
    assert R._ekey('s', e, 1, 0.0, 1.0)[-1] == ('step', 0.014)


def test_world_steps_option():
    from forge.mission.world import generate, generate_v2
    for s in range(4):
        a = generate_v2(s, steps=None, manip=None)
        v1, v1b = generate(s, n_bases=8, load=4.0, scale=3.0), generate(s, n_bases=8, load=4.0, scale=3.0, steps=None)
        assert [vars(e) for e in v1.edges] == [vars(e) for e in v1b.edges] and v1.name == v1b.name
        assert all(e.step == 0.0 for e in a.edges) and all(e.step == 0.0 for e in v1.edges)
        c = generate_v2(s, steps=(0.005, 0.0125), manip=None)
        st = [e for e in c.edges if e.step > 0]
        assert len(st) == 2 and all(0.005 <= e.step <= 0.0125 and e.surface == 'dusty' for e in st)
        assert sorted((e.gap > 0, e.width) for e in st) == [(False, 0.45), (True, 5.0)]   # detour field, hurdle
        strip = lambda w: [{k: v for k, v in vars(e).items() if k not in ('step', 'surface')} for e in w.edges]
        assert strip(c) == strip(a) and [vars(t) for t in c.tasks] == [vars(t) for t in a.tasks]
        assert c.name.endswith('-H5_12.5')


def test_real_anchor_ridgeback_datasheet():
    # Clearpath Ridgeback (mecanum, r 0.0759 m, wheelbase 0.638 m) lists 18 mm obstacle clearance; R14 at the
    # nominal dry roller mu 0.6 gives 19.5 mm, and the mu range 0.45-0.75 brackets the datasheet value
    assert 0.015 < rules.step_anchor_ridgeback(0.6) < 0.022
    assert rules.step_anchor_ridgeback(0.45) < 0.018 < rules.step_anchor_ridgeback(0.75)
