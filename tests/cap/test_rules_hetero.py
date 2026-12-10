"""R9-R13 (heterogeneous composition): headline numbers of the closed forms. The full closed-form vs mech/executor
agreement is tests/cap/test_rules.py (rules.check() includes check_hetero())."""
import math

import pytest

from forge.cap import mech, rules
from forge.cap.body import Body, Item


def test_r9_weighted_mean_equals_summed_line():
    keys, P, th = ['Bm117', 'Bm435', 'Bm312'], 25.0, math.radians(6)
    L = [rules.line(k) for k in keys]
    c = sum(q['c'] for q in L) / len(L)
    F = (sum(q['m'] for q in L) + P) * mech.G * rules.k_of(th, c)
    direct = (sum(q['F'] for q in L) - F) / sum(q['B'] for q in L)
    assert rules.v_mix(keys, P, th, cap=False) == pytest.approx(direct, rel=1e-12)


def test_r9_strong_caps_and_fast_donates():
    assert rules.v_mix(['Bm435']) == pytest.approx(mech.V_OPS)
    assert rules.v_mix(['Bm435', 'Bm117']) == pytest.approx(rules.line('Bm117')['v0'])     # a strong base caps
    th = math.radians(10)
    assert rules.v_mix(['Bm117', 'Bm435'], 60, th) > rules.v_mix(['Bm117', 'Bm117'], 60, th) > 0
    assert rules.v_mix(['Bm435', 'Bm435'], 60, th) == 0.0
    assert rules.v_cross() == pytest.approx(0.48, abs=0.005)


def test_r10_holonomy_share_and_traction_donor():
    assert not rules.strafe_ok(['Bbig', 'Bm312'], 0, 0.6)
    assert not rules.strafe_ok(['Bbig', 'Bm312', 'Bm312'], 0, 0.6)          # 65 % mecanum < 70 %
    assert rules.strafe_ok(['Bbig', 'Bm312', 'Bm312', 'Bm312'], 0, 0.6)     # 74 %
    assert mech.speed(Body.row(2, 'Bm312'), strafe=True) > 0
    wet = 0.25
    assert math.degrees(rules.theta_star_mixed(['Bm312'], 0, wet)) == pytest.approx(10.0, abs=0.05)
    assert math.degrees(rules.theta_star_mixed(['Bbig', 'Bm312'], 0, wet)) > 12.0
    assert math.degrees(rules.theta_desc_mixed(['Bm312'], 0, wet)) == pytest.approx(7.15, abs=0.05)
    assert math.degrees(rules.theta_desc_mixed(['Bbig'], 0, wet)) == pytest.approx(15.66, abs=0.05)   # own mu 0.8


def test_r10_strafe_scrub_in_mech():
    b = Body({(0, 0): 'Bbig', (1, 0): 'Bm312'})
    assert mech.speed(b, strafe=True) == 0.0                  # the big wheels would have to slide sideways
    assert mech.speed(b) > 0


def test_r11_stage_law_and_end_cell_lever():
    assert [round(rules.stage_reach(L), 3) for L in (1, 2, 3)] == [0.54, 1.08, 1.62]
    row = {(0, 0): 'Bm312', (1, 0): 'Bm312', (2, 0): 'Bm312'}
    end, mid = Body(row, {(2, 0): ['lifter']}), Body(row, {(1, 0): ['lifter']})
    block = Body({(0, 0): 'Bm312', (1, 0): 'Bm312', (0, 1): 'Bm312', (1, 1): 'Bm312'}, {(1, 1): ['lifter']})
    th = math.radians(15)
    # a 1-wide row keeps only w of lever sideways at any length: end = middle, short of the stroke; widening the
    # base (2x2) lifts 45 kg to the full stroke (widen, don't lengthen)
    assert rules.lift_reach_cf(end, 20.0, th) == rules.lift_reach_cf(mid, 20.0, th) < 0.54 - 1e-9
    assert rules.lift_reach_cf(block, 45.0, th) == pytest.approx(0.54)
    assert rules.totes_cf('Bm312', ['deck'], 8.0) == 2 and rules.totes_cf('Bm312', [], 8.0) == 1


def test_r12_break_even():
    tl, tc, dstar = rules.coalition_vs_latched(10.0, 1.0, 1.0, 2)
    assert dstar == pytest.approx(0.8 / 0.2 * (25.0 / 0.95 - 15.0), rel=1e-9)
    assert tc < tl
    tl, tc, _ = rules.coalition_vs_latched(2 * dstar, 1.0, 1.0, 4)
    assert tl < tc
    assert math.isinf(rules.coalition_vs_latched(10.0, 1.0, 1.0, 2, f=1.0)[2])


def test_r13_limp_swap_rebuild():
    assert rules.v_limp(['Bm312'] * 2, 0, 'coast', 0.05, 60.0, math.radians(10)) == 0.0
    assert rules.swap_beats_limp(10.0, 1.0, 0.0, 300.0)
    assert not rules.swap_beats_limp(30.0, 1.0, 0.95, 60.0)
    assert rules.swap_beats_rebuild(4, 100.0, 0.0)
    assert not rules.swap_beats_rebuild(4, 400.0, 0.0)
