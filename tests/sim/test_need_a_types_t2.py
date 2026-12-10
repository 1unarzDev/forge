"""NEED row 3, T2 variant (amendment A2 of docs/experiments/S3E/NEED_PROBES.md, coordinator request 12-03): the ground
terminal hold / slide checks of test_need_a_types.py at tier T2 (0.5 ms, impratio 100), lines unchanged, so the gate
shows whether the T1 creep is T1-only.  Same scenes, same lines; only the options differ."""
import pytest
from forge.sim import spec as S
from forge.sim.compile import T2
import test_need_a_types as R


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


def _check(term, axis, floor_mu=None, through_com=False):
    h = R.shear_case(term, axis, R.HOLD_K, floor_mu, T=5.0, opts=T2, through_com=through_com)
    assert h['unsanctioned'] == 0
    assert abs(h['dx']) * 60.0 / h['T'] <= R.DRIFT, h
    s = R.shear_case(term, axis, R.SLIDE_K, floor_mu, T=1.0, opts=T2, through_com=through_com)
    assert s['unsanctioned'] == 0
    want = 0.5 * (s['F'] - s['mu'] * s['N']) / s['M'] * s['T'] ** 2
    assert s['dx'] == pytest.approx(want, rel=R.SLIDE_BAND), (s, want)


@pytest.mark.parametrize('axis', (0, 1))
def test_foot_holds_below_and_slides_above_its_friction_t2(axis):
    """R3-e at T2."""
    _check('foot', axis)


def test_foot_on_a_slipperier_floor_takes_the_floor_friction_t2():
    """R3-e' at T2."""
    _check('foot', 0, floor_mu=0.4)


def test_omni_wheel_across_its_axle_is_plain_sliding_friction_t2():
    """R3-f at T2 (the omni-roller limitation stands either way)."""
    _check('wheelO', 1, through_com=True)                    # amendment A3
