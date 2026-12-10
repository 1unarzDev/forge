"""A1: the winch as a line tool, task families F12 (hoist on a line) and F13 (shuttle run), and the typed-dock
ablation, on catalogue v1.  Runs only under FORGE_CATALOG=v1 (see tests/test_catalog_v1.py).
The T0 numbers quoted here are those of docs/experiments/T0/flips_out.txt.
Tests of the quarantined forge.analytic.library / tasks (body enumeration, task families) were removed in the 2026-12 consolidation."""
import os
import math
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG') != 'v1', reason='needs FORGE_CATALOG=v1')

from forge.spec import catalog_v1 as C
from forge.analytic import mech, winch, dock
from forge.analytic.params import P3, PARAMS_V0, TYPES, TI, INV, inv_vec, pad_bill
from forge.analytic.arm import ArmModel
from forge.analytic.base import BaseSpec, base_props
from forge.analytic.alloc import fit

g = P3.g


# ---------------------------------------------------------------------------------------------- grammar
def test_winch_column_and_catalogue_values():
    w = C.CATALOG.variant('winch')
    assert TYPES[-1] == 'winch' and P3.mass('winch') == w.mass
    assert (P3.WINCH_PK, P3.WINCH_CT, P3.WINCH_V0, P3.WINCH_LINE, P3.WINCH_BREAK) == (
        w.act[0].peak, w.act[0].cont, w.act[0].w0, w.limit('line_length'), w.limit('line_break'))
    assert not winch.has_winch(PARAMS_V0) and winch.has_winch(P3)
    old = np.ones((3, len(TYPES) - 1), np.int8)
    assert pad_bill(old).shape == (3, len(TYPES)) and (pad_bill(old)[:, -1] == 0).all()
    cols = dict(bill=old, t=np.ones(3, np.float32), a=np.zeros(3, int), b=np.zeros(3, int))
    assert len(fit(cols, np.full(len(TYPES), 2))['t']) == 3


# ---------------------------------------------------------------------------------------------- line statics
def test_thermal_line_reproduces_t0_flip_3():
    assert P3.WINCH_CT / g == pytest.approx(7.4, abs=0.05)
    assert 1000 * float(winch.line_speed(7.4 * g)) == pytest.approx(89, abs=1) and 1000 * float(winch.line_speed(5 * g)) == pytest.approx(96, abs=1)
    for m, t, d in ((10, 161, 13.10), (15, 57, 3.74), (24, 20, 0.80)):
        ta = float(winch.allowed_time(m * g))
        assert ta == pytest.approx(t, abs=1.0) and ta * float(winch.line_speed(m * g)) == pytest.approx(d, abs=0.03)
    assert math.isinf(float(winch.allowed_time(7.0 * g)))
    h = winch.hoist(15, 1.5, tackle=True)                             # 2:1: 74 N, 44 mm/s, 1.5 m of the 3 m line
    assert h['ok'] and h['T'] == pytest.approx(73.6, abs=0.1) and 1000 * h['v'] == pytest.approx(44, abs=1)
    assert winch.hoist(15, 1.6, tackle=True)['why'] == 'line too short'
    assert winch.hoist(24, 1.2)['why'] == 'thermal limit' and winch.hoist(24, 0.75)['ok']      # T0 must-fail
    assert winch.hoist(40, 0.1)['why'] == 'beyond stall' and winch.hoist(2, 3.1)['why'] == 'line too short'


def test_line_rules_are_monotone():
    T = np.linspace(1, 400, 80)
    v, ta = winch.line_speed(T), winch.allowed_time(T)
    assert (v[1:] <= v[:-1]).all() and (ta[1:] <= ta[:-1]).all()
    for tackle in (False, True):
        tr = [winch.max_travel(m, tackle=tackle) for m in np.linspace(0.5, 40, 60)]
        assert all(a >= b - 1e-12 for a, b in zip(tr, tr[1:]))
        ok = [[winch.hoist(m, d, tackle=tackle)['ok'] for d in np.linspace(0.1, 3.2, 20)] for m in np.linspace(1, 40, 30)]
        ok = np.array(ok)
        assert (ok[1:] <= ok[:-1]).all() and (ok[:, 1:] <= ok[:, :-1]).all()          # heavier or further never helps
    assert winch.tackle_force(100.0) == pytest.approx(50.0)
    assert 50.0 < winch.tackle_force(100.0, 0.15) < 100.0 and winch.tackle_force(100.0, 0.15, raising=False) < 50.0
    assert winch.capstan(0.0, 2.0) == 1.0 and winch.capstan(0.15, 2.0) > winch.capstan(0.15, 1.0) > 1.0
    assert winch.swing_factor(0) == 1.0 and winch.swing_factor(15) == pytest.approx(1.068, abs=0.001)


def test_jib_root_moment_reproduces_t0_flip_2_and_differs_at_body_level():
    # T0's hand arithmetic: 0.35 kg jib, winch at the root, 20 N m working moment
    for x, m in ((0.2, 10.0), (0.3, 6.6), (0.5, 3.9)):
        assert winch.jib_payload(x, work=0.8, jib_m=0.35) == pytest.approx(m, abs=0.05)
    assert 5 * g * 0.3 + P3.beam_m(0.3) * g * 0.15 + P3.mass('hook') * g * 0.3 == pytest.approx(15.9, abs=0.05)   # E18
    # body level: the winch and hook hang at the tip and the fairlead is 0.10 m beyond the jib's tip face
    def cap(codes):
        s = ArmModel(codes, 'WNH', 'F').fk()
        return float(s.cap(0, -1)[0]) / g, float(s.tipx[0]) - 0.05
    c2, c3, c4 = cap(['B200']), cap(['B300']), cap(['B400'])
    assert c2[1] == pytest.approx(0.30) and c4[1] == pytest.approx(0.50)
    assert c2[0] > c3[0] > c4[0]                                      # reach costs payload
    assert c2[0] == pytest.approx(7.7, abs=0.1) and c4[0] == pytest.approx(4.2, abs=0.1)
    # mount-face moment: a winch on a core port holds about 25 kg on its own face (25 N m over the 0.10 m cube)
    assert cap([])[0] == pytest.approx(25.0, abs=0.3)


# ---------------------------------------------------------------------------------------------- skid turn
def test_skid_turn_rules():
    need, ratio = mech.skid_turn_t0(0.20, 0.18)
    assert need == pytest.approx(0.25) and ratio == pytest.approx(1.11, abs=0.005)       # T0 flip 2
    B4 = base_props(BaseSpec('W4h', 1, 0))['m']
    assert B4 == pytest.approx(5.88, abs=0.01)
    assert [round(need * (B4 + mp) * g) for mp in (0, 3, 8, 15)] == [14, 22, 34, 51]
    F, lever, _ = mech.skid_turn(100.0, 0.9, 0.20, 0.18)
    assert F == pytest.approx(0.9 * 25 * 0.20 / math.hypot(0.20, 0.18)) and F < need * 100.0   # sliding contacts: less thrust
    assert lever > 0.18 / 2                                           # and a slower turn than a spin about the axle
    assert mech.skid_turn(100.0, 0.9, 0.30, 0.18)[0] > F > mech.skid_turn(100.0, 0.5, 0.20, 0.18)[0]


# ---------------------------------------------------------------------------------------------- typed dock
