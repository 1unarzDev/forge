"""A2: the analytic tier recalibrated against the S1 simulator (D0022, D0023; docs/experiments/S1/calibration.csv).
Runs only under FORGE_CATALOG=v1.  Simulated values quoted here are copied from calibration.csv and the critic."""
import os
import math
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG') != 'v1', reason='needs FORGE_CATALOG=v1')

from forge.analytic import mech
from forge.analytic.params import P3, PARAMS_V0, STEP_POINT, INV
from forge.analytic.arm import ArmModel
from forge.analytic.base import BaseSpec, base_props
from forge.analytic.v1_examples import table

g = P3.g
U = P3.uncalibrated()
ROWS = {q: v for _, q, _, v, _ in table()} if P3.FACE_AT_PAD else {}       # P3 is the catalogue actually loaded
pay = lambda codes, tool, P, rating='pk': float(ArmModel(codes, tool, 'F', P).fk().cap(0, -1, rating)[0]) / P.g


def test_switches():
    assert P3.FACE_AT_PAD and P3.JH_SPRING == 170.0 and P3.TRI_SUPPORT and P3.LIN_SIDE_AT_BEARING and P3.BOOM_LOOP
    assert not (U.FACE_AT_PAD or U.JH_SPRING or U.TRI_SUPPORT or U.LIN_SIDE_AT_BEARING or U.BOOM_LOOP) and U.STEP_K_T == 1.0
    assert not (PARAMS_V0.FACE_AT_PAD or PARAMS_V0.JH_SPRING or PARAMS_V0.TRI_SUPPORT or PARAMS_V0.BOOM_LOOP)   # v0 untouched
    assert (P3.STEP_K_W, P3.STEP_K_T) == (mech.STEP_CRAWL['wheel'][1], mech.STEP_CRAWL['track'][1]) == (STEP_POINT['wheel'], STEP_POINT['track'])
    assert U.mass_table == P3.mass_table


def test_root_face_at_the_pad_centre_reproduces_the_simulator():
    # (a) face-limited peaks: simulated 3.047 kg, 46.35 N, 3.739 kg; the axis convention gave 3.96, 65.2, 5.02
    assert pay(['JH16', 'B300'], 'G', P3) == pytest.approx(3.047, rel=0.03)
    assert pay(['JH16', 'B200'], 'FK', P3) * g == pytest.approx(46.35, rel=0.03)
    assert pay(['JH16', 'B300'], 'FK', P3) == pytest.approx(3.739, rel=0.03)
    assert pay(['JH16', 'B300'], 'G', U) == pytest.approx(3.96, rel=0.01)
    assert ROWS['forearm length where heavy elbow overtakes light [m]'] == pytest.approx(0.3894, rel=0.03)
    # joint-limited values do not move (they agreed already)
    for codes, tool in ((['JH16', 'B300'], 'G'), (['JH16', 'B200'], 'FK'), (['JLb', 'B200'], 'NONE')):
        assert pay(codes, tool, P3, 'ct') == pytest.approx(pay(codes, tool, U, 'ct'), abs=1e-9)
    # the pad is JH_HALF nearer the base and the face never gains from the change
    s = ArmModel(['JH16', 'B300'], 'G', 'F', P3).fk(); s0 = ArmModel(['JH16', 'B300'], 'G', 'F', U).fk()
    assert (s.kind == 0).sum() == (s0.kind == 0).sum() + 1 and float(s.kx[0, 0]) == pytest.approx(0.05)
    assert float(s.kx[0, s.kind == 1][0]) - float(s.kx[0, 0]) == pytest.approx(P3.JH_HALF)
    for codes in (['JH16', 'B300'], ['JLb', 'B200'], ['B300', 'JH9', 'B200'], ['TWh', 'LAD']):
        assert pay(codes, 'G', P3) <= pay(codes, 'G', U) + 1e-9


def test_narrow_base_tipping_sag_and_triangle():
    # (c) simulated 0.726 kg where the P3 convention gives 1 kg
    full, rigid, edge = (ROWS[f'side payload at that reach: {k} [kg]'] for k in ('triangle edge + J-H sag', 'triangle edge, rigid joint', '0.10 m edge, J-H sag'))
    assert full < rigid and full == pytest.approx(0.726, rel=0.25) and abs(full - 0.726) < abs(1.0 - 0.726)
    lo, hi = mech.BANDS['narrow_tip']
    assert lo <= 0.726 / full <= hi
    # sag: the overturning moment of a loaded arm grows, never shrinks, and only J-H joints have the spring
    for codes in (['JH16', 'B300'], ['JH16', 'B400', 'JLb', 'B200'], ['TWh', 'B300']):
        s, s0 = ArmModel(codes, 'G', 'F', P3).fk(), ArmModel(codes, 'G', 'F', P3.scaled(JH_SPRING=0.0)).fk()
        O = [float(s.overturn(0.10, 0.0, -m * g)[0]) for m in (0.0, 1.0, 2.0)]
        O0 = [float(s0.overturn(0.10, 0.0, -m * g)[0]) for m in (0.0, 1.0, 2.0)]
        assert all(a >= b - 1e-12 for a, b in zip(O, O0)) and O[0] < O[1] < O[2]
    th = np.array([[-math.pi / 3]])
    s = ArmModel(['JH16', 'B400'], 'G', 'T', P3).fk(th); s0 = ArmModel(['JH16', 'B400'], 'G', 'T', U).fk(th)
    assert float(s.overturn(0.10, 0.0, -20.0)[0]) > float(s0.overturn(0.10, 0.0, -20.0)[0])     # raised arm: reach grows
    s = ArmModel(['JLb', 'B200'], 'G', 'F', P3).fk(); s0 = ArmModel(['JLb', 'B200'], 'G', 'F', U).fk()
    assert float(s.overturn(0.10, 0.0, -5.0)[0]) == pytest.approx(float(s0.overturn(0.10, 0.0, -5.0)[0]))
    # triangle: the side-tip resistance of a 2-wheel + caster base falls; other bases keep the rectangle
    assert base_props(BaseSpec('W2', 1, 0), P3)['bs'] < base_props(BaseSpec('W2', 1, 0), U)['bs'] == 0.10
    assert base_props(BaseSpec('W4h', 1, 0), P3)['bs'] == base_props(BaseSpec('T2', 1, 0), P3)['bs'] == 0.10
    assert base_props(BaseSpec('W2', 2, 0, 1), P3)['bs'] < base_props(BaseSpec('W2', 1, 0), P3)['bs'] * 1.5


def test_geometry_constants():
    # (e) jack: lever from the rod bearing (simulated 3.82 deg); winch jib from the body (21.94 N m); boom loop
    assert mech.jack_lever(P3) == pytest.approx(0.18) and mech.jack_lever(U) == pytest.approx(0.40)
    assert ROWS['jack tilt at which side moment binds [deg]'] == pytest.approx(3.821, rel=0.01)
    assert ROWS['root face moment, 5 kg under a 0.3 m jib [N m]'] == pytest.approx(21.94, rel=0.02)
    assert ROWS['boom sweep [deg]'] == pytest.approx(44.23, rel=0.03)
    assert ROWS['boom: time to raise 2 kg by 25 deg [s]'] == pytest.approx(5.92, rel=0.08)
    assert ROWS['boom: sustained payload, 300 mm link + fork [kg]'] == pytest.approx(5.63, rel=0.03)
    assert P3.boom()[0] == U.boom()[0] and P3.boom()[2] < U.boom()[2]
