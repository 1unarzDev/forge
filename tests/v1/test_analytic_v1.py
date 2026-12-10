"""The analytic tier evaluated on catalogue v1.  Runs only under FORGE_CATALOG=v1 (tests/test_catalog_v1.py starts
it in a subprocess); in the default v0 session every test here is skipped."""
import os
import math
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG') != 'v1', reason='needs FORGE_CATALOG=v1')

from forge.spec import catalog_v1 as C
from forge.analytic import mech
from forge.analytic.params import P3, PARAMS_V1, MASS, TYPES, TI, INV, inv_vec
from forge.analytic.arm import ArmModel
from forge.analytic.base import BaseSpec, base_props


def test_switch_points_the_tier_at_v1():
    assert P3 is PARAMS_V1 and P3.VERSION == 'v1'
    assert 'caster' in TI and 'pivot' in TI and TYPES[:23][0] == 'core'
    assert MASS == {t: C.masses()[t] for t in TYPES}
    assert INV['small']['caster'] == 1
    assert TYPES[-1] == 'winch' and INV['medium']['winch'] == 1               # A1: the winch has a bill column (appended last)


V1_PINS = {   # thresholds re-derived on v1 (docs/module_catalog.md); a change here is a catalogue change.
    # A2 (S1 recalibration): root faces at the pad centre moved E1 0.177 -> 0.383, the face-limited payload 3.96 -> 3.00
    # and the twin ladder 6.40 -> 4.92 (simulated: 0.389 m, 3.05 kg; the ladder has no simulated value)
    'forearm length where heavy elbow overtakes light [m]': 0.383,
    'face limit payload [kg]': 3.00,
    'single JH arm continuous [kg]': 2.25,
    'twin-JH ladder arm peak [kg]': 4.92,
    'part mass a JL shoulder places at 0.4 m [kg]': 0.42,
    'L-lin + gripper clamp debris mass [kg]': 28.9,
    'boom: sustained payload, 300 mm link + fork [kg]': 5.75,
    'J-H r16: sustained payload, same link [kg]': 2.98,
    'arm attach time, expected [s]': 52.2,
}


def test_worked_example_thresholds_on_v1():
    from forge.analytic.v1_examples import table
    rows = {q: val for _, q, _, val, _ in table()}
    assert {r[0] for r in table()} >= {f'E{i}' for i in range(1, 20)}
    for q, ref in V1_PINS.items():
        assert rows[q] == pytest.approx(ref, rel=0.02), q
    # corrected E5 (rigid-pad clamp is 170 N, not 340 N) and E15 (a blade deck has an 8 mm lip, under the wheel limit)
    assert rows['L-lin + gripper clamp debris mass [kg]'] == pytest.approx(170 / (0.6 * 9.81), rel=0.01)
    assert rows['lip a wheel meets on a blade deck [mm] (2-wheel limit 19)'] < rows['wheel step, 2 wheels + caster (20 % on the caster) [mm]']
    # wheels and tracks overlap once the statics are right (M0 change 2)
    assert rows['wheel step, 4WD 0.20 m wheelbase, CoM mid at 0.10 m [mm]'] > rows['track step, body CoM at 0.15 m [mm]'] - 5
    assert rows['track step, bare pair, CoM mid at 0.075 m [mm]'] < 90


def test_light_joint_uses_the_vendor_rating():
    cap = lambda rating: float(ArmModel(['JLb', 'B300'], 'G', 'F').fk().cap(0, -1, rating)[0])
    s = ArmModel(['JLb', 'B300'], 'NONE', 'F').fk()
    assert s.lim_ct[s.kind == 1][0] == pytest.approx(2.12) and s.lim_pk[s.kind == 1][0] == pytest.approx(6.87)
    assert cap('ct') == 0.0 and cap('pk') > 0.0      # cannot hold a gripper on a 300 mm link for long; can move it


def test_boom_is_admitted_and_face_limited():
    a = ArmModel(['BOOM', 'B300'], 'FK', 'F')
    assert a.bill[TI['lin']] == 1 and a.bill[TI['pivot']] == 3 and a.bill[TI['hubH']] == 1
    s = a.fk()
    hinge = s.lim_pk[s.kind == 1][0]
    assert hinge == pytest.approx(P3.BOOM_F * P3.BOOM_A) == pytest.approx(40.0)
    lo, hi = (math.degrees(x) for x in P3.boom_range())      # A2: one-sided sweep of the perpendicular strut (S1: 44 deg)
    assert lo == 0.0 and hi == pytest.approx(45.0, abs=0.01)
    th = np.degrees(a.grid['th'].ravel())
    assert th.min() >= lo - 1e-3 and th.max() <= hi + 1e-3 and len(th) >= 5
    boom = float(s.cap(0, -1, 'ct')[0]); jh = float(ArmModel(['JH16', 'B300'], 'FK', 'F').fk().cap(0, -1, 'ct')[0])
    assert boom > 1.5 * jh                           # sustained lift: the boom beats a heavy joint ...
    M = s.moments(0, -20.0)
    sj = ArmModel(['JH16', 'B300'], 'FK', 'F').fk()
    assert float(s.tmove(M)[0]) > 5 * float(sj.tmove(sj.moments(0, -20.0))[0])   # ... slowly
    strong = float(ArmModel(['BOOM', 'B300'], 'FK', 'F', P3.scaled(BOOM_F=667 / 400)).fk().cap(0, -1, 'ct')[0])
    assert strong == pytest.approx(boom, rel=0.35) and strong >= boom     # more strut force: the hub face binds


def test_bases_carry_a_caster_and_sit_on_the_datum():
    w2 = base_props(BaseSpec('W2', 1, 0))
    assert w2['bill'][TI['caster']] == 1 and w2['caster_x'] == pytest.approx(0.20)
    w4 = base_props(BaseSpec('W4h', 1, 0)); t2 = base_props(BaseSpec('T2', 1, 0))
    assert w4['bill'][TI['caster']] == 0 and t2['bill'][TI['caster']] == 0 and w4['wheelbase'] == pytest.approx(0.20)
    xs = sorted(x for _, x, _ in w4['masses'])
    assert xs[0] == pytest.approx(-0.20)             # the axle hub is behind the first pack
    assert w2['thrust_ct'] == pytest.approx(2 * 1.46 / 0.075) and w2['thrust'] == pytest.approx(2 * 7.3 / 0.075)
    arm = ArmModel(['B300'], 'NONE', 'F').fk()
    assert float(arm.kz[0, 0]) == pytest.approx(C.DATUM)


def test_face_mass_sweep_changes_masses_only():
    P = P3.scaled(FACE_M=100 / 130)
    assert P.mass('hubH') == pytest.approx(0.20 + 6 * 0.100) and P.CONN_M == P3.CONN_M
    light = float(ArmModel(['JH16', 'B300'], 'G', 'F', P).fk().cap(0, -1)[0])
    assert light > float(ArmModel(['JH16', 'B300'], 'G', 'F').fk().cap(0, -1)[0])


