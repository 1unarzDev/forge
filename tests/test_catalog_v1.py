"""Loader and consistency tests of the machine-readable catalogue v1 (forge/spec/catalog_v1.py), and of the
analytic parameter object built from it.  The catalogue is pure data, so these run whatever FORGE_CATALOG is; the
analytic tier evaluated ON v1 is tested in tests/v1/, which the last test here runs in a v1 subprocess."""
import dataclasses
import math
import os
import subprocess
import sys
import numpy as np
import pytest
from forge.spec import catalog_v1 as C
from forge.analytic import mech
from forge.analytic.params import PARAMS_V0, PARAMS_V1, Params

CAT = C.CATALOG
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_loads_frozen_and_hashable():
    assert CAT.version == 'v1' and isinstance(hash(CAT), int)
    with pytest.raises(dataclasses.FrozenInstanceError):
        CAT.dock.bending = 30.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        CAT.variant('core').mass = 0.0


def test_families_and_variants_are_consistent():
    assert 8 <= len(CAT.families) <= 14
    keys = [v.key for v in CAT.variants]
    assert len(keys) == len(set(keys))
    in_family = [k for f in CAT.families for k in f.variants]
    assert sorted(in_family) == sorted(keys)
    for f in CAT.families:
        assert f.purpose and f.wins and f.trap and f.prov
        assert all(st in ('sourced', 'assumed', 'derived') for _, st, _ in f.prov)
        assert all(CAT.variant(k).family == f.key for k in f.variants)
    for name in ('caster', 'pivot', 'winch', 'blade'):
        assert name in keys


def test_every_variant_has_geometry_mass_com_inertia_ports():
    for v in CAT.variants:
        assert v.mass == pytest.approx(v.content + v.n_faces * C.FACE_M + v.n_blanks * C.BLANK_M, abs=1e-4)
        assert v.mass > 0 and v.content > 0 and len(v.envelope) == 3 and len(v.com) == 3
        assert all(i > 0 for i in v.inertia) and len(v.inertia) == 3
        assert all(abs(c) <= e / 2 + 1e-9 for c, e in zip(v.com, v.envelope))
        assert v.n_faces >= 1
        for p in v.ports:
            assert math.isclose(sum(x * x for x in p.out), 1.0) and p.kind in ('F100', 'blank')
            assert p.part <= len(v.act)
        for n, val, unit, status in v.limits:
            assert status in ('sourced', 'assumed', 'derived')


def test_face_mass_matches_real_coupler_ratios():
    """25 N m at the strength-to-mass ratios of ATI QC-11 (20.3 N m, 0.245 kg coupled) and HOTDOCK (300 N m,
    2.56 kg per pair) needs 107-151 g per face (M0 s1)."""
    lo, hi = 25 / (300 / 2.56) / 2, 25 / (20.3 / 0.245) / 2
    assert lo <= CAT.dock.face_mass <= hi
    faces = sum(C.n_faces()[t] * n for t, n in CAT.inventory('medium').items())
    total = sum(C.masses()[t] * n for t, n in CAT.inventory('medium').items())
    assert 0.25 < faces * C.FACE_M / total < 0.45


def test_one_port_parts_have_a_handling_blank():
    for v in CAT.variants:
        if v.n_faces == 1:
            assert v.n_blanks >= 1, v.key
        assert all(p.kind == 'F100' for p in v.ports) or v.n_faces == 1


def test_single_ground_datum():
    d = CAT.dock
    assert d.datum == C.DATUM == 0.100 and d.rack_heights == (0.100, 0.200) == CAT.assembly.rail_plates
    w = CAT.variant('wheel')
    assert w.limit('radius') + w.limit('axle_below_port') == pytest.approx(d.datum)
    assert w.ports[0].pos[2] == pytest.approx(d.datum - w.limit('radius'))
    assert CAT.variant('track').limit('nose_axle_height') == d.datum
    assert CAT.variant('track').limit('belly_clearance') > 0
    for k in ('foot', 'caster'):
        assert CAT.variant(k).limit('contact_below_port') == d.datum
    assert PARAMS_V1.CORE_Z == d.datum and PARAMS_V1.RACK_Z == d.rack_heights


def test_actuation_curves():
    jl = CAT.variant('JLb').act[0]
    assert jl.cont == pytest.approx(0.2 * jl.peak) == pytest.approx(2.12)           # vendor rating
    assert jl.cont < jl.duty20 < jl.peak and jl.duty20 == pytest.approx(C.thermal_duty(2.12, 20, C.TAU_TH), abs=0.01)
    jh = CAT.variant('JH16').act[0]
    assert (jh.peak, jh.cont) == (38.0, 16.0) and jh.duty20 == jh.peak               # 16 N m holds 20 s at 38
    lin = CAT.variant('lin').act[0]
    assert lin.speed(0.0) == pytest.approx(0.0094) and lin.speed(667.0) == pytest.approx(0.0070)
    assert lin.speed(700.0) == 0.0 and not lin.backdrivable
    assert all(lin.speed(a) >= lin.speed(b) for a, b in zip(range(0, 600, 50), range(50, 650, 50)))
    lv = CAT.variant('lin')
    assert lv.envelope[0] == 0.300 and lv.envelope[0] + lin.hi == pytest.approx(0.400)
    assert lv.limit('body_part_mass') + lv.limit('rod_part_mass') == pytest.approx(lv.mass)
    w = CAT.variant('winch').act[0]
    assert w.peak == pytest.approx(365.0) and w.cont == pytest.approx(73.0) and w.w0 == pytest.approx(0.111, abs=1e-3)
    assert CAT.variant('JH16').envelope == (0.2, 0.1, 0.1)                           # the X8 body is 110 mm long


def test_dock_spec_latch_cannot_do_free_work():
    d = CAT.dock
    assert d.drawin_work == pytest.approx(0.21) and d.drawin_work < d.e_actuation
    assert d.drawin_force < 0.1 * d.axial and d.seated_tol < d.tol_lateral / 5
    assert d.t_capture + d.t_drawin == pytest.approx(2.0)
    assert d.combined_ok(0, 24.9, 0) and not d.combined_ok(0, 20, 5) and not d.combined_ok(0, 0, 0, shear=401)
    assert d.strength_spread == 0.0 and CAT.variance.face_strength == 0.0 and CAT.variance.latch_wear == 0.0
    assert 0 < d.release_max_util < 1 and 0.02 <= d.break_filter_s <= 0.05


def test_assembly_times_are_expected_values_with_retries():
    a = CAT.assembly
    assert a.t_arm_attach == pytest.approx((13 + 8) / 0.9 + (18 + 8) / 0.9) == pytest.approx(52.2, abs=0.05)
    assert a.t_drive_dock == pytest.approx(15.56, abs=0.01) and a.t_detach == 5.0
    assert mech.assembly_times(PARAMS_V1)['attach'] == pytest.approx(a.t_arm_attach)
    assert mech.assembly_times(PARAMS_V0)['attach'] == pytest.approx(31.0)
    assert set(a.table()) >= {'arm_attach', 'drive_dock', 'detach', 'stow', 'rail_park', 'helper_arm_dock'}


def test_inventories():
    names = [n for n, _ in CAT.inventories]
    assert names == ['small', 'medium', 'large']
    keys = {v.key for v in CAT.variants}
    size = {}
    for n in names:
        inv = CAT.inventory(n)
        assert set(inv) <= keys and all(c >= 1 for c in inv.values())
        size[n] = sum(inv.values())
    assert size['small'] < size['medium'] < size['large'] and size['small'] == 13
    assert CAT.inventory('small')['caster'] == 1 and CAT.inventory('medium')['pivot'] == 3
    for t, reason in CAT.scarce:
        assert t in keys and reason
        assert CAT.inventory('medium').get(t, 0) <= 2


def test_assumed_values_have_ranges_and_map_to_params():
    names = {f.name for f in dataclasses.fields(Params)}
    for a in CAT.assumed:
        assert a.lo <= a.nominal <= a.hi and a.moves
        assert a.field == '' or a.field in names


def test_analytic_params_come_from_the_catalogue_and_v0_is_untouched():
    f = C.analytic_fields()
    for k, v in f.items():
        assert getattr(PARAMS_V1, k) == v
    assert PARAMS_V1.mass_table == {t: m for t, m in C.masses().items() if t in PARAMS_V1.mass_table}
    assert PARAMS_V1.CONN_M == CAT.dock.bending and PARAMS_V1.JL_CT == 2.12 and PARAMS_V1.T_ARM_ATTACH > 50
    assert (PARAMS_V0.mass('core'), PARAMS_V0.JL_CT, PARAMS_V0.T_ARM_ATTACH, PARAMS_V0.CORE_Z) == (0.70, 3.5, 31.0, 0.15)
    assert PARAMS_V0.VERSION == 'v0' and PARAMS_V1.VERSION == 'v1'
    P = PARAMS_V1.scaled(FACE_M=150 / 130)
    assert P.mass('core') == pytest.approx(C.masses(0.150)['core']) and P.beam_m(0.3) == pytest.approx(0.39)


def test_step_statics_reproduce_the_review_numbers():
    """M0 r3: tracks 71 / 46 / 34 mm by the CoM-over-edge criterion; 4WD rear phase about 48 mm (r 75, mu 0.9,
    0.30 m wheelbase); a pad foot as third contact stalls a 2-wheel base, a caster does not."""
    for (lc, c), ref in (((0.15, 0.05), 71), ((0.15, 0.10), 46), ((0.15, 0.15), 34), ((0.25, 0.10), 107)):
        assert 1000 * float(mech.step_track(lc, c, 1.0, np.inf)) == pytest.approx(ref, abs=1.0)
    assert 1000 * float(mech.step_4wd(0.075, 0.9, 0.30, 0.15, 0.075)) == pytest.approx(48, abs=3.0)
    assert 1000 * float(mech.step_4wd(0.075, 0.6, 0.30, 0.15, 0.075)) == pytest.approx(29, abs=3.0)
    h = [float(mech.step_4wd(0.075, 0.9, 0.20, 0.10, c)) for c in (0.08, 0.12, 0.16, 0.20)]
    assert all(a >= b for a, b in zip(h, h[1:]))                       # a higher CoM never climbs more
    assert float(mech.step_2wd(0.075, 0.9, 0.2, 0.04)) == pytest.approx(mech.wheel_step(0.075, 0.9))
    assert float(mech.step_2wd(0.075, 0.9, 0.5, 0.04)) < float(mech.step_2wd(0.075, 0.9, 0.2, 0.04))
    mu_foot, mu_roll, f = 1.0, CAT.variant('caster').limit('mu_roll'), 0.5
    assert 0.9 * (1 - f) - mu_foot * f < 0 < 0.9 * (1 - f) - mu_roll * f


def test_analytic_tier_on_v1_in_a_subprocess():
    """The catalogue version is chosen at import (FORGE_CATALOG), so the v1 evaluator tests run in their own process."""
    env = dict(os.environ, FORGE_CATALOG='v1', OMP_NUM_THREADS='2')
    r = subprocess.run([sys.executable, '-m', 'pytest', os.path.join(ROOT, 'tests', 'v1'), '-q', '-x', '-p', 'no:cacheprovider'],
                       cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    assert ' passed' in r.stdout and 'skipped' not in r.stdout.splitlines()[-1]
