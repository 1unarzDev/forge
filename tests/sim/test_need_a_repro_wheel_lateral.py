"""Wheel sliding sideways meets its declared friction (was the T17 reproducer; amendment A3 of
docs/experiments/S3E/NEED_PROBES.md).  Four torque-off wheels (W4 layout, 7.9 kg) on undeclared ground, a sideways
force of 1.5 mu N shared at the wheels with its line of action through the sled's centre of mass: Coulomb says the
sled slides 1/2 (F - mu N)/M t^2 in t.

History: with the shares acting through the wheel centroid, 23.1 mm from the centre of mass, the load had a 2.4 N m
yaw moment; the sled yawed about 80 deg and the torque-off wheels rolled, which read as +40 % / +53 % slide (SIM-F
diagnosis, sim-f 39f2117, SIMF.md 6d).  It was not a friction defect."""
import pytest
from forge.sim import spec as S
import test_need_a_types as R


@pytest.fixture(autouse=True)
def _catalogue_v1(monkeypatch):
    monkeypatch.setattr(S, 'DEFAULT', 'v1')


@pytest.mark.parametrize('term', ('wheelO', 'wheel'))
def test_wheel_sliding_sideways_meets_its_declared_friction(term):
    s = R.shear_case(term, 1, 1.5, T=1.0, through_com=True)
    want = 0.5 * (s['F'] - s['mu'] * s['N']) / s['M']
    assert s['dx'] == pytest.approx(want, rel=0.15), (s, want)
