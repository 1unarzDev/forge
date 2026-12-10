"""Physical monotonicity of the arm statics.
Tests of the quarantined forge.analytic.library / tasks (body enumeration, task families) were removed in the 2026-12 consolidation."""
import os
import numpy as np
import pytest
from forge.analytic.params import P3
from forge.analytic.arm import ArmModel


def test_payload_monotone_in_strength_and_reach():
    cap = lambda r, L: float(ArmModel([('JH', r), ('B', L)], 'G', 'F').fk().cap(0, -1)[0])
    assert cap(16, 0.3) >= cap(9, 0.3) >= cap(3, 0.3)
    assert cap(9, 0.2) > cap(9, 0.3) > cap(9, 0.4)


def test_wrist_is_the_weak_link_when_proximal():
    distal = float(ArmModel(['JH16', 'B400', 'KW'], 'G', 'F').fk().cap(0, -1)[0])
    proximal = float(ArmModel(['JH16', 'KW', 'B400'], 'G', 'F').fk().cap(0, -1)[0])
    assert proximal < distal


@pytest.mark.skipif(os.environ.get('FORGE_CATALOG') == 'v1',
                    reason='v0 reference body: on v1 a J-L shoulder with a 300 mm link and gripper holds nothing at its '
                           'continuous rating, so the strict ordering is 0 > 0 (v1 scaling is pinned in tests/v1)')
def test_assumed_values_scale_the_right_limits():
    a = ArmModel(['JH16', 'B300'], 'G', 'F', P3.scaled(CONN_M=0.7))
    assert float(a.fk().cap(0, -1)[0]) < float(ArmModel(['JH16', 'B300'], 'G', 'F').fk().cap(0, -1)[0])
    j = lambda P: float(ArmModel(['JLb', 'B300'], 'G', 'F', P).fk().cap(0, -1, 'ct')[0])
    assert j(P3.scaled(JL_CT=1.3)) > j(P3) > j(P3.scaled(JL_CT=0.7))


