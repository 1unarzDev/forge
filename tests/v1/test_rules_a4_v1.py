"""A4: rule-set names and the rules-v2 candidate switches.  Runs only under FORGE_CATALOG=v1.
The plan-file tests on small libraries (quarantined forge.analytic.library) were removed in the 2026-12 consolidation;
tests/test_alloc_v2.py::test_plans_go_through_planset covers PlanSet on a stub library."""
import os
import pickle
import dataclasses
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG') != 'v1', reason='needs FORGE_CATALOG=v1')

from forge.analytic.params import P3, PARAMS_V1, RULE_CORRECTIONS, V2C, T_PARK_SIM, T_TRANSIT_SIM
from forge.analytic.base import BaseSpec, base_props, TYRE_RIM
from forge.analytic import assembly, plans
from forge.analytic.plans import PlanSet, VersionMismatch, LegacyPlanFile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPECS = [(('JH16',), 'F', 'NONE'), (('JH16', 'B300'), 'F', 'G'), (('JLb', 'B300'), 'F', 'FT'), (('JH9', 'LIN'), 'F', 'NONE'),
         (('B300', 'JH16'), 'T', 'G'), (('JH16', 'LIN'), 'F', 'NONE')]
V1 = PARAMS_V1.rules('v1')


# ------------------------------------------------------------------------------------------- the indexing offset
def test_default_rules_are_v1_and_named():
    assert os.environ.get('FORGE_RULES') or (P3 == PARAMS_V1 and P3.RULES == 'v1')
    assert V1 == PARAMS_V1 and plans.rules_name(V1) == 'v1'
    assert plans.rules_name(V1.pre_a3()) == 'custom' and plans.rules_name(PARAMS_V1.rules('v2c')) == 'v2c'
    assert V1.rules_sha() != PARAMS_V1.rules('v2c').rules_sha() != V1.pre_a3().rules_sha()


# ------------------------------------------------------------------------------------------- rules-v2 candidate
def test_rule_set_names():
    v2 = PARAMS_V1.rules('v2c')
    assert v2 == PARAMS_V1.rules('v1+' + '+'.join(V2C)).__class__(**{**dataclasses.asdict(PARAMS_V1.rules('v1+' + '+'.join(V2C))), 'RULES': 'v2c'})
    assert (v2.BASE_STEP_STAB, v2.FOOT_SUPPORT, v2.SIDE_RIM) == ('best', True, True)
    assert v2.T_DETACH == T_PARK_SIM == v2.T_PARK and V1.T_DETACH == 5.0
    assert v2.T_ARM_ATTACH == pytest.approx(V1.T_ARM_ATTACH + T_TRANSIT_SIM) and v2.T_HELP == pytest.approx(V1.T_HELP + T_TRANSIT_SIM)
    assert (v2.T_PICK, v2.T_STOW, v2.T_DRIVE_DOCK) == (V1.T_PICK, V1.T_STOW, V1.T_DRIVE_DOCK)
    one = PARAMS_V1.rules('v1+park')
    assert one.T_DETACH == T_PARK_SIM and one.T_ARM_ATTACH == V1.T_ARM_ATTACH and not one.BASE_STEP_STAB
    assert set(V2C) <= set(RULE_CORRECTIONS)
    for bad in ('v2', 'v1+', 'v1+nonsense', 'v3c'):
        with pytest.raises(ValueError):
            PARAMS_V1.rules(bad)


def test_side_rim_moves_only_the_four_wheel_side_edge():
    R = PARAMS_V1.rules('v1+rim')
    for d in ('W2', 'W4h', 'W4b', 'T2'):
        a, b = base_props(BaseSpec(d), V1), base_props(BaseSpec(d), R)
        assert (a['bf'], a['br'], a['m'], a['Sx']) == (b['bf'], b['br'], b['m'], b['Sx'])
        assert b['bs'] == (pytest.approx(TYRE_RIM) if d.startswith('W4') else pytest.approx(a['bs']))
    assert base_props(BaseSpec('W4h'), V1)['bs'] == 0.10


