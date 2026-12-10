"""A3: tipping edges at the ground contacts, caster LIFO and the latch draw-in seating rule, against the AS1 simulator
results (docs/experiments/AS1).  Runs only under FORGE_CATALOG=v1.
Tests of the quarantined forge.analytic.library / tasks (body enumeration, task families) were removed in the 2026-12 consolidation."""
import os
import dataclasses
import pytest

pytestmark = pytest.mark.skipif(os.environ.get('FORGE_CATALOG') != 'v1', reason='needs FORGE_CATALOG=v1')

from forge.analytic.params import P3
from forge.analytic.base import BaseSpec, base_props
from forge.analytic import assembly

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = P3.pre_a3()


def test_a3_rules_are_the_v1_default_and_can_be_switched_off():
    assert P3.AXLE_EDGE and P3.CASTER_LIFO and P3.LATCH_DRAWIN and P3.PEDESTAL and not P3.PARK_PROP
    assert (P3.DRAW_F, P3.DRAW_STROKE) == (35.0, 0.006)
    assert not (OLD.AXLE_EDGE or OLD.CASTER_LIFO or OLD.LATCH_DRAWIN or OLD.PEDESTAL)
    assert not P3.uncalibrated().AXLE_EDGE


def test_tipping_edges_are_the_ground_contacts():
    w2, w4, t2 = (base_props(BaseSpec(d), P3) for d in ('W2', 'W4h', 'T2'))
    assert (w2['bf'], w4['bf'], t2['bf']) == (0.0, 0.0, 0.04)
    assert w2['br'] == pytest.approx(w2['caster_x']) and w4['br'] == pytest.approx(P3.W4_BASE) and t2['br'] == 0.12
    assert (w2['fe'], t2['fe']) == (0.10, 0.15)                       # reach extent is not a tipping edge
    o2, ot = base_props(BaseSpec('W2'), OLD), base_props(BaseSpec('T2'), OLD)
    assert (o2['bf'], o2['br'], ot['bf']) == (0.10, 0.10, 0.15)
    # AS1: a W2 with one pack has a rear restoring moment of 0.163 kg m about the axle
    assert w2['m'] * w2['bf'] - w2['Sx'] == pytest.approx(0.163, abs=0.01)
    of = base_props(BaseSpec('W2', of=0.3), P3)
    assert of['bf'] == pytest.approx(0.45)                            # a front outrigger foot is still the edge


