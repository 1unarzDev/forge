"""Unit test of the analytic evaluator against P3's 15 worked examples: every flip threshold within 5 %."""
import os
import pytest
from forge.analytic.p3_examples import table

# P3's worked examples are v0 reference numbers; catalogue v1 has its own pins (tests/v1, analytic/v1_examples.py)
V1 = os.environ.get('FORGE_CATALOG') == 'v1'
pytestmark = pytest.mark.skipif(V1, reason='P3 reference thresholds are catalogue v0 numbers')
ROWS = [] if V1 else table()


def test_all_fifteen_examples_covered():
    assert {r[0] for r in ROWS} == {f'E{i}' for i in range(1, 16)}


@pytest.mark.parametrize('row', ROWS, ids=[f'{r[0]}:{r[1][:40]}' for r in ROWS])
def test_threshold_within_5pct(row):
    ex, q, ref, val, lvl, err = row
    assert abs(err) <= 5.0, f'{ex} {q}: P3 {ref} vs evaluator {val:.4g} ({err:+.1f} %)'
