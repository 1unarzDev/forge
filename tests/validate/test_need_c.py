"""NEED-C judging lines (docs/experiments/S3E/NEED_PROBES_TASKS.md sections 2.2 and 3.2) on hand-made rows.  No
simulation: these pin the arithmetic of the pre-registered lines, not any outcome."""
import math
from forge.validate import xfid
from forge.validate.probes_need_c import _judge, NEED_C_JOBS, FAMILIES


def _r(**kw):
    base = dict(family='arm: face-limited', example='E7', quantity='beam forearm payload [kg]', prefix='beam forearm payload',
                T0=5.0, T1=5.0, T2=5.0, rule_at_sim=None, bracket=None)
    base.update(kw)
    return base


def test_static_band_is_3_percent_and_rule_at_sim_explains():
    assert xfid.judge(_r(T1=5.14, T2=5.14))['cls'] == 'AGREE'
    assert xfid.judge(_r(T1=5.20, T2=5.20))['cls'] == 'GAP'
    assert xfid.judge(_r(T1=5.20, T2=5.20, rule_at_sim=5.25))['cls'] == 'RULE'


def test_convergence_5_percent_or_two_brackets():
    assert xfid.judge(_r(T1=5.0, T2=5.3))['converged'] is False
    assert xfid.judge(_r(T1=5.0, T2=5.3, bracket=0.2))['converged'] is True
    assert xfid.judge(_r(T1=math.inf, T2=5.0))['converged'] is False


def test_diagnosed_s1_needs_same_sign_and_unmoved_values():
    q = dict(family='arm: face-limited', example='E2', quantity='face limit payload [kg]', prefix='face limit payload')
    s1 = xfid.s1_of(q)
    assert s1['status'] == 'diagnosed'
    ok = xfid.judge(dict(q, T0=s1['T0'], T1=s1['T1'] * 1.02, T2=s1['T1'] * 1.02, rule_at_sim=None, bracket=None))
    assert ok['cls'] == 'DIAGNOSED-S1'
    moved = xfid.judge(dict(q, T0=s1['T0'], T1=s1['T1'] * 1.10, T2=s1['T1'] * 1.10, rule_at_sim=None, bracket=None))
    assert moved['cls'] == 'GAP'


def test_cap_row_and_diagnostic_rows():
    cap = dict(family='docking', example='E19', quantity='draw-in work per latch [J] (free 4.3 J in v0)', prefix='draw-in work')
    assert xfid.judge(dict(cap, T0=0.21, T1=0.11, T2=0.10))['cls'] == 'AGREE'
    assert xfid.judge(dict(cap, T0=0.21, T1=0.25, T2=0.10))['cls'] == 'GAP'
    d = _r(quantity='L-lin + wall dock plate, frictionless rod end [kg] (diagnostic)', family='L-lin: force and speed', T1=1.0)
    assert xfid.judge(d)['cls'] == 'INFO'
    status, bad = xfid.verdict([dict(_r(), cls='AGREE', judged=True, converged=False)])
    assert status == 'FAIL' and bad


def test_task_pair_line():
    rows = [dict(label='a', kind='feasible', success=True), dict(label='b', kind='must_fail', success=False, reason='horizon')]
    assert _judge('F3', rows)[0] == []
    rows[1]['success'] = True
    bad = _judge('F6', [rows[0], dict(label='B2c + hook arm on a 27 N drawer', kind='must_fail', success=True)])[0]
    assert bad and bad[0]['known_open'].startswith('D0084')
    assert _judge('F12', [rows[0], dict(label='m', kind='must_fail', success=False, reason='guard:G5_audit:winch_end')])[0]
    assert _judge('F1', [dict(label='a', kind='feasible', success=True)])[0]          # no must-fail row: not a pair
    assert _judge('F1', [rows[0], dict(label='x', kind='must_fail', error='KeyError: x')])[0]


def test_every_family_has_a_job_under_30_min():
    assert {p for p, _ in NEED_C_JOBS.values() if p.startswith('task_pair_')} == {f'task_pair_{f}' for f in FAMILIES}
    assert all(est <= 1800 for _, est in NEED_C_JOBS.values())


def test_need_c_probes_are_in_the_run_order_before_the_bookkeeping_probes():
    from forge.validate import run_g1      # noqa: F401
    from forge.validate.probes import ORDER, LAST
    names = [p for p, _ in NEED_C_JOBS.values()]
    assert all(n in ORDER for n in names)
    assert all(ORDER.index(n) < ORDER.index(LAST[0]) for n in names)
