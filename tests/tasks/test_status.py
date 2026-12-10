"""The third outcome state (D0092): an episode in which the audit found a known simulator limitation active is INVALID.
It is neither a pass nor a fail: `success` is None, `status` is 'invalid', and every aggregator leaves it out of the
denominator and counts it on its own.  One test per aggregator; the outcomes here are hand-made dicts."""
import json
import pytest
from forge.tasks import core, run, readiness, flips
from forge.control import score, label as L, audit as A, pilot as P

WHY = ['winch line end held in contact (L-WINCH, D0092): 1 hold(s) deeper than 1.5 mm for more than 0.1 s; worst w/g1.0 in w/g0.0, 22.6 mm, 2.59 s from t = 4.140 s']


def out(status, **kw):
    o = dict(family='F3', subtype=None, body='B4+blade', kind='feasible', status=status, success=dict(pass_=True, fail=False, invalid=None)[status if status != 'pass' else 'pass_'],
             reason=dict(pass_='success', fail='predicate_false', invalid='invalid_episode')[status if status != 'pass' else 'pass_'],
             invalid=WHY if status == 'invalid' else [], t_read=10.0, T_h=40.0, tier='T1', guards=[], notes=[], detail={}, params={}, wall_s=1.0, steps=10)
    o.update(kw)
    return o


def test_status_of_word_and_tally():
    assert [core.status_of(out(s)) for s in core.STATUSES] == ['pass', 'fail', 'invalid']
    assert [core.word(out(s)) for s in core.STATUSES] == ['PASS', 'FAIL', 'INVALID']
    # records written before `status` existed read by `success`; None is invalid, never a fail
    assert [core.status_of(dict(success=v)) for v in (True, False, None)] == ['pass', 'fail', 'invalid']
    t = core.tally([out('pass'), out('pass'), out('fail'), out('invalid')])
    assert t == dict(n=4, valid=3, passed=2, failed=1, invalid=1, rate=2 / 3)          # 2 of 3, not 2 of 4
    assert core.tally([out('invalid')])['rate'] is None and core.tally([])['rate'] is None
    b = core.brief(out('invalid', guards=[dict(name='G1_operability', stats={})]))
    assert ' INVALID ' in b and 'PASS' not in b and 'FAIL' not in b


def test_refs_as_expected_and_summary_leave_invalid_out():
    assert run.as_expected(out('pass'), 'feasible') is True and run.as_expected(out('fail'), 'feasible') is False
    assert run.as_expected(out('fail'), 'must_fail') is True and run.as_expected(out('pass'), 'must_fail') is False
    assert run.as_expected(out('pass'), 'probe') is None
    # an invalid episode neither confirms a must-fail label nor contradicts a feasible one
    assert run.as_expected(out('invalid'), 'feasible') is None and run.as_expected(out('invalid'), 'must_fail') is None
    rows = [dict(out(s), kind=k) for s, k in (('pass', 'feasible'), ('invalid', 'feasible'), ('fail', 'must_fail'), ('invalid', 'must_fail'), ('pass', 'must_fail'))]
    for o in rows:
        o['as_expected'] = run.as_expected(o, o['kind'])
    s = run.refs_summary(rows)['F3']
    assert s['feasible'] == dict(valid=1, as_expected=1, unexpected=0, invalid=1)
    assert s['must_fail'] == dict(valid=2, as_expected=1, unexpected=1, invalid=1)


def test_readiness_rows_and_summary_leave_invalid_out():
    assert readiness.row_as_expected(out('pass'), 'feasible', True) is True and readiness.row_as_expected(out('pass'), 'must_fail', False) is False
    assert readiness.row_as_expected(out('invalid'), 'feasible', True) is None and readiness.row_as_expected(out('invalid'), 'must_fail', False) is None
    assert readiness.row_as_expected(out('invalid'), 'sanity', None) is None          # not a clean sanity run either
    assert readiness.row_as_expected(out('fail', guards=[dict(name='g', ok=True)]), 'sanity', None) is True
    rows = [dict(kind='feasible', as_expected=True), dict(kind='feasible', as_expected=None), dict(kind='feasible', as_expected=False),
            dict(kind='must_fail', as_expected=None), dict(kind='must_fail', error='X', as_expected=False)]
    s = readiness.summary(rows)
    assert s['feasible'] == dict(valid=2, as_expected=1, not_as_labelled=1, invalid=1, error=0)
    assert s['must_fail'] == dict(valid=0, as_expected=0, not_as_labelled=0, invalid=1, error=1)


def test_flip_predicate_marks_an_invalid_point(monkeypatch):
    import types
    seq = iter([out('pass', guards=[dict(name='G1_operability', stats={})]), out('invalid', guards=[dict(name='G1_operability', stats={})]),
                out('fail', guards=[dict(name='G1_operability', stats={})])])
    fam = types.SimpleNamespace(build=lambda inst, body, tier=None, **kw: None, controllers=dict(default=None))
    monkeypatch.setattr(flips.registry, 'get', lambda fid: fam)
    monkeypatch.setattr(flips, 'instance', lambda fid, p, st: None)
    monkeypatch.setattr(flips, 'evaluate', lambda task, ctl: next(seq))
    monkeypatch.setattr(run, 'mem_wait', lambda *a, **k: None)
    pred = flips._pred('F3', 'B4+blade', lambda x: dict(M=x))
    res = {x: pred(x) for x in (1.0, 2.0, 3.0)}
    assert [res[x][0] for x in (1.0, 2.0, 3.0)] == [True, False, False] and all(isinstance(res[x][0], bool) for x in res)
    assert [res[x][1]['status'] for x in (1.0, 2.0, 3.0)] == ['pass', 'invalid', 'fail']
    assert flips.invalid_points({x: i for x, (ok, i) in res.items()}) == {2.0: WHY}       # the sweep lists it: threshold not quotable


def test_flip_summary_leaves_out_sweeps_that_are_not_quotable_and_says_how_many():
    def sweep(name, th_a, th_b, invalid=None):
        mk = lambda body, th, cost: dict(body=body, modules=cost, mass=float(cost), invalid=(invalid or {}) if body == 'a' else {},
                                         sim=dict(value=th, direction='below', bracket=(th, th + 1), points=[(x, x <= th) for x in (1.0, 2.0, 3.0, 4.0)]))
        return dict(name=name, bodies=[mk('a', th_a, 2), mk('b', th_b, 5)])
    flip, same, bad = sweep('s_flip', 2.0, 4.0), sweep('s_same', 4.0, 4.0), sweep('s_bad', 2.0, 4.0, invalid={3.0: WHY})
    assert flips.quotable(flip) and flips.quotable(same) and not flips.quotable(bad)
    assert [b for _, b in flips.preferred(flip)] == ['a', 'a', 'b', 'b'] and flips.preferred(bad) == []
    s = flips.summary([flip, same, bad])
    assert (s['sweeps'], s['quotable'], s['n_left_out']) == (3, 2, 1)
    assert s['thresholds'] == 4 and s['flips'] == 1                # the non-quotable sweep feeds neither count
    assert s['left_out'] == [dict(name='s_bad', bodies=dict(a=[3.0]))]
    assert flips.summary([bad]) == dict(sweeps=1, quotable=0, left_out=s['left_out'], thresholds=0, flips=0, n_left_out=1)


def test_search_reports_carry_the_invalid_candidates_and_their_share():
    rs = [rec('a', 'scripted', 'pass', 0.9),                                                    # not searched: not in the count
          rec('a', 'primary', 'pass', 0.9, search=dict(fitness=[0.0, 0.5, 0.9, 0.0], n_success=2, n_invalid=1)),
          rec('a', 'specialist', 'pass', 0.9, search=dict(fitness=[0.1] * 6, n_success=6, n_invalid=2)),
          rec('b', 'primary', 'fail', 0.0, search=dict(fitness=[0.0] * 5, n_success=0))]         # searched before n_invalid existed
    assert L.search_invalid(rs) == dict(searches=3, candidates=10, n_invalid=3, share_invalid=0.3, unknown=1)
    assert L.search_invalid([rs[0]]) == dict(searches=0, candidates=0, n_invalid=0, share_invalid=None, unknown=0)


def test_score_gives_an_invalid_episode_no_value():
    assert score.invalid(out('invalid')) and not score.invalid(out('fail')) and not score.invalid(out('pass'))
    assert score.invalid(dict(success=None)) and not score.invalid(dict(success=False))
    assert score.value(out('invalid')) is None and score.value(out('fail')) == 0.0 and 0.0 < score.value(out('pass')) <= 1.0
    assert score.fitness(out('invalid')) == 0.0            # search signal only (see score.fitness)


def rec(body, mode, status, value, **kw):
    r = dict(family='F3', params=dict(M=4.5), body=body, controller=mode, status=status, success=dict(p=True, f=False, i=None)[status[0]],
             value=None if status == 'invalid' else value, invalid=WHY if status == 'invalid' else [], reason='x', t_read=5.0, T_h=40.0,
             tier='T1', impulsive=False, pitch_deg=0.0, detail={}, theta={}, n_rollouts=1, wall_s=1.0, steps=10, cpu_s=1.0, sim_sha1='abc')
    r.update(kw)
    return r


def test_label_record_counts_gap_ranking_and_kendall():
    o = dict(out('invalid'), pitch_deg=0.0)
    r = L._record('F3', {}, 'B4+blade', 'primary', o, {}, 1, 1.0, 10)
    assert r['success'] is None and r['status'] == 'invalid' and r['value'] is None and r['invalid'] == WHY
    r = L._record('F3', {}, 'B4+blade', 'primary', dict(out('fail'), pitch_deg=0.0), {}, 1, 1.0, 10)
    assert r['success'] is False and r['status'] == 'fail' and r['value'] == 0.0
    rs = [rec('a', 'primary', 'pass', 0.9), rec('b', 'primary', 'fail', 0.0), rec('c', 'primary', 'invalid', None), rec('d', 'primary', 'pass', 0.8)]
    assert L.counts(rs) == dict(n=4, valid=3, passed=2, failed=1, invalid=1, rate=2 / 3)
    assert [L.word(x) for x in rs] == ['PASS', 'FAIL', 'INVALID', 'PASS'] and L.vfmt(None) == 'n/a' and L.vfmt(0.5) == '0.500'
    assert L.gap(rs[1], rs[0]) == dict(d_success=1, d_value=0.9)
    assert L.gap(rs[2], rs[0]) == dict(d_success=None, d_value=None, invalid=True) == L.gap(rs[0], rs[2])
    rk = L.ranking({x['body']: x for x in rs}, dict(a=(5, 2.0), b=(3, 1.0), c=(1, 0.5), d=(4, 1.5)))
    assert rk == dict(feasible=['a', 'd'], preferred='d', order=['a', 'd', 'b'], invalid=['c'])      # c: unknown, not infeasible
    assert L.kendall(dict(a=0.9, b=0.1, c=None, d=0.5), dict(a=0.8, b=0.2, c=0.7, d=0.4)) == 1.0


def _labels(tmp_path, rows):
    with open(tmp_path / 'labels.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def test_control_audit_report_counts_invalid_apart(tmp_path, monkeypatch):
    bodies = A.CELLS['F3']['bodies']
    cell = dict(A.CELLS['F3'], inst=[(f'i{k}', dict(M=float(k))) for k in range(3)])
    monkeypatch.setattr(A, 'CELLS', dict(F3=cell))
    rows = []
    for tag, _ in cell['inst']:
        for m in L.MODES:
            for j, b in enumerate(bodies):
                st = 'invalid' if (tag == 'i0' and j == 0 and m != 'scripted') else ('pass' if j < 2 else 'fail')
                rows.append(rec(b, m, st, 0.9 - 0.1 * j, cell='F3', tag=tag,
                                **({} if m == 'scripted' else dict(search=dict(fitness=[0.0, 0.5, 0.9], n_success=2, n_invalid=1)))))
    _labels(tmp_path, rows)
    A.report(str(tmp_path))
    s = json.load(open(tmp_path / 'summary.json'))['F3']
    assert s['cells'] == 9
    assert s['invalid'] == dict(scripted=0, primary=1, specialist=1) and s['valid'] == dict(scripted=9, primary=8, specialist=8)
    assert s['success'] == dict(scripted=6, primary=5, specialist=5)          # the invalid cell is not a failure of 9: 5 of 8
    assert s['flips'] == 0 and s['verdict'] == 'PASS (valid cells only)'
    assert s['search'] == dict(searches=18, candidates=54, n_invalid=18, share_invalid=round(18 / 54, 4), unknown=0)
    md = open(tmp_path / 'killline.md').read()
    assert '6 / 5 / 5 of 9 / 8 / 8 valid (0 / 1 / 1 INVALID, not counted)' in md
    assert '| 18 of 54 (33.3%) |' in md


def test_pilot_report_counts_invalid_apart(tmp_path):
    pname, xs, base, bodies = P.CELLS['F3']
    rows = []
    for m in L.MODES:
        for j, b in enumerate(bodies):
            st = 'invalid' if (j == 0 and m == 'specialist') else ('pass' if j < 2 else 'fail')
            rows.append(rec(b, m, st, 0.9 - 0.1 * j, params=dict(base, **{pname: xs[0]}),
                            **({} if m == 'scripted' else dict(search=dict(fitness=[0.0] * 4, n_success=0, n_invalid=1)))))
    _labels(tmp_path, rows)
    P.report(str(tmp_path))
    d = json.load(open(tmp_path / 'summary.json'))
    s = d['summary']
    assert s['cells'] == 3 and s['success'] == dict(scripted=2, primary=2, specialist=1)
    assert s['invalid'] == dict(scripted=0, primary=0, specialist=1) and s['valid'] == dict(scripted=3, primary=3, specialist=2)
    assert s['success_flips_spec_over_primary'] == 0 and s['value_gap_spec_primary']['cells'] == 2
    c0 = next(c for c in d['cells'] if c['body'] == bodies[0])
    assert c0['specialist'] is None and c0['d_value'] is None and c0['status']['specialist'] == 'INVALID'
    assert d['instances'][0]['ranking']['specialist']['invalid'] == [bodies[0]]
    assert s['search'] == dict(searches=6, candidates=24, n_invalid=6, share_invalid=0.25, unknown=0) == s['per_family']['F3']['search']
    md = open(tmp_path / 'tables.md').read()
    assert 'INVALID n/a' in md and '| F3 | 24 | 6 | 25.0% |' in md
