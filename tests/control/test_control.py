"""forge.control: search, parameter spaces, score, ranking helpers, and one cheap end-to-end label (about 10 s)."""
import numpy as np
import pytest
from forge.control import label as L, programs, score
from forge.control.search import cem
from forge.tasks import instance, registry, splits

F8P = dict(Hw=0.55, ht=0.0, x2=0.6)
CHEAP = 'B2c+top:B400-B400-JLb-JLb-cam'      # 2-wheel base: about 0.5 s per episode


def test_cem_spends_exactly_the_budget_is_deterministic_elitist_and_improves():
    f = lambda u: (-float(np.sum((u - 0.8) ** 2)), None)
    a = cem(f, 3, 24, starts=[np.full(3, 0.1)], seed=1)
    b = cem(f, 3, 24, starts=[np.full(3, 0.1)], seed=1)
    assert len(a['evals']) == 24
    assert [e[0] for e in a['evals']] == [e[0] for e in b['evals']]
    assert np.allclose(a['evals'][0][1], 0.1)                       # the start point is candidate 0
    assert a['best'][0] == max(e[0] for e in a['evals']) > a['evals'][0][0] + 1.0
    assert all(((e[1] >= 0) & (e[1] <= 1)).all() for e in a['evals'])
    assert len(cem(f, 3, 2, starts=[np.full(3, 0.1), np.full(3, 0.2), np.full(3, 0.3)])['evals']) == 2


def test_parameters_round_trip_and_defaults_lie_inside_their_ranges():
    for p in (programs.P('v', 0.03, 0.3, 0.05, log=True), programs.P('lead', -0.01, 0.04, 0.004)):
        for x in (p.lo, p.default, p.hi):
            assert p.decode(p.encode(x)) == pytest.approx(x)
        assert p.decode(-3.0) == pytest.approx(p.lo) and p.decode(7.0) == pytest.approx(p.hi)
    with pytest.raises(KeyError):
        programs.get('F10', 'primary')


def test_spaces_bind_to_the_body_and_the_lift_reproduces_the_primary_point():
    fam = registry.get('F8')
    task = fam.build(instance('F8', F8P), CHEAP)
    prim, spec = programs.get('F8', 'primary'), programs.get('F8', 'specialist')
    js = programs.pos_joints(task)
    assert [task.c.scene.morph.units[u] for u, _ in js] == ['JLb', 'JLb'] and programs.sensors(task)
    assert len(spec.space(task)) == 1 + len(js)                    # stand-off + every joint of THIS body
    for prog in (prim, spec):
        u = prog.default(task)
        assert ((u >= 0) & (u <= 1)).all()
        th = prog.decode(task, u)
        assert all(p.lo <= th[p.name] <= p.hi for p in prog.space(task))
    th = spec.lift(task, dict(dx=-0.1, lay=1.0, aim=0.0), dict(q={'t2:0': 1.2, 't3:0': 0.4}))
    assert spec.decode(task, spec.encode(task, th)) == pytest.approx(th)
    p, s = programs.get('F11', 'primary'), programs.get('F11', 'specialist')
    d = p.decode(None, p.default(None))
    up = s.lift(None, d, {})
    assert set(up) == {q.name for q in s.space(None)} and up['runup'] == 0.0 and up['v0'] == up['v1'] == pytest.approx(d['v'])


def test_every_program_has_a_specialist_that_contains_the_primary_point():
    """Specialist space is a superset: lift(primary default) decodes back to itself inside the specialist's ranges."""
    for (fid, sub), (prim, spec) in programs.PROGRAMS.items():
        if fid == 'F8':
            continue                                               # its space depends on the body (tested above)
        ps, xs = prim.space(None), spec.space(None)
        assert fid == 'F11' or {q.name for q in ps} <= {q.name for q in xs}, (fid, sub)     # F11 renames v -> v0, v1 in its lift
        assert all(q.lo <= q.default <= q.hi for q in ps + xs), (fid, sub)
        d = prim.decode(None, prim.default(None))
        up = spec.lift(None, d, {})
        assert set(up) == {q.name for q in xs}, (fid, sub)
        assert spec.decode(None, spec.encode(None, up)) == pytest.approx(up), (fid, sub)
    f3 = {q.name for q in programs.get('F3', 'primary').space(None)}
    assert {'v0', 'v1', 'runup'} <= f3                              # C2 item 1: run-up and two-phase speed in the primary
    assert 'F10' in programs.NOT_COVERED and all(k in programs.PROGRAMS for k in programs.SEALED)


def test_a_body_without_the_tool_is_a_failed_label_not_a_crash():
    r = L.label('F6', dict(force=10.0, travel=0.30, mass=2.0, height=0.20), 'B2c', 'primary', subtype='drawer', budget=1, confirm=1)
    assert not r['success'] and r['value'] == 0.0 and any('no binding' in n for n in r['notes'])


def test_sanity_is_only_for_sealed_families_and_label_refuses_them(tmp_path, monkeypatch):
    monkeypatch.setenv('FORGE_SEALED_LOG', str(tmp_path / 'sealed_access.jsonl'))
    with pytest.raises(AssertionError):
        L.sanity('F3', dict(M=3.0, mu_o=0.4, D=0.5, size=0.3), 'B4+blade', purpose='test')
    with pytest.raises(splits.SealedError):
        L.label('F5', dict(g=0.08, mu=0.9), 'BT', 'primary', subtype='gap')
    with pytest.raises(splits.SealedError):
        L.sanity('F5', dict(g=0.08, mu=0.9), 'BT', 'gap', purpose='')                   # no purpose: refused, and logged
    assert len(splits.read_log(str(tmp_path / 'sealed_access.jsonl'))) == 1


def test_progress_reads_the_predicate_detail_against_the_start():
    o = lambda fam, d, d0, st=None: dict(family=fam, subtype=st, params=dict(D=1.0), detail=d, detail0=d0)
    assert score.progress(o('F2', dict(obj_x=0.65, zone_x=0.45), dict(obj_x=0.85, zone_x=0.45))) == pytest.approx(0.5)
    assert score.progress(o('F5', dict(rear_x=0.2, far_x=0.7), dict(rear_x=-0.3, far_x=0.7), 'step_up')) == pytest.approx(0.5)
    assert score.progress(o('F13', dict(rear_x=5.0, zone_x=5.0, load_on_deck=False), dict(rear_x=-0.2, zone_x=5.0))) == pytest.approx(0.5)
    assert score.progress(o('F6', dict(travel_m=0.15, target_m=0.30), {}, 'drawer')) == pytest.approx(0.5)
    assert score.progress(o('F6', dict(err_deg=90.0, target_deg=180.0), dict(err_deg=180.0, target_deg=180.0), 'valve')) == pytest.approx(0.5)
    assert score.progress(o('F1', dict(err_m=0.1), dict(err_m=0.4))) == pytest.approx(0.75)
    assert score.progress(o('F1', {}, {})) == 0.0


def _o(success, t=10.0, reason=None, detail=None, impulsive=False, fam='F3'):
    return dict(success=success, t_read=t, T_h=90.0, reason=reason or ('success' if success else 'predicate_false'), family=fam,
                params=dict(D=1.0), detail=detail or {}, guards=[dict(name='push_report', stats=dict(impulsive=impulsive))])


def test_no_failure_outranks_a_success_and_faster_is_better():
    slow, fast = _o(True, t=90.0), _o(True, t=5.0)
    near = _o(False, detail=dict(err_m=0.0))                         # at the goal but not a success (e.g. not settled)
    tripped = _o(False, reason='guard:G1_operability:tilt', detail=dict(err_m=0.0))
    assert score.value(slow) == pytest.approx(0.5) and score.value(near) == 0.0
    assert score.fitness(fast) > score.fitness(slow) > score.fitness(_o(True, t=90.0, impulsive=True)) >= score.fitness(near)
    assert score.fitness(near) > score.fitness(tripped) > score.fitness(_o(False, detail=dict(err_m=1.0))) == 0.0
    assert score.fitness(_o(False, fam='F8', detail=dict(best_frac=1.0, dwell_s=0.4))) < 0.5


def test_ranking_gap_and_kendall():
    rec = lambda s, v: dict(success=s, value=v)
    cost = dict(a=(5, 4.0), b=(7, 6.0), c=(7, 5.5))
    r = L.ranking(dict(a=rec(False, 0.0), b=rec(True, 0.9), c=rec(True, 0.8)), cost)
    assert r == dict(feasible=['b', 'c'], preferred='c', order=['b', 'c', 'a'], invalid=[])     # preferred = cheapest passing, not best value; no INVALID body (D0092)
    assert L.ranking(dict(a=rec(False, 0.0)), cost)['preferred'] is None
    assert L.gap(rec(False, 0.0), rec(True, 0.7)) == dict(d_success=1, d_value=0.7)
    assert L.kendall(dict(a=0.0, b=0.9, c=0.8), dict(a=0.1, b=0.7, c=0.6)) == 1.0
    assert L.kendall(dict(a=0.0, b=0.9, c=0.8), dict(a=0.9, b=0.0, c=0.1)) == -1.0
    assert L.kendall(dict(a=0.0, b=0.0), dict(a=0.0, b=0.0)) is None


def test_sealed_instances_are_refused_before_any_rollout():
    with pytest.raises(splits.SealedError):
        L.label('F11', dict(M=2.0, w=0.30, H=0.6, mu_o=0.6), 'B4+hiblade', 'primary')     # H2a band of F11


def test_end_to_end_labels_are_deterministic_and_ordered_scripted_le_primary_le_specialist():
    s = L.label('F8', F8P, CHEAP, 'scripted')
    p = L.label('F8', F8P, CHEAP, 'primary', budget=3)
    p2 = L.label('F8', F8P, CHEAP, 'primary', budget=3)
    x = L.label('F8', F8P, CHEAP, 'specialist', budget=3, warm=p)
    assert s['success'] and s['n_rollouts'] == 1 and s['tier'] == 'T1'
    assert p['n_rollouts'] == 3 and p['search']['fitness'] == p2['search']['fitness'] and p['value'] == p2['value']
    assert p['value'] >= s['value'] > 0.5                           # candidate 0 of the primary is the reference's point
    assert x['value'] >= p['value'] and x['warm_value'] == p['value']
    assert set(x['theta']) >= {'dx'} and (x.get('from_warm') or any(k.startswith('q:') for k in x['theta']))
