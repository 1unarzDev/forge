"""Body generator (forge/learn/generator.py): design-space enumeration, evaluator parity with the executor, model,
proposal step, and the executor flag (off = unchanged; on = runs, builds generated shapes)."""
import math

import numpy as np

from forge.cap.body import Body
from forge.exec import fleet as F
from forge.exec.fleet import Fleet, Unit, compose
from forge.learn import generator as g
from forge.mission.world import generate_v2

INV = {'Bm435': 2, 'Bm312': 3, 'Bm117': 2, 'Bbig': 1, 'lifter': 3, 'camera': 2, 'arm': 2, 'gripper': 2}


def test_fixed_polyomino_counts_match_oeis_a001168():
    assert [len(g._fixed(n)) for n in range(1, 9)] == [1, 2, 6, 19, 63, 216, 760, 2725]


def test_shapes_are_long_along_x_and_distinct_under_axis_symmetries():
    for n in range(1, 7):
        S = g.shapes(n)
        assert len(S) == len(set(S))
        for c in S:
            assert max(i for i, _ in c) >= max(j for _, j in c)
            assert g._canon(c) == c
    assert [len(g.shapes(n)) for n in range(1, 6)] == [1, 1, 2, 5, 15]


def test_make_design_is_orientation_invariant():
    L = [(0, 0), (1, 0), (2, 0), (2, 1)]
    types = ['Bm117', 'Bm312', 'Bm435', 'Bbig']
    att = [('lifter',), (), (), ()]
    d0 = g.make_design(L, types, att)
    for sx, sy, tr in ((1, 1, False), (-1, 1, False), (1, -1, False), (-1, -1, False), (1, 1, True), (-1, 1, True)):
        cells = [((sy * j, sx * i) if tr else (sx * i, sy * j)) for i, j in L]
        assert g.make_design(cells, types, att) == d0


def test_enumeration_is_duplicate_free_and_counts_reported():
    ds = list(g.enumerate_designs('move', INV, 4))
    assert len(ds) == len(set(ds)) == sum(g.count_space('move', INV, 4).values())
    assert all(d == d.canonical() for d in ds)
    rb = g.rows_blocks('move', INV, 4)
    assert set(rb) <= set(ds)
    assert {d.family() for d in rb} == {'row', 'block'}
    assert {d.family() for d in ds} == {'row', 'block', 'other'}


def test_segment_time_matches_the_executor_router():
    w = generate_v2(3, n_bases=8)
    R = F.Router(w)
    bodies = [Body.row(1), Body.row(2, 'Bm117'), Body({(0, 0): 'Bm312', (1, 0): 'Bm117', (1, 1): 'Bm435'}),
              Body.block(2, 2, 'Bm435')]
    for b in bodies:
        for e in w.edges:
            for sgn in (1, -1):
                s = g.Seg(e.length, e.slope * sgn, e.surface, e.gap, e.width, e.height, getattr(e, 'step', 0.0))
                assert g._edge_time(b, s) == R._edge_time(b, e, sgn)


def test_evaluator_scores_rate_and_respects_needs():
    spec = g.TaskSpec('rigid', 60.0, 0.6, 0.4, meet=(g.Seg(10.0),), go=(g.Seg(10.0),))
    one = g.make_design([(0, 0)], ['Bm312'], [()])
    two = g.make_design([(0, 0), (1, 0)], ['Bm312', 'Bm117'], [(), ()])
    r1, r2 = g.evaluate(one, spec), g.evaluate(two, spec)
    assert not r1['ok'] and r2['ok'] and r2['rate'] > 0           # 60 kg exceeds one base's wheel ratings
    insp = g.TaskSpec('inspect', meet=(g.Seg(10.0),))
    assert not g.evaluate(one, insp)['ok']
    assert g.evaluate(g.make_design([(0, 0)], ['Bm312'], [('camera',)]), insp)['ok']


def test_model_learns_on_selfplay_and_generator_proposes_buildable_designs():
    D, S = g.selfplay(1, 30, 12, n_max=5)
    ok, lr = g.label(D, S)
    X = g.featurize(D, S)
    assert X.shape == (len(D), len(g.FEAT_NAMES)) and np.isfinite(X).all()
    net = g.ValueNet(X.shape[1], hidden=(16,)).fit(X, ok, lr, epochs=3)
    gen = g.Generator(net, n_enum=2, n_max=5, n_sample=200)
    spec = g.TaskSpec('move', 8.0, 0.4, 0.3, n_items=4, meet=(g.Seg(10.0),), go=(g.Seg(10.0),))
    avail = {'Bm312': 2, 'Bm435': 1}
    out = gen.propose(spec, avail, k=5, inv_full=INV)
    assert out and all(all(v <= avail.get(k, 0) for k, v in d.counts().items()) for d in out)
    ver = gen.propose(spec, avail, k=3, verify=True, inv_full=INV)
    rates = [g.evaluate(d, spec)['rate'] for d in ver]
    assert all(r > 0 for r in rates) and rates == sorted(rates, reverse=True)


def test_compose_with_a_generated_shape():
    us = [Unit(0, 'Bm312', ['lifter']), Unit(1, 'Bm117'), Unit(2, 'Bm435')]
    b = compose(us, ((0, 0), (1, 0), (1, 1)))
    assert b.cells == {(0, 0): 'Bm312', (1, 0): 'Bm117', (1, 1): 'Bm435'} and b.attach == {(0, 0): ['lifter']}
    assert compose(us, 'row').cells == Body.row(3).cells | {(1, 0): 'Bm117', (2, 0): 'Bm435'}


class _Stub:
    """A generator stand-in proposing one fixed L-shaped design (tests the executor glue without a trained model)."""

    def __init__(self):
        self.calls = 0

    spec_of = staticmethod(g.Generator.spec_of)
    with_items = staticmethod(g.Generator.with_items)

    def propose(self, spec, avail, k, inv_full=None):
        self.calls += 1
        if spec.kind != 'rigid' or avail.get('Bm312', 0) < 2 or avail.get('Bm117', 0) < 1:
            return []
        return [g.make_design([(0, 0), (1, 0), (1, 1)], ['Bm312', 'Bm312', 'Bm117'], [(), (), ()])]


def test_fleet_flag_off_is_default_and_on_builds_generated_shapes():
    w = generate_v2(2, n_bases=8, load=2)
    kw = dict(premerge=True, prune=True, r1=True, lam=0.01657, score='lam')
    for c in (F.EDGE_CAP, F.TOTES, F.REACH, F.ROUTERS):
        c.clear()
    base = Fleet(w, 'splitmerge', 2, **kw)
    r0 = base.run()
    stub = _Stub()
    f = Fleet(w, 'splitmerge', 2, gen=stub, **kw)
    r1 = f.run()
    assert stub.calls > 0
    assert 0 <= r1['value'] <= r1['worth'] and r0['worth'] == r1['worth']


def test_burnside_counts_match_enumeration():
    for kind in g.KINDS:
        assert g.count_space_burnside(kind, INV, 3) == g.count_space(kind, INV, 3)


def test_beam_search_edits_stay_buildable():
    D, S = g.selfplay(2, 20, 8, n_max=4)
    ok, lr = g.label(D, S)
    net = g.ValueNet(len(g.FEAT_NAMES), hidden=(8,)).fit(g.featurize(D, S), ok, lr, epochs=2)
    gen = g.Generator(net, n_enum=2, n_max=4, n_sample=50)
    spec = g.TaskSpec('reach', 2.0, height=0.8, meet=(g.Seg(10.0),), go=(g.Seg(10.0),))
    avail = {'Bm312': 3, 'Bm117': 1, 'lifter': 2}
    out = gen.search(spec, avail, beam=8, iters=3, k=5)
    assert out and all(all(v <= avail.get(k, 0) for k, v in d.counts().items()) for d in out)
    assert all(d == d.canonical() and g._connected(d.cells) for d in out)


class _Solo(_Stub):
    """Proposes rows of 1-3 bases of each available type, no attachment (rigid / tow tasks)."""

    def propose(self, spec, avail, k, inv_full=None):
        self.calls += 1
        if spec.kind not in ('rigid', 'tow'):
            return []
        return [g.make_design([(i, 0) for i in range(n)], [t] * n, [()] * n)
                for t in g.REAL_BASES for n in (1, 2, 3) if avail.get(t, 0) >= n]


def test_generated_options_under_physical_layer_variant_keys():
    """faults.attach gives units variant keys (Bm435~p..u..m..): designs name base types, so the glue matches on the
    type (before the fix no generated option was ever built under --faults)."""
    from forge.exec.faults import attach, named
    w = generate_v2(2, n_bases=8, load=2)
    built = []

    class Count(Fleet):
        def _gen_options(self, task, need, cand, t):
            out = super()._gen_options(task, need, cand, t)
            built.extend(out)
            return out

    f = Count(w, 'splitmerge', 2, gen=_Solo(), premerge=True, prune=True, r1=True, lam=0.02184, score='lam')
    f.sampled = True
    f = attach(f, named('on', 2))
    assert any('~' in u.key or '|' in u.key for u in f.units)
    f.run()
    assert built


def test_generated_shape_falls_back_when_a_response_changes_the_unit_count():
    """faults.responses rebuild a body with helpers / without a failed unit; a generated shape then has the wrong
    number of cells (the tune crashed in compose): the body falls back to block (2-row design) or row."""
    L = ((0, 0), (1, 0), (1, 1))
    us = [Unit(i, 'Bm312', []) for i in range(4)]
    assert F.fit_shape(L, 3) == L and F.fit_shape(L, 4) == 'block' and F.fit_shape(((0, 0), (1, 0)), 3) == 'row'
    assert sorted(F.compose(us, L).cells) == sorted(F.compose(us, 'block').cells)
    assert F.sig_exact(us, L) == F.sig_exact(us, 'block') and F.sig_of(us[:3], L)[2] == L
