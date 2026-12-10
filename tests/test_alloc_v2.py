"""Two-stage allocation with assembly capacity (forge.analytic.alloc_v2) and stamped plan files (forge.analytic.plans).
Synthetic column tables with graded per-column values; no library is built.  (The research loop's campaign_v2 tests --
rule-version gate, mission generator -- are not carried over: campaign_v2 is quarantined.)"""
import json
import os
import numpy as np
import pytest
from forge.analytic import alloc, alloc_v2, params
from forge.analytic.alloc_v2 import NONE, PROP, HELP
from forge.analytic.params import TYPES, TI

SC = [TI[t] for t in ('JH16', 'grip', 'lin', 'wheel')]


def synth(seed, K=3, n=4):
    r = np.random.default_rng(seed); tasks = []
    for k in range(K):
        bill = np.zeros((n, len(TYPES)), np.int8); bill[:, TI['core']] = 1
        bill[:, SC] = r.integers(0, 3, (n, len(SC)))
        tasks.append(dict(bill=bill, t=r.integers(20, 300, n).astype(np.float32), a=np.arange(n) + 10 * k, b=np.zeros(n, int)))
    inv = np.zeros(len(TYPES), int); inv[SC] = r.integers(1, 4, len(SC)); inv[TI['core']] = 2
    for c in tasks:            # graded per-column values (solver fixtures; drawn after the tables, which are unchanged)
        c['v'] = r.integers(300, 900, n).astype(float)
    return tasks, inv


def stub(tasks, need=NONE, strip=(NONE, 0)):
    """Capacity inputs of solve_real: every first build needs `need`, nobody can help, the whole body can be stripped."""
    n = [len(c['t']) for c in tasks]
    for c in tasks:
        c['base'] = np.zeros_like(c['bill']); c['base'][:, TI['core']] = 1
    return dict(first=[np.full(k, need) for k in n], flev=[np.zeros(k, int) for k in n], hlev=[np.full(k, -1) for k in n],
                strip=[[strip] * k for k in n], body=[list(zip(map(int, c['a']), map(int, c['b']))) for c in tasks])


KIT = lambda bill: [dict(bill=bill, need=NONE, body=(1, 0))]


# ------------------------------------------------------------------------------------------------ the model
@pytest.mark.parametrize('seed', range(6))
def test_abstract_model_matches_the_robot_indexed_mip(seed):
    tasks, inv = synth(seed)
    a = alloc_v2.solve_real(tasks, inv, 2); b = alloc.solve_mip(tasks, inv, 2, 2)
    # alloc.solve_mip rounds every term to 0.1 s (alloc.SCALE); on catalogue v1 the attach charges are fractional
    # (15.56 s, 52.22 s), so the two models may differ by a few such roundings
    assert a['status'] == b['status'] == 'optimal' and abs(a['value'] - b['value']) <= 0.5


def test_free_transitions_cost_nothing_and_help_needs_a_helper():
    tasks, inv = synth(1)
    v_abs = alloc_v2.solve_real(tasks, inv, 2)['value']
    assert v_abs > 0
    assert alloc_v2.solve_real(tasks, inv, 2, **stub(tasks, NONE))['value'] == pytest.approx(v_abs)
    assert alloc_v2.solve_real(tasks, inv, 2, **stub(tasks, HELP))['value'] == 0          # nobody can build anybody
    kit = np.zeros(len(TYPES), int); kit[TI['wheel']] = 1
    left = inv.copy(); left[TI['wheel']] -= 1
    one = alloc_v2.solve_real(tasks, left, 1)['value']
    r = alloc_v2.solve_real(tasks, inv, 2, kits=KIT(kit), **stub(tasks, HELP))
    assert r['helpers'] == [1] and r['value'] == pytest.approx(one) and 0 < r['value'] < v_abs   # a core and a kit are gone
    b = alloc_v2.solve_real(tasks, inv, 2, kits=KIT(kit), scenario='boot', **stub(tasks, HELP))   # its build is charged
    assert b['value'] == pytest.approx(one - float(kit @ alloc.attach_cost()))
    c1 = alloc_v2.solve_real(tasks, inv, 2, kits=KIT(kit), scenario='boot', cap=1, **stub(tasks, HELP))
    assert 0 < c1['value'] <= b['value'] and all(st == 1 for st, _, _ in c1['plan'])     # built in window 0, helps from window 1
    need_prop = [dict(bill=kit, need=PROP, body=(1, 0))]
    assert alloc_v2.solve_real(tasks, inv, 2, kits=need_prop, scenario='boot', **stub(tasks, HELP))['value'] == 0
    assert alloc_v2.solve_real(tasks, inv, 2, kits=need_prop, scenario='boot', prop=1, **stub(tasks, HELP))['value'] == pytest.approx(b['value'])


def test_helper_levels():
    """A helper of level 0 cannot serve a transition of level 1; a level-1 helper serves both."""
    tasks, inv = synth(1)
    s = stub(tasks, HELP); s['flev'] = [np.ones(len(c['t']), int) for c in tasks]
    kit = np.zeros(len(TYPES), int); kit[TI['wheel']] = 1
    k = dict(bill=kit, need=NONE, body=(1, 0))
    assert alloc_v2.solve_real(tasks, inv, 2, kits=[k, None], nl=2, **s)['value'] == 0
    r = alloc_v2.solve_real(tasks, inv, 2, kits=[None, k], nl=2, **s)
    assert r['value'] > 0 and r['helpers'] == [0, 1]


def test_no_free_stripping():
    """An idle robot keeps its whole body unless the strip is realizable; then it sheds exactly its appendage."""
    tasks, inv = synth(1)
    free = alloc_v2.solve_real(tasks, inv, 2, **stub(tasks, NONE, strip=(NONE, 0)))['value']
    stuck = alloc_v2.solve_real(tasks, inv, 2, **stub(tasks, NONE, strip=None))['value']
    helped = alloc_v2.solve_real(tasks, inv, 2, **stub(tasks, NONE, strip=(HELP, 0)))['value']
    assert stuck <= helped <= free + 1e-9
    worst = min(alloc_v2.solve_real(*synth(sd)[:2], 2, **stub(synth(sd)[0], NONE, strip=None))['value']
                - alloc_v2.solve_real(*synth(sd)[:2], 2)['value'] for sd in range(6))
    assert worst <= 0


def test_prop_slots_and_window_capacity():
    tasks, inv = synth(1)
    v_abs = alloc_v2.solve_real(tasks, inv, 2)['value']
    s = stub(tasks, PROP)
    assert alloc_v2.solve_real(tasks, inv, 2, prop=0, **s)['value'] == 0
    assert alloc_v2.solve_real(tasks, inv, 2, prop=1, **s)['value'] == pytest.approx(v_abs)       # reused in turn
    one = alloc_v2.solve_real(tasks, inv, 2, prop=1, cap=1, **s)
    assert 0 < one['value'] <= v_abs
    n0 = sum(st == 0 for st, _, _ in one['plan'])
    assert n0 <= 1 and len(one['plan']) - n0 - len(one['pairs']) <= 1                            # one first build per window
    inv3 = inv.copy(); inv3[SC] = 9                          # three robots, ample parts: only the prop binds
    assert len(alloc_v2.solve_real(tasks, inv3, 3, **stub(tasks, NONE))['plan']) == 3
    lim = alloc_v2.solve_real(tasks, inv3, 3, prop=1, cap=1, default=HELP, **s)        # no rebuilds: one build per window
    assert len(lim['plan']) <= 2 and lim['value'] < alloc_v2.solve_real(tasks, inv3, 3, prop=1, default=HELP, **s)['value']
    assert alloc_v2.solve_real(tasks, inv, 2, prop=2, cap=1, **s)['value'] >= one['value']


def test_unknown_pairs_bracket_and_same_body_is_free():
    tasks, inv = synth(2)
    s = stub(tasks, NONE)
    hi = alloc_v2.solve_real(tasks, inv, 2, default=NONE, **s)
    lo = alloc_v2.solve_real(tasks, inv, 2, default=HELP, **s)
    assert lo['value'] <= hi['value'] + 1e-9 and lo['value'] > 0
    col = {(st, k): j for st, k, j in lo['plan']}
    assert all(s['body'][a][col[0, a]] == s['body'][b][col[1, b]] for a, b in lo['pairs'])       # no helper: no rebuild
    tasks[1]['a'] = tasks[0]['a'].copy()                     # tasks 0 and 1 now share bodies: keeping one is no transition
    s2 = stub(tasks, NONE)
    assert alloc_v2.solve_real(tasks, inv, 2, default=HELP, **s2)['value'] >= lo['value'] - 1e-9


class FakeAsm:
    """Every rebuild between different bodies needs a helper; first builds and strips are free; nobody can lift."""
    levels = np.array([1.0])

    class L:
        bbill = np.zeros((1, len(TYPES)), int)

    def first(self, c): return np.full(len(c['t']), NONE), np.zeros(len(c['t']), int)
    def helper_level(self, c): return np.where(np.asarray(c['a']) % 2 == 0, self.lift, -1)
    def strip(self, c): return [(NONE, 0)] * len(c['t'])
    def kits(self, inv, scenario, rail, prop): return [None]
    def need(self, src, dst): return HELP, 0


@pytest.mark.parametrize('seed', range(4))
def test_lazy_classification_is_exact(seed):
    tasks, inv = synth(seed)
    FakeAsm.L.bbill[0, TI['core']] = 1; FakeAsm.lift = -1
    r = alloc_v2.realizable_optimum(FakeAsm(), tasks, inv, 2, rail=0, prop=0)
    ref = alloc_v2.solve_real(tasks, inv, 2, default=HELP, **stub(tasks, NONE))                  # all pairs HELP, known up front
    assert r['exact'] and r['lo'] == r['hi'] == pytest.approx(ref['value'])
    assert r['hi'] <= alloc_v2.solve_real(tasks, inv, 2)['value'] + 1e-9
    FakeAsm.lift = 0                                         # bodies with an even arm index can now help as peers
    peer = alloc_v2.realizable_optimum(FakeAsm(), tasks, inv, 2, rail=0, prop=0)
    assert peer['lo'] >= r['lo'] - 1e-9


def test_need_code():
    f = lambda s, r: dict(self_real=s, rail_real=r)
    assert [alloc_v2.need_code(f(*a), f(*b)) for a, b in (((1, 1), (1, 1)), ((0, 0), (1, 1)), ((0, 1), (0, 1)), ((0, 1), (1, 1)),
                                                         ((0, 0), (0, 1)), ((0, 0), (0, 0)))] == [0, 1, 2, 3, 4, 5]


def test_plans_go_through_planset(tmp_path):
    """Plans are stamped on save; an unstamped file or another index space is refused on load."""
    import pickle
    from types import SimpleNamespace as NS
    from forge.analytic.plans import VersionMismatch, LegacyPlanFile, PlanSet
    save_plans = lambda path, plans, L, source: PlanSet.from_library(plans, L, source).save(path)
    load_plans = lambda path, L: PlanSet.load(path).bind(L).plans
    arm = lambda c: NS(codes=(c,), tool='G', mount='F')
    L = NS(P=params.P3, arms=[None, arm('JLb'), arm('JH16')], bases=[dict(spec=('W2', 1, 0))], winch=False)
    tasks, _ = synth(0)
    for c in tasks:
        c['a'] = np.arange(len(c['t'])) % 3; c['b'] = np.zeros(len(c['t']), int)
    seqs = alloc_v2.robot_seqs(tasks, [(0, 0, 1), (1, 1, 2), (1, 2, 0)], [(0, 1)], helpers=[0, 1], kits=[None, (1, 0)])
    assert seqs == {0: [(1, 0), (2, 0)], 1: [(0, 0)], 'helper0': [(1, 0)]}
    p = str(tmp_path / 'plans.planset.pkl')
    save_plans(p, [dict(scale='medium', tight=1.0, mission=0, R=2, seqs=seqs)], L, 'test')
    assert load_plans(p, L)[0]['seqs'] == seqs
    L2 = NS(P=params.P3, arms=[None, arm('JH16'), arm('JLb')], bases=L.bases, winch=False)       # indices shifted
    with pytest.raises(VersionMismatch):
        load_plans(p, L2)
    raw = str(tmp_path / 'raw.pkl'); pickle.dump([dict(seqs=seqs)], open(raw, 'wb'))
    with pytest.raises(LegacyPlanFile):
        load_plans(raw, L)
