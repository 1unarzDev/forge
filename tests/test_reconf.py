"""RECONF (D0148): reconfiguration-time and travel parameters of alloc_v2.solve_real / realizable_optimum.
Synthetic column tables; no library is built."""
import numpy as np
import pytest
from forge.analytic import alloc_v2
from forge.analytic.alloc_v2 import Reconf, NONE, HELP, reconf_cost
from forge.analytic.alloc import attach_cost, column_value
from forge.analytic.params import TYPES, TI, P3
from test_alloc_v2 import synth, stub

W, G = TI['wheel'], TI['grip']


def sites(K, seed):
    xy, dep = alloc_v2.draw_sites(K, [seed, 7])
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)); d0 = np.sqrt(((xy - dep) ** 2).sum(-1))
    return D, d0


def pace(tasks, seed):
    r = np.random.default_rng(seed)
    return [r.uniform(2.0, 8.0, len(c['t'])) for c in tasks]


@pytest.mark.parametrize('sd', range(6))
def test_default_and_zero_travel_are_bit_exact(sd):
    tasks, inv = synth(sd, K=4)
    for R in (1, 2):
        base = alloc_v2.solve_real(tasks, inv, R)
        assert alloc_v2.solve_real(tasks, inv, R, reconf=Reconf())['value'] == base['value']
        # the active path (finer integer scale) with every term zero reaches the same value exactly
        z = Reconf(kappa=1.0, setup=0.0, dist=np.zeros((4, 4)), d0=np.zeros(4), pace=pace(tasks, sd))
        assert alloc_v2.solve_real(tasks, inv, R, reconf=z)['value'] == base['value']
        s = stub(tasks, NONE)
        assert alloc_v2.solve_real(tasks, inv, R, reconf=z, **s)['value'] == alloc_v2.solve_real(tasks, inv, R, **s)['value']


@pytest.mark.parametrize('sd', range(4))
def test_value_non_increasing_in_kappa_distance_and_setup(sd):
    tasks, inv = synth(sd, K=4); R = 1 + sd % 2
    D, d0 = sites(4, sd); pc = pace(tasks, sd)
    v = lambda **k: alloc_v2.solve_real(tasks, inv, R, reconf=Reconf(pace=pc, **k))['value']
    ks = [v(kappa=k) for k in (0.0, 0.5, 1.0, 2.0, 4.0)]
    assert all(a >= b - 1e-6 for a, b in zip(ks, ks[1:])), ks
    ts = [v(dist=m * D, d0=m * d0) for m in (0.0, 0.5, 1.0, 2.0, 4.0)]
    assert all(a >= b - 1e-6 for a, b in zip(ts, ts[1:])), ts
    ss = [v(setup=s, dist=D) for s in (0.0, 30.0, 120.0, 600.0)]
    assert all(a >= b - 1e-6 for a, b in zip(ss, ss[1:])), ss
    s = stub(tasks, NONE)                                     # the capacity path too
    kc = [alloc_v2.solve_real(tasks, inv, R, reconf=Reconf(kappa=k, setup=60.0, dist=D, d0=d0, pace=pc), **s)['value']
          for k in (0.0, 1.0, 4.0)]
    assert kc[0] >= kc[1] - 1e-6 >= kc[2] - 2e-6, kc


V_TOY = (460.0, 437.0, 503.0)


def toy():
    """3 tasks, one column each, R = 1 (the robot serves two of them).  Task 0 and 1: core + wheel (same body),
    task 2: core + wheel + grip (another body).  Sites on a line at x = 0, 10, 30 m, depot at x = 0, pace 1 s/m.
    Column values V_TOY (graded, chosen for the hand cases below)."""
    tasks = []
    for k, (t, extra, a) in enumerate(((100, None, 0), (120, None, 0), (50, G, 1))):
        bill = np.zeros((1, len(TYPES)), np.int8); bill[0, TI['core']] = 1; bill[0, W] = 1
        if extra is not None:
            bill[0, extra] = 1
        tasks.append(dict(bill=bill, t=np.array([t], np.float32), v=np.array([V_TOY[k]]), a=np.array([a]), b=np.array([0])))
    inv = np.zeros(len(TYPES), int); inv[TI['core']] = 1; inv[W] = 1; inv[G] = 1
    x = np.array([0.0, 10.0, 30.0])
    return tasks, inv, np.abs(x[:, None] - x[None]), x, [np.ones(1)] * 3


def test_toy_hand_computed():
    tasks, inv, D, d0, pc = toy()
    aw, ag, dt = attach_cost(P3)[W], attach_cost(P3)[G], P3.T_DETACH      # 10, 31, 5 s
    for kappa, setup in ((1.0, 0.0), (0.0, 0.0), (4.0, 0.0), (1.0, 50.0), (2.0, 200.0)):
        rc = Reconf(kappa=kappa, setup=setup, dist=D, d0=d0, pace=pc)
        # every ordered pair (a, b): the robot builds a's body at the depot, travels d0[a], serves a, travels |a-b|,
        # rebuilt to b's body (attach the grip, or detach it), serves b.  Single tasks: build + d0.
        cand = {}
        for a in range(3):
            cand[(a,)] = V_TOY[a] - kappa * (aw + (ag if a == 2 else 0)) - d0[a]
            for b in range(3):
                if a == b:
                    continue
                reb = 0.0 if {a, b} <= {0, 1} else (kappa * ag + setup if b == 2 else kappa * dt + setup)
                cand[(a, b)] = (V_TOY[a] + V_TOY[b] - kappa * (aw + (ag if a == 2 else 0))
                                - reb - d0[a] - D[a, b])
        best = max(cand.values())
        r = alloc_v2.solve_real(tasks, inv, 1, reconf=rc)
        assert r['value'] == pytest.approx(best, abs=1e-6), (kappa, setup, cand)
        ev = reconf_cost(tasks, r['plan'], r['pairs'], rc)
        seq = max(cand, key=cand.get)
        assert ev['travel'] == pytest.approx(d0[seq[0]] + (D[seq] if len(seq) == 2 else 0.0))
    # hand values, kappa 1 (catalogue v0: aw 10, ag 31): 0 -> 2 = 460 + 503 - 10 - 31 - 0 - 30 = 892 beats
    # 0 -> 1 = 460 + 437 - 10 - 0 - 10 = 877; with setup 50 the rebuild costs 50 more: 0 -> 2 = 842 < 877, so 0 -> 1
    # (same body, no rebuild) wins.  Written with aw / ag so that the test holds on either catalogue.
    v02, v01 = 460 + 503 - aw - ag - 30, 460 + 437 - aw - 10
    assert alloc_v2.solve_real(tasks, inv, 1, reconf=Reconf(dist=D, d0=d0, pace=pc))['value'] == pytest.approx(max(v02, v01))
    assert alloc_v2.solve_real(tasks, inv, 1, reconf=Reconf(setup=50.0, dist=D, d0=d0, pace=pc))['value'] == pytest.approx(
        max(v02 - 50, v01))
    assert alloc_v2.solve_real(tasks, inv, 1)['value'] == pytest.approx(460 + 503 - aw - ag)   # no travel: 0 -> 2


def test_speed_formula():
    class L:                                                  # bv0 as base.base_props: wheel R*w0, track TRACK_V, x0.5 feet
        bv0 = np.array([P3.WHEEL_R * P3.WHEEL_W0, P3.TRACK_V, 0.5 * P3.WHEEL_R * P3.WHEEL_W0])
    assert alloc_v2.speed(L, [0, 1, 2]) == pytest.approx(0.6 * L.bv0)


# ------------------------------------------------------------------------------------------------ S stages
@pytest.mark.parametrize('sd', range(8))
def test_S2_matches_two_stage_code(sd):
    tasks, inv = synth(sd, K=4); R = 1 + sd % 2
    assert alloc_v2.solve_real_S(tasks, inv, R, 2)['value'] == pytest.approx(alloc_v2.solve_real(tasks, inv, R)['value'])
    D, d0 = sites(4, sd); rc = Reconf(kappa=2.0, setup=40.0, dist=D, d0=d0, pace=pace(tasks, sd))
    assert alloc_v2.solve_real_S(tasks, inv, R, 2, reconf=rc)['value'] == pytest.approx(alloc_v2.solve_real(tasks, inv, R, reconf=rc)['value'])
    for need, strip in ((NONE, (NONE, 0)), (NONE, None), (HELP, (NONE, 0)), (NONE, (HELP, 0))):
        s = stub(tasks, need, strip=strip)
        a = alloc_v2.solve_real(tasks, inv, R, **s)['value']
        assert alloc_v2.solve_real_S(tasks, inv, R, 2, **s)['value'] == pytest.approx(a), (need, strip)
        for kw in (dict(default=HELP), dict(prop=1, cap=1), dict(rail=1)):
            a = alloc_v2.solve_real(tasks, inv, R, **s, **kw)['value']
            assert alloc_v2.solve_real_S(tasks, inv, R, 2, **s, **kw)['value'] == pytest.approx(a), (need, strip, kw)


def test_S_more_stages_never_worse_and_one_robot_serves_all():
    tasks, inv, D, d0, pc = toy()
    aw, ag = attach_cost(P3)[W], attach_cost(P3)[G]
    v = [alloc_v2.solve_real(tasks, inv, 1, stages=S)['value'] for S in (1, 2, 3)]
    assert v[0] <= v[1] <= v[2]
    # S = 3, no travel: the robot serves all three (0, 1 same body; grip attached last): 1400 - aw - ag
    assert v[2] == pytest.approx(sum(V_TOY) - aw - ag)
    rc = Reconf(dist=D, d0=d0, pace=pc)
    r = alloc_v2.solve_real(tasks, inv, 1, stages=3, reconf=rc)
    assert r['value'] == pytest.approx(sum(V_TOY) - aw - ag - 30)          # 0 -> 1 -> 2 along the line: 30 m
    assert reconf_cost(tasks, r['plan'], r['pairs'], rc)['travel'] == pytest.approx(30.0)
    for sd in range(4):
        tasks, inv = synth(sd, K=4)
        a, b = (alloc_v2.solve_real(tasks, inv, 1, stages=S, **stub(tasks, NONE))['value'] for S in (2, 4))
        assert b >= a - 1e-6


@pytest.mark.parametrize('sd', range(6))
def test_empty_stage_cut_keeps_the_optimum(sd, monkeypatch):
    tasks, inv = synth(sd, K=4); R = 1 + sd % 2
    D, d0 = sites(4, sd); rc = Reconf(kappa=1.5, setup=20.0, dist=D, d0=d0, pace=pace(tasks, sd))
    on = [alloc_v2.solve_real(tasks, inv, R, stages=4, reconf=rc, **kw)['value'] for kw in ({}, stub(tasks, NONE))]
    monkeypatch.setattr(alloc_v2, 'SYM_S', False)
    off = [alloc_v2.solve_real(tasks, inv, R, stages=4, reconf=rc, **kw)['value'] for kw in ({}, stub(tasks, NONE))]
    assert on == pytest.approx(off)


@pytest.mark.parametrize('stages', (2, 3))
def test_rebuild_at_depot_hand_enumerated(stages):
    """Depot at x = 40 (d0 = 40, 30, 10): a body change between a and b goes a -> depot -> b."""
    tasks, inv, D, _, pc = toy()
    d0 = np.array([40.0, 30.0, 10.0])
    aw, ag, dt = attach_cost(P3)[W], attach_cost(P3)[G], P3.T_DETACH
    bodyk = lambda k: 1 if k == 2 else 0
    for kappa, setup in ((1.0, 0.0), (0.0, 0.0), (1.0, 50.0)):
        rc = Reconf(kappa=kappa, setup=setup, dist=D, d0=d0, pace=pc, rebuild_at='depot')
        cand = {}
        import itertools
        for n in range(1, stages + 1):
            for seq in itertools.permutations(range(3), n):
                v = sum(V_TOY[k] for k in seq) - kappa * (aw + (ag if seq[0] == 2 else 0)) - d0[seq[0]]
                for a, b in zip(seq, seq[1:]):
                    if bodyk(a) == bodyk(b):
                        v -= D[a, b]
                    else:
                        v -= kappa * (ag if b == 2 else dt) + setup + d0[a] + d0[b]
                cand[seq] = v
        r = alloc_v2.solve_real(tasks, inv, 1, stages=stages, reconf=rc)
        assert r['value'] == pytest.approx(max(cand.values()), abs=1e-6), (kappa, setup)
        seq = max(cand, key=cand.get)
        ev = reconf_cost(tasks, r['plan'], r['pairs'], rc)
        exp = d0[seq[0]] + sum(D[a, b] if bodyk(a) == bodyk(b) else d0[a] + d0[b] for a, b in zip(seq, seq[1:]))
        assert ev['travel'] == pytest.approx(exp)
        site = alloc_v2.solve_real(tasks, inv, 1, stages=stages, reconf=Reconf(kappa=kappa, setup=setup, dist=D, d0=d0, pace=pc))
        assert r['value'] <= site['value'] + 1e-6          # triangle inequality: the depot detour never helps


def test_rebuild_at_validation():
    with pytest.raises(ValueError):
        Reconf(dist=np.zeros((2, 2)), pace=[np.ones(1)] * 2, rebuild_at='depot')
    with pytest.raises(ValueError):
        Reconf(rebuild_at='moon')


# ------------------------------------------------------------------------------------------------ v2 lazy loop
class FakeAsm:
    """Assembly stand-in: needs from a table keyed by body pairs (default NONE), no helpers."""
    def __init__(self, tasks, need_of):
        from types import SimpleNamespace
        nb = max(int(c['b'].max()) for c in tasks) + 1
        self.levels = np.array([1.0]); self.need_of = need_of
        self.L = SimpleNamespace(bbill=np.zeros((nb, len(TYPES)), int))
        self.L.bbill[:, TI['core']] = 1

    def first(self, c):
        return np.zeros(len(c['t']), int), np.zeros(len(c['t']), int)

    def strip(self, c):
        return [(NONE, 0)] * len(c['t'])

    def helper_level(self, c):
        return np.full(len(c['t']), -1)

    def kits(self, *a):
        return [None]

    def need(self, src, dst):
        return self.need_of(src, dst), 0


@pytest.mark.parametrize('sd', range(4))
def test_v2_bounds_bracket_the_full_model(sd):
    """v2 with lazy classification vs the model with every pair classified up front: lo <= opt <= hi, exact => equal."""
    tasks, inv = synth(sd, K=4); R = 1 + sd % 2
    need_of = lambda s, d: HELP if (s[0] + d[0]) % 3 == 0 else NONE    # some rebuilds impossible (no helper)
    asm = FakeAsm(tasks, need_of)
    full = {}
    for a in range(4):
        for b in range(4):
            if a != b:
                for j0 in range(len(tasks[a]['t'])):
                    for j1 in range(len(tasks[b]['t'])):
                        b0 = (int(tasks[a]['a'][j0]), int(tasks[a]['b'][j0])); b1 = (int(tasks[b]['a'][j1]), int(tasks[b]['b'][j1]))
                        if b0 != b1:
                            full[a, j0, b, j1] = (need_of(b0, b1), 0)
    for S in (3, 4):
        s = stub(tasks, NONE)
        opt = alloc_v2.solve_real(tasks, inv, R, stages=S, known=full, **s)['value']
        r = alloc_v2.realizable_optimum(asm, tasks, inv, R, stages=S, det_time=5.0, budget=200.0)
        assert r['lo'] <= opt + 1e-6 <= r['hi'] + 2e-6, (S, r['lo'], opt, r['hi'])
        if r['exact']:
            assert r['lo'] == pytest.approx(opt)
        assert r['hi'] <= sum(max(0, column_value(c).max()) for c in tasks) + 1e-6


@pytest.mark.parametrize('sd', range(6))
def test_chain_bound_is_an_upper_bound(sd):
    tasks, inv = synth(sd, K=4); R = 1 + sd % 2
    D, d0 = sites(4, sd)
    for rc in (None, Reconf(kappa=2.0, setup=30.0, dist=D, d0=d0, pace=pace(tasks, sd))):
        for S in (2, 3, 4):
            opt = alloc_v2.solve_real(tasks, inv, R, stages=S, reconf=rc)['value']
            cb = alloc_v2.chain_bound(tasks, inv, R, S, reconf=rc, det_time=20)
            assert cb['bound'] >= opt - 1e-6, (S, cb, opt)
    big = inv.copy(); big[big > 0] = 50; big[TI['core']] = R                # stock never binds: the bound is tight
    for S in (2, 4):
        opt = alloc_v2.solve_real(tasks, big, R, stages=S)['value']
        assert alloc_v2.chain_bound(tasks, big, R, S, det_time=20)['bound'] == pytest.approx(opt)


@pytest.mark.parametrize('sd', range(8))
def test_path_bound_is_an_upper_bound(sd):
    tasks, inv = synth(sd, K=4); R = 1 + sd % 2
    D, d0 = sites(4, sd); pc = pace(tasks, sd)
    for rc in (None, Reconf(kappa=2.0, setup=30.0, dist=D, d0=d0, pace=pc),
               Reconf(kappa=0.5, setup=10.0, dist=D, d0=d0, pace=pc, rebuild_at='depot')):
        for S in (1, 2, 3, 4):
            opt = alloc_v2.solve_real(tasks, inv, R, stages=S, reconf=rc)['value']
            assert alloc_v2.path_bound(tasks, R, S, reconf=rc)['bound'] >= opt - 1e-6, (S, rc)
    tasks, inv, D, d0, pc = toy()                              # one column per task: the bound is exact
    big = inv.copy(); big[big > 0] = 9; big[TI['core']] = 1
    rc = Reconf(dist=D, d0=d0, pace=pc)
    for S in (2, 3):
        assert alloc_v2.path_bound(tasks, 1, S, reconf=rc)['bound'] == pytest.approx(
            alloc_v2.solve_real(tasks, big, 1, stages=S, reconf=rc)['value'], abs=0.01)


def test_v2_lo_cols_plan_is_valid_and_mapped_back():
    tasks, inv = synth(3, K=4, n=8); R = 1
    asm = FakeAsm(tasks, lambda s, d: NONE)
    D, d0 = sites(4, 3); rc = Reconf(dist=D, d0=d0, pace=pace(tasks, 3))
    r = alloc_v2.realizable_optimum(asm, tasks, inv, R, stages=3, reconf=rc, det_time=5.0, budget=100.0, lo_cols=3,
                                    warm_s2=False, abstract_det=0)
    opt = alloc_v2.solve_real(tasks, inv, R, stages=3, reconf=rc, **stub(tasks, NONE))['value']
    assert r['lo'] <= opt + 1e-6 <= r['hi'] + 2e-6
    ev = alloc_v2.solve_real(tasks, inv, R, stages=3, reconf=rc, hint=r['plan'], **stub(tasks, NONE))
    assert all(0 <= j < len(tasks[k]['t']) for _, k, j in r['plan'])
