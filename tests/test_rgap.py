"""R-GAP ladder (forge.baselines.lagrangian2) on synthetic column tables with a fake assembly model."""
import numpy as np
import pytest
from forge.analytic import alloc_v2
from forge.analytic.alloc_v2 import NONE, RAIL, PROP, HELP
from forge.analytic.params import TYPES, TI
from forge.baselines import lagrangian2 as L2
from test_alloc_v2 import synth

DEPOT = dict(scenario='pre', rail=1, prop=0)                 # helpers pre-assembled, one rail slot
DEPOT_RAILPROP = dict(DEPOT, prop=1)                         # the same plus a parking prop


class Asm:
    """Rebuilds between bodies of different arm parity need a helper, the others a rail slot; first builds of odd arms
    need a prop (not in the depot); strips are free; one helper kit (a core and a gripper) at the single level."""
    levels = np.array([1.0])

    class L:
        bbill = np.zeros((1, len(TYPES)), int); bbill[0, TI['core']] = 1
        valid = np.ones((1, 1), bool)

    def __init__(self, kit=True):
        self.kit, self.calls = kit, 0

    def need(self, src, dst):
        self.calls += 1
        if src is None:
            return (PROP if dst[0] % 2 else NONE), 0
        if dst[0] == 0:
            return NONE, 0
        return (HELP if (src[0] - dst[0]) % 2 else RAIL), 0

    def first(self, c):
        r = [self.need(None, (a, b)) for a, b in zip(c['a'], c['b'])]
        return np.array([x[0] for x in r], int), np.array([x[1] for x in r], int)

    def strip(self, c):
        return [self.need((a, b), (0, b)) for a, b in zip(c['a'], c['b'])]

    def helper_level(self, c):
        return np.full(len(c['t']), -1)

    def kits(self, inv, scenario, rail, prop):
        if not self.kit:
            return [None]
        bill = np.zeros(len(TYPES), int); bill[TI['grip']] = 1
        return [dict(body=(2, 0), bill=bill, need=NONE)] if inv[TI['grip']] >= 1 else [None]


def mission(seed):
    tasks, inv = synth(seed, K=4, n=5)
    inv[TI['core']] = 3
    return tasks, inv, 3


def test_configs_are_fixed():
    c = L2.configs()
    assert len(c) == 20 and c == L2.configs() and all(x['iters'] <= 60 for x in c)
    assert {x['cap_step'] for x in c} >= {0.0} and len({tuple(x.values()) for x in c}) == 20


@pytest.mark.parametrize('seed', range(6))
def test_repair_le_abstract(seed):
    tasks, inv, R = mission(seed)
    asm = L2.Counted(Asm())
    ab = alloc_v2.solve_real(tasks, inv, R)
    rep = L2.realize(asm, tasks, L2.plan_cols(ab['plan']), inv, R, DEPOT)
    assert rep['value'] <= ab['value'] + 1e-6
    run = L2.run2(asm, tasks, inv, R, DEPOT, iters=15)
    for p in run['plans']:
        assert L2.realize(asm, tasks, L2.plan_cols(p['plan']), inv, R, DEPOT)['value'] <= p['value'] + 1e-6


@pytest.mark.parametrize('seed', range(6))
def test_l3_ge_l2_on_the_same_bodies(seed):
    tasks, inv, R = mission(seed)
    asm = L2.Counted(Asm())
    run = L2.run2(asm, tasks, inv, R, DEPOT, iters=15)
    best = run['plans'][run['traj'][-1]['abs_id']]
    l2 = L2.Repairs(asm, tasks, inv, R, DEPOT)(best['plan'])['value']
    l3 = L2.realize(asm, tasks, run['seen'], inv, R, DEPOT)['value']
    assert l3 >= l2 - 1e-6
    assert run['traj'][-1]['real'] >= l2 - 1e-6 or l3 >= l2 - 1e-6


@pytest.mark.parametrize('seed', range(6))
def test_J_bounds_every_arm(seed):
    tasks, inv, R = mission(seed)
    row, plans = L2.ladder(Asm(), tasks, inv, R, DEPOT, dict(theta0=1.0, patience=3, iters=15, cap_step=0.0),
                           dict(theta0=0.5, patience=2, iters=10, cap_step=0.0), dict(theta0=1.0, patience=3, iters=15, cap_step=0.1))
    assert row['J_exact']
    for a in L2.ARMS:
        assert row[a] <= row['J_lo'] + 1e-6, (a, row[a], row['J_lo'])
    assert row['L1'] <= row['abs_L1'] + 1e-6 and row['L0'] <= row['abs_L0'] + 1e-6 and row['L2'] <= row['abs_L2'] + 1e-6
    assert row['L4'] >= 0 and row['L_runs'] == 3 and not row['arm_above_J']
    assert row['need_J'] > 0 and {'J', 'L0', 'L1', 'L2', 'L3', 'L4'} <= set(plans)


@pytest.mark.parametrize('seed', range(4))
def test_iterate0_is_design_then_allocate_and_dual_bounds(seed):
    from forge.analytic import alloc
    tasks, inv, R = mission(seed)
    run = L2.run2(Asm(), tasks, inv, R, DEPOT, iters=30, realize_iter=False)
    best = [int(alloc.lib_best(c)[0]) for c in tasks]
    assert {k: js[0] for k, js in run['seen'].items()} == dict(enumerate(best))
    opt = alloc_v2.solve_real(tasks, inv, R)['value']
    assert all(r['dual'] >= opt - 1e-3 for r in run['traj']) and run['traj'][-1]['primal'] <= opt + 1e-6


def test_capacity_prices_steer_away_from_uncovered_first_builds():
    """Two tasks; each task's best column has an odd arm (first build needs a prop the depot lacks, no helper kit).
    Without capacity prices the design keeps proposing them; with prices the design moves to the even arms."""
    def task(a_best, a_alt, t_best, t_alt):
        bill = np.zeros((2, len(TYPES)), np.int8); bill[:, TI['core']] = 1
        return dict(bill=bill, t=np.array([t_best, t_alt], np.float32), v=500.0 - np.array([t_best, t_alt], float),
                    a=np.array([a_best, a_alt]), b=np.zeros(2, int))
    tasks = [task(1, 2, 50, 60), task(3, 4, 50, 70)]
    inv = np.zeros(len(TYPES), int); inv[TI['core']] = 2
    asm = Asm(kit=False)
    r0 = L2.run2(asm, tasks, inv, 2, DEPOT, iters=10, cap_step=0.0)
    r1 = L2.run2(asm, tasks, inv, 2, DEPOT, iters=10, cap_step=0.3)
    assert r0['traj'][-1]['real'] == 0.0                     # odd arms are never buildable here
    assert r1['traj'][-1]['real'] > 0.0 and any(len(js) > 1 for js in r1['seen'].values())


def test_counted_records_distinct_transitions():
    c = L2.Counted(Asm())
    c.need(None, (1, 0)); c.need(None, (1, 0)); c.need((1, 0), (2, 0)); c.need((2, 0), (2, 0))
    assert c.calls == 2


@pytest.mark.parametrize('seed', range(4))
def test_ladder_l3_ge_l2_with_one_config(seed):
    tasks, inv, R = mission(seed)
    c = dict(theta0=1.0, patience=3, iters=15, cap_step=0.0)
    row, _ = L2.ladder(Asm(), tasks, inv, R, DEPOT, c, c, c)
    assert row['L_runs'] == 1 and row['L3'] >= row['L2'] - 1e-6 and row['L4'] == pytest.approx(row['L3'])


@pytest.mark.parametrize('seed', range(4))
def test_widened_depot_relaxes_capacity(seed):
    """Widening the depot by a prop (DEPOT_RAILPROP).  With cap=None one rail slot already serves every transition, so
    extra rail slots change nothing; the prop is the smallest widening.  It can only help."""
    tasks, inv, R = mission(seed)
    base = alloc_v2.realizable_optimum(Asm(kit=False), tasks, inv, R, **DEPOT)
    wide = alloc_v2.realizable_optimum(Asm(kit=False), tasks, inv, R, **DEPOT_RAILPROP)
    two = alloc_v2.realizable_optimum(Asm(kit=False), tasks, inv, R, **dict(DEPOT, rail=2))
    assert wide['lo'] >= base['lo'] - 1e-6 and two['lo'] == pytest.approx(base['lo'])
