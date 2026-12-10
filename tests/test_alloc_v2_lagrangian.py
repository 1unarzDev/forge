"""Lagrangian baseline (D0048 item 6) on synthetic column tables."""
import numpy as np
import pytest
from forge.analytic import alloc
from forge.baselines import lagrangian
from test_alloc_v2 import synth


@pytest.mark.parametrize('seed', range(8))
def test_bounds_bracket_the_optimum(seed):
    tasks, inv = synth(seed, K=5, n=8)
    opt = alloc.solve_static(tasks, inv, 2)['value']
    tr = lagrangian.run(tasks, inv, 2)
    dec = alloc.solve_static(alloc.restrict([dict(c, idx=np.arange(len(c['t']))) for c in tasks], alloc.lib_best), inv, 2)['value']
    assert tr[0]['primal'] == pytest.approx(dec) and tr[0]['bodies'] == 5       # lambda = 0 is design-then-allocate
    b = [r['bodies'] for r in tr]; p = [r['primal'] for r in tr]; d = [r['dual'] for r in tr]
    assert b == sorted(b) and p == sorted(p) and d == sorted(d, reverse=True)
    assert p[-1] <= opt + 1e-6 and d[-1] >= opt - 1e-2 and b[-1] <= 5 * 8
    s = lagrangian.share_at(tr, opt, [5, 40])
    assert s[0] == pytest.approx(dec / opt) and s[1] == pytest.approx(p[-1] / opt)


def test_prices_help_when_the_best_bodies_collide():
    """Two tasks whose standalone-best bodies both want the single gripper: prices must find the split."""
    from forge.analytic.params import TYPES, TI
    def task(t_grip, t_plain, v_grip, v_plain):
        bill = np.zeros((2, len(TYPES)), np.int8); bill[:, TI['core']] = 1; bill[0, TI['grip']] = 1
        return dict(bill=bill, t=np.array([t_grip, t_plain], np.float32), v=np.array([v_grip, v_plain], float))
    tasks = [task(50, 200, 550.0, 400.0), task(50, 450, 550.0, 150.0)]     # the gripper body is worth more on both
    inv = np.zeros(len(TYPES), int); inv[TI['core']] = 2; inv[TI['grip']] = 1
    opt = alloc.solve_static(tasks, inv, 2)['value']
    tr = lagrangian.run(tasks, inv, 2)
    assert tr[0]['primal'] < opt and tr[-1]['primal'] == pytest.approx(opt) and tr[-1]['bodies'] <= 4


@pytest.mark.parametrize('seed', range(4))
def test_iterate0_is_design_then_allocate_with_an_unsolvable_task(seed):
    """A task with no column gets no body: iterate 0 evaluates `live` bodies (not K) and equals item 4's decoupled
    value, and the kept best plan is feasible and worth the final primal."""
    tasks, inv = synth(seed, K=4, n=6)
    tasks.insert(1, dict(bill=tasks[0]['bill'][:0], t=tasks[0]['t'][:0], a=tasks[0]['a'][:0], b=tasks[0]['b'][:0]))
    keep = {}
    tr = lagrangian.run(tasks, inv, 2, keep=keep)
    dec = alloc.solve_static(alloc.restrict([dict(c, idx=np.arange(len(c['t']))) for c in tasks], alloc.lib_best), inv, 2)['value']
    assert tr[0]['live'] == 4 and tr[0]['bodies'] == 4 and tr[0]['primal'] == pytest.approx(dec)
    assert 1 not in keep['evaluated'] and sum(len(v) for v in keep['evaluated'].values()) == tr[-1]['bodies']
    plan = [(r, 0, k, c) for r, (k, c) in enumerate(keep['plan'])]
    assert all(c in keep['evaluated'][k] for k, c in keep['plan'])
    # solve_static rounds each term to 0.1 s (alloc.SCALE); fractional v1 attach charges leave a rounding residue
    assert alloc.plan_value(tasks, plan, inv, 2, 1)[0] == pytest.approx(tr[-1]['primal'], abs=0.5)
