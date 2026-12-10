"""Allocation solvers: MIP vs brute force, DP vs MIP for one robot, skyline, baselines never beat the optimum."""
import itertools
import numpy as np
import pytest
from forge.analytic.params import TYPES, TI
from forge.analytic import alloc
from forge.analytic.alloc import solve_mip, solve_dp_single, greedy, plan_value, restrict, column_value
from forge.analytic.frontier import skyline

NT = len(TYPES)


def rand_tasks(r, K, ncol, types=('JH16', 'grip', 'lin', 'B300', 'JLb')):
    tasks = []
    for _ in range(K):
        bill = np.zeros((ncol, NT), np.int8); bill[:, TI['core']] = 1
        for t in types:
            bill[:, TI[t]] = r.integers(0, 3, ncol)
        tt = r.uniform(5, 200, ncol).astype(np.float32)
        tasks.append(dict(bill=bill, t=tt, a=np.arange(ncol), b=np.arange(ncol), idx=np.arange(ncol)))
    for c in tasks:            # graded per-column values (solver fixtures; drawn after the tables, which are unchanged)
        c['v'] = r.integers(150, 700, ncol).astype(float)
    return tasks


def brute_static(tasks, inv, R):
    att = alloc.attach_cost()
    best = 0.0
    for pick in itertools.product(*[range(-1, len(c['t'])) for c in tasks]):
        used = [k for k, j in enumerate(pick) if j >= 0]
        if len(used) > R:
            continue
        tot = sum(tasks[k]['bill'][pick[k]].astype(int) for k in used) if used else np.zeros(NT, int)
        if (tot > inv).any():
            continue
        v = sum(float(column_value(tasks[k])[pick[k]]) - tasks[k]['bill'][pick[k]].astype(float) @ att for k in used)
        best = max(best, v)
    return best


@pytest.mark.parametrize('seed', range(6))
def test_mip_matches_brute_force_static(seed):
    r = np.random.default_rng(seed)
    tasks = rand_tasks(r, 3, 4)
    inv = np.zeros(NT, int); inv[TI['core']] = 2
    for t in ('JH16', 'grip', 'lin', 'B300', 'JLb'):
        inv[TI[t]] = r.integers(1, 4)
    res = solve_mip(tasks, inv, R=2, S=1, time_limit=10, workers=1)
    assert res['status'] == 'optimal'
    assert res['value'] == pytest.approx(brute_static(tasks, inv, 2), abs=0.5)
    assert plan_value(tasks, res['plan'], inv, 2, 1)[0] == pytest.approx(res['value'], abs=0.5)
    st = alloc.solve_static(tasks, inv, 2)
    assert st['status'] == 'optimal' and st['value'] == pytest.approx(res['value'], abs=0.5)
    assert plan_value(tasks, st['plan'], inv, 2, 1)[0] == pytest.approx(st['value'], abs=0.5)


@pytest.mark.parametrize('seed', range(6))
def test_dp_matches_mip_single_robot_sequential(seed):
    r = np.random.default_rng(100 + seed)
    tasks = rand_tasks(r, 3, 5)
    inv = np.zeros(NT, int); inv[TI['core']] = 1
    for t in ('JH16', 'grip', 'lin', 'B300', 'JLb'):
        inv[TI[t]] = 2
    a = solve_dp_single(tasks, inv, S=3)
    b = solve_mip(tasks, inv, R=1, S=3, time_limit=10, workers=1)
    assert b['status'] == 'optimal'
    assert a['value'] == pytest.approx(b['value'], abs=0.5)
    assert plan_value(tasks, a['plan'], inv, 1, 3)[0] == pytest.approx(a['value'], abs=0.5)


@pytest.mark.parametrize('seed', range(4))
def test_baselines_never_beat_exact(seed):
    r = np.random.default_rng(200 + seed)
    tasks = rand_tasks(r, 4, 6)
    inv = np.zeros(NT, int); inv[TI['core']] = 2
    for t in ('JH16', 'grip', 'lin', 'B300', 'JLb'):
        inv[TI[t]] = r.integers(1, 3)
    for S in (1, 2):
        opt = solve_mip(tasks, inv, 2, S, time_limit=10, workers=1)['value']
        for lib in (alloc.lib_best, alloc.lib_frugal, alloc.lib_scarce_frontier):
            assert solve_mip(restrict(tasks, lib), inv, 2, S, time_limit=10, workers=1)['value'] <= opt + 0.5
        for my in (False, True):
            assert plan_value(tasks, greedy(tasks, inv, 2, S, myopic=my), inv, 2, S)[0] <= opt + 0.5


def test_skyline_is_exact():
    r = np.random.default_rng(3)
    bill = r.integers(0, 4, (300, 5)); t = np.round(r.uniform(0, 20, 300))
    k = set(skyline(bill, t).tolist())
    for i in range(300):
        dominated = any((bill[j] <= bill[i]).all() and t[j] <= t[i] and ((bill[j] < bill[i]).any() or t[j] < t[i])
                        for j in range(300) if j != i)
        dup = any((bill[j] == bill[i]).all() and t[j] == t[i] for j in k if j != i)
        assert (i in k) == (not dominated and not (dup and i not in k)) or dup
    kept = np.array(sorted(k))
    for i in kept:      # no kept row is strictly dominated by another kept row
        assert not any((bill[j] <= bill[i]).all() and t[j] <= t[i] and j != i for j in kept)
