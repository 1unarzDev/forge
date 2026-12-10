"""Service-Adams type DP vs agent-level brute force on tiny instances (synthetic utilities and executor columns)."""
import itertools

import numpy as np
import pytest

from forge.oracle.sa_dp import brute_force, single_stage


def _random_options(rng, cap, n_tasks):
    comps = [c for c in itertools.product(*(range(k + 1) for k in cap)) if sum(c) >= 1]
    opts = {}
    for tid in range(n_tasks):
        div = bool(rng.random() < 0.4)
        n_items = int(rng.integers(1, 5)) if div else 1
        cols = []
        for c in comps:
            if rng.random() < 0.5:
                continue
            if div:
                kmax = int(rng.integers(1, n_items + 1))
                tab = {k: float(rng.uniform(0, 10)) * k for k in range(1, kmax + 1)}
            else:
                tab = {1: float(rng.uniform(0, 30))}
            cols.append((c, 'row', tab))
            if rng.random() < 0.3:                      # a second realisation of the same composition
                cols.append((c, 'block', {k: v * float(rng.uniform(0.5, 1.5)) for k, v in tab.items()}))
        opts[tid] = dict(div=div, n_items=n_items, cols=cols)
    return opts


@pytest.mark.parametrize('seed', range(12))
def test_dp_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    cap = [(2, 1), (1, 1, 1), (2, 1, 1), (3, 1)][seed % 4]
    opts = _random_options(rng, cap, 3)
    v, plan = single_stage(opts, cap)
    # brute force allows at most 2 coalitions per divisible task; with <= 4 agents the DP may use up to 4, so cap it
    for o in opts.values():
        if o['div']:
            o['n_items'] = min(o['n_items'], 4)
    bf = brute_force(opts, cap, max_coal=sum(cap))
    assert v == pytest.approx(bf, abs=1e-9)
    # the plan is feasible and adds up
    used = np.zeros(len(cap), int)
    for tid, comp, kind, k, val in plan:
        used += np.array(comp)
    assert (used <= np.array(cap)).all()
    assert sum(p[-1] for p in plan) == pytest.approx(v, abs=1e-9)


def test_divisible_task_takes_several_coalitions():
    cap = (3,)
    opts = {0: dict(div=True, n_items=3, cols=[((1,), 'row', {1: 5.0})]),
            1: dict(div=False, n_items=1, cols=[((3,), 'row', {1: 12.0})])}
    v, plan = single_stage(opts, cap)
    assert v == pytest.approx(15.0)                     # three single-tote coalitions beat the 3-agent job
    assert brute_force(opts, cap, max_coal=3) == pytest.approx(15.0)


def test_sa_k_bounded_greedy_is_within_k_plus_1_of_the_dp_on_one_stage():
    """Service & Adams Theorem 5.3 on the single-stage problem: greedy max-utility coalition-task pairs with <= k
    agents are within a factor k + 1 of the optimum (here k = total agents, synthetic utilities)."""
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        cap = (2, 1, 1)
        opts = _random_options(rng, cap, 4)
        for o in opts.values():
            o['div'], o['n_items'] = False, 1
            o['cols'] = [(c, kind, {1: tab[max(tab)]}) for c, kind, tab in o['cols']]
        opt, _ = single_stage(opts, cap)
        r, left, total = list(cap), set(opts), 0.0
        while True:
            best = None
            for tid in left:
                for c, kind, tab in opts[tid]['cols']:
                    if all(a <= b for a, b in zip(c, r)) and (best is None or tab[1] > best[0]):
                        best = (tab[1], tid, c)
            if best is None:
                break
            total += best[0]
            left.discard(best[1])
            r = [a - b for a, b in zip(r, best[2])]
        k = sum(cap)
        assert total <= opt + 1e-9 and (k + 1) * total >= opt - 1e-9
