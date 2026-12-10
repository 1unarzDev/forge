import numpy as np
import pytest

from forge.exec.baselines import (GRIDS, ITAGSFleet, PriceFleet, RandomFleet, SSIFleet, make, partitions, tune)
from forge.exec.fleet import Fleet
from forge.mission.world import generate


@pytest.fixture(scope='module')
def w():
    return generate(3, n_bases=6, n_tasks=10)


def test_partitions_of_8_match_menu_budget():
    assert len(list(partitions(8))) == 22


@pytest.mark.parametrize('name', list(GRIDS))
def test_baselines_run_and_respect_value_bounds(w, name):
    params = {'ssi': dict(partition=(3, 2, 1)), 'itags': dict(partition=(3, 2, 1)), 'menu': dict(partition=(3, 2, 1)),
              'price-sm': dict(extended=True, kappa=5.0), 'random-sm': dict(n_max=4)}[name]
    f = make(name, w, 0, **params)
    r = f.run()
    assert 0.0 <= r['value'] <= r['worth'] + 1e-9
    assert r['value'] == pytest.approx(sum(l[-1] for l in f.log), abs=0.05)
    # no unit is ever lost or duplicated
    units = sorted(u for s in f.bodies.values() for u in s.units)
    assert units == list(range(6))
    for l in f.log:                                  # every job ends within the horizon and after it starts
        assert l[0] <= l[1] <= w.horizon


def test_frozen_baselines_never_merge_and_keep_their_partition(w):
    for cls in (SSIFleet, ITAGSFleet):
        f = cls(w, partition=(3, 2, 1))
        r = f.run()
        assert r['merges'] == 0
        assert sorted(len(s.units) for s in f.bodies.values()) == [1, 2, 3]


def test_ssi_with_singles_does_not_see_future_tasks():
    w = generate(5, n_bases=6, n_tasks=12)
    f = SSIFleet(w, partition=(1,) * 6)
    f.run()
    rel = {t.id: t.release for t in w.tasks}
    assert all(start >= rel[task] for start, _, task, *_ in f.log)


def test_price_planner_nests_the_greedy_policy(w):
    g = Fleet(w, 'splitmerge', 0, score='lam', lam=0.0, r1=True, prune=True).run()   # price-sm carries r1 + prune (12-07)
    p = PriceFleet(w).run()
    assert p['value'] == pytest.approx(g['value'])


def test_random_is_reproducible(w):
    a = RandomFleet(w, rseed=1).run()['value']
    assert a == RandomFleet(w, rseed=1).run()['value']


def test_itags_traits_from_mechanics(w):
    f = ITAGSFleet(w, partition=(3, 2, 1))
    big, small = sorted(f.bodies, key=lambda b: -len(f.bodies[b].units))[0], \
        sorted(f.bodies, key=lambda b: len(f.bodies[b].units))[0]
    tb = f.traits(dict(units=f.us(big), sig='big'))
    ts = f.traits(dict(units=f.us(small), sig='small'))
    assert tb['payload'] > ts['payload'] > 0
    assert tb['traction'] > ts['traction'] > 0


def test_tuner_respects_budget():
    rng = np.random.default_rng(0)
    truth = rng.random(44)
    calls = []

    def ev(c, m):
        calls.append((c, m))
        return truth[c] + 0.01 * m
    best, hist, used = tune(list(range(44)), ev, 6, 132)
    assert used == len(calls) <= 132
    assert len(hist[best]) == 6
    assert truth[best] >= np.sort(truth)[-3]
    best, hist, used = tune(list(range(22)), ev, 6, 132)        # exhaustive when it fits
    assert used == 132 and best == int(np.argmax(truth[:22]))


def _tune_reference(configs, evaluate, n_missions, budget):
    """tune() before the 2026-12-07 fix (kept to check decision identity where it did not crash)."""
    alive = list(range(len(configs)))
    hist = {c: [] for c in alive}
    used, i = 0, 0
    while i < n_missions:
        left = n_missions - i
        if len(alive) * left <= budget - used:
            jobs = [(c, m) for c in alive for m in range(i, n_missions)]
            for (c, m), s in zip(jobs, map(evaluate, *zip(*jobs))):
                hist[c].append(s)
            used += len(jobs)
            break
        if len(alive) > budget - used:
            if used == 0:
                raise ValueError('grid larger than the remaining budget')
            if budget - used <= 0:
                break
            alive = alive[:budget - used]
        for c, s in zip(alive, map(evaluate, alive, [i] * len(alive))):
            hist[c].append(s)
        used += len(alive)
        i += 1
        alive.sort(key=lambda c: -np.mean(hist[c]))
        fit = (budget - used) // max(1, n_missions - i)
        alive = alive[:fit] if fit >= len(alive) // 2 else alive[:max(1, len(alive) // 2)]
    best = max(alive, key=lambda c: (np.mean(hist[c]), -c))
    return best, hist, used


def test_tune_pool_sizes_that_emptied_the_pool_and_identity_elsewhere():
    """Successive halving emptied the pool when one survivor met less budget than missions left (worker 17: 260
    configs, 24 missions, budget 528; also 258-272 and 527 there, 68 / 71 / 131 at 6 missions and budget 132)."""
    rng = np.random.default_rng(3)
    for budget, n, sizes in ((528, 24, list(range(255, 275)) + [527, 220, 176, 60]),
                             (132, 6, [44, 60, 68, 71, 110, 131])):
        for k in sizes:
            S = rng.random((k, n))
            ev = lambda c, m: float(S[c, m])
            best, hist, used = tune(list(range(k)), ev, n, budget)
            assert used <= budget and 0 <= best < k and hist[best]
            try:
                ref = _tune_reference(list(range(k)), ev, n, budget)
            except (TypeError, ValueError):
                continue                                # the old crash
            assert (best, hist, used) == ref
