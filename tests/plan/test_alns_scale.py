"""Scaling options of the ALNS planner (window, reuse): exactness checks where they must be exact."""
import copy

from forge.exec.fleet import Fleet
from forge.mission.world import generate, generate_v2
from forge.plan.alns import ALNSFleet


def world(seed):
    return generate(seed, n_bases=6, n_tasks=12, load=4, scale=3)


def test_reuse_budget_one_equals_greedy():
    """Following the greedy continuation's trace until the next arrival is greedy itself (expected mode)."""
    for seed, r1 in ((0, False), (1, True)):
        w = world(seed)
        g = Fleet(w, 'splitmerge', 0, score='lam', lam=0.002, prune=True, r1=r1)
        a = ALNSFleet(w, budget=1, lam=0.002, r1=r1, reuse=True)
        assert g.run() == a.run()
        assert g.log == a.log
        assert a.stats['follows'] > 0


def test_reuse_searches_less_and_stays_valid():
    w = generate_v2(1, n_bases=8, load=4, scale=3)
    a = ALNSFleet(w, budget=8, lam=0.01257, r1=True, seeds=2)
    b = ALNSFleet(w, budget=8, lam=0.01257, r1=True, seeds=2, reuse=True)
    ra, rb = a.run(), b.run()
    assert 0.0 <= rb['value'] <= rb['worth'] + 1e-9
    assert b.stats['epochs'] < a.stats['epochs']


def test_window_and_reuse_never_see_future_arrivals():
    w = world(4)
    cut = sorted(t.release for t in w.tasks if t.release > 0)[len(w.tasks) // 4]
    w2 = copy.deepcopy(w)
    for tk in w2.tasks:
        if tk.release > cut:
            tk.worth *= 3.0
            tk.a, tk.b = tk.b, tk.a
    for kw in (dict(window=600.0), dict(reuse=True), dict(window=600.0, reuse=True)):
        a = ALNSFleet(w, budget=12, lam=0.002, rseed=5, **kw)
        b = ALNSFleet(w2, budget=12, lam=0.002, rseed=5, **kw)
        a.run(), b.run()
        assert [r for r in a.log if r[0] < cut] == [r for r in b.log if r[0] < cut]


def test_reuse_under_faults_layer_equals_greedy():
    """The decoder runs the faults layer's event hooks (go-home, charging ticks) like the executor, so with budget 1
    reuse still reproduces greedy exactly under --faults (expected mode)."""
    from forge.exec.faults import FaultConfig, attach
    for seed, soc0 in ((0, None), (1, (0.10, 0.45))):
        w = world(seed) if seed == 0 else generate_v2(seed, n_bases=8, load=4, scale=3)
        cfg = FaultConfig(seed=seed) if soc0 is None else FaultConfig(seed=seed, soc0=soc0)
        g = attach(Fleet(w, 'splitmerge', 0, score='lam', lam=0.02, prune=True, r1=True), cfg)
        a = attach(ALNSFleet(w, budget=1, lam=0.02, r1=True, reuse=True), cfg)
        assert g.run() == a.run() and g.log == a.log
        assert a.stats['follows'] > 0
