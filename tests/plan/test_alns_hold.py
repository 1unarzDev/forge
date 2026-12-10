from forge.exec.fleet import Fleet
from forge.mission.world import generate, generate_v2
from forge.plan.alns_hold import ALNSHold


def test_budget_one_equals_greedy():
    """The plain greedy decode never holds, and the executor's extra wait options are only taken from a plan."""
    for seed in (0, 1):
        w = generate(seed, n_bases=6, n_tasks=12, load=4, scale=3)
        for kw in (dict(), dict(reuse=True)):
            g = Fleet(w, 'splitmerge', 0, score='lam', lam=0.02, prune=True, r1=True, premerge=True)
            a = ALNSHold(w, budget=1, lam=0.02, r1=True, premerge=True, **kw)
            assert g.run() == a.run() and g.log == a.log


def test_hold_runs_valid():
    w = generate_v2(1, n_bases=8, load=4, scale=3)
    a = ALNSHold(w, budget=8, lam=0.02184, r1=True, premerge=True, prune=True, reuse=True, seeds=2, rseed=3)
    r = a.run()
    assert 0.0 <= r['value'] <= r['worth'] + 1e-9
    assert sorted(u for s in a.bodies.values() for u in s.units) == list(range(8))
