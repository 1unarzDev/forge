from forge.exec.fleet import Fleet
from forge.mission.world import generate, generate_v2
from forge.plan.alns import ALNSFleet
from forge.plan.greedy_plus import ALNSPlus, GreedyPlus


def world(seed):
    return generate(seed, n_bases=6, n_tasks=12, load=4, scale=3)


def test_plain_equals_greedy():
    for seed in (0, 1):
        w = world(seed)
        g = Fleet(w, 'splitmerge', 0, score='lam', lam=0.02, prune=True, r1=True, premerge=True)
        p = GreedyPlus(w, fill=False, wait=0.0, lam=0.02, prune=True, r1=True, premerge=True)
        assert g.run() == p.run() and g.log == p.log
        a = ALNSFleet(w, budget=1, lam=0.02, r1=True, premerge=True)
        b = ALNSPlus(w, budget=1, lam=0.02, r1=True, premerge=True, fill=False, wait=0.0)
        assert a.run() == b.run() and a.log == b.log


def test_fill_and_wait_valid_and_incremental_exact():
    w = generate_v2(2, n_bases=8, load=4, scale=3)
    for kw in (dict(fill=True), dict(fill=False, wait=120.0), dict(fill=True, wait=120.0)):
        a = GreedyPlus(w, lam=0.03, prune=True, r1=True, premerge=True, **kw)
        b = GreedyPlus(w, lam=0.03, prune=True, r1=True, premerge=True, incremental=False, **kw)
        ra, rb = a.run(), b.run()
        assert 0.0 <= ra['value'] <= ra['worth'] + 1e-9
        assert ra == rb and a.log == b.log                 # incremental option cache stays exact with wait options
        assert sorted(u for s in a.bodies.values() for u in s.units) == list(range(8))


def test_fill_serves_at_least_as_many_tasks_when_lambda_blocks():
    w = generate_v2(1, n_bases=8, load=4, scale=3)
    g = GreedyPlus(w, fill=False, lam=0.2, prune=True, r1=True).run()
    f = GreedyPlus(w, fill=True, lam=0.2, prune=True, r1=True).run()
    assert f['tasks_done'] >= g['tasks_done']
