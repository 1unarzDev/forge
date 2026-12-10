import copy

from forge.exec.baselines import SSIFleet
from forge.mission.world import generate, generate_v2
from forge.plan.reshape import ReshapeSSI


def world(seed):
    return generate(seed, n_bases=6, n_tasks=12, load=4, scale=3)


def gen(seed):
    return generate(seed, n_bases=6, n_tasks=12, load=4, scale=3)


def test_rounds_zero_is_ssi():
    for seed in (0, 1):
        w = world(seed)
        p = (2, 2, 1, 1)
        a, b = SSIFleet(w, partition=p, lam=0.005), ReshapeSSI(w, partition=p, lam=0.005, rounds=0)
        assert a.run() == b.run() and a.log == b.log


def test_reshape_runs_reshapes_and_conserves_units():
    w = generate_v2(2, n_bases=8, load=4, scale=3)
    for kw in (dict(), dict(samples=2, gen=lambda s: generate_v2(s, n_bases=8, load=4, scale=3)),
               dict(sampled=True, seed=3)):
        f = ReshapeSSI(w, partition=(2, 2, 2, 1, 1), lam=0.005, rounds=2, **kw)
        r = f.run()
        assert 0.0 <= r['value'] <= r['worth'] + 1e-9
        assert f.stats['merges'] + f.stats['splits'] > 0
        assert sorted(u for s in f.bodies.values() for u in s.units) == list(range(8))
        assert all(len(s.units) <= f.max_n for s in f.bodies.values())


def test_future_arrivals_invisible():
    """Decisions before a cut do not depend on tasks released after it (sampled futures come from the generator
    with the planner's own seeds, never from the mission)."""
    w = world(4)
    cut = sorted(t.release for t in w.tasks if t.release > 0)[len(w.tasks) // 4]
    w2 = copy.deepcopy(w)
    for tk in w2.tasks:
        if tk.release > cut:
            tk.worth *= 3.0
            tk.a, tk.b = tk.b, tk.a
    for kw in (dict(), dict(samples=2, gen=gen)):
        a = ReshapeSSI(w, partition=(2, 1, 1, 1, 1), lam=0.005, **kw)
        b = ReshapeSSI(w2, partition=(2, 1, 1, 1, 1), lam=0.005, **kw)
        a.run(), b.run()
        assert [r for r in a.log if r[0] < cut] == [r for r in b.log if r[0] < cut]


def test_options_run_and_moves_ablation():
    w = generate_v2(3, n_bases=8, load=4, scale=3)
    g = (lambda s: generate_v2(s, n_bases=8, load=4, scale=3))
    for kw in (dict(useful=1.0), dict(incremental=True), dict(samples=2, gen=g, screen=3)):
        r = ReshapeSSI(w, partition=(2, 2, 2, 1, 1), lam=0.005, **kw).run()
        assert 0.0 <= r['value'] <= r['worth'] + 1e-9
    m = ReshapeSSI(w, partition=(2, 2, 2, 1, 1), lam=0.005, moves=('merge',))
    m.run()
    assert m.stats['splits'] == 0
    s = ReshapeSSI(w, partition=(2, 2, 2, 1, 1), lam=0.005, moves=('split',))
    s.run()
    assert s.stats['merges'] == 0


def test_faults_layer_energy():
    """--faults: rounds=0 is SSI under the faults layer; merges and splits keep every unit's energy state (no unit
    below the reserve, units conserved)."""
    from forge.exec.faults import FaultConfig, attach
    w = generate_v2(2, n_bases=8, load=4, scale=3)
    for cfg in (FaultConfig(seed=2), FaultConfig(seed=2, soc0=(0.10, 0.45))):
        a = attach(SSIFleet(w, [3, 2, 2, 1], lam=0.005), cfg)
        b = attach(ReshapeSSI(w, [3, 2, 2, 1], lam=0.005, rounds=0), cfg)
        assert a.run() == b.run() and a.log == b.log
        r = attach(ReshapeSSI(w, [3, 2, 2, 1], lam=0.005, rounds=2), cfg)
        res = r.run()
        assert r.stats['merges'] + r.stats['splits'] > 0
        assert 0.0 <= res['value'] <= res['worth'] + 1e-9
        assert sorted(u for s in r.bodies.values() for u in s.units) == list(range(8))
        assert all(r.fx.wh[u] >= cfg.reserve * r.fx.cap[u] - 1e-6 for u in range(8))
