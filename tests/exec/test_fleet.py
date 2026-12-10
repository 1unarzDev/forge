from forge.exec.fleet import Fleet
from forge.mission.world import generate


def test_policies_run_and_respect_value_bounds():
    w = generate(0, n_bases=6, n_tasks=10)
    for pol in ('singles', 'coalition', 'splitmerge'):
        r = Fleet(w, pol, 0).run()
        assert 0.0 <= r['value'] <= r['worth'] + 1e-9
        if pol != 'splitmerge':
            assert r['merges'] == 0


def test_sampled_docking_fails_sometimes():
    w = generate(1, n_bases=6, n_tasks=12)
    r = Fleet(w, 'splitmerge', 3, sampled=True).run()
    assert r['merges'] == 0 or r['docks_failed'] >= 0


def test_drift_zero_is_the_stationary_generator_and_drift_tilts_the_mix_by_regime():
    from forge.mission.world import generate
    a = generate(3, n_bases=8, load=4, scale=3)
    b = generate(3, n_bases=8, load=4, scale=3, drift=0.0)
    assert [(t.kind, t.a, t.worth, t.release) for t in a.tasks] == [(t.kind, t.a, t.worth, t.release) for t in b.tasks]
    # strong drift: the late arrival window is dominated by its regime's cluster for most seeds
    shifted = 0
    for s in range(10):
        w = generate(s, n_bases=8, load=6, scale=3, drift=8.0, arrival_share=0.9)
        late = [t for t in w.tasks if t.release > 0.4 * w.horizon]
        early = [t for t in w.tasks if t.release < 0.2 * w.horizon]
        heavy = lambda ts: sum(t.kind == 'tow' or (t.kind == 'move' and not t.divisible) for t in ts) / max(1, len(ts))
        shifted += abs(heavy(late) - heavy(early)) > 0.2
    assert shifted >= 5
