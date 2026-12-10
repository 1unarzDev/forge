"""Opt-in generator knobs (mission validation): defaults reproduce the dev generator; knobs change only their draws."""
from forge.mission.world import generate


def _sig(w):
    return (repr(w.xy.tolist()), repr([vars(e) for e in w.edges]), repr([vars(t) for t in w.tasks]), repr(w.inventory))


def test_explicit_defaults_are_identical():
    for s in range(5):
        a = generate(s, n_bases=8, load=4.0, scale=3.0)
        b = generate(s, n_bases=8, load=4.0, scale=3.0, wet_slope=(5, 12), reach_h=(0.5, 1.4), tow_mass=(40, 160),
                     crate_mass=(25, 45), n_big=None)
        assert _sig(a) == _sig(b) and a.name == b.name


def test_knobs_bound_their_draws():
    import math
    for s in range(8):
        w = generate(s, n_bases=8, load=4.0, scale=3.0, wet_slope=(3, 7), reach_h=(0.3, 1.05), tow_mass=(10, 60),
                     crate_mass=(30, 90), n_big=1)
        wet = [e for e in w.edges if e.surface == 'wet'][0]
        assert 3 <= math.degrees(wet.slope) <= 7
        assert all(0.3 <= t.height <= 1.05 for t in w.tasks if t.kind == 'reach')
        assert all(10 <= t.mass <= 60 for t in w.tasks if t.kind == 'tow')
        assert all(30 <= t.mass <= 90 for t in w.tasks if t.kind == 'move' and t.length == 0.6)
        assert w.inventory['Bbig'] == 1 and sum(w.inventory[k] for k in ('Bm435', 'Bm312', 'Bm117', 'Bbig')) == 8
        d = generate(s, n_bases=8, load=4.0, scale=3.0)
        assert [t.kind for t in w.tasks] == [t.kind for t in d.tasks]      # same task sequence, only ranges differ


def test_v2_only_changes_what_it_names():
    from forge.mission.world import generate, generate_v2
    a = generate(4, n_bases=8, load=4.0, scale=3.0)
    b = generate(4, n_bases=8, load=4.0, scale=3.0, arrivals='warehouse')
    assert [(t.kind, t.a, t.b, t.mass, t.n_items) for t in a.tasks] == [(t.kind, t.a, t.b, t.mass, t.n_items) for t in b.tasks]
    assert [t.release for t in a.tasks] != [t.release for t in b.tasks]
    assert all(0 <= t.release <= 0.6 * b.horizon for t in b.tasks)
    c = generate(4, n_bases=8, load=4.0, scale=3.0, items='warehouse')
    assert [t.release for t in a.tasks] == [t.release for t in c.tasks]
    assert all(1 <= t.n_items <= 12 for t in c.tasks if t.kind == 'move' and t.divisible)
    v = generate_v2(4)
    assert v.inventory['Bbig'] == 1 and all(0.3 <= t.height <= 1.05 for t in v.tasks if t.kind == 'reach')


def test_merge_split_knobs_default_identical():
    """W-a options: explicit None reproduces v1, and V2_0 reproduces the first v2, draw for draw."""
    from forge.mission.world import generate_v2, V2_0
    for s in range(4):
        a = generate(s, n_bases=8, load=4.0, scale=3.0)
        b = generate(s, n_bases=8, load=4.0, scale=3.0, rubble_gaps=None, heavy_obj=None, heavy_site=None,
                     phases=None)
        assert _sig(a) == _sig(b) and a.name == b.name
        c = generate_v2(s, **V2_0, **{k: None for k in V2_NEW})
        d = generate(s, n_bases=8, n_big=1, **V2_0)
        assert _sig(c) == _sig(d)


V2_NEW = ('rubble_gaps', 'heavy_obj', 'heavy_site', 'phases', 'steps', 'manip')


def test_rubble_gaps_only_change_gaps():
    for s in range(6):
        a = generate(s, n_bases=8, load=4.0, scale=3.0)
        b = generate(s, n_bases=8, load=4.0, scale=3.0, rubble_gaps=((0.15, 0.35), (0.1, 0.37)))
        assert repr([vars(t) for t in a.tasks]) == repr([vars(t) for t in b.tasks])
        ga, gb = [e.gap for e in a.edges], [e.gap for e in b.edges]
        diff = [i for i, (x, y) in enumerate(zip(ga, gb)) if x != y]
        assert len(diff) == 1 and 0.1 <= gb[diff[0]] <= 0.37
        assert [(e.a, e.b, e.slope, e.width, e.height, e.surface) for e in a.edges] == \
               [(e.a, e.b, e.slope, e.width, e.height, e.surface) for e in b.edges]


def test_heavy_obj_and_site_only_change_heavy_items():
    moved = 0
    for s in range(6):
        a = generate(s, n_bases=8, load=4.0, scale=3.0)
        b = generate(s, n_bases=8, load=4.0, scale=3.0, heavy_obj=(0.2, 0.3, 0.5))
        c = generate(s, n_bases=8, load=4.0, scale=3.0, heavy_site=(0.3, 0.3))
        rub = {e.b for e in a.edges if e.surface in ('wet', 'dusty')} - {a.depot}
        for x, y, z in zip(a.tasks, b.tasks, c.tasks):
            assert (x.kind, x.release, x.deadline, x.worth) == (y.kind, y.release, y.deadline, y.worth)
            assert (x.kind, x.release, x.deadline, x.worth, x.mass, x.length) == \
                   (z.kind, z.release, z.deadline, z.worth, z.mass, z.length)
            if x.kind != 'move' or x.divisible:
                assert vars(x) == vars(y) == vars(z)
            elif (x.a, x.b) != (z.a, z.b):
                moved += 1
                assert x.length == 0.6 and (z.a in rub or z.b in rub) and a.depot in (z.a, z.b)
        assert _sig(a)[:2] == _sig(b)[:2] == _sig(c)[:2] and a.inventory == b.inventory == c.inventory
    assert moved > 0


def test_phases_only_change_kinds():
    import pytest
    from forge.mission.world import V2_0
    changed = 0
    for s in range(4):
        a = generate(s, n_bases=8, load=4.0, scale=3.0, **V2_0)
        b = generate(s, n_bases=8, load=4.0, scale=3.0, phases=(3.0, 3), **V2_0)
        assert [t.release for t in a.tasks] == [t.release for t in b.tasks]
        assert _sig(a)[:2] == _sig(b)[:2] and a.inventory == b.inventory
        changed += [t.kind for t in a.tasks] != [t.kind for t in b.tasks]
    assert changed
    with pytest.raises(ValueError):
        generate(0, phases=(3.0, 3))


def test_v2_frozen_config():
    """generate_v2 = first v2 + W-a options; its rubble gaps are bridgeable (<= 0.36 m) and some crates cross the
    rubble zone."""
    from forge.mission.world import generate_v2, V2, V2_0
    assert V2 == dict(V2_0, rubble_gaps=((0.15, 0.35), (0.1, 0.36)), heavy_site=(0.25, 0.25), phases=None,
                      steps=(0.005, 0.0125), manip=True)          # paper-world-v1
    site = 0
    for s in range(8):
        w = generate_v2(s, load=4.0, scale=3.0)
        assert all(e.gap <= 0.36 for e in w.edges)
        rub = {e.b for e in w.edges if e.surface in ('wet', 'dusty')} - {w.depot}
        site += sum(t.kind == 'move' and t.length == 0.6 and (t.a in rub or t.b in rub) for t in w.tasks)
    assert site > 0
