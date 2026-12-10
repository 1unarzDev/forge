"""Frozen-body kit at t=0 (forge.exec.fleet.frozen_kit)."""
from forge.exec.baselines import GRIDS, SSIFleet
from forge.exec.fleet import BASE_ORDER, MOUNTABLE, Fleet, Unit, compose, frozen_kit
from forge.mission.world import generate_v2


def kit(world, part, rule):
    inv = world.inventory
    units = [Unit(i, k) for i, k in enumerate(k for k in BASE_ORDER for _ in range(inv.get(k, 0)))]
    frozen_kit(units, part, {a: inv.get(a, 0) for a in MOUNTABLE}, rule)
    return units


def bodies(units, part):
    out, i = [], 0
    for sz in part:
        out.append(units[i:i + sz])
        i += sz
    return out


def test_spread_leaves_no_body_without_a_tote_slot_and_mounts_everything():
    w = generate_v2(9, n_bases=8, load=4, scale=3)
    inv = w.inventory
    for part, rule in [(p, r) for p in ([3, 2, 2, 1], [1] * 8, [2, 2, 2, 1, 1], [4, 4], [2, 2, 2, 2], [3, 3, 2])
                       for r in ('spread', 'balanced')]:
        us = kit(w, part, rule)
        assert all(compose(b).slots() >= 1 for b in bodies(us, part)), part
        for a in MOUNTABLE:
            assert sum(u.att.count(a) for u in us) == inv.get(a, 0)
            assert all(u.att.count(a) <= 1 for u in us)
    # the audit case: round-robin left a two-arm body and a gripper single with no slot
    rr = bodies(kit(w, [3, 2, 2, 1], 'roundrobin'), [3, 2, 2, 1])
    assert [compose(b).slots() for b in rr][2:] == [0, 0]


def test_fleet_kit_kwarg_and_class_default():
    w = generate_v2(9, n_bases=8, load=4, scale=3)
    a = SSIFleet(w, (3, 2, 2, 1), lam=0.01, kit='roundrobin')
    b = SSIFleet(w, (3, 2, 2, 1), lam=0.01)
    assert a.kit == 'roundrobin' and b.kit == Fleet.FROZEN_KIT == 'spread'
    assert [u.att for u in a.units] == [u.att for u in kit(w, [3, 2, 2, 1], 'roundrobin')]
    assert {g['kit'] for g in GRIDS['ssi']} == {'spread', 'roundrobin'}


def test_body_groups_orders():
    from forge.exec.fleet import body_groups
    assert body_groups([3, 2, 2, 1], 8, 'strong') == [[0, 1, 2], [3, 4], [5, 6], [7]]
    assert body_groups([3, 2, 2, 1], 8, 'weak') == [[5, 6, 7], [3, 4], [1, 2], [0]]
    assert body_groups([3, 2, 2, 1], 8, 'mixed') == [[0, 6, 7], [1, 5], [2, 4], [3]]
    for p in ([1] * 8, [4, 4], [3, 3, 2], [8], [5, 1, 1, 1]):
        for r in ('strong', 'weak', 'mixed'):
            g = body_groups(p, 8, r)
            assert [len(x) for x in g] == p and sorted(u for x in g for u in x) == list(range(8))


def test_order_kwarg_strong_is_the_old_fleet_and_others_permute_bases():
    from forge.exec.baselines import ITAGSFleet, MenuFleet, grids
    w = generate_v2(9, n_bases=8, load=4, scale=3)
    old = SSIFleet(w, (3, 2, 2, 1), lam=0.01)
    new = SSIFleet(w, (3, 2, 2, 1), lam=0.01, order='strong')
    assert old.order == Fleet.FROZEN_ORDER == 'strong'
    assert [s.units for s in old.bodies.values()] == [s.units for s in new.bodies.values()]
    assert [u.att for u in old.units] == [u.att for u in new.units]
    assert old.run() == new.run() and old.log == new.log
    weak = SSIFleet(w, (3, 2, 2, 1), lam=0.01, order='weak')
    assert [s.units for s in weak.bodies.values()] == [[5, 6, 7], [3, 4], [1, 2], [0]]
    assert all(compose([weak.units[u] for u in s.units]).slots() >= 1 for s in weak.bodies.values())
    for cls, kw in ((ITAGSFleet, dict(alpha=0.5)), (MenuFleet, {})):
        f = cls(w, (3, 2, 2, 1), order='mixed', **kw)
        assert [s.units for s in f.bodies.values()] == [[0, 6, 7], [1, 5], [2, 4], [3]]
        r = f.run()
        assert 0.0 <= r['value'] <= r['worth'] + 1e-9
    assert {(g['order'], g['kit']) for g in GRIDS['ssi']} == {('strong', 'spread'), ('weak', 'spread'),
                                                              ('mixed', 'spread'), ('strong', 'roundrobin')}
    for n in (8, 20, 50, 100):
        for name, g in grids(n, 528).items():
            assert len(g) <= 528, (n, name, len(g))
