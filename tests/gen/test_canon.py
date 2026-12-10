"""GEN-REP: canonical form up to module symmetry, tree edit distance, skeleton classes, sampler."""
import os
os.environ.setdefault('FORGE_CATALOG', 'v1')

import numpy as np
import pytest

from forge.gen import bodyspec as B, canon, grammar as Gm
from forge.gen.bodyspec import BodySpec
from forge.sim.morph import Morph

T = B.default_types()
W2 = ('W2', 1, 0, 0, 0.0, 0.0, (), 0)


@pytest.fixture(scope='module')
def bodies():
    return canon.sample(120, seed=11, grammar=Gm.Grammar(stock=Gm.inventory('large')))[0]


def relabel(spec, rng):
    """The same physical body written differently: every unit turned by a random element of its symmetry group
    (ports renamed, rolls recomputed), units and mates listed in random order and direction, new unit ids."""
    R, _ = B.poses(spec, T)
    info = [T[t] for t in spec.types]
    g = [info[i].sym[int(rng.integers(len(info[i].sym)))] for i in range(spec.n)]

    def ren(i, pn):
        p = info[i].port(pn)
        x, n = g[i].T @ np.array(p.pos, float), g[i].T @ np.array(p.out, float)
        return next(q.name for q in info[i].spec.ports if q.kind == p.kind and q.part == p.part
                    and np.allclose(q.pos, x) and np.allclose(q.out, n))
    names = [f'k{j}' for j in rng.permutation(spec.n)]
    m = Morph()
    for i in rng.permutation(spec.n):
        m.add(names[i], spec.types[i])
    mates = spec.mates()
    for k in rng.permutation(len(mates)):
        a, pa, b, pb, _ = mates[k]
        qa, qb = ren(a, pa), ren(b, pb)
        roll = B.roll_of(info[a], qa, R[a] @ g[a], info[b], qb, R[b] @ g[b])
        assert roll is not None
        if rng.random() < 0.5:
            a, qa, b, qb = b, qb, a, qa
        m.attach(names[a], qa, names[b], qb, roll)
    return BodySpec.from_morph(m, root=names[0])


def test_canonical_form_is_invariant_under_symmetry_relabelling(bodies):
    rng = np.random.default_rng(3)
    changed = 0
    for b in bodies:
        k = canon.key(b)
        c = canon.canonical(b)
        assert canon.canonical(c) == c and B.validate(c, stock=None) == []
        for _ in range(3):
            r = relabel(b, rng)
            changed += (r.types, r.edges) != (b.ordered().types, b.ordered().edges)
            assert B.validate(r) == []
            assert canon.key(r) == k and canon.canonical(r) == c
    assert changed > 100                                         # the relabelling does change the written form


def test_canonical_form_separates_different_bodies(bodies):
    keys = {canon.key(b) for b in bodies}
    assert len(keys) == len({(c.types, c.edges, c.loops) for c in map(canon.canonical, bodies)})
    s = B.from_library_key((('JH16', 'B300', 'JLb'), 'G', 'T'), W2)
    k = canon.key(s)
    e = list(s.edges)
    j = s.types.index('JLb') - 1
    for roll, same in ((1, False), (2, True), (3, False)):       # a bend joint rolled by 180 deg is the same module
        e2 = list(e)
        e2[j] = e[j][:3] + (roll,)
        e2[j + 1] = e[j + 1][:3] + ((4 - roll) % 4,)             # keep the gripper where it was
        assert (canon.key(BodySpec(s.types, tuple(e2))) == k) == same, roll
    hub = BodySpec(('core', 'hubH', 'B200'), ((0, 'z+', 'z-', 0), (1, 'y+', 'x-', 0)))
    mirror = BodySpec(('core', 'hubH', 'B200'), ((0, 'z+', 'z-', 0), (1, 'y-', 'x-', 0)))
    turned = BodySpec(('core', 'hubH', 'B200'), ((0, 'z+', 'x-', 1), (1, 'y+', 'x+', 3)))
    assert canon.key(hub) != canon.key(mirror)                   # left is not right
    R, t = B.poses(turned)
    assert canon.same(turned, hub) == bool(np.allclose(t[2], B.poses(hub)[1][2]))
    tr = B.from_library_key(None, ('T2', 1, 0, 0, 0.0, 0.0, (), 0))
    sw = BodySpec(tuple({'track': 'trackR', 'trackR': 'track'}.get(x, x) for x in tr.types), tr.edges)
    assert B.validate(sw, complete=False) != [] or canon.key(sw) != canon.key(tr)


def test_tree_edit_distance():
    s = B.from_library_key((('JH16', 'B300', 'JLb'), 'G', 'T'), W2)
    assert canon.ted(s, s) == 0
    add = BodySpec(s.types + ('cam',), s.edges + ((s.types.index('packE'), 'z+', 'x-', 0),))
    assert canon.ted(s, add) == canon.ted(add, s) == 1.0                       # insert a leaf
    typ = BodySpec(tuple('B400' if t == 'B300' else t for t in s.types), s.edges)
    assert canon.ted(s, typ) == 1.0                                            # change a type
    e = list(s.edges); j = s.types.index('grip') - 1
    e[j] = e[j][:3] + (1,)
    assert canon.ted(s, BodySpec(s.types, tuple(e))) == 0.5                    # change a roll
    front = B.from_library_key((('JH16', 'B300', 'JLb'), 'G', 'F'), W2)
    assert 0.5 <= canon.ted(s, front) <= 2.0       # the same arm on another port: the labels are core-frame port names,
                                                   # so a limb turned as a whole changes up to one attach label per unit
    assert canon.ted(s, B.from_library_key(None, W2)) == 4.0                   # delete the four arm units
    both = BodySpec(tuple('B400' if t == 'B300' else t for t in front.types), front.edges)
    assert canon.ted(s, both) == canon.ted(s, front) + 1.0


def test_tree_edit_distance_is_a_metric_on_samples(bodies):
    rng = np.random.default_rng(5)
    can = [canon.canonical(b) for b in bodies[:40]]
    for _ in range(60):
        i, j, k = rng.choice(len(can), 3, replace=False)
        dij, djk, dik = (canon.ted(can[a], can[b], canon=False) for a, b in ((i, j), (j, k), (i, k)))
        assert dij == canon.ted(can[j], can[i], canon=False) and dij > 0
        assert dik <= dij + djk + 1e-9
        assert dij <= can[i].n + can[j].n - 2 and dij >= abs(can[i].n - can[j].n)
        assert (2 * dij) == int(2 * dij)                                       # multiples of 0.5
    assert canon.distance_to_set(bodies[0], can[:10]) == 0
    assert canon.distance_to_set(bodies[30], can[:10]) == min(canon.ted(bodies[30], c) for c in can[:10])
    assert canon.distance_to_set(bodies[0], []) == float('inf')


def test_skeleton_class_ignores_in_line_beams_and_types():
    arm = lambda codes, tool='G': B.from_library_key((codes, tool, 'T'), W2)
    a = canon.skeleton(arm(('JH16', 'B300', 'JLb')))
    assert a == canon.skeleton(arm(('JH9', 'B400', 'JLb'))) == canon.skeleton(arm(('JH16', 'B300', 'B200', 'JLb')))
    assert a == canon.skeleton(arm(('JH16', 'JLb'))) == canon.skeleton(arm(('JLb', 'B200', 'LIN'), 'HK'))
    assert a != canon.skeleton(arm(('JH16', 'B300'))) != canon.skeleton(arm(('B300',)))
    assert a == 'C(d()d()j(j(t()))n(s()))'
    assert canon.topo_class(arm(('JH16', 'B300', 'JLb'))) == 'limbs1' and canon.topo_class(arm(('B300',))) == 'limbs0'
    t = canon.topology(arm(('JH16', 'B300', 'JLb')))
    assert (t['n'], t['limbs'], t['dof'], t['tools'], t['loops'], t['wheels'], t['tracks']) == (9, 1, 2, 1, 0, 2, 0)


def test_sampler_is_seeded_valid_and_diverse(bodies):
    again = canon.sample(20, seed=11, grammar=Gm.Grammar(stock=Gm.inventory('large')))[0]
    assert again == bodies[:20]
    stock = Gm.inventory('large')
    for b in bodies:
        assert B.validate(b, stock=stock, max_units=16) == []
    d = canon.diversity(bodies, pairs=60, classifier=lambda b: canon.topo_class(b))
    assert d['n'] == 120 and d['unique'] >= 118 and d['skeleton_classes'] >= 100
    assert d['types_used'] >= 28 and d['units']['max'] <= 16 and d['units']['min'] >= 4
    assert len(d['topo_classes']) >= 5 and d['ted']['mean'] > 5
    assert sum(d['hm_classes'].values()) == 120


