"""GEN-REP: the attach / close / stop action space.  The masks are checked against forge.gen.bodyspec.validate, which
recomputes every rule from scratch: a legal action never makes an invalid body, a masked action always does."""
import os
os.environ.setdefault('FORGE_CATALOG', 'v1')

import copy
from dataclasses import replace

import numpy as np
import pytest

from forge.gen import bodyspec as B, canon, grammar as Gm
from forge.gen.bodyspec import BodySpec

T = B.default_types()
LARGE = Gm.inventory('large')
W2 = ('W2', 1, 0, 0, 0.0, 0.0, (), 0)


def act(g, s, unit, port, typ):
    """The offered attach of `typ` on (unit, port): under dedup one child port / roll stands for its symmetry class."""
    return next(a for a in g.actions(s) if a[:4] == ('attach', unit, port, typ))


def partial(g, rng, k):
    """A random partial construction of k legal attach / close steps."""
    s = g.reset()
    for _ in range(k):
        att, close, _ = g.legal(s)
        if close and rng.random() < 0.5:
            g.step(s, close[int(rng.integers(len(close)))]); continue
        idx = np.argwhere(att)
        if not len(idx):
            break
        g.step(s, g.action(s, *map(int, idx[int(rng.integers(len(idx)))])))
    return s


def test_stock_and_caps():
    assert Gm.body_cap() == dict(Gm.inventory('medium'), gripS=1, fork=1, blade=1)
    assert LARGE['core'] == 1 and LARGE['track'] == 4


def test_masks_agree_with_validate_in_both_directions():
    g = Gm.Grammar(stock=LARGE, dedup=False, max_units=12)
    rng = np.random.default_rng(1)
    n_legal = n_illegal = n_stop = 0
    why = {}
    for trial in range(60):
        s = partial(g, rng, int(rng.integers(0, 12)))
        att, close, stop = g.legal(s)
        spec = g.spec(s)
        assert B.validate(spec, stock=LARGE, complete=False, max_units=12) == []
        assert stop == (B.validate(spec, stock=LARGE, complete=True, max_units=12) == [])
        n_stop += stop
        legal = np.argwhere(att)
        for i in rng.permutation(len(legal))[:6]:
            s2 = copy.deepcopy(s)
            g.step(s2, g.action(s, *map(int, legal[i])))
            assert B.validate(g.spec(s2), stock=LARGE, complete=False, max_units=12) == [], g.action(s, *legal[i])
            n_legal += 1
        cand = [(p, ti, c) for p in range(len(s.ports)) for ti, k in enumerate(T.names) if k != 'core'
                for c in range(4 * len(T[k].ports)) if not att[p, ti, c]]
        for i in rng.permutation(len(cand))[:25]:
            s2 = copy.deepcopy(s)
            a = g.action(s, *cand[i])
            g.step(s2, a, check=False)
            bad = B.validate(g.spec(s2), stock=LARGE, complete=False, max_units=12)
            assert bad, (a, s.types)
            for w in bad:
                why[w.split(':')[0]] = why.get(w.split(':')[0], 0) + 1
            n_illegal += 1
        for a in close:
            s2 = copy.deepcopy(s)
            g.step(s2, a)
            assert B.validate(g.spec(s2), stock=LARGE, complete=False, max_units=12) == []
    assert n_legal > 250 and n_illegal > 1000
    for b in canon.sample(12, seed=4, grammar=g)[0]:             # and STOP is offered on a finished body
        s = g.replay(g.trajectory(b, stop=False))
        assert g.legal(s)[2] and B.validate(g.spec(s), stock=LARGE, complete=True, max_units=12) == []
    assert {'cell', 'ground', 'datum', 'power', 'stock', 'dock'} <= set(why), why     # every mask is exercised


def test_one_core_and_stock_are_never_exceeded():
    g = Gm.Grammar(stock=LARGE)
    att, _, stop = g.legal(g.reset())
    assert not att[:, T.index['core']].any() and not stop
    for b in canon.sample(40, seed=2, grammar=g)[0]:
        assert b.types.count('core') == 1
        assert all(n <= LARGE.get(k, 0) for k, n in b.bill().items())
    tiny = Gm.Grammar(stock={'core': 1, 'wheel': 2, 'packE': 1, 'caster': 1})
    s = tiny.reset()
    seen = set()
    while True:
        att, close, stop = tiny.legal(s)
        idx = np.argwhere(att)
        if not len(idx):
            break
        tiny.step(s, tiny.action(s, *map(int, idx[0])))
        seen.add(s.types[-1])
    assert sorted(s.types) == ['caster', 'core', 'packE', 'wheel', 'wheel'] and all(v == 0 for v in s.stock.values())


def test_dedup_offers_every_distinct_body_once():
    full, ded = Gm.Grammar(stock=LARGE, dedup=False), Gm.Grammar(stock=LARGE, dedup=True)
    rng = np.random.default_rng(7)
    for trial in range(6):
        s = partial(ded, rng, int(rng.integers(0, 5)))
        sf = full.replay([('attach',) + e for e in [(u, pp, s.types[i + 1], cp, r) for i, (u, pp, cp, r) in enumerate(s.edges)]], check=False) \
            if not s.loops else None
        if sf is None:
            continue
        keys = lambda g, st: [canon.key(g.spec(g.step(copy.deepcopy(st), a))) for a in g.actions(st) if a[0] == 'attach']
        kf, kd = keys(full, sf), keys(ded, s)
        assert len(kd) == len(set(kd)), 'dedup still offers the same body twice'
        assert set(kf) == set(kd) and len(kf) > len(kd)


def test_trajectory_rebuilds_library_and_sampled_bodies():
    cap = Gm.Grammar()                                           # the library's per-robot cap
    for arm, base in [(None, W2), ((('JH16', 'B300', 'JLb'), 'G', 'T'), W2), ((('JLb', 'B200'), 'WNH', 'F'), ('T2', 1, 1, 0, 0.0, 0.3, (), 1)),
                      ((('B400',), 'WN', 'T'), ('W4h', 1, 0, 1, 0.3, 0.3, (), 1)),
                      ((('LIN', 'JLt', 'KW'), 'G', 'F'), ('W4h', 2, 0, 0, 0.0, 0.0, (), 0))]:
        s = B.from_library_key(arm, base)
        for g in (cap, Gm.Grammar(ordered=True)):
            acts = g.trajectory(s)
            assert acts[-1] == ('stop',) and len(acts) == s.n
            st = g.replay(acts)                                  # every step passes the masks
            assert st.done and canon.same(g.spec(st), s)
    g = Gm.Grammar(stock=LARGE, ordered=True)
    for b in canon.sample(40, seed=9, grammar=Gm.Grammar(stock=LARGE))[0]:
        acts = g.trajectory(b)
        assert len(acts) == b.n + len(b.loops)
        assert canon.same(g.spec(g.replay(acts)), b)
        assert g.trajectory(canon.canonical(b)) == acts          # one sequence per body, however it is written
    with pytest.raises(ValueError):
        cap.trajectory(B.from_library_key((('TWh', 'B300'), 'G', 'F'), W2, abstract=True))
    with pytest.raises(ValueError):                              # three hubs: outside the per-robot cap
        cap.trajectory(BodySpec(('core', 'hubH', 'hubB', 'hubH'), ((0, 'x+', 'x-', 0), (1, 'x+', 'x-', 0), (2, 'x+', 'x-', 0))), stop=False)


def test_closed_loops_can_be_built():
    g = Gm.Grammar(stock=LARGE)
    s = g.reset()
    g.step(s, act(g, s, 0, 'z+', 'hubH'))
    g.step(s, act(g, s, 0, 'x-', 'packE'))
    assert g.closures(s) == []
    g.step(s, act(g, s, 2, 'z+', 'hubB'))              # beside the first hub: two faces meet
    close = g.closures(s)
    assert len(close) == 1 and g.legal(s)[1] == close
    g.step(s, close[0])
    spec = g.spec(s)
    assert len(spec.loops) == 1 and B.validate(spec, complete=False) == []
    assert g.closures(s) == []
    assert not Gm.Grammar(stock=LARGE, loops=False).closures(s)
    assert canon.topo_class(spec).endswith('/loop')


def test_power_line_and_datum_masks():
    g = Gm.Grammar(stock=LARGE, dedup=False)
    s = g.reset()
    g.step(s, ('attach', 0, 'x+', 'winch', 'x-', 0))
    att, _, _ = g.legal(s)
    line = next(i for i, p in enumerate(s.ports) if p.name == 'line')
    ok = {T.names[ti] for ti in np.flatnonzero(att[line].any(1))}
    assert ok == {'foot', 'caster', 'hook', 'fork', 'blade'}     # one passive terminal
    g.step(s, ('attach', 1, 'line', 'hook', 'x-', 2))
    assert not any(p.unit == 2 for p in s.ports)                 # and it takes nothing more
    back = next(i for i, p in enumerate(s.ports) if p.unit == 1 and p.name == 'back')
    ok = {T.names[ti] for ti in np.flatnonzero(att[back].any(1))}
    assert ok and not ok & {'packE', 'JH16', 'wheel', 'cam', 'grip', 'wrist', 'lin'}     # a blank carries no bus
    s = g.reset()
    att, _, _ = g.legal(s)
    wheel = T.index['wheel']
    ports = {s.ports[p].name for p in np.flatnonzero(att[:, wheel].any(1))}
    assert ports == {'y-', 'y+'}                                 # on the datum with the axle along y: the core's sides
    c = np.flatnonzero(att[[p.name for p in s.ports].index('y+'), wheel])
    assert list(c) == [T['wheel'].pidx('y-') * 4 + 0]            # one port, one roll
    assert not att[[p.name for p in s.ports].index('z-')].any(1)[[T.index[k] for k in ('hubH', 'packE', 'B100', 'JLb')]].any()


def test_typed_dock_masks_plate_on_plate():
    from forge.analytic.params import PARAMS_V1
    g, gt = Gm.Grammar(stock=LARGE), Gm.Grammar(stock=LARGE, P=PARAMS_V1.typed())
    for G_ in (g, gt):
        s = G_.reset()
        G_.step(s, ('attach', 0, 'x+', 'B300', 'x-', 0))
        att, _, _ = G_.legal(s)
        tip = next(i for i, p in enumerate(s.ports) if p.unit == 1)
        ok = {T.names[ti] for ti in np.flatnonzero(att[tip].any(1))}
        assert ('foot' in ok) == (G_ is g) and 'JLb' in ok       # a beam face is a passive plate under the typed dock


def test_types_enter_as_feature_vectors_and_new_variants_need_no_code():
    g = Gm.Grammar(stock=LARGE)
    F = g.features
    assert F.shape == (31, len(Gm.FEATURES)) and np.isfinite(F).all()
    assert len({tuple(np.round(f, 9)) for f in F}) >= 29         # only mirror twins share a vector
    f = dict(zip(Gm.FEATURES, F[T.index['JH16']]))
    assert f['peak'] == pytest.approx(38.0) and f['cont'] == pytest.approx(16.0) and f['hinge_bend'] == 1 and f['spring'] == 170.0
    assert dict(zip(Gm.FEATURES, F[T.index['packP']]))['source_w'] == 960.0
    assert dict(zip(Gm.FEATURES, F[T.index['wheel']]))['roll'] == 1 and dict(zip(Gm.FEATURES, F[T.index['lin']]))['self_locking'] == 1
    assert np.abs(Gm.scale_features(F)).max() < 30
    # a variant the catalogue does not have: J-H at ratio 5 (inside the H2c held-out band 5-7), and a renamed clone
    jh = T['JH16'].spec
    d = jh.drives[0]
    jh5 = replace(jh, type='JH5', drives=(replace(d, peak=d.peak * 5 / 16, cont=d.cont * 5 / 16, w0=d.w0 * 16 / 5, duty20=d.duty20 * 5 / 16),))
    T2 = T.with_variants({'JH5': jh5, 'JHx': replace(jh, type='JHx')})
    g2 = Gm.Grammar(types=T2, stock=dict(LARGE, JH5=1, JHx=1))
    assert g2.features.shape == (33, len(Gm.FEATURES))
    f5, fx = g2.features[T2.index['JH5']], g2.features[T2.index['JHx']]
    assert np.array_equal(fx, g2.features[T2.index['JH16']])     # nothing depends on the name
    diff = {k for k, a, b in zip(Gm.FEATURES, f5, fx) if a != b}
    assert diff == {'peak', 'cont', 'duty20', 'speed'}
    s = g2.reset()
    g2.step(s, ('attach', 0, 'x+', 'JH5', 'x-', 0))
    assert s.stock['JH5'] == 0 and not g2.legal(s)[0][:, T2.index['JH5']].any()
    assert B.validate(g2.spec(s), types=T2, complete=False) == []
    phi = Gm.module_features(T['JH16'], override=(('peak', 35.0),))
    assert phi[Gm.FEATURES.index('peak')] == 35.0


def test_index_and_action_forms_agree():
    g = Gm.Grammar(stock=LARGE)
    rng = np.random.default_rng(3)
    s = partial(g, rng, 6)
    att, close, stop = g.legal(s)
    acts = g.actions(s)
    assert len(acts) == int(att.sum()) + len(close) + int(stop)
    for a in acts[:50]:
        if a[0] == 'attach':
            assert att[g.index(s, a)] and g.is_legal(s, a)
    assert not g.is_legal(s, ('attach', 0, 'x+', 'core', 'x-', 0))
    with pytest.raises(AssertionError):
        g.step(s, ('attach', 99, 'x+', 'B200', 'x-', 0))
