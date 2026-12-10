"""GEN-REP: BodySpec <-> Morph <-> analytic library key; V0 validity.  Analytic and geometric only (no MuJoCo step)."""
import os
os.environ.setdefault('FORGE_CATALOG', 'v1')

import numpy as np
import pytest

from forge.gen import bodyspec as B, canon
from forge.gen.bodyspec import BodySpec
from forge.sim import bodies
from forge.sim.morph import Morph
from forge.tasks import bodies as task_bodies

T = B.default_types()
W2 = ('W2', 1, 0, 0, 0.0, 0.0, (), 0)
ARM = (('JH16', 'B300', 'JLb'), 'G', 'T')


# ------------------------------------------------------------------------------------------------ catalogue
def test_types_cover_the_simulator_catalogue_and_symmetry_groups():
    assert set(T.names) == set(B.catalogue()) and len(T.names) == 31
    order = {k: len(T[k].sym) for k in T.names}
    assert order['core'] == 1                                   # the camera pins it
    assert order['hubH'] == order['hubB'] == 24
    assert order['B300'] == 8 and order['wrist'] == 8           # 4 rolls x end swap
    assert order['JH16'] == order['JLb'] == order['pivot'] == 2 # roll by 180 deg: symmetric range
    assert order['JLt'] == order['lin'] == 4
    assert order['packE'] == 2
    assert all(order[k] == 1 for k in ('wheel', 'track', 'trackR', 'grip', 'foot', 'caster', 'hook', 'winch', 'cam'))
    assert [k for k in T.names if T[k].rolling] == ['wheel', 'wheelO', 'track', 'trackR']
    assert [k for k in T.names if T[k].support and not T[k].rolling] == ['foot', 'caster']
    assert [k for k in T.names if T[k].source_w > 0] == ['packE', 'packP']
    assert not T['B300'].needs_power and not T['hook'].needs_power and T['wrist'].needs_power and T['cam'].needs_power
    assert T['winch'].line_ports == ('line',) and T['hook'].terminal and not T['grip'].terminal and not T['hubH'].terminal
    assert B.STOCK_TYPE == {'trackR': 'track'} and T['trackR'].stock == 'track'


# ------------------------------------------------------------------------------------------------ Morph round trip
def _morphs():
    cat = B.catalogue()
    out = [bodies.rover(d, arm=a, arm_port=p, cat=cat) for d in ('W4', 'W2', 'W2f', 'T2', 'T2t')
           for a, p in (((), 'z+'), (('JH16', 'B300', 'JLb', 'grip'), 'z+'), (('B200', 'JLt', 'cam'), 'x+'))]
    out += [task_bodies.morph(n, cat) for n in ('B4+jib', 'B2c+hiblade', 'BT+bal+blade', 'B4+hubtop:JH16-B300-hook@2',
                                                'B4+omni+top:B400-JLb-JLb-cam+rear:B200-foot')]
    out.append(bodies.boom_rig()[0])                            # a closed loop
    return out


def test_morph_round_trip_is_lossless():
    for m in _morphs():
        s = BodySpec.from_morph(m)
        assert s.to_morph().signature() == m.signature()        # same unit ids, same mates
        assert s.n == len(m.units) and len(s.edges) + len(s.loops) == len(m.mates)
        s2 = BodySpec.from_morph(s.to_morph())
        assert s2 == s and s2.uids == s.uids                    # BodySpec -> Morph -> BodySpec
        assert BodySpec.from_dict(s.to_dict()) == s and BodySpec.from_dict(s.to_dict()).uids == s.uids
        anon = BodySpec(s.types, s.edges, s.loops)              # no unit ids: 'core', 'u1', ...
        assert BodySpec.from_morph(anon.to_morph()) == anon


def test_from_morph_orders_breadth_first_in_port_order():
    m = Morph().add('c', 'core')
    m.add('top', 'hubH', to=('c', 'z+', 'z-'))
    m.add('rear', 'packE', to=('c', 'x-', 'x+'))
    m.add('leaf', 'B200', to=('top', 'x+', 'x-'))
    s = BodySpec.from_morph(m)
    assert s.uids == ('c', 'rear', 'top', 'leaf')               # x- before z+ (catalogue port order), leaves last
    assert s.edges == ((0, 'x-', 'x+', 0), (0, 'z+', 'z-', 0), (2, 'x+', 'x-', 0))


def test_loop_mates_are_first_class():
    s = BodySpec.from_morph(bodies.boom_rig()[0])
    assert len(s.loops) == 1 and s.n == 11
    assert not [w for w in B.validate(s, complete=False) if w.startswith('loop')]       # the strut does meet its anchor
    a, pa, b, pb, roll = s.loops[0]
    bad = BodySpec(s.types, s.edges, ((a, pa, b, pb, (roll + 1) % 4),))
    assert any(w.startswith('loop') for w in B.validate(bad, complete=False))


# ------------------------------------------------------------------------------------------------ library keys
def test_library_body_examples():
    s = B.from_library_key(ARM, W2)
    assert s.bill() == {'core': 1, 'wheel': 2, 'packE': 1, 'caster': 1, 'JH16': 1, 'B300': 1, 'JLb': 1, 'grip': 1}
    assert B.validate(s) == [] and B.library_keys(s) == [(ARM, W2)]
    R, t = B.poses(s)
    grip = s.types.index('grip')
    assert np.allclose(t[grip], [0.0, 0.0, 0.05 + 0.2 + 0.3 + 0.1 + 0.075])            # straight up from the core top
    t2 = B.from_library_key(None, ('T2', 2, 1, 1, 0.3, 0.3, (0.3, 0.3), 1))
    assert t2.types.count('track') == 1 and t2.types.count('trackR') == 1 and t2.bill()['track'] == 2
    assert B.validate(t2) == []
    w = B.from_library_key((('B400', 'HUBh'), 'WN', 'T'), ('W4b', 1, 0, 1, 0.0, 0.3, (0.3, 0.3), 1))
    assert B.validate(w) == [] and w.bill()['hubB'] == 2 and w.bill()['wheel'] == 4
    h = B.from_library_key((('JLb', 'B200'), 'WNH', 'F'), W2)
    assert h.edges[-1][1] == 'line' and h.types[-1] == 'hook'


def test_library_bill_matches_the_analytic_bill():
    from forge.analytic.arm import ArmModel
    from forge.analytic.base import BaseSpec, base_props
    from forge.analytic.params import PARAMS_V1, TYPES
    for arm, base in [(ARM, W2), ((('B400', 'HUBh'), 'WN', 'T'), ('W4h', 2, 0, 1, 0.0, 0.0, (), 1)),
                      ((('LIN', 'JLb'), 'WNH', 'F'), ('T2', 1, 1, 0, 0.0, 0.3, (), 0)),
                      ((('TWb', 'LAD', 'JLb'), 'G', 'F'), W2), ((('BOOM', 'B300'), 'HK', 'F'), W2)]:
        s = B.from_library_key(arm, base, abstract=True)
        want = ArmModel(arm[0], arm[1], arm[2], PARAMS_V1).bill + base_props(BaseSpec(*base), PARAMS_V1)['bill']
        assert s.bill() == {t: int(n) for t, n in zip(TYPES, want) if n}, (arm, base)


def test_front_outrigger_has_two_library_keys():
    """beam + foot on the core front face is a front outrigger of the base AND a front-mounted beam with a foot tool:
    the analytic library holds the same physical body under two keys."""
    a = B.from_library_key((('B300',), 'FT', 'F'), W2)
    b = B.from_library_key(None, ('W2', 1, 0, 0, 0.3, 0.0, (), 0))
    assert canon.same(a, b)
    assert sorted(B.library_keys(a), key=str) == sorted([((('B300',), 'FT', 'F'), W2), (None, ('W2', 1, 0, 0, 0.3, 0.0, (), 0))], key=str)


def test_bodies_outside_the_library_have_no_key():
    cat = B.catalogue()
    for name in ('B4+hubtop:JH16-B300-JLb-grip', 'B4+jib', 'B2c+hiblade'):       # arm on the hub; mast with a corner hub
        assert B.library_keys(BodySpec.from_morph(task_bodies.morph(name, cat))) == []
    s = B.from_library_key(ARM, W2)
    e = list(s.edges)
    i = s.types.index('JLb') - 1
    e[i] = e[i][:3] + (1,)                                      # the elbow rolled by 90 deg: not the library's planar arm
    assert B.library_keys(BodySpec(s.types, tuple(e))) == []
    two = BodySpec(s.types + ('B100',), s.edges + ((0, 'x+', 'x-', 0),))        # a second appendage
    assert B.validate(two) == [] and B.library_keys(two) == []


def test_keys_without_a_morph_are_refused_unless_abstract():
    for arm, base in [((('TWh', 'B300'), 'G', 'F'), W2), ((('TWb', 'LAD'), 'G', 'F'), W2), ((('BOOM', 'B300'), 'HK', 'F'), W2),
                      (None, ('W2', 1, 0, 0, 0.0, 0.3, (), 0)), (None, ('W4h', 2, 0, 0, 0.0, 0.0, (0.3, 0.3), 0))]:
        with pytest.raises(B.NotRealizable):
            B.from_library_key(arm, base)
        s = B.from_library_key(arm, base, abstract=True)
        assert s.abstract and s.lib == (arm, base)
        assert B.library_keys(s) == [(arm, base)]
        assert B.validate(s) and B.validate(s)[0].startswith('abstract')
        assert BodySpec.from_dict(s.to_dict()) == s and B.library_keys(BodySpec.from_dict(s.to_dict())) == [(arm, base)]
    with pytest.raises(B.NotRealizable):                        # never a library body: both need the front face
        B.from_library_key((('JH16',), 'G', 'F'), ('W2', 1, 0, 0, 0.3, 0.0, (), 0), abstract=True)


def test_twin_shoulder_is_a_closed_loop_never_a_dangling_joint():
    """Coordinator requirement (GEN-SPLITS): a tree with a dangling second joint would read as a two-appendage body."""
    for arm in [(('TWh', 'B300'), 'G', 'F'), (('TWb', 'LAD', 'JLb'), 'G', 'F'), (('TWh', 'JLb'), 'G', 'F'), (('TWh',), 'NONE', 'F')]:
        s = B.from_library_key(arm, W2, abstract=True)
        deg = [0] * s.n
        for a, _, b, _, _ in s.mates():
            deg[a] += 1; deg[b] += 1
        assert all(deg[i] == 2 for i, t in enumerate(s.types) if t in ('JH16', 'JH9')), arm


# ------------------------------------------------------------------------------------------------ V0 validity
def _with(s, type_, parent, pport, cport, roll=0):
    return BodySpec(s.types + (type_,), s.edges + ((parent, pport, cport, roll),))


def test_validate_names_each_rule():
    s = B.from_library_key(None, W2)
    pk = s.types.index('packE')
    first = lambda spec, **kw: sorted({w.split(':')[0] for w in B.validate(spec, **kw)})
    assert first(s) == []
    assert first(_with(s, 'core', 0, 'x+', 'x-')) == ['core']
    assert first(_with(s, 'hubH', 0, 'z-', 'z+'), complete=False) == ['ground']
    assert first(_with(s, 'hubH', pk, 'x-', 'x+')) == ['cell', 'port']                       # where the caster is
    assert first(_with(s, 'wheel', pk, 'z+', 'y-')) == ['datum']                     # a wheel on the pack top
    hook = _with(_with(s, 'B200', 0, 'x+', 'x-'), 'hook', s.n, 'x+', 'x-')
    assert first(hook) == []
    assert first(_with(hook, 'cam', s.n + 1, 'back', 'x-')) == ['power']             # a camera on a blank: no bus
    assert 'dock' in first(_with(hook, 'fork', s.n + 1, 'back', 'back'))             # blank on blank
    assert first(_with(s, 'B300', 0, 'x+', 'x-'), stock={'core': 1, 'wheel': 2, 'packE': 1, 'caster': 1}) == ['stock']
    assert first(s, max_units=4) == ['cap']
    assert first(BodySpec(s.types, s.edges[:1] + ((0, 'y+', 'y-', 0),) + s.edges[2:])) != []       # a port used twice
    w = _with(_with(s, 'winch', 0, 'x+', 'x-'), 'hubH', s.n, 'line', 'x-')
    assert first(w) == ['line']                                                      # only a terminal hangs on a line
    w = _with(_with(_with(s, 'winch', 0, 'x+', 'x-'), 'hook', s.n, 'line', 'x-'), 'B200', s.n + 1, 'back', 'x-')
    assert 'line' in first(w)                                                        # and it carries nothing
    bare = BodySpec(('core', 'wheel', 'wheel'), ((0, 'y+', 'y-', 0), (0, 'y-', 'y-', 0)))
    assert first(bare, complete=False) == [] and first(bare) == ['complete']
    assert len(B.validate(bare)) == 2                                                # no pack, no third contact
    assert first(BodySpec(('core', 'nope'), ((0, 'x+', 'x-', 0),))) == ['type']


def test_typed_dock_ablation_changes_dock_legality():
    from forge.analytic.params import PARAMS_V1
    s = _with(_with(B.from_library_key(None, W2), 'B300', 0, 'x+', 'x-'), 'foot', 5, 'x+', 'x-')
    assert B.validate(s) == []
    why = B.validate(s, P=PARAMS_V1.typed())                    # beam and foot are passive plates: no latch between them
    assert why and all(w.startswith('dock') for w in why)
