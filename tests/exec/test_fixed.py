import pytest

from forge.cap import mech
from forge.exec import baselines, fixed
from forge.exec import fleet as fl
from forge.exec.baselines import SSIFleet
from forge.exec.fleet import Fleet
from forge.mission.world import generate, generate_v2
from forge.spec.catalog_v2 import BASES, CONNECTORS, FACE_M


@pytest.fixture(scope='module')
def w():
    return generate(3, n_bases=6, n_tasks=10)


@pytest.fixture
def mono():
    fixed.activate()
    try:
        yield
    finally:
        fixed.deactivate()


def test_menu_design_reproduces_ssi_exactly_without_activation(w):
    """Injecting the menu policy's own composition changes nothing: the design path is the SSI path."""
    for p in ((3, 2, 1), (2, 2, 1, 1), (1,) * 6):
        a = SSIFleet(w, partition=p, lam=0.005)
        b = fixed.ssi(w, fixed.menu_design(w, p), 0.005)
        assert a.run() == b.run()
        assert a.log == b.log


def test_activate_deactivate_restore_the_executor(mono):
    assert mech.CONNECTOR == fixed.MONO and fixed.MONO in CONNECTORS
    assert fl.compose is not fixed._ORIG['compose']
    orig = dict(fixed._ORIG)
    fixed.deactivate()
    assert fl.compose is orig['compose'] and baselines.compose is orig['compose']
    assert fl.sig_exact is orig['sig_exact'] and Fleet._ekey is orig['_ekey']
    assert mech.CONNECTOR == 'f100_assumed' and fixed.MONO not in CONNECTORS and not fixed.SHAPES
    fixed.activate()                                   # the fixture deactivates again


def test_monolithic_bodies_carry_no_faces(mono):
    body = fl.compose([fl.Unit(0, 'Bm312'), fl.Unit(1, 'Bm117')])
    m = body.masses()[:, 0].sum()
    assert m == pytest.approx(BASES['Bm312'].mass + BASES['Bm117'].mass - 12 * FACE_M)
    assert mech.connector().bending > 1e6


def test_design_footprint_follows_the_design(mono):
    w = generate_v2(2000, 8, load=4.0, scale=3.0)
    bases, att = fixed.inventory_of(w)
    d = fixed._design((4, 4), bases, 'strong', 'rr', 'block', att)
    f = fixed.ssi(w, d, 0.005)
    us = f.us(0)
    assert sorted(fl.compose(us).cells) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert fl.sig_exact(us, 'row')[2] == 'block'
    r = f.run()
    assert 0.0 <= r['value'] <= r['worth'] + 1e-9 and r['merges'] == 0
    assert sorted(len(s.units) for s in f.bodies.values()) == [4, 4]


@pytest.mark.parametrize('mode', ('designed', 'big'))
def test_design_pool_respects_inventory_and_contains_menu(mode):
    w = generate_v2(2000, 8, load=4.0, scale=3.0, manip=True)
    bases, att = fixed.inventory_of(w)
    pool = fixed.design_pool(bases, att, mode, world=w, kits=baselines.COMPS)
    for c in pool:
        fixed.check(c['design'], bases, att)
        if mode == 'big':
            assert len(c['design']) <= fixed.BIG_MAX_BODIES and min(len(m) for _, m in c['design']) >= 2
    cn = fixed._canon                           # designs compared as body multisets (body order is not a design)
    menu = {cn(fixed.menu_design(w, p, k, o)) for p in baselines.partitions(8) for o, k in baselines.COMPS}
    if mode == 'designed':                      # the pool contains SSI's grid (partition x composition) as bodies
        designs = {cn(c['design']) for c in pool}
        assert menu <= designs
    capped = fixed.design_pool(bases, att, mode, cap=60, world=w, kits=baselines.COMPS)
    assert len(capped) <= max(60, sum(1 for c in pool if cn(c['design']) in menu))
    assert ({cn(c['design']) for c in capped if cn(c['design']) in menu}
            == {cn(c['design']) for c in pool if cn(c['design']) in menu})


def test_bonus_inventory_and_mass():
    w = generate_v2(2000, 8, load=4.0, scale=3.0)
    bases, att = fixed.inventory_of(w, {'lifter': 2, 'Bm312': 1})
    assert len(bases) == 9 and att['lifter'] == w.inventory['lifter'] + 2
    d = fixed.menu_design(w, (2, 2, 2, 1, 1))
    assert fixed.fleet_mass(d, 'f100_assumed') - fixed.fleet_mass(d, fixed.MONO) == pytest.approx(8 * 6 * FACE_M)


def test_bonus_base_design_runs(mono, w):
    """Equal-cost variants: a design with more bases than the world's inventory constructs and runs (fCost)."""
    bases, att = fixed.inventory_of(w, {'Bm312': 1})
    d = (('row', tuple((k, ()) for k in bases[:3])),) + tuple(('row', ((k, ()),)) for k in bases[3:])
    fixed.check(d, bases, att)
    f = fixed.ssi(w, d, 0.0)
    assert len(f.units) == len(bases) == len(fixed.inventory_of(w)[0]) + 1
    r = f.run()
    assert isinstance(r['frac'], float) and 0.0 <= r['value'] <= r['worth'] + 1e-9


def test_rigid_robots_under_physical_layer():
    """Monolithic robots under the sampled physical layer: no latch exposure, no docks, a failed base stays in its
    multi-base robot as a degraded variant (no further faults); activate/deactivate restore the fault layer."""
    from forge.exec import faults as FX
    orig = (FX.FaultLayer.__init__, FX.FaultLayer._latch_share, FX.FaultLayer.resolve, FX.FaultLayer.commit_response)
    fixed.activate()
    try:
        assert FX.FaultLayer._latch_share is not orig[1]
        w = generate_v2(0, 8, load=4.0, scale=3.0)
        f = fixed.ssi(w, fixed.menu_design(w, (3, 3, 2)), 0.005, 0)
        f.sampled = True
        f = FX.attach(f, FX.FaultConfig(hazard=20.0, seed=0, pack='pcoe'))
        r = f.run()
        held = [i for b in f.bodies.values() for i in b.units]
        assert r['merges'] == 0 and r['docks_failed'] == 0 and r['degraded_kept'] >= 1
        assert sorted(len(b.units) for b in f.bodies.values()) == [2, 3, 3] and r['broken'] == 0
        assert sum('|' in f.units[i].key for i in held) == r['degraded_kept']
    finally:
        fixed.deactivate()
    assert (FX.FaultLayer.__init__, FX.FaultLayer._latch_share, FX.FaultLayer.resolve,
            FX.FaultLayer.commit_response) == orig


def test_rigid_robot_keeps_failed_base_after_limp_or_support():
    """Review item 1: FaultLayer.commit_response detaches the failed base at the destination after limp / support;
    a rigid robot keeps it (degraded), with no split. Several seeds at a high hazard so limp / support occur."""
    from forge.exec import faults as FX
    fixed.activate()
    try:
        seen = 0
        for seed in range(6):
            w = generate_v2(seed, 8, load=4.0, scale=3.0)
            f = fixed.ssi(w, fixed.menu_design(w, (3, 3, 2)), 0.005, 0)
            f.sampled = True
            f = FX.attach(f, FX.FaultConfig(hazard=20.0, seed=seed, pack='pcoe'))
            r = f.run()
            seen += r['resp_limp'] + r['resp_support']
            assert f.splits == 0 and r['merges'] == 0
            multi = sorted(len(b.units) for b in f.bodies.values() if len(b.units) > 1)
            assert multi == [2, 3, 3], (seed, multi, r['broken'])
        assert seen > 0, 'no limp / support response drawn: the test does not exercise the fix'
    finally:
        fixed.deactivate()


def test_design_units_keep_physical_identity():
    """Review item 2: per-unit draws are made in unit-id order, so the k-th base of a key keeps the id the modular
    fleet gives it (common random numbers across fleets); bonus bases come after the inventory."""
    w = generate_v2(2000, 8, load=4.0, scale=3.0)
    ref = [u.key for u in Fleet(w, 'greedy', 0).units]
    bases, att = fixed.inventory_of(w)
    for place in ('rr', 'stack', 'pair'):
        d = fixed._design((3, 3, 2), list(reversed(bases)), 'fast', place, 'row', att)
        f = fixed.ssi(w, d, 0.005)
        assert [u.key for u in f.units] == ref and [u.id for u in f.units] == list(range(len(ref)))
    bb, _ = fixed.inventory_of(w, {'Bm312': 1})
    d = (('row', tuple((k, ()) for k in bb[:4])),) + tuple(('row', ((k, ()),)) for k in bb[4:])
    f = fixed.ssi(w, d, 0.0)
    assert [u.key for u in f.units[:len(ref)]] == ref and f.units[-1].key == 'Bm312'


def test_paired_manipulators_in_design_space():
    """Review item 6: the designed pool contains multi-robot designs with both grippers (both arms) on one robot."""
    w = generate_v2(2000, 8, load=4.0, scale=3.0, manip=True)
    bases, att = fixed.inventory_of(w)
    pool = fixed.design_pool(bases, att, 'designed', world=w, kits=baselines.COMPS)

    def both(d, a):
        return len(d) > 1 and any(sum(a in at for _, at in us) == att[a] for _, us in d)
    assert any(both(c['design'], 'gripper') for c in pool) and any(both(c['design'], 'arm') for c in pool)


def test_equal_mass_rigid_connector():
    """Review item 3: 'monolithic-mass' keeps the F-100 face mass as frame mass (fleet mass equal to modular)."""
    w = generate_v2(2000, 8, load=4.0, scale=3.0)
    d = fixed.menu_design(w, (3, 3, 2))
    fixed.register()
    try:
        assert fixed.fleet_mass(d, fixed.MONO_M) == pytest.approx(fixed.fleet_mass(d, 'f100_assumed'))
    finally:
        fixed.deactivate()
