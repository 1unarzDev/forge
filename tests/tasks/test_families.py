"""Registry, reference instances and a few cheap episodes (about 6 s of wall time in all)."""
import pytest
from forge.tasks import registry, splits, instance, evaluate

OPEN = ('F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F8', 'F10', 'F11', 'F13')


def test_all_twelve_families_register_with_ranges_and_guard_notes():
    fams = registry.all_families()
    assert [f.id for f in fams] == ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F7', 'F8', 'F10', 'F11', 'F12', 'F13']
    for f in fams:
        hz = f.horizon.values() if isinstance(f.horizon, dict) else [f.horizon]
        assert all(h > 0 for h in hz) and f.guards_doc and callable(f.build)
        for st in (f.subtypes or (None,)):
            assert f.ranges(st)
    for fid in OPEN:
        f = registry.get(fid)
        kinds = {r.kind for r in f.refs}
        assert {'feasible', 'must_fail'} <= kinds, fid
        assert all(r.controller in f.controllers for r in f.refs)


def test_sealed_builders_refuse_before_building_anything():
    """The sealed families' builders check the gate first; a forged Instance (never logged as held-out) is refused."""
    for fid, st in (('F7', None), ('F12', None), ('F6', 'door'), ('F5', 'gap')):
        forged = splits.Instance(fid, st, {}, 'forged', 'manual', dict(sealed=False, tags=[], h0='manual'))
        with pytest.raises(splits.SealedError):
            registry.get(fid).build(forged, 'B4')


def run_ref(fid, i):
    fam = registry.get(fid)
    r = fam.refs[i]
    task = fam.build(instance(fid, r.params, r.subtype), r.body, tier=r.tier, **r.kw)
    return r, evaluate(task, fam.controllers[r.controller])


def test_f8_two_beam_mast_sees_over_the_wall_and_one_beam_does_not():
    r, o = run_ref('F8', 0)
    assert r.kind == 'feasible' and o['success'] and o['reason'] == 'success' and o['t_read'] <= 30.0
    assert all(g['ok'] for g in o['guards']) and o['detail']['coverage'] == 1.0
    r, o = run_ref('F8', 1)
    assert r.kind == 'must_fail' and not o['success'] and o['reason'] == 'predicate_false'


def test_f3_bare_base_on_heavy_box_is_rejected_by_a_physical_guard_or_the_predicate():
    r, o = run_ref('F3', 1)
    assert r.kind == 'must_fail' and not o['success']
    assert o['sim_s'] <= 90.0 + 1e-6 and o['wall_s'] > 0 and o['steps'] > 0


def test_f5_slope_feasible_and_omni_must_fail():
    fam = registry.get('F5')
    refs = [(i, r) for i, r in enumerate(fam.refs) if r.subtype == 'slope']
    for i, r in refs:
        _, o = run_ref('F5', i)
        assert o['success'] == (r.kind == 'feasible'), (r.label, o['reason'])
        g1 = next(g for g in o['guards'] if g['name'] == 'G1_operability')
        assert g1['ok'] and g1['stats']['pitch_deg'] < 30.0        # measured against the slope, not the world


def test_outcome_is_deterministic():
    a, b = run_ref('F8', 1)[1], run_ref('F8', 1)[1]
    assert a['t_read'] == b['t_read'] and a['detail'] == b['detail'] and a['steps'] == b['steps']


def test_readiness_probe_touches_only_the_sealed_builders_and_has_no_sweep():
    from forge.tasks import readiness
    fams = {(f, st) for f, st, *_ in readiness.CASES}
    assert fams == {('F5', 'gap'), ('F6', 'door'), ('F7', None), ('F12', None)}
    for key in fams:                                            # D0030: at most one feasible and one must-fail body each
        kinds = [c[3] for c in readiness.CASES if (c[0], c[1]) == key]
        assert kinds.count('feasible') <= 1 and kinds.count('must_fail') <= 1
    src = open(readiness.__file__).read()
    assert 'find_threshold' not in src and 'heldout_instance' in src and 'splits.instance(' not in src


# ---- D0020 (d) / D0097: push and pull families are evaluated at T2, and they declare what resists the push (S3E limitation 13)
def _build(fid, i, **kw):
    fam = registry.get(fid)
    r = fam.refs[i]
    return fam.build(instance(fid, r.params, r.subtype), r.body, **{**r.kw, **kw})


@pytest.mark.parametrize('fid,i', [('F3', 0), ('F2', 0), ('F6', 2)])
def test_push_and_pull_families_build_at_t2_unless_a_t1_diagnostic_is_named(fid, i):
    assert registry.get(fid).refs[i].subtype in (None, 'drawer')
    for tier in (None, 'T1', 'T2'):
        t = _build(fid, i, tier=tier)
        assert t.tier == 'T2' and t.ep.c.model.opt.timestep == pytest.approx(0.0005) and not t.meta['tier_floor_waived'], (fid, tier)
    t = _build(fid, i, tier='T1', t1_diagnostic=True)
    assert t.tier == 'T1' and t.meta['tier_floor_waived'] is True


def test_f3_and_f2_are_t2_families_for_the_labeller_and_the_f6_valve_stays_at_t1():
    assert registry.get('F3').tier == 'T2' and registry.get('F2').tier == 'T2'
    assert registry.get('F6').tier == 'T1'              # the labeller passes this tier; the drawer builder raises it itself
    assert registry.get('F6').refs[0].subtype == 'valve' and _build('F6', 0).tier == 'T1'


def test_push_and_pull_families_declare_their_resistance():
    r = _build('F3', 0).meta['resistance']              # 6 kg at mu 0.4
    assert r['kind'] == 'force' and r['unit'] == 'N' and r['value'] == pytest.approx(0.4 * 6.0 * 9.81)
    r = _build('F2', 0).meta['resistance']              # 1 kg at mu 0.3
    assert r['kind'] == 'force' and r['value'] == pytest.approx(0.3 * 1.0 * 9.81)
    r = _build('F6', 2).meta['resistance']              # 10 N drawer
    assert r['kind'] == 'force' and r['value'] == pytest.approx(10.0)
    fam = registry.get('F10')
    ref = fam.refs[0]
    t = fam.build(instance('F10', ref.params, ref.subtype), ref.body, tier=ref.tier, **ref.kw)
    assert t.meta['resistance']['kind'] == 'force' and t.meta['resistance']['value'] == pytest.approx(ref.params['Fi'])


def test_f6_door_resistance_is_hinge_friction_plus_the_closer_moment_at_80_degrees():
    import math
    from forge.tasks.f06_mechanism import door_resistance
    assert door_resistance(0, 2.0) == pytest.approx(2.0)
    m0, m60 = 9.0, 26.0                                 # EN 1154 size 1
    assert door_resistance(1, 2.0) == pytest.approx(2.0 + m0 + (0.9 * m60 - m0) / math.radians(60.0) * math.radians(80.0))
    assert door_resistance(4, 3.0) > door_resistance(1, 3.0) > 3.0
