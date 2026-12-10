"""Guards R1 / R2 / R3 of forge/tasks/claims.py (branch s3e-guards, for the owner's rulings on gate p2b; not adopted).
Each test fails without its guard: without R1 or R2 the outcomes below are plain passes or fails and are counted; without
R3 a step claim inside the contact-band spread would be a headline."""
import pytest
from forge.tasks import registry, instance, evaluate, core, claims


def _task(fid, i, **kw):
    fam = registry.get(fid)
    r = fam.refs[i]
    a = dict(tier=r.tier)
    a.update(r.kw)
    a.update(kw)
    return fam.build(instance(fid, r.params, r.subtype), r.body, **a)


def _park(T):
    def ctl(t):
        t.run(T)
    return ctl


# ---------------------------------------------------------------------------------------------------------- R1
def test_r1_a_t1_hold_longer_than_ten_seconds_is_not_counted_and_a_short_one_is():
    """F8 reference 0 (open family, T1): the body is left parked.  12 s parked at T1 -> INVALID by R1, out of tally's
    denominator; 4 s parked -> counted as usual."""
    long_ = evaluate(_task('F8', 0, tier='T1'), _park(12.0))
    pm = next(g for g in long_['guards'] if g['name'] == claims.ParkMeter.name)
    assert pm['ok'] and pm['stats']['parked_max_s'] > claims.HOLD_T2_S
    assert long_['status'] == 'invalid' and long_['success'] is None
    assert any(x.startswith('R1') for x in long_['invalid']) and long_['reason'] == 'invalid_episode'
    t = core.tally([long_])
    assert t['valid'] == 0 and t['invalid'] == 1 and t['rate'] is None
    short = evaluate(_task('F8', 0, tier='T1'), _park(4.0))
    assert not [x for x in short['tier_rules'] if x.startswith('R1')] and short['status'] in ('pass', 'fail')
    assert core.tally([short])['valid'] == 1


def test_r1_rule_reads_the_meter_or_a_declared_hold_and_spares_t2():
    g = [dict(name=claims.ParkMeter.name, ok=True, bad=None, stats=dict(parked_max_s=30.0))]
    assert claims.tier_reasons(dict(family='F4', tier='T1', guards=g))[0].startswith('R1')
    assert claims.tier_reasons(dict(family='F4', tier='T2', guards=g)) == []
    assert claims.tier_reasons(dict(family='F7', tier='T1', guards=[], meta=dict(hold=120.0)))[0].startswith('R1')
    assert claims.tier_reasons(dict(family='F7', tier='T1', guards=[], meta=dict(hold=5.0))) == []
    assert claims.tier_reasons(dict(family='F4', tier='T1', guards=[])) == []        # no meter, no declared hold: not judged


# ---------------------------------------------------------------------------------------------------------- R2
def test_r2_a_t1_diagnostic_push_outcome_is_not_counted_and_the_t2_build_is():
    """F3 (push family): the floor-waived T1 diagnostic build is INVALID by R2; the default build (T2, resistance
    declared, s3e-t2push e6fb5ac / pin 37aa1c1) carries no R2 reason."""
    t1 = evaluate(_task('F3', 1, tier='T1', t1_diagnostic=True), _park(0.5))
    assert t1['tier'] == 'T1' and t1['meta']['tier_floor_waived'] and t1['meta']['resistance']['unit'] == 'N'
    assert t1['status'] == 'invalid' and sum(x.startswith('R2') for x in t1['invalid']) == 2
    assert core.tally([t1])['valid'] == 0
    t2 = evaluate(_task('F3', 1), _park(0.5))
    assert t2['tier'] == 'T2' and not [x for x in t2['tier_rules'] if x.startswith('R2')]


def test_r2_rule_covers_f2_f3_and_the_f6_drawer_only_and_needs_a_declared_resistance():
    res = dict(resistance=dict(kind='force', value=27.0, unit='N'))
    for fam, st in (('F2', None), ('F3', None), ('F6', 'drawer')):
        assert claims.tier_reasons(dict(family=fam, subtype=st, tier='T2', meta=res)) == []
        assert claims.tier_reasons(dict(family=fam, subtype=st, tier='T1', meta=res))[0].startswith('R2')
        assert claims.tier_reasons(dict(family=fam, subtype=st, tier='T2', meta={}))[0].startswith('R2')
    assert claims.tier_reasons(dict(family='F6', subtype='valve', tier='T1', meta={})) == []


# ---------------------------------------------------------------------------------------------------------- R3
@pytest.mark.parametrize('h, thr, head', [
    (0.0452, 0.0391, False),        # W4h contact-band threshold vs T1 (+15.6 %, REPORT limitation 5)
    (0.0391 * 0.85, 0.0391, False),  # 15 % below
    (0.0391 * 1.17, 0.0391, True),   # outside the 16 % band
    (0.0391 * 0.80, 0.0391, True),
    (0.03, None, False),             # threshold unknown
])
def test_r3_step_claims_within_16_percent_of_the_t1_threshold_are_non_headline(h, thr, head):
    r = claims.step_claim(h, thr)
    assert r['headline'] is head and (head or r['reason'].startswith('R3'))


def test_r3_on_outcomes_judges_only_step_and_sill_claims():
    assert claims.headline(dict(family='F5', subtype='step_up', params=dict(h=0.040)), 0.0361)[0] is False
    assert claims.headline(dict(family='F5', subtype='step_up', params=dict(h=0.040)))[0] is False      # unknown margin
    assert claims.headline(dict(family='F5', subtype='step_up', params=dict(h=0.080)), 0.0361)[0] is True
    assert claims.headline(dict(family='F13', subtype=None, params=dict(sill=0.024)), 0.0361)[0] is True
    assert claims.headline(dict(family='F13', subtype=None, params=dict(sill=0.034)), 0.0361)[0] is False
    assert claims.headline(dict(family='F5', subtype='slope', params=dict()))[0] is True
    assert claims.headline(dict(family='F1', subtype=None, params=dict()))[0] is True
