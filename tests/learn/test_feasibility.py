import hashlib
import math

import numpy as np
import pandas as pd
import pytest

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.exec import fleet as F
from forge.learn import feasibility as FE
from forge.learn import tipover as TO


# ------------------------------------------------------------------------------------------------ models (synthetic)
def _synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({'m': rng.uniform(-1, 1, n), 'x': rng.uniform(0, 1, n), 'z': rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(4 * d['m'] + np.sin(3 * d['x']))))
    return d, rng.random(n) < p


def test_gam_respects_monotone_signs_and_learns_the_signal():
    d, y = _synthetic()
    g = FE.GAM((('m', +1), ('x', 0), ('z', -1))).fit(d, y)
    grid = np.linspace(-1.5, 1.5, 61)
    assert np.all(np.diff(g.shape('m', grid)) >= -1e-12)
    assert np.all(np.diff(g.shape('z', grid)) <= 1e-12)
    assert FE.auc(y, g.predict(d)) > 0.85
    g2 = FE.GAM.from_dict(g.to_dict())
    assert np.allclose(g2.predict(d), g.predict(d))
    # a wrong sign constraint flattens that feature instead of reversing it
    gw = FE.GAM((('m', -1),)).fit(d, y)
    assert np.ptp(gw.shape('m', grid)) < 1e-6


def test_identity_gam_and_gbm_fit():
    d, y = _synthetic()
    r = FE.GAM((('m', 0), ('x', 0)), link='identity', l2=1e-6).fit(d, 2 * d['m'] + 1)
    assert np.allclose(r.predict(d), 2 * d['m'] + 1, atol=0.05)
    b = FE.GBM(['m', 'x', 'z'], n_trees=40, depth=3).fit(d, y)
    assert FE.auc(y, b.predict(d)) > 0.85


def test_metrics_and_reliability():
    y = np.array([1, 1, 0, 0, 1, 0], bool)
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3])
    m = FE.metrics(y, p)
    assert m['auc'] == 1.0 and m['agree'] == 1.0 and m['fail_accepted'] == 0.0 and m['kept'] == 1.0
    assert m['brier'] == pytest.approx(np.mean((p - y) ** 2))
    assert sum(r[2] for r in m['rel']) == len(y)


def test_margin_rule_tuning_finds_the_threshold():
    rng = np.random.default_rng(1)
    n = 3000
    T = pd.DataFrame({'pred_drive_ok': np.ones(n, bool), 'pred_traction_ratio': rng.uniform(0, 1.2, n),
                      'pred_stall_ratio': rng.uniform(0, 0.2, n), 'slope': rng.uniform(-5, 5, n),
                      'pred_tip_brake': np.full(n, 0.1), 'mu_margin': rng.uniform(-0.1, 0.4, n),
                      'stall_acc': np.zeros(n), 'tip_brake': np.full(n, 0.1)})
    y = T['pred_traction_ratio'] <= 0.7
    p, acc = FE.tune_rule(T, y, 'a')
    assert p['r'] == pytest.approx(0.7) and acc == 1.0
    pr, a = FE.rule_prob(T, y, T, 'a', p)
    assert set(np.unique(pr)) <= {0.0, 1.0} and (a == y).all()


# ------------------------------------------------------------------------------------------------ features
def test_cap_features_match_the_rollout_prediction():
    from forge.crane_ac import rollout as RO
    b = Body.row(3)
    b.items.append(Item(20.0, None, 0.15, 0.4, 0.3))
    job = RO.Job([b], [RO.Segment(1.5, 9.0, 0.45), RO.Segment(1.0, -6.0, 0.6)], 0.6)
    pr = RO.predict(job)
    for s, a in zip(job.route, pr):
        f = FE.cap_features(RO.cap_bodies(job), math.radians(s.slope), s.mu, s.gap, job.v_cmd)
        assert f['trac'] == pytest.approx(a['pred_traction_ratio'])
        assert f['stall'] == pytest.approx(a['pred_stall_ratio'])
        assert f['tip'] == pytest.approx(a['pred_tip']) and f['tip_brake'] == pytest.approx(a['pred_tip_brake'])
        assert f['face_u_brake'] == pytest.approx(min(a['pred_face_u_brake'], 5.0))
        assert f['vline'] == pytest.approx(a['pred_vline'])
    # all-mecanum body: the nominal traction ratio is a terrain number, sqrt(2) tan(theta) / mu
    f = FE.cap_features([Body.row(4)], math.radians(10), 0.5)
    assert f['trac'] == pytest.approx(math.sqrt(2) * math.tan(math.radians(10)) / 0.5)
    assert f['mu_margin'] == pytest.approx(0.5 * (1 - f['trac_acc']))


def test_tip_measures_reduce_to_the_distance_margin_and_the_tip_angle():
    b = Body.row(2)
    r = TO.tip_measures(b, 0.0, 0.0)
    assert r['dist'] == pytest.approx(mech.tip_margin(b))
    h = b.com()[2]
    assert r['angle'] == pytest.approx(math.atan2(r['dist'], h))       # flat, static: ZMP = CoM projection
    tall = Body.row(2)
    tall.items.append(Item(20.0, None, 0.3, 0.3, 0.2))
    assert TO.tip_measures(tall, 0.2, 0.5)['angle'] < TO.tip_measures(b, 0.2, 0.5)['angle']


# ------------------------------------------------------------------------------------------------ executor hook
class _Stub:
    """Constant-probability hook with the Hook interface the router and fleet use."""

    def __init__(self, p, f=1.0, p_min=0.5, risk=False):
        self.p, self.f, self.p_min, self.risk = p, f, p_min, risk
        self.tag = ('stub', p, f, p_min, risk)

    def edge(self, body, members, slope, mu, gap, v, drawbar=0.0):
        return self.p, self.f


def _edge_world():
    from forge.mission.world import generate
    return generate(3, n_bases=6, load=2, scale=2)


def test_router_gates_and_scales_edges_and_keeps_caches_apart():
    w = _edge_world()
    e = next(e for e in w.edges if e.slope == 0 and e.gap == 0)
    body = Body.row(2)
    sig = ('test-body',)
    r0 = F.Router(w)
    t0 = r0.edge_time(body, e, 1, sig=sig)
    assert math.isfinite(t0)
    slow = F.Router(w, _Stub(0.9, 1.25))
    assert slow.edge_time(body, e, 1, sig=sig) == pytest.approx(1.25 * t0)
    assert slow.edge_p(body, e, 1, sig=sig) == pytest.approx(0.9)
    assert math.isinf(F.Router(w, _Stub(0.3)).edge_time(body, e, 1, sig=sig))
    assert r0.edge_time(body, e, 1, sig=sig) == t0                       # the no-model entry is untouched
    assert r0.edge_p(body, e, 1, sig=sig) == 1.0
    a, b = e.a, e.b
    assert slow.p_path(body, a, b, sig) == pytest.approx(0.9)


def test_real_hook_from_a_tiny_fitted_model():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(300):
        n = int(rng.integers(1, 5))
        sl, mu = rng.uniform(-12, 18), rng.uniform(0.25, 0.75)
        f = FE.cap_features([Body.row(n)], math.radians(sl), mu, 0.0, 0.6)
        f['y'] = f['mu_margin'] > 0.1 and rng.random() < 0.95
        f['lt'] = rng.normal(0, 0.05)
        rows.append(f)
    d = pd.DataFrame(rows)
    term = FE.GAM(FE.TERM_SPEC).fit(d, d['y'])
    tm = FE.GAM(FE.TIME_SPEC, link='identity').fit(d, d['lt'])
    hook = FE.Hook(FE.Feasibility(term, tm, None, None), p_min=0.5)
    steep = hook.edge(Body.row(2), None, math.radians(16), 0.25, 0.0, 0.3)
    flat = hook.edge(Body.row(2), None, 0.0, 0.6, 0.0, 0.5)
    assert 0 <= steep[0] < flat[0] <= 1 and 0.5 <= flat[1] <= 2.0
    big = Body({(0, 0): 'Bbig', (1, 0): 'Bm312'})
    assert hook.edge(big, None, 0.0, 0.6, 0.0, 0.5) == (1.0, 1.0) and hook.oos == 1
    assert hook.tag[1] == hook.model.digest


def test_portable_model_takes_the_wear_model_as_an_input():
    rng = np.random.default_rng(2)
    rows = []
    for _ in range(600):
        sl, mu, off = rng.uniform(0, 18), rng.uniform(0.25, 0.75), rng.uniform(-0.25, 0.1)
        f = FE.cap_features([Body.row(2)], math.radians(sl), mu, 0.0, 0.6)
        f.update(uv_mu_off_mean=off, uv_mu_off_min=off, uv_tau_mean=1.0, uv_tau_min=1.0)
        f['y'] = (mu + off) * (1 - f['trac_acc'] * mu / max(mu + off, 0.02)) > 0.02
        rows.append(f)
    d = FE.with_selftest(pd.DataFrame(rows))
    pt = FE.GAM(FE.PORTABLE_SPEC).fit(d, d['y'])
    m = FE.Feasibility(FE.GAM(FE.TERM_SPEC).fit(d, d['y']), None, None, None, portable=pt)
    f = FE.cap_features([Body.row(2)], math.radians(8), 0.25, 0.0, 0.3)
    assert m.p_complete(f, 'faults') > m.p_complete(f, 'harness')     # relative wear costs less on a wet floor
    assert FE.expected_wear('harness', 0.25)[0] == pytest.approx(-0.125)
    assert FE.expected_wear('faults', 0.6)[0] == pytest.approx(-0.6 * 0.125 / 0.9)
    assert FE.Feasibility.from_dict(m.to_dict()).digest == m.digest


# ------------------------------------------------------------------------------------------------ bit-identical when off
# digests of (result, log) recorded on main @ 974f4d6b before the hook existed; greedy, greedy-s and faults
# regenerated 2026-12-07 for Fleet.PARALLEL_RELEASE = True (with it False they are still 5e4c280b2cba59b2,
# 6a42feb50fae8332, 51c6a944f8569a40; the kit-aware frozen kit does not move ssi here)
GOLDEN = {'greedy': '9a9df28cbd835a73', 'greedy-s': '8fa93803e9952928', 'ssi': '293e10f53496ba76',
          'faults': '185087a7651d1617'}


def _runs(w, **kw):
    from forge.exec.baselines import SSIFleet
    from forge.exec.faults import FaultConfig
    mk = {'greedy': lambda: F.Fleet(w, 'splitmerge', 0, False, score='lam', lam=0.002, **kw),
          'greedy-s': lambda: F.Fleet(w, 'splitmerge', 0, True, score='lam', lam=0.002, **kw),
          'ssi': lambda: SSIFleet(w, partition=(2, 2, 1, 1), lam=0.005, seed=0, sampled=False),
          'faults': lambda: F.Fleet(w, 'splitmerge', 0, True, score='lam', lam=0.002, faults=FaultConfig(seed=1),
                                    **kw)}
    out = {}
    for k, m in mk.items():
        f = m()
        r = f.run()
        out[k] = hashlib.sha1((repr(sorted(r.items())) + repr(f.log)).encode()).hexdigest()[:16]
    return out


def test_feasibility_none_is_bit_identical_and_a_model_run_does_not_leak_into_it():
    w = _edge_world()
    assert _runs(w) == GOLDEN
    assert _runs(w, feasibility=None) == GOLDEN
    neutral = _runs(w, feasibility=_Stub(1.0, 1.0, p_min=0.0))          # p = 1, factor 1: same plans, own caches
    assert {k: v for k, v in neutral.items() if k != 'ssi'} == {k: v for k, v in GOLDEN.items() if k != 'ssi'}
    _runs(w, feasibility=_Stub(0.6, 1.3, p_min=0.5, risk=False))          # a binding model fills its own entries
    assert _runs(w) == GOLDEN
