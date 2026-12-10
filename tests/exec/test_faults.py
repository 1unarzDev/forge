import collections
import math

import numpy as np
import pytest

from forge.cap import mech
from forge.cap.body import Item
from forge.exec import faults as FX
from forge.exec.baselines import SSIFleet
from forge.exec.faults import FaultConfig, attach
from forge.exec.fleet import Fleet, Rollout, compose
from forge.mission.world import generate
from forge.spec.catalog_v2 import BASES

# Recorded on main @ ed323776 before the faults layer existed (results of .run(): value, merges, splits,
# docks_failed, tasks_done, len(log)) on generate(2, n_bases=8, load=4, scale=3).
# goldens regenerated 12-06 after face-load checks, signed descent slopes and commit-time dock sampling;
# menu again after corridor-corner turns (its 0.9 m rows no longer pass the 0.4-0.6 m dog-legs)
GOLDEN = {"greedy-0": [1174.79, 3, 1, 0, 23, 46], "greedy-1": [1174.97, 3, 1, 0, 23, 46],
          "menu-0": [1025.93, 0, 0, 0, 17, 33], "menu-1": [1025.93, 0, 0, 0, 17, 33],   # kit-aware frozen kit
          "rollout-0": [1166.41, 3, 1, 0, 24, 49], "rollout-1": [1167.22, 3, 1, 0, 24, 49],
          "singles-0": [771.25, 0, 0, 0, 16, 44], "singles-1": [771.25, 0, 0, 0, 16, 44],
          "ssi-0": [1000.21, 0, 0, 0, 17, 26], "ssi-1": [1000.21, 0, 0, 0, 17, 26]}  # SSI camera fix (w13, 2026-12-07)
# menu / ssi regenerated 2026-12-07 for the kit-aware frozen kit (Fleet.FROZEN_KIT = 'spread'; before, round-robin:
# menu 1086.76 / 19 tasks / 38 log rows, ssi 1047.02 / 18 / 30); greedy, rollout and singles did not move with it or
# with Fleet.PARALLEL_RELEASE = True


def _make(w, name, s, faults=None):
    if name == 'singles':
        return Fleet(w, 'singles', 0, s, faults=faults)
    if name == 'menu':
        return Fleet(w, 'menu', 0, s, menu=[3, 3, 1, 1], faults=faults)
    if name == 'greedy':
        return Fleet(w, 'splitmerge', 0, s, score='lam', lam=0.002, prune=True, r1=True, faults=faults)
    if name == 'rollout':
        return Rollout(w, K=3, seed=0, sampled=s, lam=0.002, prune=True, r1=True, faults=faults)
    return attach(SSIFleet(w, partition=(3, 3, 1, 1), lam=0.005, seed=0, sampled=s), faults)


@pytest.fixture(scope='module')
def w2():
    return generate(2, n_bases=8, load=4, scale=3)


@pytest.mark.parametrize('key', sorted(GOLDEN))
def test_faults_none_reproduces_the_executor_exactly(w2, key, monkeypatch):
    name, s = key.split('-')
    monkeypatch.setattr(Rollout, 'WAIT', False)       # the goldens predate Rollout's WAIT candidate and ALLSETS
    monkeypatch.setattr(Fleet, 'ALLSETS', False)
    f = _make(w2, name, bool(int(s)))
    r = f.run()
    assert [r['value'], r['merges'], r['splits'], r['docks_failed'], r['tasks_done'], len(f.log)] == GOLDEN[key]
    assert f.fx is None


@pytest.mark.parametrize('name', ['greedy', 'ssi', 'menu'])
def test_layer_with_everything_off_is_neutral_in_expected_mode(w2, name):
    off = FaultConfig(variance=False, energy=False, dock=False, hazard=0.0)
    r = _make(w2, name, False, off).run()
    g = GOLDEN[f'{name}-0']
    assert [r['value'], r['merges'], r['splits'], r['tasks_done']] == [g[0], g[1], g[2], g[4]]


@pytest.mark.parametrize('pol', ['splitmerge', 'menu', 'singles'])
def test_invariants_under_heavy_faults(pol):
    for seed in (0, 3):
        w = generate(seed, n_bases=8, load=4, scale=3)
        f = Fleet(w, pol, seed, True, score='lam', lam=0.002, prune=True, r1=True, menu=[3, 3, 1, 1],
                  faults=FaultConfig(hazard=3.0))
        r = f.run()
        units = sorted([u for s in f.bodies.values() for u in s.units] + list(f.fx.broken))
        assert units == list(range(8))                          # no unit lost, duplicated or teleported away
        assert r['value'] == pytest.approx(sum(l[7] for l in f.log), abs=0.1)
        assert 0 <= r['value'] <= r['worth'] + 1e-9
        assert r['n_tasks'] == len(w.tasks)                     # reopened items do not inflate the task count
        assert r['faults'] + r['aborts'] > 0
        assert len(f.w.xy) >= len(w.xy) and len(w.xy) == len(generate(seed, 8, load=4, scale=3).xy)


def test_all_four_responses_are_offered_and_chosen_by_value():
    offered, chosen = collections.Counter(), collections.Counter()
    for seed in range(4):
        w = generate(seed, n_bases=8, load=4, scale=3)
        f = Fleet(w, 'splitmerge', seed, True, score='lam', lam=0.002, prune=True, r1=True,
                  faults=FaultConfig(hazard=3.0))
        f.run()
        for e in f.fx.events:
            if e['type'] == 'carry':
                offered.update(e['opts'].split())
                chosen[e['resp']] += 1
    assert set(offered) == set(FX.RESPONSES)
    assert sum(chosen.values()) > 0


def test_planner_sees_estimates_executor_runs_truth():
    w = generate(1, n_bases=8, load=4, scale=3)
    f = Fleet(w, 'splitmerge', 1, True, score='lam', lam=0.002, prune=True, r1=True, faults=FaultConfig(hazard=0.0))
    for u in f.units:
        assert u.key != f.fx.true_key[u.id] and u.key.split('~')[0] == f.fx.true_key[u.id].split('~')[0]
    f.run()
    pvo = [p for p in f.fx.pvo if math.isfinite(p['obs_dur'])]
    assert len(pvo) > 5
    assert any(abs(p['obs_dur'] - p['pred_dur']) > 1e-6 for p in pvo)
    assert all(p['pred_wh'] > 0 and p['obs_wh'] > 0 for p in pvo)


def test_unit_variance_draws_follow_the_catalogue():
    peaks = []
    for s in range(40):
        w = generate(s, n_bases=8)
        f = Fleet(w, 'singles', s, faults=FaultConfig())
        for u in f.units:
            p, mu, m = f.fx.vt[u.id]
            peaks.append(p)
            assert abs(m - 1) <= FX.UV.mass + 1e-9
            assert 0 < f.fx.cap[u.id] <= BASES[u.key.split('~')[0]].pack_wh * 1.03 + 1e-9
    share = np.mean(np.array(peaks) < 0.75 * 1.08 + 1e-9)
    assert 0.03 < share < 0.2                                   # UnitVariance.worn_share = 10 %


def test_charge_curve_matches_the_cell_spec():
    cap = 140.0
    t_cc = FX.P['soc_cv'] * cap / FX.P['charge_w'] * 3600
    assert FX.charge(0.0, cap, t_cc) == pytest.approx(FX.P['soc_cv'] * cap)
    assert FX.charge(0.0, cap, 4 * 3600) > 0.97 * cap           # standard charge: 4 h (Samsung 35E spec v1.1)
    assert FX.charge(0.0, cap, 1800) < FX.charge(0.0, cap, 3600) < cap


def test_faulty_wheel_degrades_mechanics():
    it = Item(40.0, None, 0.15, 0.6, 0.4)

    def v(keys, slope=0.1):
        b = compose([FX.F.Unit(i, k) for i, k in enumerate(keys)])
        b.items.append(it)
        return mech.speed(b, slope)
    nom = v(['Bm117', 'Bm117'])
    assert nom > 0
    for mode, x in (('weak', 0.5), ('coast', FX.P['tau_backdrive']), ('locked', 0.6)):
        assert v([FX.degrade('Bm117', mode, x), 'Bm117']) < nom
    assert v([FX.degrade('Bm312', 'dead', 0.05)], 0.0) == 0.0  # a dead single base cannot move itself
    assert v([FX.degrade('Bm117', 'weak', 1.0), 'Bm117']) == pytest.approx(nom)


def test_mu_scale_enters_traction():
    k = FX.variant('Bm312', mu=0.5)
    b0, b1 = compose([FX.F.Unit(0, 'Bm312')]), compose([FX.F.Unit(0, k)])
    assert mech.traction_cap(b1, mu=0.6) == pytest.approx(0.5 * mech.traction_cap(b0, mu=0.6))


def test_energy_rejects_options_without_reserve():
    w = generate(0, n_bases=8, load=4, scale=3)
    f = Fleet(w, 'splitmerge', 0, faults=FaultConfig(variance=False, hazard=0.0))
    idle = list(f.bodies)
    n_ok = sum(len(f.options(tk, idle, 0.0)) for tk in w.tasks if tk.release == 0)
    for u in f.units:
        f.fx.wh[u.id] = 0.16 * f.fx.cap[u.id]                  # just above the 15 % reserve
    n_low = sum(len(f.options(tk, idle, 0.0)) for tk in w.tasks if tk.release == 0)
    assert n_ok > 0 and n_low < n_ok and f.fx.e_reject > 0


def test_dock_split_and_abort_rates():
    w = generate(0, n_bases=8)
    f = Fleet(w, 'singles', 0, faults=FaultConfig())
    f.fx.rng = np.random.default_rng(0)
    n = 60000
    t = [f.fx.sample_dock(1) for _ in range(n)]
    fails = sum(f.fx.dock_fail)
    assert fails / (n + fails) == pytest.approx(1 - FX.F.P_DOCK, abs=0.01)
    share = np.array(f.fx.dock_fail) / fails
    assert share == pytest.approx(FX.P['dock_fail_split'], abs=0.04)
    assert sum(a for _, a in t) == f.fx.dock_aborts <= 25       # 0.05^3 x 60000 = 7.5 expected
    assert min(s for s, _ in t) == FX.F.T_DOCK_NOM


def test_fault_point_splits_the_edge_without_changing_distances():
    w = generate(0, n_bases=8, load=4, scale=3)
    f = Fleet(w, 'singles', 0, faults=FaultConfig(hazard=0.0))
    u = [FX.F.Unit(0, 'Bm312')]
    body, sig = compose(u), ('t',)
    before = f.router.time(body, w.depot, 5, sig)
    k = 0
    e = f.w.edges[k]
    a, b, L = e.a, e.b, e.length
    x = f.fx.split_edge(f, k, +1, 0.3)
    assert f.w.edges[k].length + f.w.edges[-1].length == pytest.approx(L)
    assert np.allclose(f.w.xy[x], f.w.xy[a] + 0.3 * (f.w.xy[b] - f.w.xy[a]))
    f.router.cache.clear()
    assert f.router.time(body, w.depot, 5, sig) == pytest.approx(before)
    assert len(w.edges) == len(generate(0, 8, load=4, scale=3).edges)       # the mission's own world is untouched


def test_same_unit_fails_after_the_same_operating_time_under_every_method():
    w = generate(4, n_bases=8, load=4, scale=3)
    a = Fleet(w, 'singles', 4, True, faults=FaultConfig(hazard=1.0)).fx
    b = Fleet(w, 'splitmerge', 4, True, faults=FaultConfig(hazard=1.0)).fx
    assert a.ttf == b.ttf and a.fmode == b.fmode and a.true_key == b.true_key and a.wh == b.wh
