import json
import math
import os

import numpy as np
import pytest

from forge.exec import baselines as B
from forge.exec import faults as FX
from forge.exec import fleet as F
from forge.exec.faults import FaultConfig
from forge.exec.fleet import Fleet, Unit
from forge.mission.world import MANIP, Task, generate, generate_v2, inventory


# ------------------------------------------------------------------------------------------------ world (opt-in)
def test_manip_is_off_by_default_and_adds_on_its_own_stream():
    w0, w1 = generate_v2(3, n_bases=8, manip=None), generate_v2(3, n_bases=8, manip=True)   # V2 has manip on (paper-world-v1)
    assert 'arm' not in w0.inventory and 'gripper' not in w0.inventory
    assert inventory(8) == inventory(8, n_arms=0, n_grippers=0)
    base = [(t.id, t.kind, t.a, t.b, t.mass, t.release, t.deadline, t.n_items) for t in w0.tasks]
    assert base == [(t.id, t.kind, t.a, t.b, t.mass, t.release, t.deadline, t.n_items) for t in w1.tasks[:len(base)]]
    add = w1.tasks[len(base):]
    assert len(add) == round(MANIP['share'] * len(base)) and {t.kind for t in add} <= {'grasp', 'drag'}
    assert [t.id for t in w1.tasks] == list(range(len(w1.tasks)))
    assert w1.inventory['arm'] == w1.inventory['gripper'] == 2
    assert {k: v for k, v in w1.inventory.items() if k not in ('arm', 'gripper')} == w0.inventory
    assert w1.name == w0.name + '-M0.15'
    g = [t for t in add if t.kind == 'grasp']
    assert g and all(0.05 <= t.standoff <= 0.40 and 0.5 <= t.mass <= 3.0 for t in g)
    # v1 generator too
    assert len(generate(1, manip=dict(share=0.3)).tasks) == len(generate(1).tasks) + round(0.3 * 24)


# ------------------------------------------------------------------------------------------------ executor
def _world(tasks, inv):
    w = generate(0, n_bases=4, n_tasks=1)
    w.tasks = tasks
    w.inventory = inv
    return w


def _grasp(standoff, mass, a=None):
    w = generate(0, n_bases=4, n_tasks=1)
    floor = 1
    return Task(0, 'grasp', floor if a is None else a, w.depot, worth=30.0, mass=mass, height=0.5, standoff=standoff)


def test_grasp_needs_an_arm_and_merging_for_far_picks():
    t = _grasp(0.25, 2.5)
    w = _world([t], {'Bm312': 3, 'arm': 1})
    f = Fleet(w, 'splitmerge', 0)
    opts = f.options(t, list(f.bodies), 0.0)
    assert opts and all(o.mounts for o in opts)                     # the arm comes from the depot pool
    assert min(o.n for o in opts) == 2                              # one base with the arm tips at 0.25 m / 2.5 kg
    near = _grasp(0.05, 2.5)
    w2 = _world([near], {'Bm312': 3, 'arm': 1})
    f2 = Fleet(w2, 'splitmerge', 0)
    assert min(o.n for o in f2.options(near, list(f2.bodies), 0.0)) == 1
    r = f.run()
    assert r['tasks_done'] == 1 and r['mounts'] == 1
    noarm = _world([t], {'Bm312': 3})
    assert Fleet(noarm, 'splitmerge', 0).run()['tasks_done'] == 0


def test_drag_grip_hold_needs_two_grippers_above_one_grippers_force():
    hold = 2 * F.MU_PAD * F.F_GRIP
    m_one = hold / (F.MU_SLED * 9.81)
    w = generate(0, n_bases=4, n_tasks=1)
    a, b = w.edges[0].a, w.edges[0].b
    light, heavy = (Task(0, 'drag', 1, 2, worth=30.0, mass=m, divisible=False) for m in (20.0, m_one + 5))
    for t, k_min in ((light, 1), (heavy, 2)):
        w = _world([t], {'Bm312': 8, 'gripper': 2})
        f = Fleet(w, 'splitmerge', 0)
        opts = f.options(t, list(f.bodies), 0.0)
        assert opts and min(sum('gripper' in a for a in o.mounts.values()) for o in opts) == k_min
        assert all(o.n >= 2 for o in opts)                          # 26.5 N drawbar per base: needs a merge
    f = Fleet(_world([light], {'Bm312': 8}), 'splitmerge', 0)
    assert f.options(light, list(f.bodies), 0.0) == []


def test_frozen_baselines_get_arms_by_the_same_round_robin():
    w = generate_v2(2, n_bases=8, manip=True)
    f = Fleet(w, 'menu', 0, menu=[2, 2, 2, 1, 1])
    atts = [a for u in f.units for a in u.att]
    assert atts.count('arm') == 2 and atts.count('gripper') == 2 and atts.count('lifter') == w.inventory['lifter']
    it = B.make('itags', w, partition=(2, 2, 2, 1, 1))
    S = {b: dict(units=it.us(b), sig=F.sig_of(it.us(b), 'row')) for b in it.bodies}
    g = next(t for t in w.tasks if t.kind == 'grasp')
    ok = [it.team_ok(g, [st]) for st in S.values()]
    assert any(ok) and not all(ok)                                  # only bodies with an arm (and enough base)


@pytest.mark.parametrize('name', ['greedy', 'ssi', 'itags', 'price-sm'])
def test_every_planner_serves_manipulation_tasks(name):
    w = generate_v2(1, n_bases=8, manip=dict(share=0.3))
    if name == 'greedy':
        f = Fleet(w, 'splitmerge', 0, score='lam', lam=0.002, prune=True, r1=True)
    else:
        f = B.make(name, w, **({'partition': (2, 2, 2, 1, 1)} if name in ('ssi', 'itags') else {'lam': 0.003}))
    f.run()
    kinds = {l[3] for l in f.log}
    assert kinds & {'grasp', 'drag'}


def test_faults_layer_runs_manipulation_jobs():
    w = generate_v2(1, n_bases=8, manip=dict(share=0.3))
    f = Fleet(w, 'splitmerge', 0, True, score='lam', lam=0.002, prune=True, r1=True, faults=FaultConfig(hazard=1.0))
    r = f.run()
    units = sorted([u for s in f.bodies.values() for u in s.units] + list(f.fx.broken))
    assert units == list(range(8))
    assert r['value'] == pytest.approx(sum(l[7] for l in f.log), abs=0.1)
    assert {l[3] for l in f.log if l[7] > 0} & {'grasp', 'drag'}


# ------------------------------------------------------------------------------------------------ battery (pcoe)
def test_pack_mapping_closed_form_matches_monte_carlo():
    rng = np.random.default_rng(0)
    cv_cell = 0.01
    two = (1 + cv_cell * rng.standard_normal((400_000, 2))).min(1)
    cv2 = two.std() / two.mean()
    mean, cv = FX.pack_spread(cv2)
    pk = (1 + cv_cell * rng.standard_normal((400_000, 3, 4))).sum(2).min(1) / 4
    assert mean == pytest.approx(pk.mean(), abs=2e-4)
    assert cv == pytest.approx(pk.std() / pk.mean(), rel=0.02)


def test_pcoe_params_match_the_measured_stats():
    mean, cv = FX.pack_spread(0.00556)
    assert FX.P['pack_mean_rel'] == pytest.approx(mean, abs=1e-4) and FX.P['pack_cv'] == pytest.approx(cv, rel=0.01)
    path = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'data', 'battery_stats.json')
    if os.path.exists(path):
        s = json.load(open(path))
        assert FX.P['pack_cv'] == pytest.approx(s['pack_3s4p']['cv'], rel=0.01)
        assert FX.P['pack_mean_rel'] == pytest.approx(s['pack_3s4p']['mean_rel'], abs=1e-4)
        assert FX.P['pack_fade_sd'] == pytest.approx(s['fade']['rel_sd_within_condition'], abs=1e-3)


def test_pcoe_pack_draws_change_only_capacity():
    caps = {'assumed': [], 'pcoe': []}
    for s in range(30):
        w = generate(s, n_bases=8)
        fa = Fleet(w, 'singles', s, faults=FaultConfig())
        fp = Fleet(w, 'singles', s, faults=FaultConfig(pack='pcoe'))
        assert fa.fx.vt == fp.fx.vt and fa.fx.ttf == fp.fx.ttf and fa.fx.fmode == fp.fx.fmode
        for u in fa.units:
            key = u.key.split('~')[0]
            caps['assumed'].append(fa.fx.cap[u.id] / F.mech.BASES[key].pack_wh)
            caps['pcoe'].append(fp.fx.cap[u.id] / F.mech.BASES[key].pack_wh)
            assert fp.fx.wh[u.id] / fp.fx.cap[u.id] == pytest.approx(fa.fx.wh[u.id] / fa.fx.cap[u.id])
    a, p = np.array(caps['assumed']), np.array(caps['pcoe'])
    assert np.corrcoef(a, p)[0, 1] > 0.95                          # same pack ages (shared stream)
    assert 0.75 < p.min() and p.max() < 1.01           # fade to 0.80 at 500 cycles, rate spread 6.7 %
    assert np.std(p - a) < 0.03                         # the 3 % uniform spread replaced by 0.25 % (+ fade spread)
    with pytest.raises(ValueError):
        Fleet(generate(0), 'singles', 0, faults=FaultConfig(pack='other'))
