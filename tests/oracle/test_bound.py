"""Mission bound and single-stage DP on small static worlds: the bound is >= every method, every executed job maps
onto a column (certificate), the mapped solution respects the capacity constraints, and the DP on executor columns
matches agent-level brute force."""
import dataclasses

import pytest

from forge.exec.baselines import SSIFleet
from forge.exec.baselines_sa import SAKFleet
from forge.exec.fleet import Fleet, Rollout
from forge.mission.world import generate, generate_v2
from forge.oracle.bound import build, solve_cpsat, solve_highs, trivial_bound
from forge.oracle.certify import certify, dp_options, first_wave, record
from forge.oracle.columns import capacity, mission_columns
from forge.oracle.sa_dp import brute_force, single_stage


@pytest.fixture(scope='module', params=[('v1', 3), ('v1', 7), ('v2', 0), ('v2', 3)])
def setup(request):
    """v1: dev generator; v2: the frozen world (paper-world-v1: steps, grasp / drag tasks with arms and grippers)
    with every release set to 0 and arrangement-exact cache keys, as scripts/bench_oracle.py runs it (v2 seed 0 has a
    grasp task, seed 3 a drag, a tow and three reach tasks)."""
    kind, seed = request.param
    Fleet.EXACT_KEYS = kind == 'v2'
    if kind == 'v1':
        w = generate(seed, n_bases=4, n_tasks=7, scale=1.0, arrival_share=0.0)
    else:
        w = generate_v2(seed, n_bases=4, n_tasks=8, scale=1.0)
        w.tasks = [dataclasses.replace(t, release=0.0) for t in w.tasks]
    yield _setup(w)
    Fleet.EXACT_KEYS = False


def _setup(w):
    cols = mission_columns(w)
    model = build(w, cols)
    res = solve_cpsat(model, time_limit=30, workers=2)
    res['highs_lp'] = solve_highs(model, flows='cum', lp=True)['bound']
    res['highs_mip'] = solve_highs(model, flows='cum', time_limit=30)['bound']
    return w, cols, model, res


def _methods(w):
    yield 'greedy', Fleet(w, 'splitmerge', 0, score='lam', lam=0.01, premerge=True, prune=True, r1=True)
    yield 'rollout', Rollout(w, K=3, lam=0.01, premerge=True, prune=True, r1=True)
    yield 'ssi', SSIFleet(w, partition=(2, 1, 1), lam=0.005)
    yield 'menu4', Fleet(w, 'menu', 0, menu=[4])
    yield 'singles', Fleet(w, 'singles', 0)
    yield 'sa-k2', SAKFleet(w, partition=(2, 1, 1), k=2)


def test_bound_dominates_every_method_with_certificate(setup):
    w, cols, model, res = setup
    assert res['bound'] >= res['incumbent'] - 1e-6
    for name, f in _methods(w):
        record(f)
        r = f.run()
        c = certify(model, cols, f.rec)
        assert not c['violations'], (name, c['violations'])
        assert c['cap_ok'], name
        assert c['value'] == pytest.approx(r['value'], abs=0.01), name      # run() rounds to 0.01
        assert c['mapped'] >= c['value'] - 1e-6, name
        assert res['bound'] >= c['mapped'] - 1e-6, (name, res['bound'], c['mapped'])
        assert res['highs_lp'] >= c['mapped'] - 1e-6, (name, res['highs_lp'], c['mapped'])
        assert res['highs_mip'] >= c['mapped'] - 1e-6, (name, res['highs_mip'], c['mapped'])
        assert trivial_bound(w, cols) >= c['value'] - 1e-6, name


def test_dp_dominates_first_wave_and_matches_brute_force(setup):
    w, cols, model, res = setup
    opts = dp_options(w, cols, 0.0, model['L'])
    cap = capacity(w)
    v, plan = single_stage(opts, cap)
    for name, f in _methods(w):
        record(f)
        f.run()
        assert v >= first_wave(f.rec) - 1e-6, name
    # brute force on a 3-task restriction (agent-level enumeration is exponential)
    small = dict(list(((k, o) for k, o in opts.items() if o['cols']))[:3])
    for o in small.values():
        o['n_items'] = min(o['n_items'], 2)            # <= 2 coalitions per divisible task matter
    nb, sc = 0, []
    for k in cap[:4]:                                   # at most 3 bases, one lifter, one camera
        sc.append(min(k, 3 - nb))
        nb += sc[-1]
    sc = tuple(sc) + tuple(min(k, 1) for k in cap[4:])
    assert single_stage(small, sc)[0] == pytest.approx(brute_force(small, sc, max_coal=2), abs=1e-6)
