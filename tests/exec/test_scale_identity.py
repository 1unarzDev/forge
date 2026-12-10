"""The scale speedups in forge/exec/fleet.py and forge/cap/mech.py do not change decisions.

Golden runs (tests/exec/data/scale_golden.json) were recorded on main @ 10f0bd1f, before the speedups: run() result and
the full decision log of each case at 8 bases (generate(seed, n_bases=8, load=4, scale=3)), each case started from
cold executor caches. The executor's mechanics caches are keyed by a unit-multiset signature, so their content can
depend on evaluation history; every case therefore clears them first, as the recording did.

Speedups covered: exact _eval memo on canonical, time-free inputs (shared by rollout clones), incremental option
lists within an event time, rollout clones seeded with the parent's option lists, lazy body composition on router
cache hits, BodyS signature cache, and in mech: memoised speed / support hull / face-load prep / gap masks, the
vectorised (row-wise, same IEEE operations) cross products and ordered np.add.at sums, cheap checks first.
"""
import json
import math
import os

import numpy as np
import pytest

from forge.cap import mech
from forge.cap.body import Item
from forge.exec import fleet as F
from forge.exec.baselines import SSIFleet
from forge.exec.fleet import Fleet, Rollout, Unit, compose
from forge.mission.world import generate

GOLD = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'scale_golden.json')))
KW = dict(premerge=True, prune=True, r1=True, lam=0.01657, score='lam')


def cold():
    for c in (F.EDGE_CAP, F.TOTES, F.REACH, F.ROUTERS):
        c.clear()


def make(name, w, s, **x):
    if name == 'greedy':
        return Fleet(w, 'splitmerge', s, **KW, **x)
    if name == 'greedy-nopm':
        return Fleet(w, 'splitmerge', s, score='lam', lam=0.002, prune=True, r1=True, **x)
    if name == 'greedy-sampled':
        return Fleet(w, 'splitmerge', s, sampled=True, **KW, **x)
    if name == 'rollout':
        return Rollout(w, K=6, seed=s, **KW, **x)
    if name == 'ssi':
        return SSIFleet(w, partition=(2, 2, 2, 1, 1), lam=0.005, seed=s)
    if name == 'menu':
        return Fleet(w, 'menu', s, menu=[3, 2, 2, 1], **x)
    raise KeyError(name)


def run(case, **x):
    m, s = case.rsplit('-', 1)
    s = int(s)
    cold()
    keep = Fleet.MOUNT_PREMERGE, Fleet.PARALLEL_RELEASE, Fleet.FROZEN_KIT, Rollout.WAIT, Fleet.ALLSETS
    # the goldens predate the W-a mount-premerge option, parallel split releases, the kit-aware frozen kit and
    # Rollout's WAIT candidate and Fleet.ALLSETS
    Fleet.MOUNT_PREMERGE, Fleet.PARALLEL_RELEASE, Fleet.FROZEN_KIT, Rollout.WAIT, Fleet.ALLSETS = (False, False,
                                                                                         'roundrobin', False, False)
    try:
        f = make(m, generate(s, n_bases=8, load=4, scale=3), s, **x)
        r = f.run()
    finally:
        Fleet.MOUNT_PREMERGE, Fleet.PARALLEL_RELEASE, Fleet.FROZEN_KIT, Rollout.WAIT, Fleet.ALLSETS = keep
    return dict(result=r, log=[list(e) for e in f.log])


@pytest.mark.parametrize('case', sorted(GOLD))
def test_fast_executor_reproduces_the_original_decisions(case):
    assert run(case) == GOLD[case]


@pytest.mark.parametrize('case', ['greedy-2', 'rollout-1'])
def test_reference_path_reproduces_the_original_decisions(case):
    """memo=False, incremental=False: the original evaluation order (mechanics speedups only)."""
    assert run(case, memo=False, incremental=False) == GOLD[case]


def test_fast_and_reference_paths_agree_at_larger_scale():
    """Incremental option lists matter most with many bodies: 16 bases, light load, fast vs reference."""
    out = []
    for x in ({}, dict(memo=False, incremental=False)):
        cold()
        w = generate(5, n_bases=16, load=1.5, scale=3)
        f = Fleet(w, 'splitmerge', 5, **KW, **x)
        out.append((f.run(), f.log))
    assert out[0] == out[1]


def test_exact_keys_results_do_not_depend_on_evaluation_history():
    """exact_keys=True (decision-changing flag): mechanics caches keyed by the arrangement, so a run after other
    missions have filled the caches equals the run from cold caches."""
    def go():
        w = generate(1, n_bases=8, load=4, scale=3)
        f = Fleet(w, 'splitmerge', 1, exact_keys=True, **KW)
        return f.run(), f.log
    cold()
    a = go()
    for s in (0, 2, 3):
        Fleet(generate(s, n_bases=8, load=4, scale=3), 'splitmerge', s, exact_keys=True, **KW).run()
        Rollout(generate(s, n_bases=8, load=2, scale=3), K=2, seed=s, exact_keys=True, **KW).run()
    assert go() == a


def test_truncated_rollout_runs_and_none_is_the_full_rollout():
    w = generate(4, n_bases=6, load=2, scale=3)
    cold()
    full = Rollout(w, K=3, seed=4, **KW).run()
    cold()
    assert Rollout(w, K=3, seed=4, H=None, **KW).run() == full
    r = Rollout(w, K=3, seed=4, H=300.0, **KW).run()
    assert 0.0 <= r['value'] <= r['worth']


def test_track_records_the_read_prefix():
    t = F._Track([5, 6, 7, 8, 9])
    for b in t:
        if b == 7:
            break
    assert t.read() == {5, 6, 7}
    _ = t[:4]
    assert t.read() == {5, 6, 7, 8}
    assert sorted(t) == [5, 6, 7, 8, 9] and t.read() == {5, 6, 7, 8, 9}


def test_memoised_mechanics_equal_the_raw_functions():
    rng = np.random.default_rng(7)
    keys = ['Bm435', 'Bm312', 'Bm117', 'Bbig']
    for _ in range(60):
        n = int(rng.integers(1, 7))
        us = [Unit(i, keys[rng.integers(4)], ['lifter'] if rng.random() < 0.2 else []) for i in range(n)]
        b = compose(us, 'row' if rng.random() < 0.6 else 'block')
        if rng.random() < 0.5:
            b.items.append(Item(float(rng.uniform(1, 60)), None, 0.15, float(rng.uniform(0.3, 2.0)), 0.5))
        sl = float(rng.uniform(-0.2, 0.2))
        v = mech.speed_raw(b, sl, mu=0.45)
        assert mech.speed(b, sl, mu=0.45) == v and mech.speed(b, sl, mu=0.45) == v
        for d in ((1, 0), (-1, 0)):
            assert mech.tips_ok(b, abs(sl), (d,), 0.5) == (mech.tip_margin(b, abs(sl), d, 0.5) >= mech.TIP_MARGIN)
        g = float(rng.uniform(0.1, 0.5))
        mech._GAPMASK.clear()
        a = mech.gap_ok(b, g)
        assert mech.gap_ok(b, g) == a                      # second call served from the mask memo
        for acc in (0.5, -0.5):
            fl = mech.face_loads(b, sl, (1, 0), acc)
            mech._PREP.clear()
            assert [f[3] for f in mech.face_loads(b, sl, (1, 0), acc)] == [f[3] for f in fl]
    assert math.isfinite(mech.speed(compose([Unit(0, 'Bm312')]), 0.0))
