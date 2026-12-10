import glob
import os

import numpy as np
import pytest

from forge.exec.fleet import Fleet
from forge.learn import qvalue as qv
from forge.mission.world import generate

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def small(seed):
    return generate(seed, n_bases=6, n_tasks=10, load=4, scale=3)


def test_no_dev_seed_in_training_data():
    """Dev seeds 0-11 never generate training or validation missions: the config refuses them, the driver's seed
    ranges start at 1000 / 5000, and every dataset file on disk comes from a seed >= 1000."""
    for s in qv.DEV_SEEDS:
        with pytest.raises(AssertionError):
            qv.train_config(s)
    assert qv.TRAIN_SEED0 >= 1000 and qv.VAL_SEED0 >= 1000
    assert not set(qv.DEV_SEEDS) & set(range(qv.TRAIN_SEED0, qv.TRAIN_SEED0 + 4000))
    files = (glob.glob(os.path.join(ROOT, 'results/learn/pi*/data*/m*.npz'))
             + glob.glob(os.path.join(ROOT, 'results/learn/*/pi*/data*/m*.npz')))     # v2 / mix tracks
    for fn in files:
        z = np.load(fn)
        assert int(z['seed']) >= qv.TRAIN_SEED0, fn
        assert int(os.path.basename(fn)[1:-4]) >= qv.TRAIN_SEED0, fn
    for d in sorted(set(os.path.dirname(f) for f in files)):
        data = qv.load_dir(d)
        assert data['seed'].min() >= qv.TRAIN_SEED0
        assert not np.isin(data['seed'], list(qv.DEV_SEEDS)).any()


def test_held_out_conditions_not_in_training_distribution():
    cfgs = [qv.train_config(qv.TRAIN_SEED0 + i) for i in range(500)]
    assert max(c['load'] for c in cfgs) < 6.0                      # load 6 held out
    assert all(c['arrival_share'] == 0.5 for c in cfgs)            # arrival 0.8 held out
    assert {c['n_bases'] for c in cfgs} >= {6, 8, 12, 20}
    assert min(c['drift'] for c in cfgs) >= 0 and max(c['drift'] for c in cfgs) <= 5


def test_pi0_is_the_greedy_policy():
    for seed in (1000, 1001):
        w = small(seed)
        g = Fleet(w, 'splitmerge', 0, **qv.GREEDY)
        q = qv.QFleet(w, None)
        assert g.run() == q.run()
        assert g.log == q.log


def test_targets_are_rollout_values():
    """The recorded target of a candidate is the value Rollout gives the same option (clone, commit, base policy on
    the known tasks); the policy's own choice has advantage 0."""
    w = small(1002)
    rec = qv.Recorder(p_rec=1.0, n_top=3, n_rand=2, max_dec=3)
    checks = []

    class P(qv.QFleet):
        def choose(self, opts, t):
            n0 = rec.n_dec
            o = super().choose(opts, t)
            if rec.n_dec > n0 and opts:
                c = self.clone()
                c.__class__ = Fleet
                i = int(np.argmax([self.score_of(x, t) for x in opts]))
                c.commit(opts[i], t)
                c.loop([t], known=t)
                checks.append((self.continuation(opts, i, t), c.value))
            return o

    f = P(w, None)
    f.recorder = rec
    f.run()
    arr = rec.arrays()
    assert arr is not None and len(checks) >= 1
    assert np.allclose(arr['y'][arr['pi'] == 1], 0.0)
    for a, b in checks:
        assert a == pytest.approx(b)
    assert np.isfinite(arr['X']).all()


def test_features_size_agnostic():
    for nb in (6, 20):
        w = generate(1003, n_bases=nb, n_tasks=8, load=3, scale=3)
        f = qv.QFleet(w, None)
        idle = list(f.bodies)
        opts = [o for tk in w.tasks if tk.release <= 0 for o in f.options(tk, idle, 0.0)]
        X = qv.features(f, opts, 0.0)
        assert X.shape == (len(opts) + 1, qv.D)
        assert np.isfinite(X).all()
        assert X[-1, qv.IX['wait']] == 1 and (X[:-1, qv.IX['wait']] == 0).all()


def test_mlp_fit_and_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8000, qv.D))
    y = np.tanh(X[:, 0]) + 0.5 * X[:, 1] * X[:, 2]
    m = qv.MLP(hidden=(32, 32)).fit(X[:6400], y[:6400], X[6400:], y[6400:], epochs=30)
    err = np.mean(np.abs(m.predict(X[6400:]) - y[6400:]))
    assert err < 0.5 * np.mean(np.abs(y[6400:] - y[6400:].mean()))
    m.save(tmp_path / 'm.npz')
    m2 = qv.MLP.load(tmp_path / 'm.npz')
    assert np.allclose(m.predict(X[:50]), m2.predict(X[:50]))
    e = qv.Ensemble([m, qv.MLP(hidden=(4,), seed=3)])
    e.save(tmp_path / 'e.npz')
    e2 = qv.MLP.load(tmp_path / 'e.npz')
    assert isinstance(e2, qv.Ensemble) and np.allclose(e.predict(X[:50]), e2.predict(X[:50]))


def test_learned_policy_runs():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, qv.D))
    m = qv.MLP(hidden=(8,)).fit(X, X[:, qv.IX['score']], epochs=2)
    w = small(1004)
    r = qv.QFleet(w, m).run()
    assert 0.0 <= r['frac'] <= 1.0
    r2 = qv.QFleet(w, m, K=2).run()
    assert 0.0 <= r2['frac'] <= 1.0


class _NoStore(dict):
    def __setitem__(self, k, v):
        pass


def test_memo_is_result_preserving():
    """Option / Q memos shared with continuation clones do not change any decision (learned policy with K=2)."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, qv.D))
    m = qv.MLP(hidden=(8,)).fit(X, X[:, qv.IX['score']] - X[:, qv.IX['n']], epochs=2)
    w = small(1005)
    a = qv.QFleet(w, m, K=2)
    b = qv.QFleet(w, m, K=2)
    b.ocache, b.qcache = _NoStore(), _NoStore()
    assert a.run() == b.run()
    assert a.log == b.log


def test_v2first_is_the_first_v2():
    """The v2 track trains on the first v2 (world.V2_0, v1 rubble gaps, no heavy_site / phases); the current V2
    (paper world) stays unseen."""
    from forge.mission import world as W
    cfg = dict(n_bases=8, load=4.0, scale=3.0)
    a = qv.make_world(3, cfg, 'v2first')
    b = W.generate(3, **cfg, **dict(W.V2_0, n_big=1))
    assert a.name == b.name and [(t.kind, t.a, t.b, t.worth) for t in a.tasks] == [(t.kind, t.a, t.b, t.worth)
                                                                                  for t in b.tasks]
    assert qv.make_world(3, cfg, 'v2').name != a.name
    assert qv.world_of(1001, 'mix') == 'v2first' and qv.world_of(1002, 'mix') == 'v1'


def test_full_targets_see_the_future_policy_does_not():
    """Full-mission targets: the continuation runs the rest of the mission (future arrivals) under the policy; the
    policy's own features (demand context included) use released tasks only."""
    import copy
    w = qv.make_world(1003, dict(n_bases=6, load=4.0, scale=3.0), 'v2var')
    ts = sorted({tk.release for tk in w.tasks})
    t = ts[len(ts) // 3]

    def state(world):                            # the first decision state at or after t
        got = []

        class P(qv.QFleet):
            def choose(self, opts, tt):
                if tt >= t and not got and opts:
                    got.append((self.clone(), list(opts), tt))
                return super().choose(opts, tt)
        P(world, None, seed=0).run()
        c, opts, tt = got[0]
        c.__class__ = qv.QFleet
        return c, opts, tt

    f, opts, t1 = state(w)
    X = qv.features(f, opts, t1)
    w2 = copy.deepcopy(w)                       # change every future task: features at t must not move
    w2.__dict__.pop('_q_rel', None)
    for tk in w2.tasks:
        if tk.release > t1:
            tk.kind, tk.worth = 'inspect', tk.worth * 3
    f2, opts2, t2 = state(w2)
    assert t2 == t1 and np.allclose(qv.features(f2, opts2, t1), X)
    known = [f.continuation(opts, i, t1) for i in range(len(opts) + 1)]
    full = [f.continuation(opts, i, t1, full=True) for i in range(len(opts) + 1)]
    assert all(b > a for a, b in zip(known, full))      # future arrivals add value under every candidate
    assert qv.Recorder(full=True).full and not qv.Recorder().full
    # rollout clones (known = t1) evaluated at a later time read no task released after t1
    t3 = max(tk.release for tk in w.tasks)
    f._known, f2._known = t1, t1
    assert np.allclose(qv.features(f, opts, t3)[:, :qv.IX['t_frac']], qv.features(f2, opts2, t3)[:, :qv.IX['t_frac']])
    assert np.allclose(qv.features(f, opts, t3)[:, qv.D0:], qv.features(f2, opts2, t3)[:, qv.D0:])


def test_old_models_read_first_inputs():
    m = qv.MLP(d=qv.D0, hidden=(8,), seed=0)
    X = np.random.default_rng(0).normal(size=(5, qv.D))
    assert np.allclose(m.predict(X), m.predict(X[:, :qv.D0]))
