import copy

from forge.exec.fleet import Fleet
from forge.mission.world import generate
from forge.plan.alns import ALNSFleet, Decoder


def world(seed):
    return generate(seed, n_bases=6, n_tasks=12, load=4, scale=3)


def test_budget_one_equals_greedy():
    """Budget 1 decodes only the greedy continuation: decisions must equal the base policy exactly."""
    for seed, r1 in ((0, False), (1, True), (2, True)):
        w = world(seed)
        g = Fleet(w, 'splitmerge', 0, score='lam', lam=0.002, prune=True, r1=r1)
        a = ALNSFleet(w, budget=1, lam=0.002, r1=r1)
        assert g.run() == a.run()
        assert g.log == a.log


def test_cached_options_equal_uncached():
    """The decoder's option memo is result-preserving: same jobs as Fleet.options at every greedy decision state."""
    w = world(3)

    class Probe(Fleet):
        def choose(self, opts, t):
            d = self.clone()
            d.__class__ = Decoder
            d.ocache = {}
            idle = [b for b, s in self.bodies.items() if s.free <= t]
            for tk in w.tasks:
                if tk.release <= t and self.remaining[tk.id] > 0:
                    ref = Fleet.options(self, tk, idle, t)
                    assert d.options(tk, idle, t) == ref
                    assert d.options(tk, idle, t) == ref           # second call is a cache hit
            return super().choose(opts, t)

    Probe(w, 'splitmerge', 0, score='lam', lam=0.002, prune=True).run()
    Probe(w, 'splitmerge', 0, score='lam', lam=0.002, prune=True, r1=True).run()


def test_future_arrivals_invisible():
    """Changing tasks that arrive after T must not change any decision taken before T."""
    w = world(4)
    cut = sorted(t.release for t in w.tasks if t.release > 0)[len(w.tasks) // 4]
    w2 = copy.deepcopy(w)
    for tk in w2.tasks:
        if tk.release > cut:
            tk.worth *= 3.0
            tk.a, tk.b = tk.b, tk.a
    a = ALNSFleet(w, budget=12, lam=0.002, rseed=5)
    b = ALNSFleet(w2, budget=12, lam=0.002, rseed=5)
    a.run(), b.run()
    assert [r for r in a.log if r[0] < cut] == [r for r in b.log if r[0] < cut]


def test_alns_value_bounds_and_sampled_mode():
    w = world(5)
    r = ALNSFleet(w, budget=10, lam=0.002).run()
    assert 0.0 <= r['value'] <= r['worth'] + 1e-9
    r2 = ALNSFleet(w, budget=10, lam=0.002, sampled=True, seed=3).run()
    assert 0.0 <= r2['value'] <= r2['worth'] + 1e-9


def test_rollout_seed_with_prefix_one_is_forced_option_then_greedy():
    """With prefix=1 a rollout seed decodes to: commit that option, then the greedy base policy (Bertsekas rollout)."""
    from forge.plan.alns import Enc
    w = world(6)
    f = ALNSFleet(w, budget=8, lam=0.002, prefix=1, seeds=4)
    t = 0.0
    open_ = [tk.id for tk in w.tasks if tk.release <= t]
    seeds = f._seeds(Enc(list(open_)), t, open_)
    base = f._base()
    idle = [b for b, s in base.bodies.items() if s.free <= t]
    ranked = sorted((o for tid in open_ for o in base.options(w.tasks[tid], idle, t) if base.score_of(o, t) > 0),
                    key=lambda o: (-base.score_of(o, t), o.task))
    assert len(seeds) == 4
    for e, o in zip(seeds, ranked):
        v, first = f._decode(e, t)[:2]
        c = f._base()
        c.commit(o, t)
        c.loop([t], known=t)
        assert first[0] == o
        assert abs(v - c.value) < 1e-9
