import copy

from forge.exec.fleet import Fleet
from forge.mission.world import generate
from forge.plan.alns import ALNSFleet
from forge.plan.auction import AuctionRollout, SplitMergeAuction


def world(seed):
    return generate(seed, n_bases=6, n_tasks=12, load=4, scale=3)


def test_auction_runs_within_value_bounds_and_sampled():
    w = world(0)
    for f in (SplitMergeAuction(w, lam=0.005), SplitMergeAuction(w, lam=0.005, sampled=True, seed=2),
              AuctionRollout(w, K=2, lam=0.005)):
        r = f.run()
        assert 0.0 <= r['value'] <= r['worth'] + 1e-9


def test_alns_budget_one_with_auction_base_equals_auction():
    for seed in (0, 1):
        w = world(seed)
        a = SplitMergeAuction(w, lam=0.005, tiers=2)
        b = ALNSFleet(w, budget=1, lam=0.005, base='auction', tiers=2, r1=True)
        assert a.run() == b.run()
        assert a.log == b.log


def test_auction_future_arrivals_invisible():
    w = world(4)
    cut = sorted(t.release for t in w.tasks if t.release > 0)[len(w.tasks) // 4]
    w2 = copy.deepcopy(w)
    for tk in w2.tasks:
        if tk.release > cut:
            tk.worth *= 3.0
            tk.a, tk.b = tk.b, tk.a
    a, b = SplitMergeAuction(w, lam=0.005), SplitMergeAuction(w2, lam=0.005)
    a.run(), b.run()
    assert [r for r in a.log if r[0] < cut] == [r for r in b.log if r[0] < cut]


def test_alns_budget_one_with_ssi_base_equals_ssi():
    from forge.exec.baselines import SSIFleet
    for seed in (0, 2):
        w = world(seed)
        p = (2, 2, 1, 1)
        a = SSIFleet(w, partition=p, lam=0.005)
        b = ALNSFleet(w, budget=1, lam=0.005, base='ssi', policy='menu', menu=list(p))
        ra, rb = a.run(), b.run()
        assert ra['value'] == rb['value'] and a.log == b.log


def test_nomerge_ablation_never_latches():
    w = world(1)
    for f in (SplitMergeAuction(w, lam=0.005, nomerge=True),
              ALNSFleet(w, budget=8, lam=0.005, base='auction', seeds=3, nomerge=True, r1=True)):
        r = f.run()
        assert r['merges'] == 0 and r['splits'] == 0
        assert all((jk == 'single' and n == 1) or (jk == 'coalition' and n == 2) for (_, _, _, _, jk, n, _, _) in f.log)


def test_no_lookahead_any_planner():
    """Every planner (ALNS with greedy / auction / SSI base, rollout seeds, prefix decoding, auction rollout) takes the
    same decisions before T when only tasks released after T change -- even when those tasks are made 50x more
    valuable and moved, which does change the decisions after T (so the test can fail)."""
    from forge.exec.fleet import Rollout
    w = generate(7, n_bases=6, n_tasks=14, load=4, scale=3)
    rel = sorted(t.release for t in w.tasks if t.release > 0)
    cut = rel[len(rel) // 3]
    w2 = copy.deepcopy(w)
    for tk in w2.tasks:
        if tk.release > cut:
            tk.worth *= 50.0
            tk.a, tk.b = tk.b, tk.a
    makers = {
        'alns-greedy': lambda w: ALNSFleet(w, budget=10, lam=0.005, seeds=3, rseed=1, r1=True),
        'alns-greedy-prefix1': lambda w: ALNSFleet(w, budget=10, lam=0.005, seeds=3, prefix=1, rseed=1, r1=True),
        'alns-auction': lambda w: ALNSFleet(w, budget=10, lam=0.005, base='auction', seeds=3, rseed=1, r1=True),
        'alns-auction-prefix2': lambda w: ALNSFleet(w, budget=10, lam=0.005, base='auction', seeds=3, prefix=2,
                                                    rseed=1, r1=True),
        'alns-ssi-frozen': lambda w: ALNSFleet(w, budget=10, lam=0.005, base='ssi', policy='menu', menu=[2, 2, 1, 1],
                                               seeds=3, rseed=1),
        'auction': lambda w: SplitMergeAuction(w, lam=0.005),
        'auction-rollout': lambda w: AuctionRollout(w, K=2, lam=0.005),
        'rollout': lambda w: Rollout(w, K=3, lam=0.005, prune=True, r1=True),
    }
    changed = 0
    for name, mk in makers.items():
        a, b = mk(w), mk(w2)
        a.run(), b.run()
        assert [r for r in a.log if r[0] < cut] == [r for r in b.log if r[0] < cut], name
        changed += [r for r in a.log if r[0] >= cut] != [r for r in b.log if r[0] >= cut]
    assert changed >= len(makers) // 2


def test_premerge_off_is_the_default_executor():
    w = world(3)
    kw = dict(score='lam', lam=0.002, prune=True, r1=True)
    a, b = Fleet(w, 'splitmerge', 0, **kw), Fleet(w, 'splitmerge', 0, premerge=False, **kw)
    assert a.run() == b.run()
