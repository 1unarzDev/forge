"""Split-merge auction: an SSI-style online auction whose bidders are split-merge options, not frozen bodies.

At every event (arrival or completion) the planner rebuilds tentative schedules from scratch on a virtual clone of
the executor. Every body is a potential bidder from the time and place its tentative schedule ends, so a task can
wait for a better body that frees up soon instead of taking the nearest idle one. Each round, every open task
receives the bids of the options `Fleet.options()` generates over those virtual bodies: single bodies, latched
merges with their dock time and travel to the meet point, split-off sub-bodies, coalitions, attachment mounts and
R1 replicated moves (with r1=True). The option is appended to the affected units' schedules. Its bid is the graded
value minus lam x bases x added busy time (`SSIFleet.bid_score`): each member body's used bases are charged from
the end of their current schedule to the trip's end, and split-off bases pay the release round. The best bid wins
and is committed in the virtual clone, and the affected bids are refreshed. This repeats until no bid is
profitable (Koenig et al. AAAI 2006; Lagoudakis et al. RSS 2005; online re-auction as in Nunes & Gini AAAI 2015).
Only the winning trips whose members are all idle now are executed; the rest is re-auctioned at the next event.

Bidder sets per task (`tiers`): the bodies available by each of the first `tiers` distinct availability times
(available now, by the next completion, ...), plus all bodies. `Fleet.options` picks the nearest members from the
set it is given, so the tiers let it build options from bodies that free up soon.

Differences from SSI: trips are appended, not inserted at the cheapest position. Merged and split bodies change
which bodies exist, so inserting a trip earlier would re-evaluate every later trip (see the report). Re-auctioning
at every event is what lets an urgent new task go to the front.

Classes:
  SplitMergeAuction   the auction as an executor policy (also the base policy for rollout and the ALNS decoder)
  AuctionRollout      Bertsekas rollout with the auction as base policy: the auction's own decision plus the top-K
                      start-now options by bid, each continued by the auction on the known tasks
"""

import math

from forge.exec.baselines import SSIFleet
from forge.exec.fleet import T_SPLIT, Fleet

CACHE_MAX = 40000


def restrict(fleet, opts):
    """nomerge ablation: single bases and unlatched two-base coalitions only (no merge, no split, no latching)."""
    if not getattr(fleet, 'nomerge', False):
        return opts
    return [o for o in opts if (o.kind == 'single' and o.n == 1) or (o.kind == 'coalition' and o.n == 2)]


def job_key(o):
    return (o.task, tuple(o.members), o.kind, o.n, tuple(o.split_extra), tuple(map(tuple, o.groups)),
            tuple(sorted(o.mounts.items())))


class SplitMergeAuction(Fleet):
    def __init__(self, world, lam=0.01, tiers=2, seed=0, sampled=False, prune=True, r1=True, nomerge=False, **kw):
        super().__init__(world, 'splitmerge', seed=seed, sampled=sampled, score='lam', lam=lam, prune=prune, r1=r1,
                         **kw)
        self.tiers, self.nomerge = int(tiers), nomerge
        self.ocache = {}

    # ---- bids
    bid_score = SSIFleet.bid_score

    def _opts(self, task, cand, t):
        """Options over virtual bodies, memoised on the exact state (expected mode only)."""
        key = (task.id, self.remaining[task.id], t,
               tuple((b, tuple(self.bodies[b].units), self.bodies[b].node, max(t, self.bodies[b].free)) for b in cand),
               tuple(tuple(u.att) for u in self.units), tuple(self.pool.values()))
        out = self.ocache.get(key)
        if out is None:
            out = restrict(self, Fleet.options(self, task, cand, t))
            if len(self.ocache) >= CACHE_MAX:
                self.ocache.clear()
            self.ocache[key] = out
        return out

    def bid(self, o, t):
        ends = []
        used = set(o.split_extra)
        for b in o.members:
            s = self.bodies[b]
            nu = sum(u in used for u in s.units)
            ends.append((nu, o.t_end - max(t, s.free)))
            if len(s.units) > nu:
                ends.append((len(s.units) - nu, T_SPLIT))
        return self.bid_score(o.value, ends, o.t_end, None)

    def best_bid(self, task, t):
        avail = sorted({max(t, s.free) for s in self.bodies.values()})
        sets, seen = [], set()
        for tau in avail[:self.tiers] + [math.inf]:
            cand = tuple(b for b, s in self.bodies.items() if max(t, s.free) <= tau)
            if cand and cand not in seen:
                seen.add(cand)
                sets.append(cand)
        best = None
        for cand in sets:
            for o in self._opts(task, list(cand), t):
                sc = self.bid(o, t)
                if sc > 0 and o.value > 0 and (best is None or sc > best[0]):
                    best = (sc, o)
        return best

    # ---- one auction on a virtual clone; returns the winning trips that start now (in auction order)
    def auction(self, t, known=math.inf):
        V = self.clone()
        V.__class__ = SplitMergeAuction
        V.ocache = self.ocache
        idle0 = {b for b, s in V.bodies.items() if s.free <= t}
        open_ = [tk.id for tk in V.w.tasks if tk.release <= min(t, known) and V.remaining[tk.id] > 0]
        bids = {j: V.best_bid(V.w.tasks[j], t) for j in open_}
        now = []
        while True:
            live = [(v[0], j) for j, v in bids.items() if v is not None]
            if not live:
                break
            _, j = max(live, key=lambda x: (x[0], -x[1]))
            o = bids[j][1]
            touched = set(o.members)
            if touched <= idle0:
                now.append(o)
            V.commit(o, t)
            idle0 -= touched
            for i in list(bids):
                if V.remaining[i] <= 0:
                    del bids[i]
                elif i == j or (bids[i] is not None and touched & set(bids[i][1].members)):
                    bids[i] = V.best_bid(V.w.tasks[i], t)
        return now, V.value

    # ---- executor
    def realise(self, o):
        """A planned trip as executed. Fleet.commit draws the sampled dock attempts (sampled mode), so planned trips
        carry the expected dock time and are committed unchanged."""
        return o

    def execute(self, o, t):
        self.commit(self.realise(o), t)

    def step(self, t, known=math.inf):
        now, _ = self.auction(t, known)
        k = 0
        for o in now:
            if all(b in self.bodies and self.bodies[b].free <= t for b in o.members):
                self.execute(o, t)
                k += 1
        return k

    def loop(self, pending, known=math.inf):
        w = self.w
        while pending:
            t = pending.pop(0)
            if t > w.horizon:
                break
            for _ in range(len(self.units)):                        # re-auction at t until nothing starts
                if not any(s.free <= t for s in self.bodies.values()) or not self.step(t, known):
                    break
            nxt = sorted({s.free for s in self.bodies.values() if s.free > t})
            if nxt:
                pending = sorted(set(pending) | {nxt[0]})


class AuctionRollout(SplitMergeAuction):
    """Rollout with the auction as base policy, on the known tasks only. Candidates at an event: the auction's own
    start-now trips (as a set), and each of the top-K start-now options by bid committed alone; every candidate is
    continued by the auction from t to the horizon in an expected-mode clone; the best total value wins."""

    def __init__(self, world, K=4, **kw):
        super().__init__(world, **kw)
        self.K = int(K)

    def _cont(self, jobs, t):
        c = self.clone()
        c.__class__ = SplitMergeAuction
        c.ocache = self.ocache
        for o in jobs:
            c.commit(o, t)
        c.loop([t], known=t)
        return c.value

    def step(self, t, known=math.inf):
        now, _ = self.auction(t, known)
        idle = [b for b, s in self.bodies.items() if s.free <= t]
        open_ = [tk for tk in self.w.tasks if tk.release <= min(t, known) and self.remaining[tk.id] > 0]
        if not idle or not open_:
            return 0
        V = self.clone()
        V.__class__ = SplitMergeAuction
        V.ocache = self.ocache
        alts = {}
        for tk in open_:
            for o in V._opts(tk, idle, t):
                sc = V.bid(o, t)
                if sc > 0:
                    alts[job_key(o)] = (sc, o)
        ranked = [o for _, o in sorted(alts.values(), key=lambda x: -x[0])[:self.K]]
        cands = ([now] if now else []) + [[o] for o in ranked if not (now and job_key(o) == job_key(now[0])
                                                                      and len(now) == 1)]
        best, bv = None, -math.inf
        for jobs in cands:
            v = self._cont(jobs, t)
            if v > bv + 1e-9:
                best, bv = jobs, v
        k = 0
        for o in best or []:
            if all(b in self.bodies and self.bodies[b].free <= t for b in o.members):
                self.execute(o, t)
                k += 1
        return k
