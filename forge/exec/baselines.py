"""Cited, equally tuned baselines for the split-merge fleet planner. They run on the same event executor as the
proposed method: option evaluation (`Fleet._eval`, `Fleet._coalitions`), commits, dock costs, routing and the
mission's online arrivals all come from `forge.exec.fleet`, so only the decision rule differs.

  ssi        Sequential single-item auction, marginal-value bids, cheapest insertion, frozen bodies + coalitions
             for rigid items, re-auctioned at every event (Koenig et al. AAAI 2006; Lagoudakis et al. RSS 2005).
  price-sm   Price/auction planner that may merge and split: bodies (idle or busy) bid on tasks, teams are latched
             when the task's price covers the dock time and a dock premium (Dias et al. Proc. IEEE 2006; Vig & Adams
             T-RO 2006). This is SYSTEM.md s8's "tuned auction/price planner".
  itags      ITAGS-style trait-coalition allocation with frozen bodies: task trait requirements (payload, reach,
             lift, traction, camera; arm payload and grippers when the world has them) from forge/cap, linear trait
             aggregation for coalitions, greedy incremental allocation scored by a TETAQ-style trade-off of allocated
             quality vs makespan (Neville et al. IROS 2021; graded quality as in Q-ITAGS, Neville et al. arXiv
             2404.07902).
  random-sm  Random split-merge at an equal evaluation budget: the same split-merge option set as the greedy
             policy, but the committed option is drawn at random instead of chosen by value rate.

Citations marked (m) in a docstring were given from memory and not re-opened in this session; ITAGS / Q-ITAGS
are in docs/scouting/lit_2026-12.md s1 [V].

Equal tuning: every baseline's free parameters are tuned on training missions with the same budget as the menu
baseline (22 partitions x 6 missions = 132 mission evaluations), with `tune()` (exhaustive when the grid fits,
otherwise successive halving over missions). Frozen-body baselines tune their fixed partition jointly with their
own parameters; the partition-to-attachment convention is the same as the menu policy's.
"""

import math
from contextlib import contextmanager

import numpy as np

from forge.cap import mech
from forge.cap.body import Item
from forge.exec.fleet import (F_GRIP, MU_PAD, MU_SLED, BodyS, Fleet, compose, sig_of)
from forge.spec.catalog_v2 import ATTACH

INF = math.inf


def partitions(n, mx=None):
    mx = mx or n
    if n == 0:
        yield []
        return
    for k in range(min(n, mx), 0, -1):
        for rest in partitions(n - k, k):
            yield [k] + rest


def _dock_ops(job):
    """Dock operations a job needs (each one pays time and risk): latched teams join len(members) bodies."""
    if job.kind == 'latched':
        return len(job.members) - 1
    if job.kind == 'coalition':
        return max(0, len(job.members) - 2)
    return 0


class _Loop:
    """Event loop shared by the baselines: decide at time 0, at every arrival and whenever a body frees up."""

    def run(self):
        w = self.w
        pending = sorted({0.0} | {t.release for t in w.tasks})
        while pending:
            t = pending.pop(0)
            if t > w.horizon:
                break
            if self.fx is not None:
                self.fx.on_event(self, t)                   # fault responses, go-home for charging
            self.step(t)
            nxt = sorted({s.free for s in self.bodies.values() if s.free > t}
                         | (self.fx.next_times(self, t) if self.fx is not None else set()))
            if nxt:
                pending = sorted(set(pending) | {nxt[0]})
        return self.result()

    def open_tasks(self, t):
        return [tk for tk in self.w.tasks if tk.release <= t and self.remaining[tk.id] > 0]

    def result(self):
        w = self.w
        worth = sum(tk.worth * (tk.n_items if tk.kind == 'move' and tk.divisible else 1) for tk in w.tasks)
        done = sum(1 for tk in w.tasks if self.remaining[tk.id] <= 0)
        r = dict(value=round(self.value, 2), worth=round(worth, 2), frac=round(self.value / worth, 4),
                 tasks_done=done, n_tasks=len(w.tasks), merges=self.merges, splits=self.splits,
                 docks_failed=self.docks_failed)
        return self.fx.result(self, r) if self.fx is not None else r


# ================================================================================================ frozen bodies
class ScheduleFleet(_Loop, Fleet):
    """Frozen bodies (a fixed partition built at t=0, never re-latched) with tentative per-body schedules that are
    rebuilt from scratch at every event; only legs that start now are committed (rolling-horizon allocation).

    A schedule is a list of legs. A single leg is one body doing one task trip; a pair leg is two bodies holding
    one rigid item (the executor's unlatched coalition). Leg durations come from the executor itself: the body is
    evaluated as a ghost standing at the task's pick node (core = work + loaded trip), and travel to the pick node
    is added from the body's position in its schedule. Nothing is inserted before a pair leg (it is synchronised)."""

    insert = False

    def __init__(self, world, partition=None, seed=0, sampled=False, kit=None, order=None):
        partition = list(partition or [1] * world.inventory.get('Bm312', 0))
        super().__init__(world, 'menu', seed, sampled, menu=partition, kit=kit, order=order)
        self.partition = partition
        self._core = {}
        self._tt = {}

    # ---- executor-derived leg costs
    @contextmanager
    def _ghost(self, unit_lists, node, task, rem):
        ids = []
        for k, us in enumerate(unit_lists):
            gid = -1 - k
            self.bodies[gid] = BodyS(gid, [u.id for u in us], node, 0.0)
            ids.append(gid)
        saved = (self.remaining[task.id], self.sampled)
        self.remaining[task.id], self.sampled = rem, False
        try:
            yield ids
        finally:
            for gid in ids:
                del self.bodies[gid]
            self.remaining[task.id], self.sampled = saved

    def core1(self, st, task, rem):
        """(core duration, items) of one trip of `task` by the body in state `st`, or None if infeasible."""
        key = (st['sig'], task.id, min(rem, 99))
        if key not in self._core:
            with self._ghost([st['units']], task.a, task, rem) as g:
                job = self._eval(task, g, st['units'], 'row', 0.0, latched=False)
            self._core[key] = None if job is None else (job.t_end, job.items)
        return self._core[key]

    def core2(self, s1, s2, task):
        key = ('pair', tuple(sorted((s1['sig'], s2['sig']))), task.id)
        if key not in self._core:
            with self._ghost([s1['units'], s2['units']], task.a, task, 1) as g:
                jobs = self._coalitions(task, g, 0.0)
            self._core[key] = jobs[0].t_end if jobs else None
        return self._core[key]

    def tt(self, st, a, b):
        key = (st['sig'], a, b)
        if key not in self._tt:
            self._tt[key] = self.router.time(compose(st['units']), a, b, st['sig'])
        return self._tt[key]

    def chain(self, st, tail):
        """Value, end time and end node of a body's single legs after its anchor; None if a leg is infeasible."""
        cur, node, val = st['t'], st['node'], 0.0
        for j, k, core in tail:
            tk = self.w.tasks[j]
            cur += self.tt(st, node, tk.a) + core
            if cur > self.w.horizon:
                return None
            val += tk.value_at(cur) * k
            node = tk.b
        return val, cur, node

    # ---- policy hooks
    def team_ok(self, task, sts):
        """An inspection needs a camera on the team (Fleet._eval does not check it; Fleet.options does). Before
        2026-12-06 (worker 13, oracle certificate) SSI inspected with camera-less bodies."""
        return task.kind != 'inspect' or any('camera' in u.att for st in sts for u in st['units'])

    def bid_score(self, d_val, d_ends, new_end, ctx):
        raise NotImplementedError

    def accept(self, sc, d_val):
        return d_val > 0

    # ---- planning
    _ban = frozenset()                  # (body, task) / (body, body, task) legs rejected at commit this event

    def _bid1(self, j, b, S, rem, ctx):
        st = S[b]
        task = self.w.tasks[j]
        if not self.team_ok(task, [st]) or (b, j) in self._ban:
            return None
        c = self.core1(st, task, rem[j])
        if c is None:
            return None
        core, k = c
        best = None
        poss = range(len(st['tail']) + 1) if self.insert else (len(st['tail']),)
        for p in poss:
            tail = st['tail'][:p] + [(j, k, core)] + st['tail'][p:]
            r = self.chain(st, tail)
            if r is None:
                continue
            if self.fx is not None and not self.fx.chain_ok(self, st, tail):
                continue
            d_val = r[0] - st['tval']
            sc = self.bid_score(d_val, [(st['n'], r[1] - st['tend'])], r[1], ctx)
            if self.accept(sc, d_val) and (best is None or sc > best[0]):
                best = (sc, ('one', j, b, p, k, core))
        return best

    def _bid2(self, j, b1, b2, S, ctx):
        s1, s2 = S[b1], S[b2]
        task = self.w.tasks[j]
        if not self.team_ok(task, [s1, s2]) or (b1, b2, j) in self._ban:
            return None
        core = self.core2(s1, s2, task)
        if core is None:
            return None
        if self.fx is not None and not self.fx.pair_ok(self, s1, s2, task, core):
            return None
        t1 = s1['tend'] + self.tt(s1, s1['tnode'], task.a)
        t2 = s2['tend'] + self.tt(s2, s2['tnode'], task.a)
        end = max(t1, t2) + core
        if end > self.w.horizon:
            return None
        q = task.value_at(end)
        sc = self.bid_score(q, [(s1['n'], end - s1['tend']), (s2['n'], end - s2['tend'])], end, ctx)
        if not self.accept(sc, q):
            return None
        return (sc, ('two', j, b1, b2, end))

    def plan(self, t):
        S = {}
        for b, s in self.bodies.items():
            us = self.us(b)
            t0 = max(t, s.free)
            S[b] = dict(units=us, sig=self._sig(us, 'row'), n=len(us), t=t0, node=s.node, tail=[], fixed=[],
                        tval=0.0, tend=t0, tnode=s.node)
        open_ = self.open_tasks(t)
        rem = {tk.id: self.remaining[tk.id] for tk in open_}
        rigid = {tk.id for tk in open_ if tk.kind == 'move' and not tk.divisible}
        ctx = self.context(t, S, rem)
        bodies = sorted(S)
        bids = {}

        def refresh(js, bs):
            for j in list(rem):
                for b in bodies:
                    if j in js or b in bs:
                        bids[(j, b)] = self._bid1(j, b, S, rem, ctx)
                if j in rigid:
                    for i, b1 in enumerate(bodies):
                        for b2 in bodies[i + 1:]:
                            if j in js or b1 in bs or b2 in bs:
                                bids[(j, b1, b2)] = self._bid2(j, b1, b2, S, ctx)

        refresh(set(rem), set(bodies))
        pv = 0.0                                    # planned value of the schedule (read by forge.plan.reshape)
        while rem:
            live = [(v[0], kk) for kk, v in bids.items() if v is not None and kk[0] in rem]
            if not live:
                break
            _, kk = max(live, key=lambda x: (x[0], -x[1][0]))
            act = bids[kk][1]
            if act[0] == 'one':
                _, j, b, p, k, core = act
                st = S[b]
                st['tail'].insert(p, (j, k, core))
                pv -= st['tval']
                st['tval'], st['tend'], st['tnode'] = self.chain(st, st['tail'])
                pv += st['tval']
                rem[j] -= k
                dirty_b = {b}
            else:
                _, j, b1, b2, end = act
                pv += self.w.tasks[j].value_at(end)
                for b in (b1, b2):
                    st = S[b]
                    st['fixed'] += [('one',) + leg for leg in st['tail']] + [('two', j, b1, b2)]
                    st['tail'] = []
                    st['t'] = st['tend'] = end
                    st['node'] = st['tnode'] = self.w.tasks[j].b
                    st['tval'] = 0.0
                rem[j] -= 1
                dirty_b = {b1, b2}
            ctx = self.context(t, S, rem, ctx)
            if rem[j] <= 0:
                del rem[j]
            refresh({j}, dirty_b | self.dirty_all(ctx))
        self._pv = pv
        return {b: (S[b]['fixed'] + [('one',) + leg for leg in S[b]['tail']]) for b in S}

    def context(self, t, S, rem, old=None):
        return None

    def dirty_all(self, ctx):
        return set()

    def step(self, t):
        """Commit the first leg of every free body's schedule. A leg the executor rejects at commit (with a physical
        layer: the energy check on the actual job, or a learned shortfall, which the ghost-based bids do not see) is
        banned for this event and the schedules are rebuilt, so the body takes its next feasible leg instead of
        idling on a plan it cannot start (2026-12-07; before, such a body idled until its state changed)."""
        self._ban = set()
        while True:
            n_ban = len(self._ban)
            self._step(t)
            if len(self._ban) == n_ban:
                break
        self._ban = frozenset()

    def _step(self, t):
        sched = self.plan(t)
        done = set()
        for b in sorted(sched):
            if b in done or b not in self.bodies or self.bodies[b].free > t or not sched[b]:
                continue
            leg = sched[b][0]
            task = self.w.tasks[leg[1]]
            if self.remaining[task.id] <= 0:
                continue
            if leg[0] == 'one':
                job = self._eval(task, [b], self.us(b), 'row', t, latched=False)
                if job is not None:
                    self.commit(job, t)
                    done.add(b)
                else:
                    self._ban.add((b, task.id))
            else:
                _, j, b1, b2 = leg
                o = b2 if b == b1 else b1
                if o in done or o not in self.bodies or self.bodies[o].free > t or not sched[o] or sched[o][0] != leg:
                    continue
                jobs = self._coalitions(task, [b1, b2], t)
                if jobs:
                    self.commit(jobs[0], t)
                    done |= {b1, b2}
                else:
                    self._ban.add((b1, b2, task.id))


class SSIFleet(ScheduleFleet):
    """Sequential single-item auction (SSI) with marginal-cost bids on frozen bodies, plus two-body coalitions for
    rigid items.

    Koenig, Tovey, Lagoudakis, Markakis, Kempe, Keskinocak, Kleywegt, Meyerson, Jain, "The power of sequential
    single-item auctions for agent coordination", AAAI 2006 (m); Lagoudakis, Markakis, Kempe, Keskinocak,
    Kleywegt, Koenig, Tovey, Meyerson, Jain, "Auction-based multi-robot routing", RSS 2005 (m). Each round, every
    body bids on every unallocated task trip its marginal cost of inserting the trip at the cheapest position of
    its current schedule; the overall best bid wins; repeat until no bid is profitable. Rigid items get combined
    bids from two-body teams, synchronised at the end of both schedules (coalition bidding as in Vig & Adams 2006).
    Graded value enters the bid: marginal cost = -(change in scheduled value) + lam * bases * (added busy time).
    Re-auctioned at every arrival and completion (online SSI, as in Nunes & Gini AAAI 2015 TeSSI (m)).
    Tuned: frozen partition, lam."""

    insert = True

    def __init__(self, world, partition=None, lam=0.0, seed=0, sampled=False, kit=None, order=None):
        super().__init__(world, partition, seed, sampled, kit, order)
        self.lam = lam

    def bid_score(self, d_val, d_ends, new_end, ctx):
        return d_val - self.lam * sum(n * de for n, de in d_ends)

    def accept(self, sc, d_val):
        return sc > 0 and d_val > 0


class ITAGSFleet(ScheduleFleet):
    """ITAGS-style trait-based coalition formation and greedy scheduling with frozen bodies.

    Neville, Messing, Ravichandar, Hutchinson, Chernova, "An interleaved approach to trait-based task allocation and
    scheduling", IROS 2021, arXiv 2108.02773; graded quality per Q-ITAGS (Neville, Liu, Chernova, Ravichandar,
    arXiv 2404.07902). Robots carry trait vectors, tasks carry trait requirements, a coalition's traits add up
    linearly, and a coalition may serve a task only when its traits cover the requirement. Traits here come from
    forge/cap at t=0: rigid payload (kg), tote slots, lift reach (m, stacked when two lifters), lift capacity (kg),
    spare traction (N), cameras. Allocation is incremental and greedy: every step adds the (task, coalition) pair
    that maximises the TETAQ-style trade-off alpha * (quality allocated / open quality) - (1 - alpha) * (makespan
    increase / horizon), appending to the coalition members' schedules (ITAGS's scheduler is a precedence MILP;
    greedy appending is the 'scheduled greedily' variant). Every allocated trip must also pass the executor's
    mechanics, standing in for ITAGS's motion-planning check. Multi-body coalitions are pairs under rigid items,
    the only unlatched team the executor can run. Tuned: frozen partition, alpha."""

    def __init__(self, world, partition=None, alpha=0.5, seed=0, sampled=False, kit=None, order=None):
        super().__init__(world, partition, seed, sampled, kit, order)
        self.alpha = alpha
        self._traits = {}

    # ---- traits
    def traits(self, st):
        if st['sig'] in self._traits:
            return self._traits[st['sig']]
        us = st['units']
        b = compose(us)
        lo, hi = 0.0, 400.0

        def can(m):
            trial = compose(us)
            it = Item(m, None, 0.15, 0.6, 0.4)
            if not mech.carry_ok(trial, it):
                return False
            trial.items.append(it)
            return mech.speed(trial) > 0
        if not can(0.0):
            hi = 0.0
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if can(mid) else (lo, mid)
        nl = sum('lifter' in u.att for u in us)
        reach = mech.lift_reach(b, 0.0) if nl else 0.0
        if nl >= 2 and len(us) >= 3:
            reach = max(reach, self._stack_reach(us, 0.0) or 0.0)
        tr = dict(payload=lo, slots=b.slots(), reach=reach,
                  lift=ATTACH['lifter'].lift_force / mech.G if nl else 0.0,
                  traction=max(0.0, mech.traction_cap(b) - mech.required_force(b)),
                  camera=sum('camera' in u.att for u in us), gripper=sum('gripper' in u.att for u in us),
                  arm=sum('arm' in u.att for u in us))
        self._traits[st['sig']] = tr
        return tr

    def team_ok(self, task, sts):
        T = [self.traits(s) for s in sts]
        tot = {k: sum(t[k] for t in T) for k in T[0]}
        if task.kind == 'move':
            return tot['payload'] >= task.mass and (not task.divisible or tot['slots'] >= 1)
        if task.kind == 'reach':
            return max(t['reach'] for t in T) >= task.height and max(t['lift'] for t in T) >= task.mass
        if task.kind == 'inspect':
            return tot['camera'] >= 1
        if task.kind == 'grasp':            # arm payload at the task's standoff and height, from forge/cap (cap.arm)
            from forge.cap import arm
            return any(t['arm'] and arm.capacity(self._arm_body(s), task.standoff, task.height) >= task.mass
                       for s, t in zip(sts, T))
        db = MU_SLED * task.mass * mech.G
        if task.kind == 'drag':
            return tot['gripper'] * 2 * MU_PAD * F_GRIP >= db and tot['traction'] >= db
        return tot['traction'] >= db             # tow

    def _arm_body(self, st):
        us = st['units']
        return compose([u for u in us if 'arm' not in u.att] + [u for u in us if 'arm' in u.att])

    # ---- TETAQ-style score
    def context(self, t, S, rem, old=None):
        q = sum(self.w.tasks[j].worth * r for j, r in rem.items()) or 1.0
        ms = max(st['tend'] for st in S.values())
        if old is not None:
            q = old['q']
        return dict(t=t, q=q, ms=ms, ms_old=None if old is None else old['ms'])

    def dirty_all(self, ctx):
        # the makespan term of every bid depends on the current makespan: refresh all when it moves
        return set(self.bodies) if ctx['ms_old'] is not None and ctx['ms'] != ctx['ms_old'] else set()

    def bid_score(self, d_val, d_ends, new_end, ctx):
        dms = max(0.0, new_end - ctx['ms'])
        return self.alpha * d_val / ctx['q'] - (1 - self.alpha) * dms / self.w.horizon

    def accept(self, sc, d_val):
        return d_val > 0


# ================================================================================================ split-merge
class MenuFleet(Fleet):
    """Tuned fixed partition ('menu-tuned'): frozen bodies of a partition, the executor's own rate-score dispatch
    (Fleet policy 'menu'), no schedule. Tuned: partition x (base-to-body order, kit) (bench_dev's menu-tuned runner
    has no --world / --faults; this one runs under bench_baselines on any world and physical layer)."""

    def __init__(self, world, partition=None, seed=0, sampled=False, kit=None, order=None):
        partition = list(partition or [1] * sum(v for k, v in world.inventory.items() if k.startswith('B')))
        super().__init__(world, 'menu', seed, sampled, menu=partition, kit=kit, order=order)
        self.partition = partition


class PriceFleet(_Loop, Fleet):
    """Tuned price/auction planner that may merge and split (same physical actions as the proposed method).

    Market-based multi-robot coordination (Dias, Zlot, Kalra, Stentz, "Market-based multirobot coordination: a
    survey and analysis", Proc. IEEE 94(7):1257-1270, 2006 (m)) with coalition bids (Vig & Adams, "Multi-robot
    coalition formation", IEEE T-RO 22(4):637-649, 2006 (m)). At each event every open task is put up for auction;
    teams of nearest bodies bid (the executor's split-merge option set: 1..N_MAX bases, rows and blocks, stacked
    lifters, coalitions), price = graded value at the bid's completion time, cost = lam * bases * time occupied +
    kappa per dock operation (dock premium on top of the dock time already inside the completion time). A team is
    latched only if its price covers that. Rounds award the most profitable bid until none is positive. With
    `extended`, busy bodies bid too, from their completion time and place (time-extended allocation): if a team that
    includes a busy body wins, its members and the task are reserved until the next event instead of being taken
    by a worse idle team. With `eager`, idle multi-base bodies split back into singles at every event.
    Tuned: lam, kappa, extended, eager. (lam = kappa = 0, not extended, lazy = the splitmerge greedy policy.)"""

    def __init__(self, world, lam=0.0, kappa=0.0, extended=False, eager=False, premerge=False, seed=0, sampled=False):
        # same physical actions as the proposed method: premerge (tuned), r1 and prune (review 12-07)
        super().__init__(world, 'splitmerge', seed, sampled, lazy=not eager, premerge=premerge, r1=True, prune=True)
        self.lam, self.kappa, self.extended, self.eager = lam, kappa, extended, eager

    def profit(self, o, t):
        return o.value - self.lam * o.n * max(o.t_end - t, 1.0) - self.kappa * _dock_ops(o)

    def step(self, t):
        if self.eager:
            self.split_idle(t)
        reserved, claimed = set(), set()
        while True:
            idle = [b for b, s in self.bodies.items() if s.free <= t and b not in reserved]
            busy = [b for b, s in self.bodies.items() if s.free > t and b not in reserved]
            open_ = [tk for tk in self.open_tasks(t) if tk.id not in claimed]
            if not idle or not open_:
                break
            best, bp = None, 0.0
            for tk in open_:
                opts = self.options(tk, idle, t)
                if self.extended and busy:
                    opts += [o for o in self.options(tk, idle + busy, t)
                             if any(self.bodies[m].free > t for m in o.members)]
                for o in opts:
                    p = self.profit(o, t)
                    if p > bp:
                        best, bp = o, p
            if best is None:
                break
            if all(self.bodies[m].free <= t for m in best.members):
                self.commit(best, t)
            else:
                reserved |= set(best.members)
                claimed.add(best.task)


class RandomFleet(_Loop, Fleet):
    """Random split-merge at an equal evaluation budget: at every decision the executor generates the same feasible
    split-merge options the greedy policy sees (it pays the same option evaluations), and one is drawn at random
    instead of picking the best value rate. The random-generation control of SYSTEM.md s8 (as RoboGrammar's and
    the morphology literature's random-search baselines at equal evaluation counts, lit_2026-12.md s4).
    `mode='option'` draws uniformly over all feasible options; `mode='task'` draws a task, then one of its options.
    Tuned: n_max (largest team it may form), mode, eager (split idle bodies back into singles)."""

    def __init__(self, world, n_max=10, mode='option', eager=False, seed=0, sampled=False, rseed=None):
        super().__init__(world, 'splitmerge', seed, sampled, lazy=not eager, r1=True, prune=True)
        self.n_max, self.mode, self.eager = n_max, mode, eager
        self.prng = np.random.default_rng(10_007 + (seed if rseed is None else rseed))

    def step(self, t):
        if self.eager:
            self.split_idle(t)
        while True:
            idle = [b for b, s in self.bodies.items() if s.free <= t]
            open_ = self.open_tasks(t)
            if not idle or not open_:
                break
            per = [[o for o in self.options(tk, idle, t) if o.n <= self.n_max] for tk in open_]
            per = [p for p in per if p]
            if not per:
                break
            if self.mode == 'task':
                p = per[self.prng.integers(len(per))]
                o = p[self.prng.integers(len(p))]
            else:
                flat = [o for p in per for o in p]
                o = flat[self.prng.integers(len(flat))]
            self.commit(o, t)


# ================================================================================================ tuning
def parts(n):
    """Frozen partitions searched at n bases: all of them up to 10 bases, else k x m blocks + singles (as bench_auction)."""
    if n <= 10:
        return [tuple(p) for p in partitions(n)]
    return [tuple([m] * k + [1] * (n - m * k)) for m in range(2, min(n, 10) + 1) for k in range(1, n // m + 1)]


PARTS8 = parts(8)
KITS = ('spread', 'roundrobin')
# frozen-body composition (base-to-body order, kit rule; forge.exec.fleet.body_groups / frozen_kit), tuned with the
# partition for every frozen-body method (2026-12-07 review). Curated, not the full 3 x 2 product, so the 8-base
# grids fit tune()'s budget 528 (ssi 22 x 3 x 4 = 264, itags 264, menu 88): the three orders with the kit-aware
# rule, plus the old kit rule with the old order. Larger fleets keep the leading compositions that fit (comps()).
# Grid size vs successive halving (paper world, 24 train missions, budget 528, dev seeds 0-11): 440 SSI configs pick
# the winner on 2 training missions (dev 0.640); 264 configs on 11 (dev 0.663; the old 220-config grid 0.661). So the
# never-chosen lambda edges 0.0 / 0.04 and alpha 0.1 are dropped (8 and 20 bases chose lambda 0.01-0.02, alpha 0.5).
COMPS = (('strong', 'spread'), ('weak', 'spread'), ('mixed', 'spread'), ('strong', 'roundrobin'))
SSI_LAMS = (0.005, 0.01, 0.02)                 # was (0.0, 0.005, 0.01, 0.02, 0.04) to 2026-12-07 (see above)
ITAGS_ALPHAS = (0.25, 0.5, 1.0)                # was (0.1, 0.25, 0.5, 1.0) to 2026-12-07


def comps(n_cfg, budget=528, pool=COMPS):
    """The leading compositions of `pool` for which n_cfg configs each fit the budget (at least one)."""
    return tuple(pool)[:max(1, min(len(pool), budget // max(1, n_cfg)))]


def _frozen(P, knobs, budget):
    while len(P) * len(knobs) > budget and len(knobs) > 1:    # 100 bases: drop the lowest knob (lambda 0.005)
        knobs = knobs[1:]
    return [dict(partition=p, **kn, order=o, kit=k) for o, k in comps(len(P) * len(knobs), budget) for p in P
            for kn in knobs]


def grids(n, budget=528):
    """Tuning grids at n bases (the partition grids follow the fleet size; 2026-12-07 review: they were 8-base only)
    for tune() budget `budget`: as many frozen-body compositions as fit (comps)."""
    g = dict(GRIDS)
    P = parts(n)
    g['ssi'] = _frozen(P, [dict(lam=l) for l in SSI_LAMS], budget)
    g['itags'] = _frozen(P, [dict(alpha=x) for x in ITAGS_ALPHAS], budget)
    g['menu'] = _frozen(P, [{}], budget)
    return g


GRIDS = {
    'ssi': _frozen(PARTS8, [dict(lam=l) for l in SSI_LAMS], 528),
    'itags': _frozen(PARTS8, [dict(alpha=x) for x in ITAGS_ALPHAS], 528),
    'menu': _frozen(PARTS8, [{}], 528),
    'price-sm': [dict(lam=l, kappa=k, extended=x, eager=e, premerge=pm) for l in (0.0, 0.003, 0.01, 0.02, 0.04)   # lam, kappa
                 for k in (0.0, 10.0, 30.0)                                                  # were at edges
                 for x in (False, True) for e in (False, True) for pm in (False, True)],  # premerge tuned (review 12-07)
    'random-sm': [dict(n_max=n, mode=m, eager=e) for n in (1, 2, 3, 4, 6, 10) for m in ('option', 'task')
                  for e in (False, True)],
}
CLASSES = {'ssi': SSIFleet, 'itags': ITAGSFleet, 'menu': MenuFleet, 'price-sm': PriceFleet, 'random-sm': RandomFleet}


def make(name, world, seed=0, sampled=False, **params):
    return CLASSES[name](world, seed=seed, sampled=sampled, **params)


def tune(configs, evaluate, n_missions, budget=132, pmap=map):
    """Pick the config with the best mean score on training missions using at most `budget` mission evaluations.
    Exhaustive if len(configs) * n_missions fits; otherwise successive halving over missions (evaluate the alive
    configs on the next mission, keep the top half, until the survivors can be run on every remaining mission).
    `evaluate(config_index, mission_index) -> score`. Returns (best index, {index: [scores]}, evaluations used)."""
    alive = list(range(len(configs)))
    hist = {c: [] for c in alive}
    used, i = 0, 0
    while i < n_missions:
        left = n_missions - i
        if len(alive) * left <= budget - used:
            jobs = [(c, m) for c in alive for m in range(i, n_missions)]
            for (c, m), s in zip(jobs, pmap(evaluate, *zip(*jobs))):
                hist[c].append(s)
            used += len(jobs)
            break
        if len(alive) > budget - used:
            if used == 0:
                raise ValueError('grid larger than the remaining budget')
            if budget - used <= 0:              # budget spent before the last mission: best mean over the missions
                break                           # every survivor has seen (only changes runs that used to crash)
            alive = alive[:budget - used]       # keep the best survivors that the budget can still evaluate
        for c, s in zip(alive, pmap(evaluate, alive, [i] * len(alive))):
            hist[c].append(s)
        used += len(alive)
        i += 1
        alive.sort(key=lambda c: -np.mean(hist[c]))
        fit = (budget - used) // max(1, n_missions - i)
        # max(1, .): with one survivor and less budget than missions left, fit is 0 and alive[:0] emptied the pool
        # (the exhaustive branch then crashed on an empty job list); every pool size that worked is unchanged
        alive = alive[:max(1, fit)] if fit >= len(alive) // 2 else alive[:max(1, len(alive) // 2)]
    best = max(alive, key=lambda c: (np.mean(hist[c]), -c))
    return best, hist, used
