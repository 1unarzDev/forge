"""Reshaping SSI: sequential single-item auction schedules over a partition that merges and splits during the mission.

Why. On the dev worlds the split/merge greedy policy loses to SSI on frozen bodies (8 bases: -1.3; 20/50 bases:
-3 to -4). The loss is in dispatch, not in reshaping: greedy commits, at each event, the best-scoring option among
the bodies idle *now* (value - lam x base-seconds), so a task never waits for a better body that frees up soon and a
body is never held back for a task it alone can serve; SSI keeps a tentative schedule per body (insertion at the
cheapest position, re-auctioned at every event), which prices exactly those opportunity costs. With more bodies and
tasks the gap grows. The fix keeps SSI's dispatch and adds the owner's two moves on top of it.

Method. At every event t (arrival or completion), before SSI dispatches:
  candidates   merge(b1, b2): two idle bodies meet at one of their nodes (the one with the shorter gather) and dock
               (one dock round, expected time T_DOCK_NOM / P_DOCK; sampled at commit in sampled mode); both unit
               orders of the row are tried. split(b, k): an idle body releases into its first k units and the rest
               (T_SPLIT). Merged bodies are capped at `max_n` bases; every result must be able to drive home.
  criterion    each candidate is applied in a clone and SSI plans all known tasks over the reshaped fleet; the
               candidate's worth is the planned schedule value (sum of graded values of the scheduled trips, with
               their travel, dock and split times) minus that of the unreshaped fleet. The best candidate is applied
               if it gains more than `margin`; up to `rounds` reshapes per event (hill climbing). `gather` caps the
               meet travel of a merge (s).
  dispatch     SSI over the reshaped fleet (forge.exec.baselines.SSIFleet.step: trips starting now are committed).
Bodies start from `partition` (tuned like SSI's, same grid and budget), so rounds=0 is SSI exactly.

Sampled futures (`samples` > 0, Bent & Van Hentenryck, Oper. Res. 52(6), 2004, "Scenario-based planning for
partially dynamic vehicle routing with stochastic customers" (m)): the criterion is averaged over `samples`
scenarios, each adding future tasks drawn from the mission generator's distribution (a world generated with another
seed, same knobs, its tasks released in (t, t + `look`]) to the known tasks; a sampled task cannot start before its
release time. Only the reshape decision sees samples; dispatch stays SSI on the known tasks. `screen` = M > 0:
candidates are first ranked by the known-tasks criterion and only the top M are scored over the scenarios (cost
C + M x samples plans instead of C x samples). `useful` = u > 0: a merge is scored only if the merged row serves some open or sampled task
that neither part can, or with a leg core below u x the faster part's (R1: latching never pays for divisible loads
alone); 0 scores every merge. `incremental`: at an event with no new arrival since the last one, only candidates
involving a body that became idle since then are scored (the others were scored and rejected on the same tasks).
"""

import copy
import dataclasses
import math

import numpy as np

from forge.exec.baselines import SSIFleet
from forge.spec.catalog_v2 import BASES
from forge.exec.fleet import T_SPLIT, BodyS, compose


class ReshapeSSI(SSIFleet):
    def __init__(self, world, partition=None, lam=0.0, seed=0, sampled=False, rounds=2, margin=0.0, max_n=6,
                 gather=math.inf, samples=0, look=600.0, gen=None, sseed=0, screen=0, useful=0.0,
                 moves=('merge', 'split'), incremental=False, kit=None, order=None):
        super().__init__(world, partition, lam, seed, sampled, kit, order)
        self.rounds, self.margin, self.max_n, self.gather = int(rounds), float(margin), int(max_n), float(gather)
        self.samples, self.look, self.gen, self.screen = int(samples), float(look), gen, int(screen)
        self.incremental = incremental                    # completion events: only candidates with a newly idle body
        self._last_known, self._old_idle = None, set()
        self.moves = tuple(moves)                         # ablations: ('merge',) or ('split',)
        self.useful = float(useful)                       # > 0: score only merges that pass _useful (factor)
        self.srng = np.random.default_rng(sseed)
        self.scen_pool = None                             # scenario pool (built on first use)
        self.stats = dict(evals=0, merges=0, splits=0)

    # ---- reshape moves (applied to self or to a clone)
    def _merge(self, f, b1, b2, order, t, commit=False):
        s1, s2 = f.bodies[b1], f.bodies[b2]
        u1, u2 = f.us(b1), f.us(b2)
        g, m = math.inf, None
        for node in dict.fromkeys((s1.node, s2.node)):
            tg = max(f.router.time(lambda: compose(u1), s1.node, node, f._sig(u1, 'row')),
                     f.router.time(lambda: compose(u2), s2.node, node, f._sig(u2, 'row')))
            if tg < g:
                g, m = tg, node
        if not math.isfinite(g) or g > self.gather:
            return False
        ids = s1.units + s2.units if order == 0 else s2.units + s1.units
        units = [f.units[i] for i in ids]
        if not f.home_ok(units, m):
            return False
        aborted = False
        if commit and f.sampled and f.fx is not None:
            dock, aborted = f.fx.sample_dock(1)
        else:
            dock = f.sample_docks([b1, b2]) if (commit and f.sampled) else f.dock_time([b1, b2])
        free = max(t, s1.free, s2.free) + g + dock
        if f.fx is not None and not self._merge_energy(f, (s1, s2), (u1, u2), m, t, free):
            return False
        if aborted:                                       # faults layer: dock aborted, both stay apart at the meet
            for s_ in (s1, s2):
                s_.node, s_.free = m, free
            f.docks_failed += 1
            return True
        del f.bodies[b1], f.bodies[b2]
        f.bodies[f.next_id] = BodyS(f.next_id, ids, m, free)
        f.next_id += 1
        f.merges += 1
        return True

    def _split(self, f, b, k, t):
        s = f.bodies[b]
        parts = [s.units[:k], s.units[k:]]
        if not all(f.home_ok([f.units[i] for i in p], s.node) for p in parts):
            return False
        if f.fx is not None and f.fx.cfg.energy:          # sync the units, idle through the release
            fx, owner = f.fx, f.fx.owner(f)
            fx.sync(f, s.units, t, owner)
            for i in s.units:
                fx.wh[i] = max(0.0, fx.wh[i] - BASES[f.units[i].key].p_idle * T_SPLIT / 3600.0)
                fx.t_wh[i] = max(t, s.free) + T_SPLIT
        del f.bodies[b]
        for p in parts:
            f.bodies[f.next_id] = BodyS(f.next_id, p, s.node, max(t, s.free) + T_SPLIT)
            f.next_id += 1
        f.splits += 1
        return True

    @staticmethod
    def _merge_energy(f, bodies, parts, m, t, free):
        """Faults layer (forge/exec/faults.py), energy on: units are synced at t, the moving part pays empty-drive
        energy for its gather trip and every unit idles through the wait and the dock (as a latched job's units do in
        FaultLayer.job_energy); the merge is refused if a unit would end below the reserve plus its trip home."""
        fx = f.fx
        if not fx.cfg.energy:
            return True
        owner = fx.owner(f)
        new = {}
        for s_, us in zip(bodies, parts):
            tt = 0.0 if s_.node == m else f.router.time(lambda: compose(us), s_.node, m, f._sig(us, 'row'))
            for u in us:
                wh = fx.soc(f, u.id, t, owner)
                e = (fx.p_empty(u) * tt + BASES[u.key].p_idle * max(0.0, free - t - tt)) / 3600.0
                if wh - e - fx.e_home(f, u, m) < fx.cfg.reserve * fx.cap[u.id]:
                    fx._block(f, [b for b, x in f.bodies.items() if x is s_])
                    return False
                new[u.id] = max(0.0, wh - e)
        for i, wh in new.items():
            fx.wh[i], fx.t_wh[i] = wh, free
        return True

    def _candidates(self, t, fresh=None):
        """Merge and split candidates over the idle bodies; with `fresh` (a set of body ids), only those involving a
        fresh body."""
        idle = sorted(b for b, s in self.bodies.items() if s.free <= t)
        out, seen = [], set()
        for i, b1 in enumerate(idle):
            s1 = self.bodies[b1]
            for b2 in (idle[i + 1:] if 'merge' in self.moves else ()):
                s2 = self.bodies[b2]
                if len(s1.units) + len(s2.units) > self.max_n:
                    continue
                if fresh is not None and b1 not in fresh and b2 not in fresh:
                    continue
                for order in (0, 1):
                    a, c = (b1, b2) if order == 0 else (b2, b1)
                    key = ('m', self._sig(self.us(a) + self.us(c), 'row'), self.bodies[a].node, self.bodies[c].node)
                    if key in seen:
                        continue
                    seen.add(key)
                    if self.useful and not self._useful(self.us(a) + self.us(c), self.us(a), self.us(c), t):
                        continue
                    out.append(('merge', b1, b2, order))
            for k in range(1, len(s1.units) if 'split' in self.moves and (fresh is None or b1 in fresh) else 1):
                us = self.us(b1)
                key = ('s', self._sig(us[:k], 'row'), self._sig(us[k:], 'row'), s1.node)
                if key in seen:
                    continue
                seen.add(key)
                out.append(('split', b1, k))
        return out

    def _tasks_for_useful(self, t):
        """(planning fleet, task) pairs the usefulness test looks at: the open known tasks and, with samples, each
        scenario's sampled tasks in (t, t + look] (scored in that scenario's clone and caches)."""
        if getattr(self, '_ut', (None,))[0] != t:
            out = [(self, tk) for tk in SSIFleet.open_tasks(self, t)]
            if self.samples and self.gen is not None:
                n = len(self.w.tasks)
                for sc in self._scenarios():
                    c = self._clone(sc)
                    out += [(c, tk) for tk in sc['world'].tasks[n:] if t < tk.release <= t + self.look]
            self._ut = (t, out)
        return self._ut[1]

    def _useful(self, units, ua, ub, t):
        """A merge is worth scoring only if the merged row does some task that neither part can, or does it faster
        (leg core < `useful` x the faster part's): R1 says latching never pays for divisible loads alone."""
        def core(f, us, tk):
            st = dict(units=us, sig=f._sig(us, 'row'))
            c = f.core1(st, tk, f.remaining.get(tk.id, 1) or 1)
            return math.inf if c is None else c[0]
        for f, tk in self._tasks_for_useful(t):
            cm = core(f, units, tk)
            if not math.isfinite(cm):
                continue
            cp = min(core(f, ua, tk), core(f, ub, tk))
            if cm < self.useful * cp:
                return True
        return False

    def _apply(self, f, cand, t, commit=False):
        if cand[0] == 'merge':
            return self._merge(f, cand[1], cand[2], cand[3], t, commit)
        return self._split(f, cand[1], cand[2], t)

    # ---- criterion
    def _clone(self, scen=None):
        c = self.clone()
        c.__class__ = _Planner
        c.scen = scen
        if scen is not None:
            c.w, c._core, c._memo, c.n_known = scen['world'], scen['core'], scen['memo'], len(self.w.tasks)
            for tk in scen['world'].tasks[c.n_known:]:
                c.remaining[tk.id] = tk.n_items if tk.kind == 'move' and tk.divisible else 1
            if c.fx is not None:
                c.fx._leg = scen['leg']                   # leg-energy cache is keyed by task id
        return c

    def _scenarios(self):
        """Scenario pool, built once: the known world's tasks followed by another generator draw's tasks (re-numbered);
        each scenario keeps its own option memo and leg-core cache (task ids differ between scenarios)."""
        if not self.scen_pool or self.scen_pool[0]['n'] != len(self.w.tasks):   # faults: reopened items
            self.scen_pool = []
            n = len(self.w.tasks)
            for k in range(self.samples):
                w2 = self.gen(int(self.srng.integers(1 << 30)))
                aw = copy.copy(self.w)
                aw.tasks = list(self.w.tasks) + [dataclasses.replace(tk, id=n + i) for i, tk in
                                                 enumerate(x for x in w2.tasks if x.release > 0)]
                self.scen_pool.append(dict(world=aw, core={}, memo={}, leg={}, n=n))
        return self.scen_pool

    def criterion(self, cand, t, known=False):
        """Mean planned value over the scenarios (known tasks only if samples=0 or known=True) after applying cand
        (None: as is); None if the move is infeasible."""
        vals = []
        for sc in (self._scenarios() if self.samples and self.gen is not None and not known else [None]):
            c = self._clone(sc)
            if cand is not None and not self._apply(c, cand, t):
                return None
            c.t_now = t
            c.plan(t)
            vals.append(c._pv)
            self.stats['evals'] += 1
        return float(np.mean(vals))

    def reshape(self, t):
        if not self.rounds:
            return
        fresh = None
        if self.incremental:
            known = frozenset(tk.id for tk in self.w.tasks if tk.release <= t)
            if known == self._last_known:          # no arrival since the last reshape: only newly idle bodies
                fresh = {b for b, s in self.bodies.items() if s.free <= t} - self._old_idle
            self._last_known = known
        for _ in range(self.rounds):
            cands = self._candidates(t, fresh)
            if not cands:
                return
            if self.screen and self.samples and len(cands) > self.screen:
                # two-stage: rank by the known-tasks criterion, re-score the top `screen` over the scenarios
                k0 = self.criterion(None, t, known=True)
                sc = [(v - k0, i) for i, cand in enumerate(cands) for v in [self.criterion(cand, t, known=True)]
                      if v is not None]
                cands = [cands[i] for _, i in sorted(sc, key=lambda x: (-x[0], x[1]))[:self.screen]]
            v0 = self.criterion(None, t)
            best, bv = None, v0 + self.margin
            for cand in cands:
                v = self.criterion(cand, t)
                if v is not None and v > bv + 1e-9:
                    best, bv = cand, v
            if best is None:
                return
            self._apply(self, best, t, commit=True)
            self.stats['merges' if best[0] == 'merge' else 'splits'] += 1

    def step(self, t):
        self.reshape(t)
        SSIFleet.step(self, t)
        self._old_idle = {b for b, s in self.bodies.items() if s.free <= t}


class _Planner(ReshapeSSI):
    """Planning clone: SSI's plan over the known tasks plus, in a scenario, the sampled tasks released in
    (t, t + look]; a sampled task cannot start before its release."""
    scen = None

    def open_tasks(self, t):
        if self.scen is None:
            return SSIFleet.open_tasks(self, t)
        n = self.n_known
        ts = self.w.tasks
        return ([tk for tk in ts[:n] if tk.release <= t and self.remaining[tk.id] > 0]
                + [tk for tk in ts[n:] if t < tk.release <= t + self.look])

    def chain(self, st, tail):
        cur, node, val = st['t'], st['node'], 0.0
        for j, k, core in tail:
            tk = self.w.tasks[j]
            cur = max(cur + self.tt(st, node, tk.a), tk.release) + core
            if cur > self.w.horizon:
                return None
            val += tk.value_at(cur) * k
            node = tk.b
        return val, cur, node

    def _bid2(self, j, b1, b2, S, ctx):
        tk = self.w.tasks[j]
        if tk.release <= self.t_now:
            return SSIFleet._bid2(self, j, b1, b2, S, ctx)
        s1, s2 = S[b1], S[b2]
        core = self.core2(s1, s2, tk)
        if core is None:
            return None
        end = max(s1['tend'] + self.tt(s1, s1['tnode'], tk.a), s2['tend'] + self.tt(s2, s2['tnode'], tk.a),
                  tk.release) + core
        if end > self.w.horizon:
            return None
        q = tk.value_at(end)
        sc = self.bid_score(q, [(s1['n'], end - s1['tend']), (s2['n'], end - s2['tend'])], end, ctx)
        return (sc, ('two', j, b1, b2, end)) if self.accept(sc, q) else None
