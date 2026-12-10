"""Decoder-based ALNS planner for the split-merge fleet (rolling horizon, known tasks only).

At every decision epoch t (a task arrival or a body freeing up) the planner searches over a *plan encoding* with an
adaptive large neighbourhood search in the style of Ropke & Pisinger (Transp. Sci. 40(4), 2006): roulette-wheel
operator selection with adaptive weights (segment scores sigma1/2/3, reaction factor r) and simulated-annealing
acceptance with geometric cooling.

Encoding (`Enc`), over the open tasks known at t:
  perm   priority permutation of the task ids
  hint   task id -> body-size hint in bases (None: the base policy's choice among that task's options)
  pref   task id -> None | 'latched' | 'coal' (latched merge vs unlatched coalition, rigid items)
  alt    task id -> rank of the option taken among those the hint ranks best (other members / shape / mount)

Decoder: a clone of the executor (`Decoder`, expected mode) runs a serial schedule-generation scheme: at each event
time it repeatedly dispatches the highest-priority open task that has an option with positive base score
(value - lam x base-seconds), using the option whose size is nearest the task's hint (ties: base score; `alt` skips
down that ranking), until no task can be dispatched; then it advances to the next time a body frees up. After
`prefix` dispatches (None: never) it hands over to the base policy (greedy) to the horizon, a pilot-method decode.
Tasks released after t are invisible (the clone only ever sees the tasks known at t). Objective: the decoded total
value.

Initial solutions per epoch: the warm-started incumbent and, if `seeds` > 0, the top-`seeds` first decisions by base
score written as encodings (that task first, that option's rank as alt): with prefix=1 they decode exactly to the
Bertsekas rollout candidates. The plain greedy continuation is always decoded too, so the plan the planner executes
is never worse than greedy on the known tasks. The decisions the best plan takes at time t are committed (rolling
horizon: execute until the next event), and the best encoding warm-starts the next epoch; newly arrived tasks are
inserted by regret; option ranks (alt) are reset because they are state-dependent.

Speed: `Decoder.options` memoises option lists on the exact decision state (task, items left, t, idle bodies with
their units and nodes, all unit attachments, the attachment pool). Option generation is a pure function of that
state in expected mode, so results are unchanged (tests/plan/test_alns.py checks this against the uncached executor).
"""

import math
from dataclasses import dataclass, field

import numpy as np

from forge.exec.fleet import N_MAX, Fleet
from forge.exec.baselines import SSIFleet
from forge.plan.auction import SplitMergeAuction, restrict

OPS = ('heavy_earlier', 'merge_for_task', 'split_for_parallel', 'swap_urgency', 'segment_shuffle', 'regret_reinsert',
       'flip_pref', 'alt_option')
SIGMA = (33.0, 9.0, 13.0)              # Ropke & Pisinger 2006 Table 3: new best, better than current, accepted worse
REACTION = 0.1                         # Ropke & Pisinger 2006: r = 0.1
SEGMENT = 10                           # iterations per weight-update segment (R&P use 100 over 25k iterations; our
                                       # per-epoch budgets are tens of decodes, weights persist across epochs)
COOL_END = 0.01                        # final temperature as a fraction of the start temperature (geometric cooling)
CACHE_MAX = 40000                      # option-cache entries before it is cleared (memory bound)


@dataclass
class Enc:
    perm: list
    hint: dict = field(default_factory=dict)
    pref: dict = field(default_factory=dict)
    alt: dict = field(default_factory=dict)       # task id -> rank of the option taken among those the hint ranks best

    def key(self):
        return (tuple(self.perm), tuple(self.hint.get(i) for i in self.perm), tuple(self.pref.get(i) for i in self.perm),
                tuple(self.alt.get(i, 0) for i in self.perm))

    def copy(self):
        return Enc(list(self.perm), dict(self.hint), dict(self.pref), dict(self.alt))


def job_key(o):
    return (o.task, tuple(o.members), o.kind, o.n, tuple(o.split_extra), tuple(map(tuple, o.groups)),
            tuple(sorted(o.mounts.items())))


def rigid(tk):
    return (tk.kind == 'move' and not tk.divisible) or tk.kind in ('tow', 'drag')


class Decoder(Fleet):
    """Expected-mode executor clone used to decode encodings. Never sees tasks released after the epoch."""

    def options(self, task, idle, t):
        key = (task.id, self.remaining[task.id], t,
               tuple((b, tuple(self.bodies[b].units), self.bodies[b].node, self.bodies[b].rel) for b in idle),
               tuple(tuple(u.att) for u in self.units), tuple(self.pool.values()))
        out = self.ocache.get(key)
        if out is None:
            out = restrict(self, Fleet.options(self, task, idle, t))
            if len(self.ocache) >= CACHE_MAX:
                self.ocache.clear()
            self.ocache[key] = out
        return out

    def commit(self, job, t):
        self.trace.append((t, job))
        Fleet.commit(self, job, t)

    def select(self, opts, hint, pref, t, alt=0):
        if pref == 'coal':
            opts = [o for o in opts if o.kind == 'coalition'] or opts
        elif pref == 'latched':
            opts = [o for o in opts if o.kind != 'coalition'] or opts
        if hint is None:
            if not alt:
                return max(opts, key=lambda o: self.score_of(o, t))
            ranked = sorted(opts, key=lambda o: -self.score_of(o, t))
        else:
            ranked = sorted(opts, key=lambda o: (abs(o.n - hint), -self.score_of(o, t)))
        return ranked[min(alt, len(ranked) - 1)]

    def decode(self, enc, t0, prefix=None, until=math.inf):
        """Serial schedule generation from t0 in the encoding's priority order for the first `prefix` dispatches
        (None: all of them), then the base policy (greedy over the same known tasks) to the horizon."""
        w = self.w
        ids = sorted(enc.perm)
        ndisp = 0
        pending = [t0]
        while pending:
            t = pending.pop(0)
            if t > w.horizon or t > until:
                break
            if self.fx is not None:
                self.fx.on_event(self, t)               # as the executor: go-home for charging, fault responses
            while True:
                idle = [b for b, s in self.bodies.items() if s.free <= t]
                if not idle:
                    break
                job = None
                if prefix is not None and ndisp >= prefix:
                    if isinstance(self, (AuctionDecoder, SSIDecoder)):   # auction / SSI base policy from here on
                        assert until == math.inf, 'window: greedy base only'
                        self.loop(sorted(set(pending) | {t}), known=t0)
                        return self.value
                    opts = [o for tid in ids if self.remaining[tid] > 0 for o in self.options(w.tasks[tid], idle, t)]
                    job = self.choose(opts, t)                  # Fleet.choose (PlusDecoder: with its fill rule)
                    if job is None:
                        break
                    self.commit(job, t)
                    continue
                for tid in enc.perm:
                    if self.remaining[tid] <= 0:
                        continue
                    opts = [o for o in self.options(w.tasks[tid], idle, t) if self.score_of(o, t) > 0]
                    if opts:
                        job = self.select(opts, enc.hint.get(tid), enc.pref.get(tid), t, enc.alt.get(tid, 0))
                        break
                if job is None and getattr(self, 'fill', False):
                    # fill rule (forge.plan.greedy_plus): no option scores positive, but an idle body can still earn
                    # value -> the highest-priority task with a positive-value option is served anyway
                    for tid in enc.perm:
                        if self.remaining[tid] <= 0:
                            continue
                        opts = [o for o in self.options(w.tasks[tid], idle, t) if o.value > 0]
                        if opts:
                            job = self.select(opts, enc.hint.get(tid), enc.pref.get(tid), t, enc.alt.get(tid, 0))
                            break
                if job is None:
                    break
                self.commit(job, t)
                ndisp += 1
            nxt = sorted({s.free for s in self.bodies.values() if s.free > t}
                         | (self.fx.next_times(self, t) if self.fx is not None else set()))
            if nxt:
                pending = sorted(set(pending) | {nxt[0]})
        return self.value


class AuctionDecoder(Decoder, SplitMergeAuction):
    """Decoder whose base policy (continuation and fallback candidate) is the split-merge auction."""


class SSIDecoder(Decoder, SSIFleet):
    """Decoder whose base policy is SSI over frozen bodies (forge/exec/baselines.SSIFleet), on the known tasks."""

    def open_tasks(self, t):
        k = getattr(self, 'known', math.inf)
        return [tk for tk in self.w.tasks if tk.release <= min(t, k) and self.remaining[tk.id] > 0]

    def loop(self, pending, known=math.inf):
        self.known = known
        while pending:
            t = pending.pop(0)
            if t > self.w.horizon:
                break
            self.step(t)
            nxt = sorted({s.free for s in self.bodies.values() if s.free > t})
            if nxt:
                pending = sorted(set(pending) | {nxt[0]})


class ALNSFleet(Fleet):
    """Split-merge fleet driven by the decoder-based ALNS planner (see module docstring)."""

    def __init__(self, world, budget=48, ops=OPS, temp=0.05, prefix=None, seeds=0, lam=0.002, seed=0, sampled=False, rseed=0,
                 base='greedy', tiers=2, policy='splitmerge', menu=None, nomerge=False, segment=SEGMENT,
                 reaction=REACTION, sigma=SIGMA, cool_end=COOL_END, prune=True, window=None, reuse=False,
                 refresh=None, **kw):
        super().__init__(world, policy, seed=seed, sampled=sampled, menu=menu, score='lam', lam=lam, prune=prune, **kw)
        self.nomerge = nomerge                            # ablation: no merges / splits (forge.plan.auction.restrict)
        if base == 'ssi':                                 # SSI base on the frozen partition `menu` (policy='menu')
            self.partition, self._core, self._tt = list(menu), {}, {}
        self.budget, self.ops, self.temp = int(budget), tuple(ops), float(temp)
        self.seeds = int(seeds)                           # rollout-seed encodings per epoch (0: none)
        self.prefix = prefix                              # dispatches decoded by the encoding, then the base policy
        self.base, self.tiers = base, int(tiers)          # base policy: 'greedy', 'auction' or 'ssi'
        self.segment, self.reaction, self.sigma, self.cool_end = segment, reaction, sigma, cool_end
        self.window = window                              # decode only to t + window (s; None: to the horizon)
        self.reuse = reuse                                # follow the last plan until an arrival (expected mode)
        self.refresh = refresh                            # with reuse: search again once t > last search + refresh
        self.ptrace, self.pt0, self.pknown = None, None, None
        self.arng = np.random.default_rng(rseed)          # search randomness, separate from dock sampling (self.rng)
        self.weights = {o: 1.0 for o in self.ops}
        self.seg_score = {o: 0.0 for o in self.ops}
        self.seg_uses = {o: 0 for o in self.ops}
        self.iters = 0
        self.enc = None                                   # incumbent encoding (warm start)
        self.plan_t, self.queued = None, []                 # decisions of the chosen plan at time plan_t
        self.ocache = {}
        self.stats = dict(epochs=0, decodes=0, alns_wins=0, gain=0.0, follows=0)

    # ---- executor hook
    def options(self, task, idle, t):
        return restrict(self, Fleet.options(self, task, idle, t))

    def _known(self, t):
        return sum(1 for tk in self.w.tasks if tk.release <= t)

    def _follow(self, opts, t):
        """reuse: with no arrival since the last search (and within its window), the expected-mode executor is where
        the chosen plan's decode was at t, so the plan's dispatches at t are taken without a new search. Returns the
        option, None (the plan dispatches nothing more at t) or False (state diverged: search)."""
        if self.ptrace is None or self._known(t) != self.pknown or self.sampled:
            return False
        if ((self.window is not None and t > self.pt0 + self.window)
                or (self.refresh and t > self.pt0 + self.refresh)):
            return False
        if self.plan_t != t:
            self.plan_t, self.queued = t, [j for (tt, j) in self.ptrace if tt == t]
        if not self.queued:
            return None
        k = job_key(self.queued[0])
        for o in opts:
            if job_key(o) == k:
                self.queued.pop(0)
                self.stats['follows'] += 1
                return o
        self.stats['diverged'] = self.stats.get('diverged', 0) + 1
        self._div = (t, self.queued[0], [o for o in opts if o.task == self.queued[0].task])
        return False

    def choose(self, opts, t):
        if not opts:
            return None
        if self.reuse:
            o = self._follow(opts, t)
            if o is not False:
                return o
            self.plan_t = None
        if self.plan_t == t:
            if not self.queued:
                return None                              # the chosen plan dispatches nothing more at t
            k = job_key(self.queued[0])
            for o in opts:
                if job_key(o) == k:
                    self.queued.pop(0)
                    return o
            if all(b in self.bodies and self.bodies[b].free <= t for b in self.queued[0].members):
                return SplitMergeAuction.realise(self, self.queued.pop(0))
        self.search(opts, t)
        if not self.queued:
            return None
        p = self.queued.pop(0)
        k = job_key(p)
        for o in opts:
            if job_key(o) == k:
                return o
        # the auction base builds options over virtual bodies, so its trip may not be among the idle-only options;
        # its members are idle now, so it is executed as planned (with this merge's dock attempts realised)
        return SplitMergeAuction.realise(self, p)

    # ---- decoding
    def _base(self):
        c = self.clone()
        c.__class__ = {'auction': AuctionDecoder, 'ssi': SSIDecoder}.get(self.base, Decoder)
        c.trace = []
        return c

    def _decode(self, enc, t):
        c = self._base()
        until = math.inf if self.window is None else t + self.window
        if enc is None:
            if self.window is None:
                c.loop([t], known=t)                     # base policy (greedy) continuation, known tasks only
            else:
                c.loop([t], known=t, until=until)
        else:
            c.decode(enc, t, self.prefix, until)
        self.stats['decodes'] += 1
        first = [j for (tt, j) in c.trace if tt == t]
        order, size = [], {}
        for _, j in c.trace:
            if j.task not in size:
                order.append(j.task)
                size[j.task] = j.n
        return c.value, first, order, size, c.trace

    # ---- search
    def search(self, opts, t):
        w = self.w
        rng = self.arng
        self.stats['epochs'] += 1
        open_ = [tk.id for tk in w.tasks if tk.release <= t and self.remaining[tk.id] > 0]
        self.ctx = self._context(opts, t, open_)
        vg, first_g, order_g, size_g, trace_g = self._decode(None, t)
        self.plan_t, self.queued = t, list(first_g)
        self.ptrace, self.pt0, self.pknown = trace_g, t, self._known(t)
        if self.budget <= 1:                              # budget 1: the greedy continuation only (== base policy)
            return
        memo = {}

        # warm start: incumbent order restricted to open tasks; new tasks inserted by regret
        if self.enc is None:
            perm = order_g + sorted((i for i in open_ if i not in order_g), key=lambda i: self.ctx['due'][i])
            cur = Enc(perm)
        else:
            cur = Enc([i for i in self.enc.perm if i in set(open_)],
                      {i: h for i, h in self.enc.hint.items() if i in open_},
                      {i: p for i, p in self.enc.pref.items() if i in open_}, {})
            new = [i for i in open_ if i not in set(cur.perm)]
            cur = self._insert_regret(cur, new)

        def evaluate(enc):
            k = enc.key()
            if k not in memo:
                memo[k] = self._decode(enc, t)
            return memo[k]

        banked = self.value
        res = evaluate(cur)
        v_cur = res[0]
        best, v_best, res_best = cur, v_cur, res
        self.size_cur = res[2], res[3]
        # rollout seeds: each of the top-`seeds` first decisions by base score, as an encoding (its task first, that
        # option's rank as alt); with prefix=1 these decode exactly to Bertsekas rollout candidates
        n_seed = 0
        for e in self._seeds(cur, t, open_)[:max(0, self.budget - 2)]:
            res = evaluate(e)
            n_seed += 1
            if res[0] > v_cur + 1e-9:
                cur, v_cur = e, res[0]
                self.size_cur = res[2], res[3]
                if res[0] > v_best + 1e-9:
                    best, v_best, res_best = e, res[0], res
        T = self.temp * max(v_cur - banked, 1.0) / math.log(2.0)
        n_it = max(0, self.budget - 2 - n_seed)
        cool = self.cool_end ** (1.0 / max(1, n_it))
        if len(open_) >= 1 and self.ops:
            for _ in range(n_it):
                op = self._pick_op()
                cand = getattr(self, 'op_' + op)(cur, rng)
                if cand is None:
                    continue
                res = evaluate(cand)
                v = res[0]
                score = 0.0
                if v > v_best + 1e-9:
                    best, v_best, res_best = cand, v, res
                    score = self.sigma[0]
                if v > v_cur + 1e-9:
                    score = max(score, self.sigma[1])
                    cur, v_cur = cand, v
                    self.size_cur = res[2], res[3]
                elif v < v_cur - 1e-9 and T > 0 and rng.random() < math.exp((v - v_cur) / T):
                    score = max(score, self.sigma[2])
                    cur, v_cur = cand, v
                    self.size_cur = res[2], res[3]
                self._credit(op, score)
                T *= cool
        self.enc = best
        if v_best > vg + 1e-9:
            self.queued = list(res_best[1])
            self.ptrace = res_best[4]
            self.stats['alns_wins'] += 1
            self.stats['gain'] += v_best - vg

    def _seeds(self, cur, t, open_):
        if not self.seeds:
            return []
        base = self._base()
        idle = [b for b, s in base.bodies.items() if s.free <= t]
        cands = []
        for tid in open_:
            opts = [o for o in base.options(self.w.tasks[tid], idle, t) if base.score_of(o, t) > 0]
            for r, o in enumerate(sorted(opts, key=lambda o: -base.score_of(o, t))):
                cands.append((-base.score_of(o, t), tid, r))
        out = []
        for _, tid, r in sorted(cands)[:self.seeds]:
            e = cur.copy()
            e.perm.remove(tid)
            e.perm.insert(0, tid)
            e.hint.pop(tid, None)
            e.pref.pop(tid, None)
            e.alt[tid] = r
            out.append(e)
        return out

    def _context(self, opts, t, open_):
        """Per-epoch facts the operators use: feasible sizes, best option end time, due times, regret."""
        w = self.w
        sizes, best_end, best_k = {}, {}, {}
        durs = []
        for o in opts:
            if self.score_of(o, t) <= 0:
                continue
            sizes.setdefault(o.task, set()).add(o.n)
            if o.t_end < best_end.get(o.task, math.inf):
                best_end[o.task], best_k[o.task] = o.t_end, o.items
            durs.append(o.t_end - t)
        D = max(60.0, float(np.median(durs))) if durs else 300.0
        due = {i: w.tasks[i].release + w.tasks[i].deadline for i in open_}
        regret = {}
        for i in open_:
            tk = w.tasks[i]
            te = best_end.get(i, t + D)
            regret[i] = (tk.value_at(te) - tk.value_at(te + D)) * best_k.get(i, 1)
        heavy = [i for i in open_ if rigid(w.tasks[i]) or w.tasks[i].kind in ('reach', 'grasp')
                 or (i in sizes and min(sizes[i]) >= 2)]
        return dict(sizes={i: sorted(s) for i, s in sizes.items()}, due=due, regret=regret, heavy=heavy,
                    rigid=[i for i in open_ if rigid(w.tasks[i])])

    # ---- adaptive weights (Ropke & Pisinger 2006, eq. for w_{i,j+1})
    def _pick_op(self):
        ops = self.ops
        wts = np.array([self.weights[o] for o in ops])
        return ops[int(self.arng.choice(len(ops), p=wts / wts.sum()))]

    def _credit(self, op, score):
        self.seg_score[op] += score
        self.seg_uses[op] += 1
        self.iters += 1
        if self.iters % self.segment == 0:
            r = self.reaction
            for o in self.ops:
                if self.seg_uses[o]:
                    self.weights[o] = (1 - r) * self.weights[o] + r * self.seg_score[o] / self.seg_uses[o]
                self.weights[o] = max(self.weights[o], 0.05)
                self.seg_score[o], self.seg_uses[o] = 0.0, 0

    # ---- operators (each returns a new encoding or None)
    def _cur_n(self, enc, i):
        if enc.hint.get(i) is not None:
            return enc.hint[i]
        size = self.size_cur[1]
        if i in size:
            return size[i]
        s = self.ctx['sizes'].get(i)
        return s[0] if s else 1

    def op_heavy_earlier(self, enc, rng):
        cand = [i for i in self.ctx['heavy'] if enc.perm.index(i) > 0]
        if not cand:
            return None
        i = cand[rng.integers(len(cand))]
        e = enc.copy()
        p = e.perm.index(i)
        e.perm.pop(p)
        e.perm.insert(int(rng.integers(0, p)), i)
        return e

    def op_merge_for_task(self, enc, rng):
        if not enc.perm:
            return None
        pool = self.ctx['heavy'] or enc.perm
        i = pool[rng.integers(len(pool))]
        e = enc.copy()
        e.hint[i] = min(N_MAX, self._cur_n(enc, i) + int(rng.integers(1, 3)))
        if rigid(self.w.tasks[i]) and rng.random() < 0.5:
            e.pref[i] = 'latched'
        return e

    def op_split_for_parallel(self, enc, rng):
        big = [i for i in enc.perm if self._cur_n(enc, i) > 1]
        if not big:
            return None
        k = int(rng.integers(1, min(4, len(big)) + 1))
        e = enc.copy()
        for j in rng.choice(len(big), size=k, replace=False):
            i = big[j]
            e.hint[i] = max(1, self._cur_n(enc, i) - int(rng.integers(1, 3)))
        return e

    def op_swap_urgency(self, enc, rng):
        due, p = self.ctx['due'], enc.perm
        inv = [(a, b) for a in range(len(p)) for b in range(a + 1, len(p)) if due[p[b]] < due[p[a]]]
        if not inv:
            return None
        a, b = inv[rng.integers(len(inv))]
        e = enc.copy()
        e.perm[a], e.perm[b] = e.perm[b], e.perm[a]
        return e

    def op_segment_shuffle(self, enc, rng):
        n = len(enc.perm)
        if n < 2:
            return None
        L = int(rng.integers(2, min(5, n) + 1))
        s = int(rng.integers(0, n - L + 1))
        e = enc.copy()
        seg = e.perm[s:s + L]
        rng.shuffle(seg)
        e.perm[s:s + L] = seg
        return e

    def op_regret_reinsert(self, enc, rng):
        n = len(enc.perm)
        if n < 2:
            return None
        q = int(rng.integers(1, min(3, n - 1) + 1))
        out = [enc.perm[j] for j in rng.choice(n, size=q, replace=False)]
        e = enc.copy()
        e.perm = [i for i in e.perm if i not in out]
        return self._insert_regret(e, out)

    def op_flip_pref(self, enc, rng):
        pool = self.ctx['rigid']
        if not pool:
            return None
        i = pool[rng.integers(len(pool))]
        e = enc.copy()
        e.pref[i] = {None: 'coal', 'coal': 'latched', 'latched': None}[enc.pref.get(i)]
        return e

    def op_alt_option(self, enc, rng):
        """Take another of the task's options (other members, shape, mount, coalition): the rollout move, inside the
        encoding. Tasks near the front of the order are picked more often (they are dispatched first)."""
        if not enc.perm:
            return None
        j = min(int(rng.geometric(0.5)) - 1, len(enc.perm) - 1)
        i = enc.perm[j]
        e = enc.copy()
        a = enc.alt.get(i, 0)
        e.alt[i] = a + 1 if (a == 0 or rng.random() < 0.7) else a - 1
        return e

    def _insert_regret(self, enc, tasks):
        """Reinsert tasks in decreasing regret (value lost by a typical delay), each just before the first task in
        the order whose regret is lower."""
        rg = self.ctx['regret']
        for i in sorted(tasks, key=lambda i: -rg.get(i, 0.0)):
            pos = next((k for k, j in enumerate(enc.perm) if rg.get(j, 0.0) < rg.get(i, 0.0)), len(enc.perm))
            enc.perm.insert(pos, i)
        return enc
