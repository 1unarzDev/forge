"""Executable lower side of the bracket: the relaxation's solution turned into an executor plan.

The MILP/LP solution of forge.oracle.bound says, per task, which coalition (type vector, latched body or coalition)
serves it and in which time bucket it completes. That is written as an ALNS plan encoding (forge.plan.alns.Enc):
priority = tasks by planned completion time (unserved tasks last, by deadline), size hint = the column's bases,
preference = coalition vs latched. The ALNS decoder - the executor itself in expected mode - turns it into a schedule,
so its value is achievable (static missions: every task known at t = 0, so one decode from t = 0 is the whole
mission). `lp_guided` tries a few dispatch thresholds lam and returns the best decode; with `alns_budget` > 0 the
ALNS planner is warm-started from the best encoding (its first epoch searches around it; it never returns less than
its greedy continuation).
"""

from forge.oracle.columns import AI, NB
from forge.plan.alns import Enc, ALNSFleet


def encoding(world, plan):
    """plan: [(task, comp, kind, k, bucket, x)] from solve_highs / solve_cpsat."""
    best = {}
    for tid, comp, kind, k, b, x in plan:
        cur = best.get(tid)
        w = x * (k or 1)
        if cur is None or w > cur[0]:
            best[tid] = (w, comp, kind, b)
    tb = {}
    for tid, comp, kind, k, b, x in plan:
        tb.setdefault(tid, []).append((b, x))
    when = {tid: sum(b * x for b, x in v) / max(sum(x for _, x in v), 1e-9) for tid, v in tb.items()}
    served = sorted(best, key=lambda t: when[t])
    rest = sorted((t.id for t in world.tasks if t.id not in best), key=lambda i: world.tasks[i].deadline)
    hint = {tid: sum(c[1][:NB]) for tid, c in best.items()}
    pref = {tid: ('coal' if c[2] == 'coal' else 'latched') for tid, c in best.items()
            if world.tasks[tid].kind == 'move' and not world.tasks[tid].divisible}
    return Enc(served + rest, hint, pref, {})


def decode(world, enc, lam, premerge=True, t0=0.0):
    f = ALNSFleet(world, budget=1, ops=(), lam=lam, premerge=premerge, r1=True)
    v, first, order, size = f._decode(enc, t0)
    return v


def lp_guided(world, plan, lams=(0.0, 0.002, 0.005, 0.01, 0.01657), alns_budget=0, seed=0, **alns_kw):
    enc = encoding(world, plan)
    tried = [(decode(world, enc, lam), lam, 'lp') for lam in lams]
    # also the plain deadline order with the LP's size hints (a second, simpler reading of the same solution)
    enc2 = Enc(sorted(enc.perm, key=lambda i: world.tasks[i].release + world.tasks[i].deadline), enc.hint, enc.pref, {})
    tried += [(decode(world, enc2, lam), lam, 'deadline') for lam in lams]
    v, lam, which = max(tried)
    out = dict(value=v, lam=lam, order=which, tried=[(round(a, 2), b, c) for a, b, c in tried])
    if alns_budget > 0:
        f = ALNSFleet(world, budget=alns_budget, lam=lam, premerge=True, r1=True, seed=seed, rseed=seed, **alns_kw)
        f.enc = enc if which == 'lp' else enc2
        r = f.run()
        out['alns'] = r['value']
        out['fleet'] = f
    return out


# ------------------------------------------------------------------------------------------------ plan dispatcher
from forge.exec.fleet import BASE_ORDER, Fleet, Unit  # noqa: E402


class PlanDispatch(Fleet):
    """List-schedules the relaxation's integer plan in the executor: planned jobs (task, column) in order of planned
    completion; at every event each planned job is built from idle units of exactly its type vector (units already
    carrying the needed attachments first, then nearest; missing attachments mounted from the depot pool) and taken
    through the executor's own _eval / options, so the result is an executable schedule. fill=True lets idle bodies
    take the greedy option of tasks the remaining plan does not cover."""

    def __init__(self, world, jobs, fill=False, lam=0.01657, **kw):
        super().__init__(world, 'splitmerge', score='lam', lam=lam, premerge=True, prune=True, r1=True, **kw)
        self.plan, self.fill = list(jobs), fill

    def _pick(self, task, comp, idle, t):
        units_by = {}
        for b in idle:
            for uid in self.bodies[b].units:
                units_by.setdefault(self.units[uid].key.split('~')[0], []).append((b, uid))
        need_att = {a: comp[AI[a]] for a in AI}
        chosen = []
        for ti, key in enumerate(BASE_ORDER):
            cand = units_by.get(key, [])
            if len(cand) < comp[ti]:
                return None
            cand.sort(key=lambda bu: (-sum(need_att[a] > 0 for a in self.units[bu[1]].att if a in need_att),
                                      self.travel(bu[0], task.a, t)))
            for b, uid in cand[:comp[ti]]:
                chosen.append((b, uid))
                for a in self.units[uid].att:
                    if a in need_att and need_att[a] > 0:
                        need_att[a] -= 1
        mounts = {}
        for a, m in need_att.items():
            if m > self.pool.get(a, 0):
                return None
            free = [uid for _, uid in chosen if a not in self.units[uid].att and uid not in mounts]
            if len(free) < m:
                return None
            for uid in free[:m]:
                mounts[uid] = a
        return chosen, mounts

    def build(self, task, col, idle, t):
        if col['kind'] == 'coal':
            opts = [o for o in self.options(task, idle, t) if o.kind == 'coalition' and o.n == sum(col['comp'][:NB])]
            return max(opts, key=lambda o: o.value) if opts else None
        p = self._pick(task, col['comp'], idle, t)
        if p is None:
            return None
        chosen, mounts = p
        members = sorted({b for b, _ in chosen})
        units = sorted((self.units[uid] for _, uid in chosen), key=lambda u: BASE_ORDER.index(u.key.split('~')[0]))
        if mounts:
            units = [Unit(u.id, u.key, u.att + [mounts[u.id]]) if u.id in mounts else u for u in units]
        return self._eval(task, members, units, col['kind'], t, latched=len(members) > 1, mounts=mounts)

    def loop(self, pending, known=None):
        w = self.w
        while pending:
            t = pending.pop(0)
            if t > w.horizon:
                break
            progress = True
            while progress:
                progress = False
                idle = [b for b, s in self.bodies.items() if s.free <= t]
                if not idle:
                    break
                for i, (tid, col) in enumerate(self.plan):
                    if self.remaining[tid] <= 0 or w.tasks[tid].release > t:
                        continue
                    job = self.build(w.tasks[tid], col, idle, t)
                    if job is not None and job.value > 0:
                        self.commit(job, t)
                        self.plan.pop(i)
                        progress = True
                        break
                if not progress and self.fill:
                    open_ = [tk for tk in w.tasks if tk.release <= t and self.remaining[tk.id] > 0
                             and not any(p[0] == tk.id for p in self.plan)]
                    best = self.choose([o for tk in open_ for o in self.options(tk, idle, t)], t)
                    if best is not None:
                        self.commit(best, t)
                        progress = True
            nxt = sorted({s.free for s in self.bodies.values() if s.free > t})
            if nxt:
                pending = sorted(set(pending) | {nxt[0]})


def plan_jobs(model, x, round_tol=0.5):
    """Integer plan from a MILP solution vector x over model['entries']: (task, column) copies in order of planned
    completion bucket (higher value first within a bucket)."""
    jobs = []
    for j, e in enumerate(model['entries']):
        n = int(round(x[j])) if x[j] >= round_tol else 0
        jobs += [(e[2], -e[3], e[0], e[1])] * n
    jobs.sort(key=lambda z: (z[0], z[1]))
    return [(tid, col) for _, _, tid, col in jobs]


def dispatch_best(world, model, x, lams=(0.0, 0.01657)):
    """Best executable value over dispatcher variants (fill off; fill on with each lam)."""
    out = []
    for fill, lam in [(False, lams[0])] + [(True, lam) for lam in lams]:
        f = PlanDispatch(world, plan_jobs(model, x), fill=fill, lam=lam)
        r = f.run()
        out.append((r['value'], fill, lam, f))
    return max(out, key=lambda z: z[0])
