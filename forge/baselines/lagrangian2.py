"""R-GAP ladder: price coordination against joint design + allocation + assembly when the
plan must be built.  Medium two-stage missions (ALLOC item 5), one depot setting (dict rail / prop, as alloc_v2.realizable_optimum takes).

Every arm is scored as REALIZABLE value (alloc_v2 assembly capacity under the depot) in % of J.lo, where
    J   = alloc_v2.realizable_optimum over every column (the method; lazy pair classification inside the joint MIP).
Arms (cumulative ladder):
    L0  design-then-allocate (abstract two-stage optimum over each task's standalone-best body) + repair
    L1  abstract two-stage exact optimum over every column + repair
    L2  two-stage Lagrangian (forge/baselines/lagrangian.py extended to two stages) + repair of its best abstract plan
    L3  the same Lagrangian design iterates + realizable exact allocation (alloc_v2 over the designed columns) at every
        iterate that adds a column; L2's repaired plan is a feasible incumbent over the same columns
    L4  L3 + capacity prices in the design step: a price per lift level on every first build (asm.first) and strip
        (asm.strip) whose need the depot's fixtures do not cover.  Its price rises with the designed columns the
        realizable allocation of the iterate could not use, and falls when it uses them (strongest tuned baseline).
Repair (pre-declared): fix the arm's bodies (the columns its plan uses), run the realizable allocation restricted to
those columns; it may drop tasks, reassign stages and use helpers within stock.

Two-stage Lagrangian.  Prices lambda[s, t] >= 0 on every module type at each stage (the core's price stands for the
robot count; the two-stage stock constraints n0 <= inv, n1 + hold <= inv and robots <= R imply the per-stage ones,
so relaxing per stage is valid).  Design: each live task takes argmax over (stage, column) of v_j - lambda[s].bill_j
(minus capacity charges in L4).  Allocate: alloc_v2.solve_real (abstract) over the columns designed so far.  Dual
bound: sum_s lambda[s].stock + sum_k max(0, best reduced value), with the stage-1 value raised by the column's whole
attach charge (the most that keeping parts can save), so it bounds the abstract optimum.  Polyak step on the best
abstract primal; theta halves after `patience` iterates without a dual improvement.  Iterate 0 (zero prices) designs
exactly L0's bodies.

Accounting: every arm's assembly classifications go through `Counted`, which records the distinct transitions the arm
asked for (asm.need), so the compute column is order-independent although the Assembly cache is shared."""
from __future__ import annotations
import time
import numpy as np
from forge.analytic.params import TYPES, TI, P3
from forge.analytic.alloc import attach_cost, tie_key, TIE, column_value
from forge.analytic import alloc_v2
from forge.analytic.alloc_v2 import NONE, PROP, RAIL, EITHER, BOTH, HELP

CORE = TI['core']
ARMS = ('L0', 'L1', 'L2', 'L3', 'L4')
# Equal tuning: 20 configs drawn with seed 1624 from this grid; L2/L3 ignore cap_step.
GRID = dict(theta0=(0.5, 1.0, 2.0), patience=(2, 3, 5), iters=(20, 40, 60), cap_step=(0.0, 0.01, 0.03, 0.1, 0.3))
TUNE_SEED, N_CONFIGS = 1624, 20


def configs(seed=TUNE_SEED, n=N_CONFIGS):
    """The n tuning configs: dicts theta0, patience, iters, cap_step (same list for L2, L3 and L4)."""
    import itertools
    allc = list(itertools.product(*GRID.values()))
    pick = np.random.default_rng(seed).choice(len(allc), n, replace=False)
    return [dict(theta0=float(t), patience=int(p), iters=int(i), cap_step=float(c)) for t, p, i, c in (allc[x] for x in sorted(pick))]


class Counted:
    """Assembly proxy that records the distinct transitions one arm classifies (src None = first build)."""

    def __init__(self, asm):
        self.asm, self.keys = asm, set()

    def __getattr__(self, name):
        return getattr(self.asm, name)

    def need(self, src, dst):
        s = None if src is None else (int(src[0]), int(src[1])); d = (int(dst[0]), int(dst[1]))
        if s != d:
            self.keys.add((s, d))
        return self.asm.need(src, dst)

    def first(self, cols):
        r = [self.need(None, (a, b)) for a, b in zip(cols['a'], cols['b'])]
        return np.array([x[0] for x in r], int), np.array([x[1] for x in r], int)

    def strip(self, cols):
        out = []
        for a, b in zip(map(int, cols['a']), map(int, cols['b'])):
            out.append(self.need((a, b), (0, b)) if a != 0 and self.asm.L.valid[0, b] else None)
        return out

    @property
    def calls(self):
        return len(self.keys)


def covered(c, rail, prop):
    """The depot's fixtures alone cover a transition of need c."""
    return c == NONE or (c == PROP and prop) or (c == RAIL and rail) or (c == EITHER and (prop or rail)) \
        or (c == BOTH and prop and rail)


def restrict(tasks, cols):
    """Task tables restricted to the columns cols[k] (a task without columns is dropped); returns (tables, index maps)."""
    out, maps = [], []
    for k, c in enumerate(tasks):
        js = np.array(sorted(set(cols.get(k, []))), int)
        out.append({f: (np.broadcast_to(np.asarray(c[f]), np.shape(c['t'])) if f == 'v' else np.asarray(c[f]))[js]
                    for f in ('bill', 't', 'v', 'a', 'b') if f in c} | dict(idx=js))
        maps.append(js)
    return out, maps


def realize(asm, tasks, cols, inv, R, depot, det=20.0, max_iter=40):
    """Realizable optimum over the columns cols[k] of each task (repair, and the L3/L4 allocation step).  The arm's
    earlier classifications are passed as known pairs, so no transition is classified twice by one arm.
    Returns dict(value=lo, hi, exact, plan [(s, k, j original)], pairs, helpers, kits, rtasks, rplan)."""
    rt, maps = restrict(tasks, cols)
    if not any(len(m) for m in maps):
        return dict(value=0.0, hi=0.0, exact=True, plan=[], pairs=[], helpers=[], kits=[], rtasks=rt, rplan=[])
    body = [list(zip(map(int, c['a']), map(int, c['b']))) for c in rt]
    known = {}
    keys = getattr(asm, 'keys', None)
    if keys:
        for a in range(len(rt)):
            for b in range(len(rt)):
                if a != b:
                    for j0, b0 in enumerate(body[a]):
                        for j1, b1 in enumerate(body[b]):
                            if b0 != b1 and (b0, b1) in keys:
                                known[a, j0, b, j1] = asm.need(b0, b1)
    r = alloc_v2.realizable_optimum(asm, rt, inv, R, known=known, max_iter=max_iter, det_time=det, **depot)
    return dict(value=r['lo'], hi=r['hi'], exact=r['exact'], plan=[(s, k, int(maps[k][j])) for s, k, j in r['plan']],
                pairs=r['pairs'], helpers=r['helpers'], kits=r['kits'], rtasks=rt, rplan=r['plan'])


def plan_cols(plan):
    out = {}
    for s, k, j in plan:
        out.setdefault(k, []).append(int(j))
    return out


def uncovered_transitions(asm, tasks, plan, pairs, depot):
    """Transitions of a two-stage plan (first builds and rebuilds) whose need the depot's fixtures do not cover."""
    col = {(s, k): (int(tasks[k]['a'][j]), int(tasks[k]['b'][j])) for s, k, j in plan}
    nxt = dict(pairs); n = 0
    for (s, k), bd in col.items():
        if s == 0 or k not in nxt.values():
            n += not covered(asm.need(None, bd)[0], depot.get('rail', 0), depot.get('prop', 0))
    for a, b in pairs:
        if col[0, a] != col[1, b]:
            n += not covered(asm.need(col[0, a], col[1, b])[0], depot.get('rail', 0), depot.get('prop', 0))
    return n


def run2(asm, tasks, inv, R, depot, theta0=1.0, patience=3, iters=60, cap_step=0.0, det=5.0, realize_iter=True,
         real_iter=20, P=P3):
    """Two-stage Lagrangian (L2/L3 with cap_step = 0; L4 with cap_step > 0).  Returns dict(traj, plans, seen, cpu):
    traj rows it, bodies, primal (best abstract), dual, new, real (best realizable over the designed columns so far),
    abs_id (index into plans of the best abstract plan so far); plans: the abstract plans that improved the primal."""
    att = attach_cost(P); T = len(TYPES)
    stock = np.asarray(inv, float).copy(); stock[CORE] = R
    live = [k for k, c in enumerate(tasks) if len(c['t'])]
    B = {k: tasks[k]['bill'].astype(float) for k in live}
    v = {k: column_value(tasks[k]) - B[k] @ att for k in live}
    vk = {k: B[k] @ att for k in live}                     # most that keeping parts can save at stage 1
    tie = {k: TIE * tie_key(tasks[k]) for k in live}
    rail, prop = depot.get('rail', 0), depot.get('prop', 0)
    nl = len(asm.levels)
    hn = {}
    if cap_step > 0:                                       # uncovered first builds and strips per lift level
        for k in live:
            f, fl = asm.first(tasks[k]); st = asm.strip(tasks[k])
            h = np.zeros((len(f), nl))
            for j in range(len(f)):
                if not covered(f[j], rail, prop):
                    h[j, fl[j]] += 1
                if st[j] is not None and not covered(st[j][0], rail, prop):
                    h[j, st[j][1]] += 1
            hn[k] = h
    vbar = float(np.mean([max(v[k].max(), 0.0) for k in live])) if live else 0.0
    lam = np.zeros((2, T)); mu = np.zeros(nl); theta = float(theta0); stall = 0
    seen = {k: [] for k in live}
    primal, dual, bodies, traj, plans = 0.0, float('inf'), 0, [], []
    real = dict(value=0.0, plan=[]); best_real = 0.0; abs_id = -1
    cpu = dict(abs=0.0, real=0.0, design=0.0); nsolve = dict(abs=0, real=0)
    for it in range(iters):
        t0 = time.process_time()
        g = -np.tile(stock, (2, 1)); d = float((lam @ stock).sum()); new = 0; chosen = {}
        for k in live:
            sc = [v[k] - B[k] @ lam[s] - (hn[k] @ mu if cap_step > 0 else 0.0) for s in (0, 1)]
            s = int(np.argmax([x.max() for x in sc])); j = int(np.argmax(sc[s] - tie[k]))
            if j not in seen[k]:
                seen[k].append(j); new += 1
            if sc[s][j] > 0:
                g[s] += B[k][j]; chosen[k] = j
            d += max(0.0, float((v[k] - B[k] @ lam[0]).max()), float((v[k] + vk[k] - B[k] @ lam[1]).max()))
        cpu['design'] += time.process_time() - t0
        bodies += new
        if d < dual - 1e-9:
            dual, stall = d, 0
        else:
            stall += 1
        if new:
            t0 = time.process_time()
            rt, maps = restrict(tasks, seen)
            sol = alloc_v2.solve_real(rt, inv, R, det_time=det); nsolve['abs'] += 1
            cpu['abs'] += time.process_time() - t0
            if sol['value'] > primal + 1e-9 or abs_id < 0:
                plans.append(dict(value=sol['value'], plan=[(s, k, int(maps[k][j])) for s, k, j in sol['plan']],
                                  pairs=sol['pairs'], status=sol['status']))
                abs_id = len(plans) - 1
            primal = max(primal, sol['value'])
            if realize_iter:
                t0 = time.process_time()
                real = realize(asm, tasks, seen, inv, R, depot, det=det, max_iter=real_iter); nsolve['real'] += 1
                cpu['real'] += time.process_time() - t0
                if real['value'] > best_real + 1e-9:
                    best_real = real['value']
        traj.append(dict(it=it, bodies=bodies, primal=primal, dual=dual, new=new, real=best_real, abs_id=abs_id,
                         live=len(live), nseen={k: len(js) for k, js in seen.items()}))
        gg = float((g * g).sum())
        unabsorbed = 0.0
        if cap_step > 0 and live:                          # demand the realizable allocation could not absorb
            used = {(k, j) for _, k, j in real['plan']}
            gc = np.zeros(nl)
            for k, j in chosen.items():
                gc += hn[k][j] if (k, j) not in used else -0.5 * hn[k][j]
            unabsorbed = float(np.clip(gc, 0, None).sum())
        closed = dual - primal <= 1e-6 * max(1.0, abs(dual)) or gg == 0.0
        if closed and unabsorbed == 0.0:                  # L4 keeps pricing capacity while the abstract gap is closed
            break
        if stall >= patience or closed:
            theta, stall = theta / 2, 0
        if gg > 0:
            lam = np.maximum(0.0, lam + theta * max(d - primal, 0.0) / gg * g)
        if cap_step > 0 and live:
            mu = np.maximum(0.0, mu + cap_step * theta * vbar * gc / len(live))
    return dict(traj=traj, plans=plans, seen=seen, cpu=cpu, nsolve=nsolve)


def at_prefix(run, n):
    """(index of the best abstract plan, best realizable) within the first n iterates of a run."""
    r = run['traj'][min(n, len(run['traj'])) - 1]
    return r['abs_id'], r['real']


def prefix_seen(run, n):
    """Columns designed within the first n iterates (seen[k] only grows by appending)."""
    ns = run['traj'][min(n, len(run['traj'])) - 1]['nseen']
    return {k: js[:ns[k]] for k, js in run['seen'].items()}


class Repairs:
    """Cache of repairs of abstract plans (by column set) for one arm's Counted assembly."""

    def __init__(self, asm, tasks, inv, R, depot, det=20.0):
        self.asm, self.tasks, self.inv, self.R, self.depot, self.det, self.c = asm, tasks, inv, R, depot, det, {}

    def __call__(self, plan):
        cols = plan_cols(plan)
        key = tuple(sorted((k, tuple(sorted(v))) for k, v in cols.items()))
        if key not in self.c:
            self.c[key] = realize(self.asm, self.tasks, cols, self.inv, self.R, self.depot, det=self.det)
        return self.c[key]


def score_run(run, repair, n, arm):
    """Realizable value of an arm at a prefix of n iterates: L2 = repair of the best abstract plan; L3/L4 = the best
    realizable allocation over the designed columns, with the arm's own repaired plan as an incumbent."""
    aid, best = at_prefix(run, n)
    rep = repair(run['plans'][aid]['plan']) if aid >= 0 else dict(value=0.0)
    if arm == 'L2':
        return rep['value']
    return max(best, rep['value'])


def tune_mission(asm, tasks, inv, R, depot, J_lo, cfgs=None, det=5.0):
    """Tuning rows on one mission: per config, realizable % of J.lo of L2, L3, L4.  Runs one Lagrangian per distinct
    (theta0, patience) for L2/L3 and per distinct (theta0, patience, cap_step) for L4, each to the largest iters, and
    reads every config's value off its prefix."""
    cfgs = cfgs or configs()
    nmax = max(c['iters'] for c in cfgs)
    runs23, runs4 = {}, {}
    c23, c4 = Counted(asm), Counted(asm)
    rep23 = Repairs(c23, tasks, inv, R, depot); rep4 = Repairs(c4, tasks, inv, R, depot)
    t0 = time.process_time()
    rows = []
    for i, c in enumerate(cfgs):
        k23 = (c['theta0'], c['patience'])
        if k23 not in runs23:
            runs23[k23] = run2(c23, tasks, inv, R, depot, c['theta0'], c['patience'], nmax, 0.0, det)
        k4 = (c['theta0'], c['patience'], c['cap_step'])
        if k4 not in runs4:
            runs4[k4] = runs23[k23] if c['cap_step'] == 0 else run2(c4, tasks, inv, R, depot, *k4[:2], nmax, k4[2], det)
        r23, r4 = runs23[k23], runs4[k4]
        rep_4 = rep23 if c['cap_step'] == 0 else rep4
        vals = dict(L2=score_run(r23, rep23, c['iters'], 'L2'), L3=score_run(r23, rep23, c['iters'], 'L3'),
                    L4=score_run(r4, rep_4, c['iters'], 'L4'))
        rows.append(dict(cfg=i, **c, J_lo=J_lo, **{a: x for a, x in vals.items()},
                         **{f'pct_{a}': (100 * x / J_lo if J_lo > 0 else float('nan')) for a, x in vals.items()}))
    cpu = time.process_time() - t0
    for r in rows:
        r.update(tune_cpu_s=cpu, runs23=len(runs23), runs4=len(runs4), need23=c23.calls, need4=c4.calls)
    return rows


def _progress(msg):
    """Progress line for the job log (the cluster flags a job without output as no_progress)."""
    print(f'  rgap {msg} cpu-s={time.process_time():.0f}', flush=True)


def ladder(asm, tasks, inv, R, depot, cfg2, cfg3, cfg4, det=5.0, j_det=20.0, j_iter=40, row_cap=150, log=_progress):
    """The full ladder on one mission, each Lagrangian arm with its own tuned config (equal tuning).  Arms whose
    configs share (theta0, patience, cap_step) share one run, read at their own iteration prefix.  Returns (row, plans):
    row = values (realizable unless named abs_), J bounds, per-arm distinct asm.need counts, CPU seconds, solve
    counts; plans = {setting: (tables, plan, pairs, helpers, kits)} for PlanSet (robot_seqs)."""
    row, plans, cpu = {}, {}, {}
    live = [k for k, c in enumerate(tasks) if len(c['t'])]
    none = dict(value=0.0, rtasks=tasks, rplan=[], pairs=[], helpers=[], kits=[])
    # J: the method
    t0 = time.process_time(); cj = Counted(asm)
    J = alloc_v2.realizable_optimum(cj, tasks, inv, R, max_iter=j_iter, row_cap=row_cap, det_time=j_det, **depot)
    cpu['J'] = time.process_time() - t0
    row.update(J_lo=J['lo'], J_hi=J['hi'], J_exact=int(J['exact']), J_iters=J['iters'], J_helpers=sum(J['helpers']),
               need_J=cj.calls)
    log(f"J done lo={J['lo']:.1f} exact={int(J['exact'])}")
    plans['J'] = (tasks, J['plan'], J['pairs'], J['helpers'], J['kits'])
    # L1: abstract exact optimum + repair
    t0 = time.process_time(); c1 = Counted(asm)
    ab = alloc_v2.solve_real(tasks, inv, R, det_time=j_det)
    rep1 = realize(c1, tasks, plan_cols(ab['plan']), inv, R, depot, det=j_det)
    cpu['L1'] = time.process_time() - t0
    row.update(abs_L1=ab['value'], abs_status=ab['status'], abs_bound=ab['bound'], L1=rep1['value'], need_L1=c1.calls)
    plans['abstract'] = (tasks, ab['plan'], ab['pairs'], [], [])
    plans['L1'] = (rep1['rtasks'], rep1['rplan'], rep1['pairs'], rep1['helpers'], rep1['kits'])
    log('L1 done')
    # Lagrangian runs, one per distinct (theta0, patience, cap_step); L2/L3 never use capacity prices
    cfg = dict(L2=dict(cfg2, cap_step=0.0), L3=dict(cfg3, cap_step=0.0), L4=dict(cfg4))
    key = {a: (c['theta0'], c['patience'], c['cap_step']) for a, c in cfg.items()}
    runs = {}
    for a in ('L2', 'L3', 'L4'):
        k = key[a]
        if k not in runs:
            t0 = time.process_time(); ca = Counted(asm)
            n = max(cfg[b]['iters'] for b in cfg if key[b] == k)
            r = run2(ca, tasks, inv, R, depot, k[0], k[1], n, k[2], det)
            log(f'Lagrangian run {k} done, {len(r["traj"])} iterates')
            runs[k] = dict(run=r, asm=ca, rep=Repairs(ca, tasks, inv, R, depot, det=j_det), cpu=time.process_time() - t0, final={})
    # L0 = iterate 0 of any run (zero prices: each task's standalone-best body) + repair
    R0 = runs[key['L2']]
    p0 = R0['run']['plans'][0] if R0['run']['plans'] else dict(value=0.0, plan=[], pairs=[])
    rep0 = R0['rep'](p0['plan']) if p0['plan'] else none
    row.update(abs_L0=p0['value'], L0=rep0['value'])
    plans['L0'] = (rep0['rtasks'], rep0['rplan'], rep0['pairs'], rep0['helpers'], rep0['kits'])
    for a in ('L2', 'L3', 'L4'):
        RR = runs[key[a]]; run = RR['run']; n = cfg[a]['iters']
        t0 = time.process_time()
        aid, best = at_prefix(run, n)
        pa = run['plans'][aid] if aid >= 0 else dict(value=0.0, plan=[], pairs=[])
        rep = RR['rep'](pa['plan']) if pa['plan'] else none
        if a == 'L2':
            val, src, out = rep['value'], 'repair', rep
            row.update(abs_L2=pa['value'],
                       L2_uncovered=uncovered_transitions(asm, tasks, pa['plan'], pa['pairs'], depot) if pa['plan'] else 0,
                       L2_beyond=int(rep['value'] < pa['value'] - 1e-6))
            row['L2_beyond_fixtures'] = int(row['L2_uncovered'] > 0)
            plans['L2_abstract'] = (tasks, pa['plan'], pa['pairs'], [], [])
        else:                                              # final allocation over the designed columns, at J's limits
            nb = run['traj'][min(n, len(run['traj'])) - 1]['bodies']
            seen = prefix_seen(run, n)
            if nb not in RR['final']:
                RR['final'][nb] = realize(RR['asm'], tasks, seen, inv, R, depot, det=j_det, max_iter=j_iter)
            fin = RR['final'][nb]
            val, src, out = max([(best, 'iterate', fin), (fin['value'], 'final', fin), (rep['value'], 'repair', rep)],
                                key=lambda x: x[0])
            plans[f'{a}_evaluated'] = (tasks, [(0, k, j) for k, js in seen.items() for j in js], [], [], [])
        tr = run['traj'][:n]
        row.update({a: val, f'{a}_src': src, f'need_{a}': RR['asm'].calls, f'{a}_iters': len(tr),
                    f'{a}_bodies': tr[-1]['bodies'] if tr else 0, f'{a}_abs_solves': run['nsolve']['abs'],
                    f'{a}_real_solves': run['nsolve']['real'], f'{a}_cpu_abs': run['cpu']['abs'],
                    f'{a}_cpu_real': run['cpu']['real'], f'{a}_cfg': ','.join(str(cfg[a][x]) for x in GRID)})
        cpu[a] = RR['cpu'] + time.process_time() - t0
        plans[a] = (out['rtasks'], out['rplan'], out['pairs'], out['helpers'], out['kits'])
    row['L_runs'] = len(runs)
    row.update({f'cpu_{k}': v for k, v in cpu.items()})
    row.update({f'pct_{a}': (100 * row[a] / row['J_lo'] if row['J_lo'] > 0 else float('nan')) for a in ARMS})
    row['n_live'] = len(live)
    row['arm_above_J'] = int(any(row[a] > row['J_lo'] + 1e-6 for a in ARMS))
    return row, plans
