"""Mission-level upper bound on the executor's value: a time-indexed, flow-coupled relaxation over the coalition
columns of forge.oracle.columns. Solved by HiGHS (scipy.optimize.milp; MILP dual bound or LP optimum, both valid upper
bounds) - the default - or by CP-SAT (integer-scaled, coefficients rounded in the safe direction, proven objective
bound; weaker in practice: 1243 vs 1136 on dev seed 0 at 60-120 s).

Variables. x[col, b] = number of jobs of column col (task i, type vector c, realisation, items k, core duration d)
that complete in time bucket b = (theta_{b-1}, theta_b] (60 s grid; 30 / 120 s move the seed-0 LP by -0.5 / +0.5 %);
f[t, b, u, v] = units of type t that, among the jobs completing by theta_b, travel from an end node u (the depot or a
task's drop node) to a pick node v.

Constraints (each is implied by any schedule the executor can produce; `certify` maps executed jobs onto them):
  items      a divisible move gets at most n_items items over its jobs; any other task at most one job
  value      a job of col completing in bucket b earns at most k x worth x frac(max(T_lb, theta_{b-1})), where
             T_lb = max(D_c(depot, a), release + A_c(a)) + d is the earliest completion (units start at the depot at
             t = 0; a job starts no earlier than its task's release and its members must first reach a), frac is the
             task's graded value (Task.value_at), nonincreasing
  cum flows  for every type t and breakpoint theta_b, over the jobs completing by theta_b: units starting at v arrive
             from end nodes of those jobs or the depot stock, every job end releases its units once, and the core time
             sum c_t d plus the travel sum f D_t(u, v) fits cap_t theta_b (each unit's counted travel and core lie in
             its own disjoint busy intervals inside [0, theta_b])
  pulse      a job completing in bucket b keeps all its units busy over [t_end - d - A_t(a), t_end], so it is
             running at every breakpoint in [theta_b - d - A_t(a), theta_{b-1}]; at any breakpoint at most cap_t
             units of type t run (needs uncollapsed buckets)
D_t(u, v) = shortest path length over every edge / the speed cap of type t (type_speed: V_OPS, or the smallest wheel
no-load speed; Bm117 0.61 m/s); D_c uses the column's slowest base type; A_t(a) = min over end nodes u of D_t(u, a).
Route feasibility and turns are ignored, which only shortens D.

What the relaxation drops (so the bound is loose by): which unit does which job beyond type counts (synchronisation
of a multi-unit job is only seen through the pulse rows), dock and mount times (frozen bodies are built before
t = 0 for free in the executor, so no positive dock time is valid for every policy), approach-route feasibility, and
travel slower than the speed caps. It keeps the executor's own job durations, items, value grading, feasibility of the
job's body on the loaded leg, and the horizon. For a static mission it is a relaxation of the whole mission; for a
dynamic one (releases > 0) it is a clairvoyant relaxation, valid for every online policy.
"""

import heapq
import math

import numpy as np

from forge.cap import mech
from forge.exec.fleet import BASE_ORDER
from forge.oracle.columns import NB, TYPES, capacity, pareto

SCALE = 100                     # value units per objective unit in CP-SAT (coefficients rounded up: still a bound)


def distances(world):
    """All-pairs shortest path length (m) over every edge."""
    n = len(world.xy)
    adj = world.adj()
    D = np.full((n, n), math.inf)
    for s in range(n):
        dist = {s: 0.0}
        pq = [(0.0, s)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, k, _ in adj[u]:
                nd = d + world.edges[k].length
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
        for v, d in dist.items():
            D[s, v] = d
    return D


def grid(H, step):
    th = list(np.arange(0.0, H, step)) + [H]
    return [float(x) for x in th]


def frac(task, t):
    return task.value_at(t) / task.worth if task.worth > 0 else 0.0


def type_speed(key):
    """Speed cap of any body that contains a base of this type: mech.speed clips at the smallest wheel no-load speed
    r w_nl over the driving wheels, and at V_OPS (coalitions move at FORM_SPEED <= 1 of that)."""
    from forge.cap.body import Body
    return min([mech.V_OPS] + [w.radius * m.w_nl for m, w, _ in mech._wheels(Body({(0, 0): key}))])


def col_speed(comp):
    return min(type_speed(k) for k, n in zip(BASE_ORDER, comp[:NB]) if n > 0)


def build(world, cols, step=60.0, prune=True, collapse=False):
    """Column-bucket entries for the relaxation. Returns a dict with everything the solvers need.
    Travel lower bounds per type: a unit of base type t never moves faster than type_speed(t) (it is in some body
    containing it); attachments ride on unknown hosts and get V_OPS."""
    H = world.horizon
    Lm = distances(world)
    D = Lm / mech.V_OPS
    ends = sorted({world.depot} | {t.b for t in world.tasks})
    starts = sorted({t.a for t in world.tasks})
    Dt = [Lm / type_speed(k) for k in BASE_ORDER] + [D] * (len(TYPES) - NB)
    At = [{v: min(Dt[ti][u, v] for u in ends) for v in starts} for ti in range(len(TYPES))]
    th = grid(H, step)
    entries = []                # (task id, col, bucket index b >= 1, value, T_lb)
    for t in world.tasks:
        cs = pareto(cols.get(t.id, [])) if prune else cols.get(t.id, [])
        full_until = t.release + t.deadline
        zero_at = full_until + t.grace
        for col in cs:
            Dc = Lm / col_speed(col['comp'])
            T = max(Dc[world.depot, t.a], t.release + min(Dc[u, t.a] for u in ends)) + col['d']
            if T > H + 1e-9 or T >= zero_at:
                continue
            b0 = next(b for b in range(1, len(th)) if th[b] >= T - 1e-9)
            # collapse=True: full-value buckets merge into the last one (same value, capacity in fewer rows); off by
            # default because the pulse rows need the completion bucket to place the job's busy interval
            bD = max(b0, max([b for b in range(1, len(th)) if th[b - 1] <= max(full_until, T)] or [b0])) \
                if collapse else b0
            for b in range(bD, len(th)):
                v = col['k'] * t.worth * frac(t, max(T, th[b - 1]))
                if v <= 0:
                    break
                entries.append((t.id, col, b, v, T))
    return dict(world=world, D=D, Dt=Dt, At=At, L=Lm, ends=ends, starts=starts, th=th, entries=entries,
                cap=capacity(world), collapse=collapse)


def solve_cpsat(m, time_limit=60.0, workers=4, flows=True, log=False):
    """CP-SAT on the relaxation. Returns dict(bound, incumbent, status, n_vars, secs). `bound` is CP-SAT's proven
    objective bound (value units), valid even if the solve stops at the time limit."""
    from ortools.sat.python import cp_model
    import time
    w, th, cap = m['world'], m['th'], m['cap']
    tasks = {t.id: t for t in w.tasks}
    md = cp_model.CpModel()
    x = []
    for (tid, col, b, v, T) in m['entries']:
        t = tasks[tid]
        ub = 1 if not (t.kind == 'move' and t.divisible) else t.n_items // col['k']
        x.append(md.NewIntVar(0, ub, ''))
    # items
    by_task = {}
    for var, e in zip(x, m['entries']):
        by_task.setdefault(e[0], []).append((var, e))
    for tid, lst in by_task.items():
        t = tasks[tid]
        if t.kind == 'move' and t.divisible:
            md.Add(sum(e[1]['k'] * var for var, e in lst) <= t.n_items)
        else:
            md.Add(sum(var for var, _ in lst) <= 1)
    # capacity per type and breakpoint
    for ti in range(len(TYPES)):
        if cap[ti] == 0:
            continue
        for bb in range(1, len(th)):
            terms = [(int(math.floor(e[1]['comp'][ti] * (e[1]['d'] + m['At'][ti][tasks[e[0]].a]))), var)
                     for var, e in zip(x, m['entries']) if e[2] <= bb and e[1]['comp'][ti] > 0]
            if terms:
                md.Add(sum(c * v for c, v in terms) <= int(math.ceil(cap[ti] * th[bb])))
    # flows
    if flows:
        for ti in range(len(TYPES)):
            if cap[ti] == 0:
                continue
            D = m['Dt'][ti]
            f = {(u, v): md.NewIntVar(0, 10 ** 6, '') for u in m['ends'] for v in m['starts']}
            for v in m['starts']:
                md.Add(sum(f[u, v] for u in m['ends'])
                       == sum(e[1]['comp'][ti] * var for var, e in zip(x, m['entries']) if tasks[e[0]].a == v))
            for u in m['ends']:
                md.Add(sum(f[u, v] for v in m['starts'])
                       <= sum(e[1]['comp'][ti] * var for var, e in zip(x, m['entries']) if tasks[e[0]].b == u)
                       + (cap[ti] if u == w.depot else 0))
            md.Add(sum(int(math.floor(e[1]['comp'][ti] * e[1]['d'])) * var for var, e in zip(x, m['entries'])
                       if e[1]['comp'][ti] > 0)
                   + sum(int(math.floor(D[u, v])) * f[u, v] for (u, v) in f if u != v)
                   <= int(math.ceil(cap[ti] * w.horizon)))
    md.Maximize(sum(int(math.ceil(e[3] * SCALE)) * var for var, e in zip(x, m['entries'])))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    s.parameters.num_workers = workers
    s.parameters.log_search_progress = log
    t0 = time.time()
    st = s.Solve(md)
    out = dict(status=s.StatusName(st), n_vars=len(x), secs=round(time.time() - t0, 1))
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out['bound'] = s.BestObjectiveBound() / SCALE
        out['incumbent'] = s.ObjectiveValue() / SCALE
        out['plan'] = [(m['entries'][i][0], m['entries'][i][1]['comp'], m['entries'][i][1]['kind'],
                        m['entries'][i][1]['k'], m['entries'][i][2], int(s.Value(var)))
                       for i, var in enumerate(x) if s.Value(var) > 0]
    else:
        out['bound'] = s.BestObjectiveBound() / SCALE
        out['incumbent'] = None
    return out


def trivial_bound(world, cols):
    """Per-task ceiling: each task alone at its earliest completion (no capacity at all)."""
    Lm = distances(world)
    ends = sorted({world.depot} | {t.b for t in world.tasks})
    tot = 0.0
    for t in world.tasks:
        best = 0.0
        n_items = t.n_items if t.kind == 'move' and t.divisible else 1
        for col in cols.get(t.id, []):
            Dc = Lm / col_speed(col['comp'])
            T = max(Dc[world.depot, t.a], t.release + min(Dc[u, t.a] for u in ends)) + col['d']
            if T <= world.horizon:
                best = max(best, t.worth * frac(t, T))
        tot += best * n_items
    return tot


# ------------------------------------------------------------------------------------------------ HiGHS (scipy.milp)
def linear_model(m, flows='cum', pulse=True):
    """The relaxation as a sparse MILP: max c x s.t. lo <= A x <= hi, integrality. flows:
      'none'  capacity rows with the approach lower bound A(a) only
      'H'     plus one flow-coupled row per type at the horizon (as solve_cpsat)
      'cum'   cumulative flows per breakpoint: for every theta_b, the units of the jobs completing by theta_b travel
              between those jobs' end and pick nodes (or start from the depot stock), and their core plus travel
              time fits cap_t theta_b (replaces the A(a) rows; each unit's counted travel and core lie in [0, theta_b])
    """
    from scipy.sparse import coo_matrix
    w, th, cap, D = m['world'], m['th'], m['cap'], m['D']          # D (V_OPS) only to list finite pairs
    tasks = {t.id: t for t in w.tasks}
    E = m['entries']
    nx = len(E)
    cols_c, lb, ub, integ = [], [], [], []
    for (tid, col, b, v, T) in E:
        t = tasks[tid]
        cols_c.append(v)
        lb.append(0.0)
        ub.append(1.0 if not (t.kind == 'move' and t.divisible) else float(t.n_items // col['k']))
        integ.append(1)
    rows, cs, vals, lo, hi = [], [], [], [], []
    r = [0]

    def row(entries, l, h):
        for j, a in entries:
            if a != 0:
                rows.append(r[0])
                cs.append(j)
                vals.append(a)
        lo.append(l)
        hi.append(h)
        r[0] += 1
    by_task = {}
    for j, e in enumerate(E):
        by_task.setdefault(e[0], []).append(j)
    for tid, js in by_task.items():
        t = tasks[tid]
        if t.kind == 'move' and t.divisible:
            row([(j, E[j][1]['k']) for j in js], -math.inf, t.n_items)
        else:
            row([(j, 1.0) for j in js], -math.inf, 1.0)
    types = [ti for ti in range(len(TYPES)) if cap[ti] > 0]
    nv = nx

    def newvars(k):
        nonlocal nv
        ids = list(range(nv, nv + k))
        nv += k
        cols_c.extend([0.0] * k)
        lb.extend([0.0] * k)
        ub.extend([math.inf] * k)
        integ.extend([0] * k)
        return ids
    pairs = [(u, v) for u in m['ends'] for v in m['starts'] if math.isfinite(D[u, v])]
    for ti in types:
        if pulse:
            if m.get('collapse'):
                raise ValueError('pulse rows need uncollapsed buckets (build(..., collapse=False))')
            # pulse rows: a job completing in bucket b, (theta_{b-1}, theta_b], keeps all its units busy over
            # [t_end - d - A_t(a), t_end], so it is surely running at every breakpoint theta_j with
            # theta_b - d - A_t(a) <= theta_j <= theta_{b-1}; at any instant at most cap_t units of type t run
            act = {}
            for j in range(nx):
                e = E[j]
                c = e[1]['comp'][ti]
                if not c:
                    continue
                busy = e[1]['d'] + m['At'][ti][tasks[e[0]].a]
                for jj in range(e[2] - 1, 0, -1):
                    if th[jj] < th[e[2]] - busy - 1e-9:
                        break
                    act.setdefault(jj, []).append((j, c))
            for jj, lst in act.items():
                row(lst, -math.inf, float(cap[ti]))
        if flows != 'cum':
            for bb in range(1, len(th)):
                row([(j, E[j][1]['comp'][ti] * (E[j][1]['d'] + m['At'][ti][tasks[E[j][0]].a]))
                     for j in range(nx) if E[j][2] <= bb], -math.inf, cap[ti] * th[bb])
        bbs = range(1, len(th)) if flows == 'cum' else ([len(th) - 1] if flows == 'H' else [])
        for bb in bbs:
            f = dict(zip(pairs, newvars(len(pairs))))
            sel = [j for j in range(nx) if E[j][2] <= bb and E[j][1]['comp'][ti] > 0]
            for v in m['starts']:
                row([(f[p], 1.0) for p in pairs if p[1] == v]
                    + [(j, -E[j][1]['comp'][ti]) for j in sel if tasks[E[j][0]].a == v], 0.0, 0.0)
            for u in m['ends']:
                row([(f[p], 1.0) for p in pairs if p[0] == u]
                    + [(j, -E[j][1]['comp'][ti]) for j in sel if tasks[E[j][0]].b == u],
                    -math.inf, float(cap[ti]) if u == w.depot else 0.0)
            row([(j, E[j][1]['comp'][ti] * E[j][1]['d']) for j in sel]
                + [(f[p], m['Dt'][ti][p]) for p in pairs if p[0] != p[1]], -math.inf, cap[ti] * th[bb])
    A = coo_matrix((vals, (rows, cs)), shape=(r[0], nv)).tocsr()
    return dict(c=np.array(cols_c), A=A, lo=np.array(lo), hi=np.array(hi), lb=np.array(lb), ub=np.array(ub),
                integ=np.array(integ), nx=nx)


def solve_highs(m, flows='cum', time_limit=120.0, lp=False, pulse=True):
    """HiGHS on the relaxation: the LP optimum first (always a valid upper bound), then (lp=False) the MILP with a time
    limit, whose dual bound is also valid. `bound` = the smaller of the two; `incumbent` = the MILP's best integer
    relaxation solution (None if it found none); `x` = its column-bucket vector (else None)."""
    import time
    from scipy.optimize import Bounds, LinearConstraint, milp
    L = linear_model(m, flows, pulse)
    cons, bnds = LinearConstraint(L['A'], L['lo'], L['hi']), Bounds(L['lb'], L['ub'])
    t0 = time.time()
    r_lp = milp(-L['c'], constraints=cons, bounds=bnds, integrality=np.zeros_like(L['integ']),
                options=dict(time_limit=max(time_limit, 600.0), disp=False))
    lp_bound = -r_lp.fun if r_lp.status == 0 else math.inf
    out = dict(status=f'lp:{r_lp.status}', n_vars=L['A'].shape[1], n_rows=L['A'].shape[0], lp_bound=lp_bound,
               bound=lp_bound, incumbent=None, x=None)
    if not lp:
        res = milp(-L['c'], constraints=cons, bounds=bnds, integrality=L['integ'],
                   options=dict(time_limit=time_limit, disp=False, mip_rel_gap=1e-4))
        db = getattr(res, 'mip_dual_bound', None)
        mip_bound = -db if db is not None and np.isfinite(db) else math.inf
        out['status'] += f';mip:{res.status}'
        out['mip_bound'] = mip_bound
        out['bound'] = min(lp_bound, mip_bound)
        if res.x is not None:
            out['incumbent'] = -res.fun
            out['x'] = res.x[:L['nx']]
    out['secs'] = round(time.time() - t0, 1)
    if out['x'] is not None:
        x = out['x']
        out['plan'] = [(m['entries'][j][0], m['entries'][j][1]['comp'], m['entries'][j][1]['kind'],
                        m['entries'][j][1]['k'], m['entries'][j][2], round(float(x[j]), 3))
                       for j in range(L['nx']) if x[j] > 1e-6]
    return out
