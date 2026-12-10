"""Fleet allocation over per-task column tables: exact MIP (CP-SAT), baselines, and the sequential-reuse model.

A column is (bill of materials, execution time, value).  Mission value (seconds):
    V = sum over served tasks of the served column's value v  -  reconfiguration time,
where v = column_value(c) is supplied by the mission model that built the column tables (key 'v', one entry per
column).  The planner holds no value constant of its own (the old fixed per-task worth PEN = 600 s, which made the
value near-binary, is gone; a caller that wants a time-dependent value puts the time into v).
with reconfiguration charged per module moved: detach 5 s; attach 10 s (drive-dock class: base parts) or 31 s
(arm-dock class: appendage parts and tools) -- P3 s4.2.  Every robot starts as a bare core (the seed) and the rest
of the stock starts in the rack, so the first build is charged too.

Model (R robots = cores, S stages):  x[r,s,k,c]=1 if robot r runs column c of task k at stage s; n[r,s,type] is
what robot r holds during stage s (free when idle, so parts may be kept on an idle robot); stock constraint
sum_r n[r,s,.] <= inventory per stage; transition cost from |n[r,s]-n[r,s-1]|.  S=1 is the concurrent-only slice.
"""
from __future__ import annotations
import itertools
import numpy as np
from .params import TYPES, TI, BASE_PARTS, P3, pad_bill
from .frontier import scarce_frontier

CORE = TI['core']
SCALE = 10       # CP-SAT integer scaling of seconds


def attach_cost(P=P3):
    return np.array([0.0 if t == 'core' else P.T_DRIVE_DOCK if t in BASE_PARTS else P.T_ARM_ATTACH for t in TYPES])


def column_value(c):
    """Value of serving task c with each of its columns (before build / transition charges): c['v'], one entry per
    column (a scalar broadcasts).  The mission model that builds the column tables supplies it; there is no default."""
    if 'v' not in c:
        if not len(c['t']):
            return np.zeros(0)
        raise KeyError("column table has no value 'v' (one entry per column); the mission model must supply it")
    return np.broadcast_to(np.asarray(c['v'], float), np.shape(c['t'])).astype(float)


def take(c, k, **extra):
    """Columns k of table c: every per-column array of c (bill, t, v, a, b, ...) indexed by k, plus `extra`."""
    n = len(c['t'])
    out = {}
    for f, x in c.items():
        if f == 'idx':
            continue
        x = np.asarray(x) if not np.isscalar(x) else x
        out[f] = x[k] if (not np.isscalar(x) and x.ndim and len(x) == n) else x
    out.update(extra)
    return out


def fit(cols, inv):
    """Restrict a column table to the bodies that fit the inventory on their own.  A table stored before a module
    type was added to the grammar (the winch column, A1) is completed with zero columns."""
    bill = pad_bill(cols['bill'])
    k = np.flatnonzero((bill <= inv[None, :]).all(1))
    return take(dict(cols, bill=bill), k, idx=k)


# ----------------------------------------------------------------------------------------------- column policies
def standalone_value(cols, P=P3, build=True):
    v = column_value(cols)
    if build:
        v = v - cols['bill'].astype(float) @ attach_cost(P)
    return v


TIE = 1e-4


def _scarce(scarce):
    """Type indices counted as scarce: `scarce` (names or indices) or, by default, every non-core type.  No fixed
    scarce list is assumed (the quarantined params.SCARCE is gone); a caller that has one passes it."""
    if scarce is None:
        return [i for i in range(len(TYPES)) if i != CORE]
    return [TI[t] if isinstance(t, str) else int(t) for t in scarce]


def tie_key(cols, scarce=None):
    """Ties in value are broken toward fewer scarce units, then fewer parts (the designer is not made to hoard)."""
    b = cols['bill']
    return b[:, _scarce(scarce)].sum(1) + 1e-3 * b.sum(1)


def lib_all(cols, P=P3):
    return np.arange(len(cols['t']))


def lib_best(cols, P=P3):
    """Decoupled design: the single standalone-best body (build charge included)."""
    v = standalone_value(cols, P)
    if not len(v):
        return np.zeros(0, int)
    return np.array([int(np.argmax(v - TIE * tie_key(cols)))])


def lib_scarce_frontier(cols, P=P3, scarce=None):
    """Price-blind frontier library: bodies not dominated in (standalone value, scarce-part use)."""
    return scarce_frontier(cols['bill'], standalone_value(cols, P), _scarce(scarce))


def lib_frugal(cols, P=P3, tol=0.05, scarce=None):
    """Frugal-then-pack: the body with the fewest scarce units within tol of the standalone-best value."""
    v = standalone_value(cols, P)
    if not len(v):
        return np.zeros(0, int)
    ok = np.flatnonzero(v >= v.max() - tol * abs(v.max()))
    sc = cols['bill'][ok][:, _scarce(scarce)].sum(1)
    j = ok[np.lexsort((-v[ok], sc))[0]]
    return np.array([int(j)])


# ----------------------------------------------------------------------------------------------- plan evaluation
def plan_value(tasks, plan, inv, R, S, P=P3, check=True):
    """plan: list of (robot, stage, task, column index into tasks[task]) -> (value, served, reconfig seconds).
    Idle robots keep what they held unless the stock constraint forces a release (released at no detach saving)."""
    att = attach_cost(P); det = P.T_DETACH
    nT = len(TYPES)
    hold = np.zeros((R, nT), int); hold[:, CORE] = 1
    by_stage = {s: [] for s in range(S)}
    for r, s, k, c in plan:
        by_stage[s].append((r, k, c))
    val = 0.0; rec = 0.0
    vals = [column_value(c) if len(c['t']) else None for c in tasks]
    for s in range(S):
        new = hold.copy(); busy = set()
        for r, k, c in by_stage[s]:
            new[r] = tasks[k]['bill'][c]; busy.add(r)
            val += float(vals[k][c])
        over = new.sum(0) - inv
        for t in np.flatnonzero(over > 0):
            for r in range(R):
                if r in busy or t == CORE:
                    continue
                d = min(new[r, t], over[t]); new[r, t] -= d; over[t] -= d
            if check and over[t] > 0:
                raise ValueError('plan exceeds stock')
        diff = new - hold
        rec += (np.clip(diff, 0, None) @ att).sum() + det * np.clip(-diff, 0, None)[:, [i for i in range(nT) if i != CORE]].sum()
        hold = new
    return val - rec, len(plan), rec


# ----------------------------------------------------------------------------------------------- greedy
def greedy(tasks, inv, R, S, P=P3, myopic=False, order=None):
    """Best robot per task in arrival order.  Stage by stage each free robot takes the next unserved task and the
    column of highest standalone value that fits the stock not claimed by robots already assigned in this stage
    (other robots' idle parts are raided).  myopic=True subtracts the robot's own reconfiguration time instead of
    the from-scratch build charge."""
    att = attach_cost(P); det = P.T_DETACH
    K = len(tasks); order = list(range(K)) if order is None else list(order)
    done = set(); plan = []
    vals = [column_value(c) if len(c['t']) else None for c in tasks]
    hold = np.zeros((R, len(TYPES)), int); hold[:, CORE] = 1
    for s in range(S):
        used = np.zeros(len(TYPES), int); busy = {}
        for r in range(R):
            for k in order:
                if k in done:
                    continue
                c = tasks[k]
                if not len(c['t']):
                    continue
                free = inv - used
                ok = (c['bill'] <= free[None, :]).all(1)
                if not ok.any():
                    continue
                if myopic:
                    d = c['bill'].astype(int) - hold[r][None, :]
                    cost = np.clip(d, 0, None) @ att + det * np.clip(-d, 0, None).sum(1)
                else:
                    cost = c['bill'].astype(float) @ att
                v = np.where(ok, vals[k] - cost, -np.inf)
                j = int(np.argmax(v - TIE * tie_key(c)))
                if v[j] <= 0:
                    continue
                plan.append((r, s, k, j)); done.add(k); used += c['bill'][j]; busy[r] = c['bill'][j]
                break
        new = hold.copy()
        for r, b in busy.items():
            new[r] = b
        over = new.sum(0) - inv
        for t in np.flatnonzero(over > 0):
            for r in range(R):
                if r in busy or t == CORE:
                    continue
                d = min(new[r, t], over[t]); new[r, t] -= d; over[t] -= d
        hold = new
    return plan


# ----------------------------------------------------------------------------------------------- exact MIP
def solve_mip(tasks, inv, R, S, P=P3, time_limit=20.0, workers=2, hint=None, carry=False, det_time=None):
    """CP-SAT over the given columns. Returns dict(value, plan, status, bound).
    carry=True lets a working robot hold parts beyond its column's bill at no performance penalty: an optimistic
    relaxation (upper bound) of plans that keep parts mounted through a task.  det_time is CP-SAT's deterministic
    time limit, used so that results do not depend on machine load."""
    from ortools.sat.python import cp_model
    att = attach_cost(P); det = P.T_DETACH
    types = [i for i in range(len(TYPES)) if i != CORE and inv[i] > 0]
    m = cp_model.CpModel()
    x = {}
    vals = [column_value(c) if len(c['t']) else None for c in tasks]
    for k, c in enumerate(tasks):
        for j in range(len(c['t'])):
            for r in range(R):
                for s in range(S):
                    x[r, s, k, j] = m.NewBoolVar('')
    for k, c in enumerate(tasks):
        v = [x[r, s, k, j] for j in range(len(c['t'])) for r in range(R) for s in range(S)]
        if v:
            m.AddAtMostOne(v)       # TODO(REALITY s2): at most one column (one robot) per task; teams need a new model
    obj = []
    n = {}
    for r in range(R):
        for s in range(S):
            here = [(k, j) for k, c in enumerate(tasks) for j in range(len(c['t']))]
            w = sum(x[r, s, k, j] for k, j in here) if here else 0
            if here:
                m.AddAtMostOne([x[r, s, k, j] for k, j in here])
            for k, j in here:
                obj.append(int(round(SCALE * float(vals[k][j]))) * x[r, s, k, j])
            for t in types:
                n[r, s, t] = m.NewIntVar(0, int(inv[t]), '')
                need = sum(int(tasks[k]['bill'][j][t]) * x[r, s, k, j] for k, j in here if tasks[k]['bill'][j][t])
                m.Add(n[r, s, t] >= need)
                if not carry:
                    m.Add(n[r, s, t] <= need + int(inv[t]) * (1 - w))
                if s:                                   # an idle robot never gains parts (no loss of generality)
                    m.Add(n[r, s, t] <= n[r, s - 1, t] + int(inv[t]) * w)
    for s in range(S):
        for t in types:
            m.Add(sum(n[r, s, t] for r in range(R)) <= int(inv[t]))
    for r in range(R):
        for s in range(S):
            for t in types:
                prev = n[r, s - 1, t] if s else 0
                up = m.NewIntVar(0, int(inv[t]), ''); dn = m.NewIntVar(0, int(inv[t]), '')
                m.Add(up - dn == n[r, s, t] - prev)
                obj.append(-int(round(SCALE * att[t])) * up); obj.append(-int(round(SCALE * det)) * dn)
    for r in range(R - 1):          # symmetry: robots are interchangeable; order them by use at stage 0
        a = sum(x[r, 0, k, j] for k, c in enumerate(tasks) for j in range(len(c['t'])))
        b = sum(x[r + 1, 0, k, j] for k, c in enumerate(tasks) for j in range(len(c['t'])))
        m.Add(a >= b)
    m.Maximize(sum(obj))
    if hint is not None:                 # complete hint on the assignment variables
        hs = set(hint)
        for key, var in x.items():
            m.AddHint(var, 1 if key in hs else 0)
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = time_limit
    if det_time:
        sol.parameters.max_deterministic_time = det_time
    sol.parameters.num_workers = workers
    st = sol.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(value=0.0, plan=[], status='none', bound=float('inf'))
    plan = [key for key, var in x.items() if sol.Value(var)]
    return dict(value=sol.ObjectiveValue() / SCALE, plan=plan, status='optimal' if st == cp_model.OPTIMAL else 'feasible',
                bound=sol.BestObjectiveBound() / SCALE)


def solve_static(tasks, inv, R, P=P3, time_limit=60.0, workers=2, det_time=None):
    """Exact concurrent (one-stage) allocation as a multiple-choice multi-dimensional knapsack: robots and units are
    interchangeable, so no robot index is needed.  Plan entries are (robot, 0, task, column)."""
    from ortools.sat.python import cp_model
    att = attach_cost(P)
    types = [i for i in range(len(TYPES)) if i != CORE and inv[i] > 0]
    m = cp_model.CpModel(); x = {}; obj = []
    for k, c in enumerate(tasks):
        v = column_value(c) - c['bill'].astype(float) @ att if len(c['t']) else []
        for j in range(len(c['t'])):
            if v[j] <= 0:
                continue
            x[k, j] = m.NewBoolVar(''); obj.append(int(round(SCALE * v[j])) * x[k, j])
        row = [x[k, j] for j in range(len(c['t'])) if (k, j) in x]
        if row:
            m.AddAtMostOne(row)     # TODO(REALITY s2): at most one column (one robot) per task; teams need a new model
    if not x:
        return dict(value=0.0, plan=[], status='optimal', bound=0.0)
    m.Add(sum(x.values()) <= R)
    for t in types:
        terms = [int(tasks[k]['bill'][j][t]) * var for (k, j), var in x.items() if tasks[k]['bill'][j][t]]
        if terms:
            m.Add(sum(terms) <= int(inv[t]))
    m.Maximize(sum(obj))
    sol = cp_model.CpSolver()
    sol.parameters.max_time_in_seconds = time_limit
    if det_time:
        sol.parameters.max_deterministic_time = det_time
    sol.parameters.num_workers = workers
    st = sol.Solve(m)
    if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(value=0.0, plan=[], status='none', bound=float('inf'))
    chosen = [key for key, var in x.items() if sol.Value(var)]
    return dict(value=sol.ObjectiveValue() / SCALE, plan=[(r, 0, k, j) for r, (k, j) in enumerate(chosen)],
                status='optimal' if st == cp_model.OPTIMAL else 'feasible', bound=sol.BestObjectiveBound() / SCALE)


def restrict(tasks, lib, P=P3):
    out = []
    for c in tasks:
        k = lib(c, P)
        out.append(take(c, k, idx=np.asarray(c.get('idx', np.arange(len(c['t']))))[k]))
    return out


# ----------------------------------------------------------------------------------------------- exact DP, one robot
def solve_dp_single(tasks, inv, S, P=P3):
    """Exact optimum for one robot (R=1): DP over (set of served tasks, current body column).  Independent of the
    MIP; used at the small scale and as a cross-check of solve_mip.  Parts cannot be kept beyond the column's own
    bill here, so the MIP (which may keep idle parts) can only be >= this value when S > number of tasks served."""
    att = attach_cost(P); det = P.T_DETACH
    K = len(tasks)
    nc = [len(c['t']) for c in tasks]
    bills = [c['bill'].astype(float) for c in tasks]
    vals = [column_value(c) if len(c['t']) else None for c in tasks]
    nocore = np.array([i != CORE for i in range(len(TYPES))])
    best = {(frozenset(), None): (0.0, [])}
    answer = (0.0, [])
    for s in range(S):
        new = {}
        for (done, last), (val, plan) in best.items():
            for k in range(K):
                if k in done or nc[k] == 0:
                    continue
                if last is None:
                    cost = bills[k] @ att
                    v = val + vals[k] - cost
                    key = (done | {k}, k)
                    cand = (v, [plan + [(0, s, k, j)] for j in range(nc[k])])
                    cur = new.get(key)
                    if cur is None:
                        new[key] = cand
                    else:
                        better = v > cur[0]
                        new[key] = (np.where(better, v, cur[0]), [p if b else q for p, q, b in zip(cand[1], cur[1], better)])
                else:
                    kl = last
                    v = np.full(nc[k], -np.inf); i = np.zeros(nc[k], int)
                    for c0 in range(0, nc[kl], 128):                             # chunked over previous columns
                        d = bills[k][None, :, :] - bills[kl][c0:c0 + 128, None, :]   # [prev col, new col, type]
                        cost = np.clip(d, 0, None) @ att + det * np.clip(-d, 0, None)[:, :, nocore].sum(2)
                        tot = val[c0:c0 + 128, None] + vals[k][None, :] - cost
                        vv = tot.max(0); better = vv > v
                        i = np.where(better, tot.argmax(0) + c0, i); v = np.where(better, vv, v)
                    key = (done | {k}, k)
                    cand_plans = [plan[i[j]] + [(0, s, k, j)] for j in range(nc[k])]
                    cur = new.get(key)
                    if cur is None:
                        new[key] = (v, cand_plans)
                    else:
                        better = v > cur[0]
                        new[key] = (np.where(better, v, cur[0]), [p if b else q for p, q, b in zip(cand_plans, cur[1], better)])
        for key, (v, plans) in new.items():
            j = int(np.argmax(v))
            if v[j] > answer[0]:
                answer = (float(v[j]), plans[j])
        # staying idle keeps the state; merge with states that acted
        for key, val in best.items():
            if key not in new:
                new[key] = val
            elif key[1] is not None:
                better = val[0] > new[key][0]
                new[key] = (np.where(better, val[0], new[key][0]), [p if b else q for p, q, b in zip(val[1], new[key][1], better)])
        best = new
    return dict(value=answer[0], plan=answer[1], status='optimal', bound=answer[0])
