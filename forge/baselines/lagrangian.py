"""Minimal joint baseline (D0048 item 6): textbook Lagrangian prices on module types.

    repeat:  price     lambda_t >= 0 on every module type (the core's price stands for the robot count)
             design    every task takes its best body at these prices: argmax_j  v_j - lambda . bill_j
             allocate  exact concurrent allocation (alloc.solve_static) over the bodies designed so far
             update    lambda <- max(0, lambda + step * (parts the designs ask for - stock)),  Polyak step

Nothing else: no exchange neighbourhood, no beam, no master LP duals, no learned model (those are the study's own
priced search, forge.methods.n1s, and the companion pricing study).  The design step is the exact priced best
response over the enumerated library: it is computed on the task's full-bill frontier, which holds a maximiser for
every non-negative price vector (forge.analytic.frontier: exact for any objective non-increasing in time and in
every part count).  The first iterate (lambda = 0) is design-then-allocate.

Accounting, as in the study's metered comparisons: a body counts as evaluated the first time the design step returns
it for a task (one true label per new body per task); looking up the priced argmax is a model query and is free."""
from __future__ import annotations
import numpy as np
from forge.analytic.params import TYPES, TI, P3
from forge.analytic.alloc import attach_cost, solve_static, tie_key, TIE, column_value, take

CORE = TI['core']


def run(tasks, inv, R, P=P3, iters=60, patience=3, det_time=None, keep=None):
    """tasks: alloc.fit column tables (each task's body library).  Returns a list of dict(it, bodies, primal, dual,
    new, live): cumulative distinct bodies evaluated, best feasible mission value so far, best dual bound so far, and
    the number of tasks with at least one column (only those get a body, so iterate 0 evaluates exactly `live`
    bodies; a per-task budget is per live task, else '1 per task' admits later iterates when some task is unsolvable).
    keep: a dict, filled with 'plan' = [(task, column)] of the best primal allocation and 'evaluated' = {task: [column]}
    (column indices into tasks[task])."""
    att = attach_cost(P)
    stock = np.asarray(inv, float).copy(); stock[CORE] = R
    live = [k for k, c in enumerate(tasks) if len(c['t'])]
    B = {k: tasks[k]['bill'].astype(float) for k in live}
    v = {k: column_value(tasks[k]) - B[k] @ att for k in live}
    tie = {k: TIE * tie_key(tasks[k]) for k in live}
    lam = np.zeros(len(TYPES)); theta = 1.0; stall = 0
    seen = {k: [] for k in live}
    primal, dual, bodies, traj, best_plan = 0.0, float('inf'), 0, [], []
    for it in range(iters):
        g = -stock.copy(); d = float(lam @ stock); new = 0
        for k in live:
            rc = v[k] - B[k] @ lam
            j = int(np.argmax(rc - tie[k]))
            if j not in seen[k]:
                seen[k].append(j); new += 1
            if rc[j] > 0:
                d += float(rc[j]); g += B[k][j]
        bodies += new
        if d < dual - 1e-9:
            dual, stall = d, 0
        else:
            stall += 1
        if new:
            lib = [take(c, np.array(seen.get(k, []), int)) for k, c in enumerate(tasks)]
            sol = solve_static(lib, inv, R, P, det_time=det_time)
            if sol['value'] > primal or not best_plan:
                best_plan = [(k, seen[k][j]) for (_, _, k, j) in sol['plan']]
            primal = max(primal, sol['value'])
        traj.append(dict(it=it, bodies=bodies, primal=primal, dual=dual, new=new, live=len(live)))
        gg = float(g @ g)
        if dual - primal <= 1e-6 * max(1.0, abs(dual)) or gg == 0.0:
            break
        if stall >= patience:
            theta, stall = theta / 2, 0
        lam = np.maximum(0.0, lam + theta * (d - primal) / gg * g)
    if keep is not None:
        keep.update(plan=best_plan, evaluated={k: list(v) for k, v in seen.items()})
    return traj


def share_at(traj, v_opt, budgets):
    """Share of the optimum reached within each budget of evaluated bodies."""
    out = []
    for b in budgets:
        ok = [r['primal'] for r in traj if r['bodies'] <= b]
        out.append((max(ok) if ok else 0.0) / v_opt if v_opt > 0 else float('nan'))
    return out
