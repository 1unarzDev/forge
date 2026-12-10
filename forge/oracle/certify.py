"""Recorder and certificate: every job a method executes is mapped onto a column of the relaxation, which proves
method value <= mapped objective <= relaxation optimum <= reported bound (forge.oracle.bound), and every job a method
commits at t = 0 onto an option of the single-stage DP.

A job J of task i (commit time t, end t_end, items k, units with attachments, each unit coming from its previous end
node p_u) maps onto a column col of task i with comp(col) <= comp(J) componentwise, k(col) = k and
d(col) <= t_end - t - max_u D(p_u, a_i). Then T_lb(col) <= t_end, the column's bucket value is >= the job's value, and
the mapped solution satisfies the capacity and flow constraints (each counted unit's travel and core lie inside its
own disjoint busy intervals). A job without such a column is a certificate violation: either the column table missed
a realisation (e.g. ballast attachments) or the executor did something the relaxation does not model.
"""

import math

from forge.exec.fleet import Fleet
from forge.oracle.columns import TYPES, comp_of, pareto


def record(fleet):
    """Make `fleet` record its committed jobs (fleet.rec) without touching clones (rollout / ALNS / auction
    clones are other objects, and most reassign __class__)."""
    base = type(fleet)

    def commit(self, job, t):
        if self is fleet:
            if job.kind == 'coalition':
                uids = [u for g in job.groups for u in g]
            else:
                uids = list(job.split_extra)
            where = {u: self.bodies[b].node for b in job.members for u in self.bodies[b].units}
            units = []
            for uid in uids:
                u = self.units[uid]
                att = list(u.att) + ([job.mounts[uid]] if uid in job.mounts else [])
                units.append(type(u)(uid, u.key, att))
            entry = dict(task=job.task, t=t, kind=job.kind, comp=comp_of(units), prev=[where.get(u) for u in uids],
                         keys=[u.key.split('~')[0] for u in units])
            base.commit(self, job, t)
            entry.update(t_end=job.t_end, items=job.items, value=job.value)
            self.rec.append(entry)
        else:
            base.commit(self, job, t)
    fleet.rec = []
    fleet.__class__ = type('Rec' + base.__name__, (base,), {'commit': commit})
    return fleet


def certify(model, cols, rec, tol=1e-6):
    """Map recorded jobs onto relaxation entries. Returns dict(mapped (objective of the mapped solution), value
    (method's recorded value), violations [..], cap_ok)."""
    from forge.exec.fleet import BASE_ORDER
    w, Dt, At, th = model['world'], model['Dt'], model['At'], model['th']
    tasks = {t.id: t for t in w.tasks}
    pr = {tid: pareto(cs) for tid, cs in cols.items()}
    ent = {}
    for e in model['entries']:
        ent.setdefault((e[0], id(e[1])), []).append(e)
    mapped, value, viol = 0.0, 0.0, []
    usage = {}                                         # (type, bucket) -> unit-seconds
    for r in rec:
        t = tasks[r['task']]
        value += r['value']
        if r['value'] <= 0:
            continue
        travel = max((Dt[BASE_ORDER.index(k)][p, t.a] for p, k in zip(r['prev'], r['keys']) if p is not None),
                     default=0.0)
        budget = r['t_end'] - r['t'] - travel
        best = None
        for col in pr.get(t.id, []):
            if col['k'] != r['items'] or col['d'] > budget + tol:
                continue
            if any(a > b for a, b in zip(col['comp'], r['comp'])):
                continue
            es = [e for e in ent.get((t.id, id(col)), []) if th[e[2]] >= r['t_end'] - tol]
            if not es:
                continue
            e = min(es, key=lambda e: e[2])
            if best is None or e[3] > best[3]:
                best = e
        if best is None:
            viol.append(dict(task=t.id, kind=t.kind, job=r['kind'], comp=r['comp'], items=r['items'],
                             core=round(budget, 2), t=r['t'], t_end=r['t_end'], value=r['value']))
            continue
        if best[3] < r['value'] - 1e-6:
            viol.append(dict(task=t.id, why='value', entry=best[3], value=r['value']))
        mapped += best[3]
        col = best[1]
        for ti in range(len(TYPES)):
            if col['comp'][ti]:
                usage[(ti, best[2])] = usage.get((ti, best[2]), 0.0) + col['comp'][ti] * (col['d'] + At[ti][t.a])
    cap = model['cap']
    cap_ok = True
    for ti in range(len(TYPES)):
        acc = 0.0
        for b in range(1, len(th)):
            acc += usage.get((ti, b), 0.0)
            if acc > cap[ti] * th[b] + 1e-6:
                cap_ok = False
    return dict(mapped=mapped, value=value, violations=viol, cap_ok=cap_ok)


def first_wave(rec, t0=0.0):
    return sum(r['value'] for r in rec if abs(r['t'] - t0) < 1e-9)


def dp_options(world, cols, t=0.0, L=None):
    """Single-stage options at time t with every agent at the depot: a column's job ends no earlier than
    t + L(depot, a) / v + d (no dock or mount time, travel along the shortest path at the speed cap v of the
    column's slowest base type), so its utility is an upper
    bound on the executor's value of any job of that composition committed at t (frozen or split-merge)."""
    from forge.oracle.bound import col_speed, distances
    if L is None:
        L = distances(world)
    opts = {}
    for tk in world.tasks:
        if tk.release > t:
            continue
        div = tk.kind == 'move' and tk.divisible
        groups = {}
        for col in pareto(cols.get(tk.id, [])):
            te = t + L[world.depot, tk.a] / col_speed(col['comp']) + col['d']
            if te > world.horizon:
                continue
            v = tk.value_at(te) * col['k']
            if v <= 0:
                continue
            tab = groups.setdefault((col['comp'], col['kind']), {})
            tab[col['k']] = max(tab.get(col['k'], 0.0), v)
        cl = [(c, kind, tab) for (c, kind), tab in groups.items()]
        if not div:
            cl = [(c, kind, {1: tab[1]}) for c, kind, tab in cl if 1 in tab]
        opts[tk.id] = dict(div=div, n_items=tk.n_items if div else 1, cols=cl)
    return opts
