"""Coalition-utility table from the executor's own job model (Service & Adams 2011 utility u_i(C) over agent types).

Agent types: the four base types (BASE_ORDER) plus the mountable attachments (fleet.MOUNTABLE: lifter, camera, arm,
gripper), which are agents of their own in the type vector because split-merge mounts them from a pool onto any base
(frozen-body policies pre-mount them). A composition c = (n_Bm117, n_Bbig, n_Bm312, n_Bm435, n_lifter, n_camera,
n_arm, n_gripper) with 1..N_MAX bases and each attachment count at most the number of bases (worlds without arms /
grippers have capacity 0 for them, so those entries stay 0).

For a task i and a composition c, `task_columns` evaluates every realisation the executor can form - a latched
'row' or 'block' body (forge.exec.fleet._eval) and, for rigid items, an unlatched two-row coalition with any split
of the bases into the two rows (_coalitions) - on a *ghost* body standing at the pick node at time 0, so the job's
core duration d = t_work + t_go (+ T_FORM for coalitions) comes out of the executor with zero approach and zero
build time. Approach travel is added by the consumers (sa_dp: from the depot; bound: lower bounds).

Same objective as the executor: a job's value is task.value_at(t_end) x items, items = min(remaining, totes the body
carries) for divisible moves, 1 otherwise; the executor's feasibility (cap layer, home invariant, horizon) decides
which columns exist. With the default cache keys the executor caches travel, totes and reach by multiset signature
(fleet.sig_of), so attachment placement and base order matter only for the rigid-carry and coalition support checks;
those are retried over up to PERM_MAX distinct base orders before a column is declared infeasible. With exact keys
(Fleet.EXACT_KEYS, fleet.sig_exact) every arrangement is its own mechanics evaluation; the ghost inherits the
setting and evaluates the canonical arrangement (canon_units). In both cases every executed job is checked against
the columns by the certificate (forge.oracle.certify): an arrangement that beats the column shows up there.
"""

import itertools
import math

from forge.exec.fleet import BASE_ORDER, MOUNTABLE, N_MAX, NEED, BodyS, Fleet, Unit, compose

TYPES = BASE_ORDER + MOUNTABLE
NB = len(BASE_ORDER)
NA = len(MOUNTABLE)
ZA = (0,) * NA                  # no attachments
AI = {a: NB + i for i, a in enumerate(MOUNTABLE)}
PERM_MAX = 8                    # base orders retried when an arrangement-dependent support check fails


def capacity(world):
    inv = world.inventory
    return tuple(int(inv.get(k, 0)) for k in TYPES)


def n_bases(c):
    return sum(c[:NB])


def compositions(cap, n_max=N_MAX):
    """All type vectors c <= cap with 1..n_max bases and each attachment count at most the number of bases."""
    out = []
    for bs in itertools.product(*(range(k + 1) for k in cap[:NB])):
        n = sum(bs)
        if not 1 <= n <= n_max:
            continue
        out += [bs + at for at in itertools.product(*(range(min(k, n) + 1) for k in cap[NB:]))]
    return out


def canon_units(c, order=None):
    """Units of composition c: bases strong-first (BASE_ORDER) unless `order` (a base-key sequence) is given;
    attachments round-robin in MOUNTABLE order from the first unit (lifters first, as the frozen mount convention)."""
    keys = list(order) if order is not None else [k for k, m in zip(BASE_ORDER, c[:NB]) for _ in range(m)]
    n = len(keys)
    att = [[] for _ in range(n)]
    j = 0
    for a, m in zip(MOUNTABLE, c[NB:]):
        for _ in range(m):
            att[j % n].append(a)
            j += 1
    return [Unit(i, k, att[i]) for i, k in enumerate(keys)]


def comp_of(units):
    """Type vector of a list of units (attachments counted from the units' att lists)."""
    c = [0] * len(TYPES)
    for u in units:
        c[BASE_ORDER.index(u.key.split('~')[0])] += 1
        for a in u.att:
            if a in TYPES:
                c[TYPES.index(a)] += 1
    return tuple(c)


def _orders(c, limit=PERM_MAX):
    keys = [k for k, m in zip(BASE_ORDER, c[:NB]) for _ in range(m)]
    seen = set()
    for p in itertools.permutations(keys):
        if p in seen:
            continue
        seen.add(p)
        yield p
        if len(seen) >= limit:
            return


def _fits(body, item):
    """The order-independent footprint part of mech.carry_ok (no retry if the item cannot rest on the deck)."""
    from forge.cap import mech
    p = body.pitch
    xs = [i for i, _ in body.cells]
    ys = [j for _, j in body.cells]
    a, b = sorted(((max(xs) - min(xs) + 1) * p, (max(ys) - min(ys) + 1) * p), reverse=True)
    L, W = sorted((item.length, item.width), reverse=True)
    return L <= a + 2 * mech.OVERHANG and W <= b + 2 * mech.OVERHANG


class Ghost(Fleet):
    """An executor whose only bodies are the ghost bodies being evaluated (expected mode, no faults, no hook)."""

    def __init__(self, world):
        super().__init__(world, 'menu', 0, False, menu=None, memo=False)    # ghost evaluations do not repeat
        self.pool = {a: 0 for a in self.pool}

    def body_job(self, task, units, shape, node, rem):
        self.units = [Unit(i, u.key, list(u.att)) for i, u in enumerate(units)]
        self.bodies = {0: BodyS(0, [u.id for u in self.units], node, 0.0)}
        self.remaining[task.id] = rem
        return self._eval(task, [0], self.units, shape, 0.0, latched=False)

    def coal_job(self, task, ua, ub, node):
        us = ua + ub
        self.units = [Unit(i, u.key, list(u.att)) for i, u in enumerate(us)]
        self.bodies = {0: BodyS(0, list(range(len(ua))), node, 0.0),
                       1: BodyS(1, list(range(len(ua), len(us))), node, 0.0)}
        self.remaining[task.id] = 1
        jobs = self._coalitions(task, [0, 1], 0.0)
        return jobs[0] if jobs else None


def task_compositions(task, cap, n_max=N_MAX):
    """Compositions evaluated for a task: every base vector (1..n_max bases) with the attachments the task needs -
    one camera for an inspection; every lifter count >= 1 and every camera count for a reach (two or more lifters
    allow the two-stage stack; a camera's mass can raise the lift's tip margin, so it is enumerated) - and none
    otherwise. Extra attachments on moves and tows are ballast: they add mass (slower on the speed-torque line, fewer
    totes on wheel ratings), so the attachment-free column dominates them whenever it is feasible; `certify` checks
    this on every executed job. A tow the bare bases cannot pull can become feasible with ballast (more normal force,
    more traction): task_columns adds those attachment variants for every base vector whose bare tow fails."""
    out = []
    for bs in itertools.product(*(range(k + 1) for k in cap[:NB])):
        n = sum(bs)
        if not 1 <= n <= n_max:
            continue
        if task.kind == 'inspect':
            if cap[AI['camera']] >= 1:
                out.append(bs + _att(camera=1))
        elif task.kind == 'reach':                  # a camera's mass can raise a lift's tip margin: enumerate them
            out += [bs + _att(lifter=nl, camera=nc) for nl in range(1, min(cap[AI['lifter']], n) + 1)
                    for nc in range(min(cap[AI['camera']], n) + 1)]
        elif task.kind in ('grasp', 'drag'):        # arms (arm capacity of the body) / grippers (grip force)
            a = NEED[task.kind]
            out += [bs + _att(**{a: m}) for m in range(1, min(cap[AI[a]], n) + 1)]
        else:
            out.append(bs + ZA)
    return out


def _att(**m):
    return tuple(m.get(a, 0) for a in MOUNTABLE)


def task_columns(world, task, ghost=None, n_max=N_MAX, comps=None):
    """Columns of one task: dicts (comp, kind, k, d). d = core duration of the job at the pick node from t = 0
    (t_work + t_go, plus T_FORM for coalitions). A divisible move gets one column per item count k = 1..kmax (kmax =
    the executor's min(n_items, totes the body carries)); for k < kmax, d is the lower bound 2 T_LOAD_TOTE k +
    min(t_go loaded with kmax, t_go empty) (the trip time is monotone in payload mass between the two)."""
    from forge.cap import mech
    from forge.cap.body import Item
    from forge.exec.fleet import T_LOAD_TOTE
    g = ghost or Ghost(world)
    cap = capacity(world)
    comps = comps if comps is not None else task_compositions(task, cap, min(n_max, n_bases(cap)))
    rigid = task.kind == 'move' and not task.divisible
    div = task.kind == 'move' and task.divisible
    n_items = task.n_items if div else 1
    it = Item(task.mass, None, 0.15, task.length, task.width)
    out = []
    seen = set()

    def add(cc, units, shape, job):
        if (cc, shape) in seen:
            return
        seen.add((cc, shape))
        kmax = job.items
        out.append(dict(comp=cc, kind=shape, k=kmax, d=job.t_end))
        if kmax > 1:
            sig = g._sig(units, shape)
            t_empty = g.router.time(compose(units, shape), task.a, task.b, sig)
            t_go = job.t_end - 2 * T_LOAD_TOTE * kmax
            for k in range(1, kmax):
                out.append(dict(comp=cc, kind=shape, k=k, d=2 * T_LOAD_TOTE * k + min(t_go, t_empty), lb=True))

    for c in comps:
        n = n_bases(c)
        for shape in (('row',) if n == 1 else ('row', 'block')):
            units = canon_units(c)
            job = g.body_job(task, units, shape, task.a, n_items)
            if job is None and rigid and n > 1 and _fits(compose(units, shape), it) \
                    and not mech.carry_ok(compose(units, shape), it):
                for order in _orders(c):                    # arrangement-dependent support check: other orders
                    us = canon_units(c, order)
                    if mech.carry_ok(compose(us, shape), it):
                        units = us
                        job = g.body_job(task, units, shape, task.a, n_items)
                        break
            if job is not None:
                add(c, units, shape, job)
                continue
            # ballast: an attachment the task does not use still adds mass - traction for a tow or drag, tip margin
            # for a lift, a carry or an arm (seen: v1 seed 3, an 8-base tow with a lifter and two cameras; frozen
            # world, a single Bm312 reaching 0.68 m with its lifter only because it also carries an arm). When c is
            # infeasible, every vector with more attachments (each <= capacity and <= bases) is tried in order of
            # added count, keeping the feasible ones at the smallest added count and one more; heavier ballast is
            # slower on the speed-torque line, and the certificate checks every executed job against these columns.
            extra = sorted((at for at in itertools.product(*(range(c[NB + i], min(k, n) + 1)
                                                             for i, k in enumerate(cap[NB:])))
                            if at != tuple(c[NB:])), key=sum)
            s_min = None
            for at in extra:
                s_add = sum(at) - sum(c[NB:])
                if s_min is not None and s_add > s_min + 1:
                    break
                cb = c[:NB] + at
                ub = canon_units(cb)
                jb = g.body_job(task, ub, shape, task.a, n_items)
                if jb is not None:
                    add(cb, ub, shape, jb)
                    s_min = s_add if s_min is None else s_min
    if rigid:
        out += coalition_columns(world, task, g, cap)
    return out


def coalition_columns(world, task, g, cap, side_max=4):
    """Unlatched two-row coalitions under a rigid item: every split of a base multiset into two non-empty rows of
    at most side_max bases (rows without attachments: attachments only add member mass for the gap check)."""
    from forge.cap import mech
    from forge.cap.body import Item
    from forge.exec.fleet import coalition_body
    it = Item(task.mass, None, 0.15, task.length, task.width)
    out = []
    nb = n_bases(cap)
    base_vecs = [bs for bs in itertools.product(*(range(k + 1) for k in cap[:NB])) if 1 <= sum(bs) <= side_max]
    seen = set()

    def support_ok(ua, ub):
        cb = coalition_body(ua, ub, it)
        return mech.tip_margin(cb) >= mech.TIP_MARGIN and mech.wheel_load_ok(cb)
    for ca in base_vecs:
        for cb in base_vecs:
            tot = tuple(x + y for x, y in zip(ca, cb))
            if sum(tot) > nb or any(t > k for t, k in zip(tot, cap[:NB])):
                continue
            key = tuple(sorted((ca, cb)))
            if key in seen:
                continue
            seen.add(key)
            ca_, cb_ = ca + ZA, cb + ZA
            ua, ub = canon_units(ca_), canon_units(cb_)
            if not support_ok(ua, ub):
                found = False
                for oa in _orders(ca_, 4):
                    for ob in _orders(cb_, 4):
                        ua, ub = canon_units(ca_, oa), canon_units(cb_, ob)
                        if support_ok(ua, ub):
                            found = True
                            break
                    if found:
                        break
                if not found:
                    continue
            job = g.coal_job(task, ua, ub, task.a)
            if job is None:
                continue
            out.append(dict(comp=tot + ZA, kind='coal', k=1, d=job.t_end, sides=(ca, cb)))
    return out


def pareto(cols, key='d'):
    """Drop columns dominated within the same k: another column with c' <= c componentwise and key' <= key
    (fewer agents of every type, no longer). Lossless for both the DP (free disposal) and the bound."""
    out = []
    by_k = {}
    for col in cols:
        by_k.setdefault(col['k'], []).append(col)
    for k, cs in by_k.items():
        cs = sorted(cs, key=lambda x: (x[key], sum(x['comp'])))
        kept = []
        for col in cs:
            v = col[key]
            if any(all(a <= b for a, b in zip(o['comp'], col['comp'])) and o[key] <= v + 1e-9 for o in kept):
                continue
            kept.append(col)
        out += kept
    return out


def mission_columns(world, n_max=N_MAX, tasks=None):
    """{task id: [columns]} for every task of the world (unpruned)."""
    g = Ghost(world)
    out = {}
    for t in (tasks or world.tasks):
        out[t.id] = task_columns(world, t, g, n_max)
        if g.exact_keys:
            clear_mech_caches(g)
    return out


def clear_mech_caches(g):
    """Drop the executor's mechanics caches (edge seconds per metre, totes, reach, grasp, routes). With exact keys
    every entry is a pure function of its key, so clearing changes no number - it only bounds memory: arrangement-
    exact keys over every composition, ballast variant and unrounded edge terrain grow the caches past 2 GB on one
    frozen-world mission (the shared machine OOM-killed it). Not done with the default rounded keys, whose values
    depend on evaluation history."""
    from forge.exec import fleet
    for d in (fleet.EDGE_CAP, fleet.EDGE_P, fleet.TOTES, fleet.REACH, fleet.GRASP):
        d.clear()
    for d in (g.router.cache, g.router.ecache, g.router.tcache, g.router.pcache, g.router.memo):
        d.clear()
