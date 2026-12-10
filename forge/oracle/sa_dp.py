"""Service & Adams (JAAMAS 22:225-248, 2011, s5) type dynamic program for the single-stage coalition problem.

Problem (the one every planner here faces at a decision epoch, frozen bodies): a set of agents of j types (base
types and attachments, forge.oracle.columns.TYPES) and a set of open tasks; choose disjoint coalitions, each serving
one task, to maximise the summed executor value. Agents of one type are interchangeable, so a coalition is its type
vector c and the DP runs over remaining type vectors r <= cap: V_i(r) = max(V_{i+1}(r), max_{c <= r} u_i(c) +
V_{i+1}(r - c)). With |R| = prod(cap_t + 1) <= (n/j + 1)^j this is polynomial in n for fixed j (Service & Adams'
result; here |R| = 540-1728 at 8 bases).

Extension for divisible moves (totes): the executor can send several coalitions to one task, each taking
k = min(items left, totes it carries); the task's stage keeps the items left q in its state and repeats.

`options` format: {task: {'div': bool, 'n_items': int, 'cols': [(comp, kind, kcap_table)]}} where kcap_table maps
an item count k to the job value carrying k items (a non-divisible task has the single entry k = 1).
"""

import itertools


def _sub(r, c):
    return tuple(a - b for a, b in zip(r, c))


def _le(c, r):
    return all(a <= b for a, b in zip(c, r))


def single_stage(options, cap):
    """Exact optimum. Returns (value, plan = [(task, comp, kind, k, value)]); stage back-pointers are kept for the
    argmax."""
    hist = []
    states = {tuple(cap): 0.0}
    for tid, opt in options.items():
        cols = opt['cols']
        tab_stage = {}
        if not opt['div']:
            new = dict(states)
            back = {}
            for r, v in states.items():
                for comp, kind, tab in cols:
                    if _le(comp, r):
                        nr, nv = _sub(r, comp), v + tab[1]
                        if nv > new.get(nr, -1.0) + 1e-12:
                            new[nr] = nv
                            back[nr] = [(r, (tid, comp, kind, 1, tab[1]))]
            hist.append(back)
            states = new
        else:
            q0 = opt['n_items']
            cur = {(r, q0): v for r, v in states.items()}
            back_q = {}
            frontier = dict(cur)
            while frontier:
                nxt = {}
                for (r, q), v in frontier.items():
                    if q <= 0:
                        continue
                    for comp, kind, tab in cols:
                        if not _le(comp, r):
                            continue
                        k = min(q, max(tab))
                        if k not in tab:
                            continue
                        key, nv = (_sub(r, comp), q - k), v + tab[k]
                        if nv > max(cur.get(key, -1.0), nxt.get(key, -1.0)) + 1e-12:
                            nxt[key] = nv
                            back_q[key] = ((r, q), (tid, comp, kind, k, tab[k]))
                for key, nv in nxt.items():
                    cur[key] = nv
                frontier = nxt
            new, back = {}, {}
            for (r, q), v in cur.items():
                if v > new.get(r, -1.0) + 1e-12:
                    new[r] = v
                    chain, st = [], (r, q)
                    while st in back_q:
                        prev, step = back_q[st]
                        chain.append(step)
                        st = prev
                    back[r] = [(st[0], s) for s in chain]
            hist.append(back)
            states = new
    r = max(states, key=lambda x: states[x])
    best = states[r]
    plan = []
    for back in reversed(hist):
        if r in back and back[r]:
            steps = back[r]
            plan += [s for _, s in steps]
            r = steps[0][0]
    return best, plan


def brute_force(options, cap, max_coal=2):
    """Agent-level enumeration for tests: every agent gets a label (idle or a coalition slot of a task; divisible
    tasks have up to max_coal slots, every slot order tried for the item count)."""
    agents = [t for t, m in enumerate(cap) for _ in range(m)]
    slots = []
    for tid, opt in options.items():
        for j in range(max_coal if opt['div'] else 1):
            slots.append((tid, j))
    lookup = {}
    for tid, opt in options.items():
        for comp, kind, tab in opt['cols']:
            d = lookup.setdefault((tid, tuple(comp)), {})
            for k, v in tab.items():
                d.setdefault(kind, {})[k] = v
    best = 0.0
    for lab in itertools.product(range(len(slots) + 1), repeat=len(agents)):
        comps = {}
        for a, l in zip(agents, lab):
            if l:
                c = comps.setdefault(slots[l - 1], [0] * len(cap))
                c[a] += 1
        total, ok = 0.0, True
        by_task = {}
        for (tid, j), c in comps.items():
            by_task.setdefault(tid, []).append(tuple(c))
        for tid, cs in by_task.items():
            opt = options[tid]
            tabs = [lookup.get((tid, c)) for c in cs]
            if any(t is None for t in tabs):
                ok = False
                break
            if not opt['div']:
                total += max(tab[1] for tab in tabs[0].values())
                continue
            bt = -1.0
            for perm in itertools.permutations(range(len(cs))):
                # each coalition picks its realisation (kind); items flow in slot order
                for kinds in itertools.product(*[list(tabs[i].items()) for i in perm]):
                    q, v, good = opt['n_items'], 0.0, True
                    for kind, tab in kinds:
                        if q <= 0:
                            good = False
                            break
                        k = min(q, max(tab))
                        if k not in tab:
                            good = False
                            break
                        v += tab[k]
                        q -= k
                    if good:
                        bt = max(bt, v)
            if bt < 0:
                ok = False
                break
            total += bt
        if ok:
            best = max(best, total)
    return best
