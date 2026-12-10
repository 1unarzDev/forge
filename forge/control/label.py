"""label(): one (instance, body) under one controller -> a record; plus the gap and ranking helpers of the audit.

Tiers.  Candidates are searched at SEARCH_TIER (T1 rollouts: the simulator is the model).  The label itself is read at
the family's own tier (F11: T2): the best `confirm` candidates of the search are re-run there and the best confirmed
outcome is the label.  An F3 success flagged impulsive by the push report is re-run at T2 (D0020 d) and the T2 outcome
replaces it.  The simulator is deterministic, so a candidate searched at the label tier is not re-run."""
from __future__ import annotations
import time
import numpy as np
from forge.tasks import registry, instance, evaluate
from . import programs, score
from .search import cem

MODES = ('scripted', 'primary', 'specialist')
SEARCH_TIER = 'T1'
BUDGET = dict(primary=8, specialist=12)
CONFIRM = dict(primary=2, specialist=2)


def _guard_detail(task, o):
    """evaluate() drops the predicate read-out after a guard trip; the shaped fitness still wants it."""
    if not o.get('detail'):
        try:
            o['detail'] = task.success(task)[1]
        except Exception:                                 # noqa: BLE001  (a broken body may have no object to read)
            o['detail'] = {}
    return o


def rollout(fam, inst, body, controller, tier):
    task = fam.build(inst, body, tier=tier) if tier else fam.build(inst, body)
    try:
        d0 = task.success(task)[1]                         # the predicate's read-out before anything moves
    except Exception:                                     # noqa: BLE001
        d0 = {}
    o = _guard_detail(task, evaluate(task, controller))
    o['detail0'] = d0
    g1 = score.guard_stats(o, 'G1_operability')
    return dict(success=o['success'], status=o.get('status'), invalid=list(o.get('invalid') or []),
                reason=o['reason'], t_read=o['t_read'], T_h=o['T_h'], tier=o['tier'], detail=o['detail'],
                family=o['family'], subtype=o['subtype'], detail0=o['detail0'], params=o['params'], guards=o['guards'], wall_s=o['wall_s'], steps=o['steps'],
                pitch_deg=g1.get('pitch_deg', 0.0), notes=o['notes'])


def _record(fid, params, body, mode, o, theta, n_roll, wall, steps, extra=None):
    return dict(family=fid, subtype=o.get('subtype'), notes=list(o.get('notes') or [])[:3], params=dict(params), body=body, controller=mode,
                success=None if score.invalid(o) else bool(o['success']), status='invalid' if score.invalid(o) else ('pass' if o['success'] else 'fail'),
                invalid=list(o.get('invalid') or []), value=None if score.invalid(o) else round(score.value(o), 4),
                reason=o['reason'], t_read=round(o['t_read'], 3), T_h=o['T_h'], tier=o['tier'], impulsive=score.impulsive(o),
                pitch_deg=round(float(o['pitch_deg']), 2), detail=o['detail'], theta=theta, n_rollouts=n_roll,
                wall_s=round(wall, 2), steps=int(steps), **(extra or {}))


def label(fid, params, body, mode='primary', *, subtype=None, budget=None, seed=0, warm=None, search_tier=SEARCH_TIER, confirm=None):
    """Label one (family instance, body).  mode: 'scripted' | 'primary' | 'specialist'.
    warm: a primary record (from this function) to start the specialist from; without it the specialist first runs
    the primary itself.  Returns the record; for searched modes record['search'] holds the fitness trace."""
    assert mode in MODES, mode
    fam = registry.get(fid)
    inst = instance(fid, params, subtype)
    tier = fam.tier
    w0, cost = time.time(), dict(n=0, steps=0)

    def roll(ctl, t):
        o = rollout(fam, inst, body, ctl, t)
        cost['n'] += 1; cost['steps'] += o['steps']
        return o

    def final(o, ctl):
        """Label-tier outcome of a candidate whose search-tier outcome is o."""
        if o['tier'] != tier:
            o = roll(ctl, tier)
        if o['success'] and score.impulsive(o) and o['tier'] != 'T2':
            o = roll(ctl, 'T2')
        return o

    if mode == 'scripted':
        ctl = fam.controllers[subtype if subtype in fam.controllers else 'default']
        o = final(roll(ctl, tier), ctl)
        return _record(fid, params, body, mode, o, None, cost['n'], time.time() - w0, cost['steps'])

    prog = programs.get(fid, mode, subtype)
    probe = fam.build(inst, body, tier=search_tier)            # the space may depend on the body (its joints)
    space = prog.space(probe)
    starts, extra = [prog.default(probe)], {}
    if mode == 'specialist':
        if warm is None:
            warm = label(fid, params, body, 'primary', subtype=subtype, seed=seed, search_tier=search_tier)
            cost['n'] += warm['n_rollouts']; cost['steps'] += warm['steps']
        starts = [prog.encode(probe, prog.lift(probe, warm['theta'], warm.get('info') or {}))] + starts
        extra['warm_value'] = warm['value']

    def f(u):
        info = {}
        o = roll(prog.controller(u, info), search_tier)
        return score.fitness(o), (o, info)

    budget = budget or BUDGET[mode]
    res = cem(f, len(space), budget, starts=starts, seed=seed)
    ranked = sorted(res['evals'], key=lambda e: -e[0])
    best = None
    for fit, u, (o, info) in ranked[:(confirm or CONFIRM[mode])]:
        of = final(o, prog.controller(u))
        cand = (score.fitness(of), u, of, info)
        if best is None or cand[0] > best[0]:
            best = cand
        if o['tier'] == tier and not (o['success'] and score.impulsive(o)):
            break                                              # searched at the label tier: the top candidate is final
    _, u, o, info = best
    rec = _record(fid, params, body, mode, o, {k: round(v, 5) for k, v in prog.decode(probe, u).items()}, cost['n'],
                  time.time() - w0, cost['steps'], extra)
    rec['info'] = info
    rec['search'] = dict(tier=search_tier, budget=budget, fitness=[round(e[0], 4) for e in res['evals']],
                         n_success=sum(bool(e[2][0]['success']) for e in res['evals']),
                         n_invalid=sum(score.invalid(e[2][0]) for e in res['evals']), dim=len(space))
    # an INVALID record has no value: a valid warm start is kept over it, and it is never kept over a valid result
    if mode == 'specialist' and warm is not None and warm['value'] is not None and (rec['value'] is None or warm['value'] > rec['value']):
        # the warm start is a member of the specialist's candidate set: the audit reference is never below it
        keep = dict(rec, **{k: warm[k] for k in ('success', 'value', 'reason', 't_read', 'tier', 'impulsive', 'pitch_deg', 'detail')},
                    status=warm.get('status', 'pass' if warm['success'] else 'fail'), invalid=list(warm.get('invalid') or []))
        keep['theta'], keep['from_warm'] = warm['theta'], True
        rec = keep
    return rec


def sanity(fid, params, body, subtype=None, *, purpose):
    """Readiness sanity of a SEALED family's program (D0030 ruling 1): one logged held-out instance, the program's
    default point, one episode at the builder's own tier, no search.  The result may not feed any tuning."""
    from forge.tasks import splits
    assert (fid, subtype) in programs.SEALED, 'sanity() is for the sealed families; use label() elsewhere'
    fam = registry.get(fid)
    inst = splits.heldout_instance(fid, params, subtype, unseal=splits.UNSEAL, purpose=purpose)
    prog = programs.get(fid, 'primary', subtype)
    w0 = time.time()
    probe = fam.build(inst, body)
    theta = prog.decode(probe, prog.default(probe))
    info = {}
    o = rollout(fam, inst, body, prog.controller(prog.default(probe), info), None)
    rec = _record(fid, params, body, 'primary_default', o, {k: round(v, 5) for k, v in theta.items()}, 1, time.time() - w0, o['steps'])
    rec.update(info=info, sealed=True, guards_tripped=[g['name'] for g in o['guards'] if not g.get('ok', True)])
    return rec


# ------------------------------------------------------------------------------------------------- audit helpers
def word(r):
    """PASS | FAIL | INVALID of a record."""
    return 'INVALID' if score.invalid(r) else ('PASS' if r['success'] else 'FAIL')


def vfmt(v, spec='.3f'):
    return 'n/a' if v is None else format(v, spec)


def counts(records):
    """Success counts over records: invalid ones leave the denominator (D0092).  rate = passed / valid, None if no valid one."""
    inv = sum(score.invalid(r) for r in records)
    ok = sum(bool(r['success']) for r in records if not score.invalid(r))
    valid = len(records) - inv
    return dict(n=len(records), valid=valid, passed=ok, failed=valid - ok, invalid=inv, rate=None if not valid else ok / valid)


def search_invalid(records):
    """Over the searched records (primary, specialist): candidates the search evaluated, how many were INVALID episodes
    and their share.  The search gives an invalid candidate fitness 0.0 (score.fitness), which steers it away from the
    designs that run into the limitation: this is the size of that bias, reported with every search.  `unknown` counts
    records searched before n_invalid was recorded."""
    rs = [r for r in records if r.get('search')]
    known = [r for r in rs if 'n_invalid' in r['search']]
    n = sum(len(r['search']['fitness']) for r in known)
    k = sum(r['search']['n_invalid'] for r in known)
    return dict(searches=len(rs), candidates=n, n_invalid=k, share_invalid=None if not n else round(k / n, 4), unknown=len(rs) - len(known))


def gap(primary, specialist):
    """Amortisation gap of one cell: what the per-body specialist finds that the primary does not."""
    if score.invalid(primary) or score.invalid(specialist):       # no gap where either side was not a valid episode
        return dict(d_success=None, d_value=None, invalid=True)
    return dict(d_success=int(specialist['success']) - int(primary['success']), d_value=round(specialist['value'] - primary['value'], 4))


def ranking(records, cost):
    """records: {body: record} of one instance under one controller; cost: {body: (modules, mass)}.
    Returns dict(feasible=sorted bodies, preferred=cheapest passing body or None, order=bodies by value, best first,
    invalid=bodies whose episode was INVALID (D0092)).  Invalid bodies are in neither `feasible` nor `order`: they are
    unknown, not infeasible, and a ranking with any of them is a ranking of the valid bodies only."""
    inv = sorted(b for b, r in records.items() if score.invalid(r))
    ok = sorted(b for b, r in records.items() if r['success'])
    pref = min(ok, key=lambda b: cost[b]) if ok else None
    order = sorted((b for b in records if b not in inv), key=lambda b: (-records[b]['value'], cost[b]))
    return dict(feasible=ok, preferred=pref, order=order, invalid=inv)


def kendall(ra, rb):
    """Kendall tau-b between two {body: value} maps over the same bodies (None if either is constant).  Bodies with no
    value on either side (an INVALID episode, D0092) are left out."""
    bs = sorted(b for b in ra if ra[b] is not None and rb.get(b) is not None)
    c = d = ta = tb = 0
    for i in range(len(bs)):
        for j in range(i + 1, len(bs)):
            a = np.sign(ra[bs[i]] - ra[bs[j]]); b = np.sign(rb[bs[i]] - rb[bs[j]])
            if a == 0 and b == 0:
                continue
            if a == 0:
                ta += 1
            elif b == 0:
                tb += 1
            elif a == b:
                c += 1
            else:
                d += 1
    den = ((c + d + ta) * (c + d + tb)) ** 0.5
    return None if den == 0 else round((c - d) / den, 3)
