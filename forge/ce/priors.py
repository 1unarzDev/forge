"""S1 rule priors on CE cases (analytic tier v2): R5, R6, R9, R10 from forge.rules (s1-rules @73dbfe3d).

ANNOTATIONS ONLY (D0048).  Nothing here changes a CE value, a feasibility verdict or a binding class, and nothing here
may prune a body: every annotation carries status 'prior' and prune False until the rule's false-infeasible rate is
measured on held-out simulated bodies (CE validation layer 4).  statics.run is the CE answer; annotate() reads the
case (and optionally that answer) and says what each closed-form rule predicts next to it.

How the case is mapped onto each rule's formula (simplifications are the rule's, not the LP's):
  ground split  N_i per contact line of a robot from its own weight (base masses + limbs at their poses), the
                minimum-norm split of sum N = W, sum N x = W x_cm, clipped at 0 (limb-tip contacts ignored).
  R5  carry with >= 2 attachments: the two outermost tool points along x carry the object (beam statics);
      capacity of each = its limb's CE hold value (statics.run on a hold query, N -> kg); rigid -> bounds.
  R6  traverse / slope: parallel drives, F = sum min(mu N_i, thrust_i); thrust = drive cap of the line, 0 for feet
      and casters (they resist, they do not pull).
  R9  yaw brace: closure by ground friction, sum mu N r with r the horizontal distance of each contact point from
      the tool tip; no anchors in the S1LP export.  A pitch brace closes through tipping (R7): not applicable.
  R10 slope: the slope angle as a ramp of unit length, climbable iff tan <= 0.7 mu (tasks.f9's k).
R17 (time composition) is dropped; see forge.rules.registry."""
from __future__ import annotations
import math
import numpy as np
from forge.analytic.params import P3
from forge.rules import REGISTRY
from . import statics as S
from . import body as Bd
from . import TIER

SOURCE = 's1-rules @73dbfe3d forge/rules'
CE_RULES = ('R5', 'R6', 'R9', 'R10')


def _note(rid, value, explain, holds=None, **x):
    r = REGISTRY[rid]
    assert r.status == 'prior' and r.tier in ('CE', 'I/CE')
    return dict(rule=rid, name=r.name, value=value, holds=holds, explain=explain, status='prior', prune=False,
                tier=TIER, source=SOURCE, **x)


def _robot_mass(r, P):
    ms = [(m, x) for _, m, x, _ in S.base_masses(r.body.base, P)]
    for l in r.body.limbs:
        s = S._fk_cache(l, P)
        ms += [(float(m), float(x)) for m, x in zip(s.m, s.MX[0])]
    W = sum(m for m, _ in ms) * P.g
    xc = sum(m * x for m, x in ms) / max(sum(m for m, _ in ms), 1e-12)
    return W, xc


def ground_split(r, P=P3, rating='pk'):
    """[(contact line dict, N per line [N])] of robot r standing on its own (body frame)."""
    cs = S.contacts(r.body.base, P, rating)
    W, xc = _robot_mass(r, P)
    E = np.array([[1.0] * len(cs), [c['x'] for c in cs]])
    N = np.clip(np.linalg.pinv(E) @ np.array([W, W * xc]), 0.0, None)
    return list(zip(cs, N.tolist()))


def r5(case, P=P3):
    q = case.query
    att = q.get('attachments', [])
    if len(att) < 2:
        return _note('R5', None, 'single attachment: no load sharing', applicable=False)
    pts = []
    for a in att:
        rid, lid = a['limb'].split('/')
        r = next(rr for rr in case.robots if rr.id == rid)
        s = S._fk_cache(r.body.limbs[int(lid[1:])], P)
        x = r.X + (float(s.tipx[0]) if r.yaw == 0 else -float(s.tipx[0]))
        hold = S.run(S.Case(case.robots, dict(type='hold', limb=a['limb'], rating=q.get('rating', 'pk')),
                            case.id + '/prior'), P)
        pts.append((x, hold['value'] / P.g if hold['status'] == 'ok' else 0.0, a.get('type', 'rigid') == 'rigid'))
    pts.sort()
    (xa, ca, ra), (xb, cb, rb) = pts[0], pts[-1]
    (lo, hi), why = REGISTRY['R5'].fn(xa, xb, q['com'][0], ca, cb, rigid=ra and rb)
    return _note('R5', (lo, hi), why, applicable=True, supports=[xa, xb], caps_kg=[ca, cb])


def r6(case, P=P3):
    if case.query['type'] not in ('traverse', 'slope'):
        return _note('R6', None, 'not a traction query', applicable=False)
    parts = []
    for r in case.robots:
        for c, N in ground_split(r, P, case.query.get('rating', 'pk')):
            th = len(c['ys']) * c['cap'] if c['cap'] else 0.0
            parts.append((c['mu'], N, th))
    F, why = REGISTRY['R6'].fn(parts)
    return _note('R6', F, why, applicable=True)


def r9(case, result=None, P=P3):
    q = case.query
    if q['type'] != 'brace':
        return _note('R9', None, 'not a brace query', applicable=False)
    a = q.get('axis', [0, -1, 0])
    if abs(a[2]) < 1e-12:
        return _note('R9', None, 'pitch brace: closes through tipping (R7), not friction', applicable=False)
    rid, lid = q['limb'].split('/')
    r = next(rr for rr in case.robots if rr.id == rid)
    s = S._fk_cache(r.body.limbs[int(lid[1:])], P)
    tx = float(s.tipx[0])
    cts = []
    for c, N in ground_split(r, P, q.get('rating', 'pk')):
        for y in c['ys']:
            cts.append((c['mu'], N / len(c['ys']), math.hypot(c['x'] - tx, y)))
    tau = result['value'] if result is not None else 0.0
    holds, (lo, hi), why = REGISTRY['R9'].fn(tau, cts)
    return _note('R9', (lo, hi), why, holds=holds, applicable=True)


def r10(case, result=None, P=P3):
    if case.query['type'] != 'slope' or result is None:
        return _note('R10', None, 'needs a slope query and its CE angle', applicable=False)
    mus = [c['mu'] for r in case.robots for c in S.contacts(r.body.base, P) if c['cap']]
    if not mus:
        return _note('R10', None, 'no driven contact', applicable=False)
    h = math.sin(math.radians(result['value']))
    holds, why = REGISTRY['R10'].fn(h, 1.0, min(mus))
    return _note('R10', result['value'], why, holds=holds, applicable=True)


def annotate(case, result=None, P=P3):
    """{rule id: annotation} for R5 / R6 / R9 / R10 on one CE statics case.  Read-only on case and result."""
    return {'R5': r5(case, P), 'R6': r6(case, P), 'R9': r9(case, result, P), 'R10': r10(case, result, P)}


def annotated_run(case, P=P3):
    """statics.run(case) plus a 'priors' field; every other field is statics.run's, unchanged."""
    res = S.run(case, P)
    return dict(res, priors=annotate(case, res, P))


__all__ = ['annotate', 'annotated_run', 'ground_split', 'CE_RULES', 'SOURCE']
