"""T0 vs T1 cross-fidelity table at the pin (NEED row 8; line: docs/experiments/S3E/NEED_PROBES_TASKS.md section 3).

The rows are S1's (docs/experiments/S1/c_crossfid.py + a_terrain.py, ported in .table and .terrain).  Every row runs
at the pin's T1 and T2 objects (forge.sim.compile).  The judging line below was committed before the first run:

  band        per row, from its class: STATIC 3 % (exact statics on the compiled geometry), FRICTION 10 %
              (friction- or contact-limited), RATE 10 % (drive-limited speeds and times; the validation draft names no
              band for these, the looser of its two is taken), CAP (T0 is an upper bound: pass iff T1 <= T0 and T2 <= T0).
  convergence |T1 - T2| <= max(5 % of |T2|, 2 x the final bisection bracket of the bisection that returned the value)
              (validation_draft decision 4).  A value that is not finite at either tier fails unless both are equal.
  class       AGREE        |T1 - T0| <= band x |T0|
              RULE         not AGREE, rule@sim given and |T1 - rule@sim| <= band x |rule@sim|  (the gap is the T0 lumping
                           or convention, measured on the simulated body)
              DIAGNOSED-S1 neither, S1 marked the row 'diagnosed' or 'partly diagnosed' before this run, the sign of
                           T1 - T0 is S1's, T1 moved by at most the band from S1's T1, and T0 moved by at most the band
                           from S1's T0 (the diagnosis describes the same simulator behaviour against the same rule)
              GAP          everything else
              INFO         not judged: S1 diagnostic rows ('(diagnostic)' in the quantity); T0 not finite and no rule@sim
  group verdict PASS iff no row raised, every judged row is AGREE, RULE or DIAGNOSED-S1, and every judged row converges.
              Otherwise FAIL.  A diagnosis written after this run never changes a class; the owner rules (D0097 item 3).
Rows S1 never simulated are listed per group with status RUN-AFTER-TAG.

Instrument note: like S1, the arm / boom / push rigs apply their test load through MjData.xfrc_applied on bare
mj_step (no Episode, no audit ledger); forge/validate is outside the static force scan (scan.scan_tree skip), and
these rigs are a load the probe applies on purpose, not a rollout."""
from __future__ import annotations
import math
import time
import traceback

STATIC, FRICTION, RATE, CAP = 'STATIC', 'FRICTION', 'RATE', 'CAP'
BAND = {STATIC: 0.03, FRICTION: 0.10, RATE: 0.10, CAP: 0.0}
CLASS_OF_FAMILY = {'arm: face-limited': STATIC, 'arm: joint-limited': STATIC, 'L-lin: rod side moment': STATIC, 'tipping': STATIC,
                   'boom': STATIC, 'winch': STATIC, 'joint speed under load': RATE, 'locomotion speed': RATE,
                   'L-lin: force and speed': FRICTION, 'traction push': FRICTION, 'wheel step': FRICTION, 'track step': FRICTION,
                   'gap': FRICTION, 'docking': CAP}
CLASS_OF_ROW = {('E17', 'boom: time to raise'): RATE, ('E5', 'inchworm speed'): RATE, ('E18', 'winch line speed'): RATE}
CONV_REL = 0.05


def row_class(r):
    for (ex, pre), c in CLASS_OF_ROW.items():
        if r['example'] == ex and r['quantity'].startswith(pre):
            return c
    return CLASS_OF_FAMILY[r['family']]


def _finite(*x):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in x)


def _rel(a, b):
    return abs(a - b) / abs(b) if b else (0.0 if a == b else math.inf)


def s1_of(r):
    from .s1_ref import S1
    if (r['example'], r['quantity']) in S1:
        return S1[(r['example'], r['quantity'])]
    hit = [v for (e, q), v in S1.items() if e == r['example'] and q.startswith(r['prefix'])]
    return hit[0] if len(hit) == 1 else None


def judge(r):
    """Class, convergence and verdict of one measured row (the line in this module's docstring)."""
    c = row_class(r)
    band = BAND[c]
    t0, v1, v2, rule = r['T0'], r['T1'], r['T2'], r.get('rule_at_sim')
    out = dict(rule_class=c, band=band)
    if '(diagnostic)' in r['quantity']:
        return dict(out, cls='INFO', judged=False, converged=None)
    # convergence
    if _finite(v1, v2):
        tol = max(CONV_REL * abs(v2), 2 * (r.get('bracket') or 0.0))
        conv = abs(v1 - v2) <= tol
        out.update(conv_tol=tol, t1_vs_t2_pct=100 * _rel(v1, v2) if v2 else None)
    else:
        conv = v1 == v2
    out['converged'] = bool(conv)
    if c == CAP:
        ok = _finite(v1, v2, t0) and v1 <= t0 and v2 <= t0
        return dict(out, cls='AGREE' if ok else 'GAP', judged=True)
    if not _finite(t0) and not _finite(rule if rule is not None else float('nan')):
        return dict(out, cls='INFO', judged=False)
    if _finite(t0, v1) and t0 != 0 and _rel(v1, t0) <= band:
        return dict(out, cls='AGREE', judged=True)
    if rule is not None and _finite(rule, v1) and rule != 0 and _rel(v1, rule) <= band:
        return dict(out, cls='RULE', judged=True)
    s1 = s1_of(r)
    if (s1 and s1['status'] in ('diagnosed', 'partly diagnosed') and _finite(t0, v1, s1['T0'], s1['T1'])
            and math.copysign(1, v1 - t0) == math.copysign(1, s1['T1'] - s1['T0'])
            and _rel(v1, s1['T1']) <= band and _rel(t0, s1['T0']) <= band):
        return dict(out, cls='DIAGNOSED-S1', judged=True, s1=s1)
    return dict(out, cls='GAP', judged=True, s1=s1)


def _bracket(v):
    from .common import BRACKETS
    hit = [w for m, w in BRACKETS if m == v]
    return hit[-1] if hit else None


def measure(spec):
    """Run one registered row at T1 and T2 (S1's row(), with the second tier being the pin's T2)."""
    from .common import BRACKETS, T1, T2
    t = time.time()
    r = {k: v for k, v in spec.items() if k not in ('fn', 'rule')}
    try:
        vals = {}
        for name, o in (('T1', T1), ('T2', T2)):
            BRACKETS.clear()
            res = spec['fn'](o)
            v, info = res if isinstance(res, tuple) else (res, '')
            br = _bracket(v)
            vals[name] = (float(v) * spec['scale'], info, br * spec['scale'] if br is not None else None)
        (v1, info, br1), (v2, _, br2) = vals['T1'], vals['T2']
        rule = spec['rule']
        r.update(T1=v1, T2=v2, info=str(info)[:600], bracket=max([b for b in (br1, br2) if b is not None], default=None),
                 rule_at_sim=float(rule(info)) if callable(rule) else rule,
                 sim_vs_T0_pct=100 * (v1 - r['T0']) / r['T0'] if r['T0'] and _finite(r['T0']) else None)
        r.update(judge(r))
    except Exception as e:                                       # noqa: BLE001  API drift on the pin is a finding
        r.update(error=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-1500:], cls='ERROR', judged=True, converged=False)
    r['wall_s'] = round(time.time() - t, 1)
    return r


def load():
    from . import table, terrain        # noqa: F401  (registers the rows)
    from .registry import ROWS, SKIPS
    return ROWS, SKIPS


def run_group(group):
    rows, skips = load()
    out = []
    for spec in rows:
        if spec['group'] != group:
            continue
        r = measure(spec)
        out.append(r)
        print(f"  xfid {r['example']:4s} {r['quantity'][:60]:60s} T0 {r['T0']:.4g} T1 {r.get('T1', float('nan')):.4g} "
              f"T2 {r.get('T2', float('nan')):.4g} {r['cls']} conv {r.get('converged')}", flush=True)
    return out, [s for s in skips if s['group'] == group]


def verdict(rows):
    bad = [r for r in rows if r['cls'] in ('ERROR', 'GAP') or (r.get('judged') and r['cls'] != 'INFO' and not r.get('converged'))]
    return ('FAIL' if bad or not rows else 'PASS'), bad


def probe_result(group, Result):
    rows, skips = run_group(group)
    status, bad = verdict(rows)
    n = {k: sum(r['cls'] == k for r in rows) for k in ('AGREE', 'RULE', 'DIAGNOSED-S1', 'GAP', 'INFO', 'ERROR')}
    nconv = sum(1 for r in rows if r.get('judged') and r['cls'] not in ('INFO', 'ERROR') and not r.get('converged'))
    txt = (f"T0 vs T1 ({group}): {len(rows)} rows: " + ', '.join(f'{v} {k}' for k, v in n.items() if v) +
           f"; {nconv} judged rows not converged T1 vs T2; {len(skips)} rows RUN-AFTER-TAG (never simulated)")
    if bad:
        txt += '; failing: ' + '; '.join(f"{r['example']} {r['quantity'][:50]} [{r['cls']}{'' if r.get('converged', True) else ', not converged'}]" for r in bad)
    return Result('', '', status, txt, dict(rows=rows, run_after_tag=skips, counts=n, not_converged=nconv))
