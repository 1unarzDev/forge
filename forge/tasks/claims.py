"""Tier and headline rules on task outcomes (branch s3e-guards; built for the owner's rulings on gate p2b, NOT adopted).

Each rule implements a guard that a limitation of docs/experiments/S3E/REPORT_draft.md section 8 names but that had no
code at pin s3e-pin2b 2f0db02.  None of them changes a probe line or turns a failing probe into a passing one; they
only decide whether an outcome may be COUNTED (R1, R2) or QUOTED AS A HEADLINE (R3).

R1  T1 creep on long holds (limitation 3; D0073, D0084 (3); gate p2b rows support_creep, unit_v0 / unit_v1 /
    need_a_types = the four D0102 (A) hold-line tests).  A hold longer than HOLD_T2_S is settled at T2: an outcome
    produced at T1 in which the robot stayed parked for more than HOLD_T2_S (measured by ParkMeter), or whose task
    declares a hold longer than that (meta['hold'], F7), is not counted.  It takes the D0092 third state (INVALID:
    neither pass nor fail, out of every denominator, counted apart), so every aggregator that already honours
    INVALID (core.tally, run, readiness, flips, forge.control) leaves it out without further change.
R2  T1 push non-convergence (limitation 13; D0020 (d); gate p2b conv_drawer_force / traction_wedge / xfid_mech E5).
    The push and pull families F2, F3 and the F6 drawer build at T2 through f03_relocate.tier_floor (branch s3e-t2push
    e6fb5ac, merged into the pin as 37aa1c1) and declare their resistance in meta['resistance'].  What was only a
    proposal there ("an outcome of a push or pull family produced at T1 is not counted") is enforced here: such an
    outcome at T1, built with the floor waived (t1_diagnostic=True), or without a declared resistance is INVALID.
R3  conv_step band (limitation 5; D0083; gate p2b conv_step, xfid_terrain_w4).  T1 understates the crawl step limit
    and the contact band moves it up to +15.6 % over the T1 threshold (W4h 45.2 vs 39.1 mm).  A step or sill claim
    within STEP_BAND (16 %) of the T1 threshold, on either side, is flagged non-headline; a step outcome whose margin
    to the T1 threshold is not known is non-headline too.  R3 does not change counting.
"""
from __future__ import annotations
import math

from .guards import Guard

HOLD_T2_S = 10.0            # R1: a parked hold longer than this is settled at T2 (limitation 3)
PARK_V = 0.01               # R1: every core slower than this [m/s] ...
PARK_W = 0.05               # ... and turning slower than this [rad/s] counts as parked
STEP_BAND = 0.16            # R3: limitation 5, contact-band spread up to +15.6 % of the T1 threshold

PUSH_FAMILIES = (('F2', None), ('F3', None), ('F6', 'drawer'))     # R2 (limitation 13); F6 valve is not a traction push


class ParkMeter(Guard):
    """Read-only meter for R1: the longest stretch of sim time during which every core of the body was parked
    (linear speed < PARK_V and angular speed < PARK_W).  Never trips; reports stats['parked_max_s']."""
    name = 'M_parked'
    terminal = False

    def __init__(self, cores=None):
        super().__init__()
        self.cores, self.bodies, self.t0 = cores, [], None
        self.stats['parked_max_s'] = 0.0

    def rebind(self, ep):
        m, morph = ep.c.model, ep.c.scene.morph
        cores = self.cores or [u for u, t in morph.units.items() if ep.c.spec(u).family == 'X-core' or t == 'core']
        self.bodies = [m.body(f'{u}/p0').id for u in cores]

    def parked(self, ep):
        for b in self.bodies:
            w, v = ep.d.cvel[b][:3], ep.d.cvel[b][3:]
            if math.sqrt(float(v @ v)) >= PARK_V or math.sqrt(float(w @ w)) >= PARK_W:
                return False
        return bool(self.bodies)

    def post(self, ep):
        t = float(ep.d.time)
        if self.parked(ep):
            if self.t0 is None:
                self.t0 = t
            self.peak('parked_max_s', t - self.t0)
        else:
            self.t0 = None


def hold_s(o):
    """Longest hold of an outcome [s]: the ParkMeter reading or the task's declared hold, whichever is larger;
    None when the outcome carries neither (a hand-built Task without the meter)."""
    vals = [g['stats'].get('parked_max_s') for g in o.get('guards', []) if g.get('name') == ParkMeter.name]
    vals.append((o.get('meta') or {}).get('hold'))
    vals = [float(v) for v in vals if v is not None]
    return max(vals) if vals else None


def is_push_family(o):
    return any(o.get('family') == f and (st is None or o.get('subtype') == st) for f, st in PUSH_FAMILIES)


def tier_reasons(o):
    """R1 and R2: reasons why an outcome is not counted (INVALID by tier); [] when it may be counted."""
    out = []
    tier, meta = o.get('tier'), o.get('meta') or {}
    h = hold_s(o)
    if tier != 'T2' and h is not None and h > HOLD_T2_S:
        out.append(f'R1 (limitation 3): hold of {h:.1f} s at {tier} is over {HOLD_T2_S:.0f} s: long holds are settled at T2, '
                   f'a T1 hold outcome is not counted')
    if is_push_family(o):
        if tier != 'T2':
            out.append(f'R2 (limitation 13, D0020 (d)): push / pull family outcome at {tier}: counted at T2 only')
        if meta.get('tier_floor_waived'):
            out.append('R2 (limitation 13): built as a T1 diagnostic (tier floor waived): not counted')
        if not meta.get('resistance'):
            out.append('R2 (limitation 13): push / pull family outcome without a declared resistance: not counted')
    return out


def step_claim(h, t1_threshold, band=STEP_BAND):
    """R3 for one claim: a step or sill height `h` [m] compared with a body's T1 step threshold [m].  Headline only
    when |h / t1_threshold - 1| > band; otherwise the claim is non-headline (settle it at T2 and across the contact
    band first)."""
    if h is None or not t1_threshold or t1_threshold <= 0:
        return dict(headline=False, margin=None, reason='R3 (limitation 5): margin to the T1 step threshold unknown')
    margin = h / t1_threshold - 1.0
    if abs(margin) <= band:
        return dict(headline=False, margin=margin,
                    reason=f'R3 (limitation 5): step {1e3 * h:.1f} mm is within {100 * band:.0f} % of the T1 threshold '
                           f'{1e3 * t1_threshold:.1f} mm ({100 * margin:+.1f} %): non-headline')
    return dict(headline=True, margin=margin, reason='')


def step_height(o):
    """The step or sill height an outcome crosses [m], or None for an outcome with no step claim."""
    p = o.get('params') or {}
    if o.get('family') == 'F5' and o.get('subtype') in ('step_up', 'step_down'):
        return float(p.get('h', 0.0))
    if o.get('family') == 'F13' and p.get('sill', 0.0) > 0:
        return float(p['sill'])
    return None


def headline(o, t1_step_threshold=None):
    """R3 on an outcome: (headline?, reasons).  Outcomes without a step claim are not judged here (True, [])."""
    h = step_height(o)
    if h is None:
        return True, []
    r = step_claim(h, t1_step_threshold)
    return r['headline'], ([r['reason']] if r['reason'] else [])
