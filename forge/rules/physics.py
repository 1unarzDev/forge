"""S1 physics rules R1-R11, R16 (DEEP_PLAN_GEN_V2 s3; R17 dropped, see registry).

Status (D0048): every rule in this module is a PRIOR / ANNOTATION.  None may prune a body until its false-infeasible
rate is measured on held-out simulated bodies (CE validation layer 4).  Functions return (value, explanation) where
value is a bool (the rule holds / the body passes), a number, or a (lo, hi) bound pair.

Rules marked CE compose several limbs, robots or stages.  They are written here as standalone formulas with hand
statics test cases (tests/test_rules_s1.py); their integration into the compositional evaluator (branch s1-ce) is later
work.  Rules marked I restate what the current single-arm evaluator (forge.analytic) already computes; their checks
compare the formula with the evaluator.
"""
from __future__ import annotations
import math
import numpy as np
from forge.analytic.params import P3
from forge.analytic.arm import TOOLS, PITCH_KINDS, norm, elem_len
from forge.analytic import mech

EPS = 1e-9


# ---------------------------------------------------------------------------------------------------------------- R1
def arm_segments(codes, tool='NONE', P=P3):
    """Rigid segments between successive rotation centres of a planar serial arm: mount port origin -> pitch axis 1
    -> ... -> pitch axis k -> tool load point, as (shortest, longest) length pairs: a linear actuator makes its
    segment prismatic over [retracted, retracted + LIN_STROKE].  Axis offsets follow forge.analytic.arm.fk: J-H and
    twin shoulders at JH_HALF from the port, J-L and the boom hinge at 0.05 m."""
    segs, lo, hi = [], 0.0, 0.0
    for e in map(norm, codes):
        k = e[0]
        if k in PITCH_KINDS:
            half = P.JH_HALF if k in ('JH', 'TW') else 0.05
            segs.append((lo + half, hi + half))
            lo = hi = elem_len(e, P) - half
        else:
            lo += elem_len(e, P); hi += elem_len(e, P) + (P.LIN_STROKE if k == 'LIN' else 0.0)
    tp = TOOLS[tool][2]
    segs.append((lo + tp, hi + tp))
    return segs


def annulus(segs):
    """Minkowski sum of link annuli: distances from the chain root reachable with free relative angles.  Segments are
    lengths or (shortest, longest) pairs (prismatic links); the set is
    [max(0, max_i shortest_i - sum_{j != i} longest_j), sum longest]."""
    segs = [(s, s) if np.isscalar(s) else tuple(s) for s in segs]
    segs = [s for s in segs if s[1] > EPS]
    if not segs:
        return 0.0, 0.0
    tot = float(sum(b for _, b in segs))
    lo = max(a - (tot - b) for a, b in segs)
    return max(0.0, lo), tot


def r1_reach(codes, tool='NONE', mount='F', P=P3, target=None):
    """R1 (I part): reach bounds of one arm about its mount port.  target = (dx, dz) from the port -> holds iff the
    distance lies in the annulus (necessary for reachability; joint ranges can only shrink the set)."""
    lo, hi = annulus(arm_segments(codes, tool, P))
    if target is None:
        return (lo, hi), f'reach annulus [{lo:.3f}, {hi:.3f}] m = Minkowski sum of {len(arm_segments(codes, tool, P))} link annuli'
    d = math.hypot(*target)
    ok = lo - EPS <= d <= hi + EPS
    return ok, f'target at {d:.3f} m {"inside" if ok else "outside"} annulus [{lo:.3f}, {hi:.3f}]'


def r1_limbs(limbs, target):
    """R1 (CE part): a body with several limbs reaches `target` (x, y, z) only if some limb's annulus, centred on its
    port, contains it.  A limb mounted on the end of another limb (serial composition) is one limb whose segment
    list is the concatenation.  limbs = [(port_xyz, segments)].  Returns (holds, explanation)."""
    best = None
    for i, (port, segs) in enumerate(limbs):
        lo, hi = annulus(segs)
        d = float(np.linalg.norm(np.subtract(target, port)))
        if lo - EPS <= d <= hi + EPS:
            return True, f'limb {i} reaches: d={d:.3f} in [{lo:.3f}, {hi:.3f}]'
        best = (i, d, lo, hi) if best is None else best
    return False, 'no limb annulus contains the target' + (f' (limb {best[0]}: d={best[1]:.3f} vs [{best[2]:.3f}, {best[3]:.3f}])' if best else '')


# ---------------------------------------------------------------------------------------------------------------- R2
def r2_weakest_link(constraints):
    """R2: payload along a direction = min over constraint points (joints, faces, rods) of the remaining margin over
    the lever: (lim - A) / c for c > 0, (lim + A) / (-c) for c < 0, unconstrained for c = 0.  A = moment already
    carried (self-weight), c = lever of a unit tool force.  An already overloaded link gives 0.
    constraints = [(lim, A, c, name)].  Returns (payload, explanation naming the binding link)."""
    best, who = math.inf, None
    for lim, A, c, name in constraints:
        if abs(A) > lim + EPS:
            return 0.0, f'{name} already overloaded by self-weight ({abs(A):.2f} > {lim:.2f})'
        v = (lim - A) / c if c > EPS else (lim + A) / (-c) if c < -EPS else math.inf
        if v < best:
            best, who = v, name
    return max(best, 0.0), f'weakest link {who}: {best:.3f}'


def r2_statics(s, ux=0.0, uz=-1.0, rating='pk'):
    """R2 applied to an evaluator pose set (forge.analytic.arm.Statics): every constraint point is one link,
    the linear actuator's axial rating (LIN_F minus the distal weight component) one more.  Per pose payload [N]."""
    P = s.P
    lim = s.lim_pk if rating == 'pk' else s.lim_ct
    n, k = s.A.shape
    out = np.empty(n)
    lin = np.flatnonzero(s.kind == 2)
    for i in range(n):
        cons = []
        for j in range(k):
            c = (s.tipx[i] - s.kx[i, j]) * uz - (s.tipz[i] - s.kz[i, j]) * ux
            cons.append((lim[j], s.A[i, j], c, f'c{j}'))
        v, _ = r2_weakest_link(cons)
        for j in lin:
            along = abs(ux * s.kc[i, j] + uz * s.ks[i, j])
            if along > EPS:
                v = min(v, (P.LIN_F - P.g * s.md[j] * abs(s.ks[i, j])) / along)
        out[i] = max(v, 0.0)
    return out


# ---------------------------------------------------------------------------------------------------------------- R3
def r3_effective_torque(joint_pk, face_lims):
    """R3: a joint drives through the faces next to it, so its usable static torque is min(joint, faces).
    Returns (effective torque, explanation); the joint is 'wasted' by joint_pk - effective."""
    eff = min([joint_pk] + list(face_lims))
    w = joint_pk - eff
    return eff, (f'{w:.2f} N m of the joint wasted behind a {min(face_lims):.1f} N m latch' if w > EPS
                 else 'joint binds before its latch: nothing wasted')


# ---------------------------------------------------------------------------------------------------------------- R4
def r4_proximal(lim_strong, lim_weak, c_prox, c_dist, A_prox=0.0, A_dist=0.0):
    """R4: of two joint ratings, put the stronger where the moment is larger (proximal).  With levers
    c_prox >= c_dist > 0 and the same self-weight moments in both orders, the strong-proximal order holds at least as
    much (exchange argument).  Returns (holds, (payload strong-proximal, payload weak-proximal))."""
    sp = min((lim_strong - A_prox) / c_prox, (lim_weak - A_dist) / c_dist)
    wp = min((lim_weak - A_prox) / c_prox, (lim_strong - A_dist) / c_dist)
    return sp >= wp - EPS, (sp, wp)


# ---------------------------------------------------------------------------------------------------------------- R5
def r5_carry(xa, xb, x, cap_a, cap_b, rigid=False):
    """R5 (CE): a load W at x carried by two supports at xa < xb (two limbs or two robots) with vertical capacities
    cap_a, cap_b.  Pinned supports: R_a = W (xb - x) / (xb - xa), R_b = W (x - xa) / (xb - xa) (beam statics), so
    W_max = min(cap_a (xb-xa)/(xb-x), cap_b (xb-xa)/(x-xa)); a load outside the span needs a hold-down (0 here).
    rigid=True (both grips carry moment: closed kinematic loop, statically indeterminate) -> bounds
    (pinned value, cap_a + cap_b) and the flag 'indeterminate'.
    Returns ((lo, hi), explanation)."""
    span = xb - xa
    if span <= EPS or not (xa - EPS <= x <= xb + EPS):
        lo = 0.0
    else:
        wa = cap_a * span / (xb - x) if xb - x > EPS else math.inf
        wb = cap_b * span / (x - xa) if x - xa > EPS else math.inf
        lo = min(wa, wb)
    if rigid:
        return (lo, cap_a + cap_b), f'indeterminate (closed loop): W in [{lo:.3f}, {cap_a + cap_b:.3f}]'
    return (lo, lo), f'pinned two-support carry: W_max = {lo:.3f}'


# ---------------------------------------------------------------------------------------------------------------- R6
def r6_traction(contacts):
    """R6 (CE): pull of parallel drives, F = sum_i min(mu_i N_i, thrust_i).  contacts = [(mu, N, thrust)].
    One drive carrying the whole weight reduces to forge.analytic.tasks.f3's push test."""
    parts = [min(mu * N, th) for mu, N, th in contacts]
    return float(sum(parts)), ' + '.join(f'min({mu * N:.2f}, {th:.2f})' for mu, N, th in contacts)


# ---------------------------------------------------------------------------------------------------------------- R7
def r7_tip_payload(masses, edge, x_load):
    """R7 (I): largest downward point load at x_load before the mass set [(m, x)] tips about the edge x = edge
    (load beyond the edge).  Same formula as mech.tip_payload; restated so that CE can call it per support edge."""
    if x_load <= edge:
        return math.inf, 'load inside the support: no tipping'
    v = sum(m * (edge - x) for m, x in masses) / (x_load - edge)
    return v, f'restoring {sum(m * (edge - x) for m, x in masses):.3f} kg m over lever {x_load - edge:.3f} m'


def r7_margin(com_xy, support_xy):
    """R7 (CE): static stability margin of a CoM over a support polygon (several bases / feet / robots): the smallest
    signed distance from the CoM's ground projection to the convex hull's edges (> 0 inside).  Returns (margin m,
    explanation).  Points given counter-clockwise or not: the hull is taken."""
    pts = np.asarray(support_xy, float)
    hull = _hull(pts)
    c = np.asarray(com_xy, float)
    m = math.inf
    for i in range(len(hull)):
        p, q = hull[i], hull[(i + 1) % len(hull)]
        e = q - p
        nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)       # outward for a CCW hull
        m = min(m, float(np.dot(p - c, nrm)))
    return m, f'stability margin {m:.3f} m over a {len(hull)}-edge support polygon'


def _hull(P):
    P = sorted(map(tuple, P))
    if len(P) < 3:
        return np.array(P)
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


# ---------------------------------------------------------------------------------------------------------------- R8
def r8_counterweight(masses, edge, x_load, load_kg, x_cw):
    """R8: a counterweight at x_cw (behind the edge) helps only when tipping binds.  Returns (mass needed [kg],
    explanation); 0 = tipping does not bind, so any counterweight is dead weight for this task."""
    if x_load <= edge:
        return 0.0, 'load inside the support: tipping never binds'
    over = load_kg * (x_load - edge) - sum(m * (edge - x) for m, x in masses)
    if over <= 0:
        return 0.0, 'tipping does not bind: counterweight useless'
    if x_cw >= edge:
        return math.inf, 'counterweight not behind the edge'
    return over / (edge - x_cw), f'tipping binds by {over:.3f} kg m: {over / (edge - x_cw):.3f} kg at {x_cw:.3f} m'


def r8_useful(tipping_binds):
    return bool(tipping_binds), 'counterweight may help' if tipping_binds else 'tipping not binding: counterweight cannot help'


# ---------------------------------------------------------------------------------------------------------------- R9
def r9_closure(tau, contacts=(), anchors=()):
    """R9 (CE): a reaction torque tau (valve, crank, drill) closes through friction at the contacts,
    sum mu N r, or through an anchor / brace rated in N m.  Friction and an anchor acting together are statically
    indeterminate: bounds (max(friction, anchor), friction + anchor).  Returns (holds, (lo, hi), explanation) where
    holds is True / False when tau is below lo / above hi and None in between."""
    fr = float(sum(mu * N * r for mu, N, r in contacts))
    an = float(max(anchors)) if anchors else 0.0
    lo, hi = max(fr, an), fr + an
    holds = True if tau <= lo + EPS else False if tau > hi + EPS else None
    return holds, (lo, hi), f'closure friction {fr:.3f} N m, anchor {an:.3f} N m; tau {tau:.3f}'


# ---------------------------------------------------------------------------------------------------------------- R10
def r10_stack(heights, top_reach):
    """R10 (CE): elevations add: a tool reaches sum(platform heights) + its own height above its platform."""
    z = float(sum(heights)) + top_reach
    return z, f'{" + ".join(f"{h:.3f}" for h in heights)} + {top_reach:.3f} = {z:.3f} m'


def r10_ramp(h, L_ramp, mu, k=0.7):
    """R10 (CE): a ramp of length L_ramp turns a step h into a slope asin(h / L_ramp); a drive climbs it while
    tan(slope) <= k mu (k = 0.7 effective traction, as tasks.f9).  Returns (holds, explanation)."""
    if h > L_ramp:
        return False, 'ramp shorter than the step'
    th = math.asin(h / L_ramp)
    ok = math.tan(th) <= k * mu + EPS
    return ok, f'slope {math.degrees(th):.1f} deg vs atan({k} mu) = {math.degrees(math.atan(k * mu)):.1f} deg'


# ---------------------------------------------------------------------------------------------------------------- R11
def r11_sag(face_moments, face_dists, k):
    """R11: tip deflection of a serial chain = sum over compliant faces of |M_f| / k times the face-to-tip distance
    (small rotations add).  Returns (sag m, explanation)."""
    v = float(sum(abs(M) / k * d for M, d in zip(face_moments, face_dists)))
    return v, f'{len(face_moments)} faces in series: sag {1000 * v:.2f} mm'


# ---------------------------------------------------------------------------------------------------------------- R16
def r16_power(nJH=0, nJL=0, nW=0, nT=0, nLin=0, nWinch=0, nE=0, nP=0, P=P3):
    """R16: all actuators share one pack bus: sum of peak powers <= pack power (P3 E10).  For several limbs on one
    core the counts add over limbs.  Returns (holds, explanation)."""
    pk = mech.peak_power(nJH, nJL, nW, nT, nLin) + nWinch * mech.PEAK_W['winch']
    pw = mech.pack_power(nE, nP, P)
    return pk <= pw + EPS, f'peak {pk:.0f} W vs pack {pw:.0f} W'


def r16_bill(bill, P=P3):
    """R16 on a bill-of-materials vector (forge.analytic.params.TYPES order)."""
    from forge.analytic.params import TI
    g = lambda t: int(bill[TI[t]]) if t in TI else 0
    return r16_power(g('JH16') + g('JH9'), g('JLb') + g('JLt'), g('wheel'), g('track'), g('lin'), g('winch'),
                     g('packE'), g('packP'), P)

