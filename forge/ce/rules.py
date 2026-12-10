"""Combining rules of the compositional evaluator as standalone closed-form functions (analytic tier v2).

Implemented here (own implementation, consistent with DEEP_PLAN_GEN_V2 s3; the sibling s1-rules branch had no
committed code when this was written).  Planar sagittal statics, x forward, z up, gravity -z unless a slope is
given.  Moments of a force (Fx, Fz) at (x, z) about a point (x0, z0) are (x - x0) Fz - (z - z0) Fx (arm.py sign).
forge.ce.statics composes the same rules as linear constraints of one LP per query (the general case); these
functions are the closed forms the hand cases (tests/ce) check and the family evaluator uses."""
from __future__ import annotations
import math
import numpy as np
from forge.analytic import mech
from forge.analytic.params import TI, P3

G = 9.81


# ------------------------------------------------------------------------------------------------ R5 two-limb carry
def r5_carry(xc, x1, x2, cap1, cap2, mcap1=0.0, mcap2=0.0):
    """Object of weight W (com at xc) held at x1 < x2 by two limbs with vertical capacities cap1, cap2 [N] and grasp
    moment capacities mcap1, mcap2 [N m] (0 = ball / pinned grasp).
    lo: lever-rule split (pinned contacts: W1 = W (x2 - xc) / (x2 - x1)); hi: the split free (closed loop through
    rigid grasps: any W1 + W2 = W with |W1 (xc - x1) - W2 (x2 - xc)| <= mcap1 + mcap2).  Returns dict(lo, hi,
    indeterminate = hi - lo > 2 % hi, s1, s2 = lever shares)."""
    L = x2 - x1
    s1 = (x2 - xc) / L; s2 = (xc - x1) / L
    lo = min(cap1 / s1 if s1 > 0 else math.inf, cap2 / s2 if s2 > 0 else math.inf)
    if s1 < 0 or s2 < 0:                       # com outside the span: a pinned pair would need a pull-down
        lo = 0.0
    # hi: maximise W1 + W2 s.t. 0 <= Wi <= capi, |W1 a - W2 b| <= Mc with a = xc - x1, b = x2 - xc
    a, b, Mc = xc - x1, x2 - xc, mcap1 + mcap2
    best = 0.0
    cands = [(cap1, cap2)]
    for W1 in (0.0, cap1):                     # vertices of the box cut by the moment band
        for sgn in (-1, 1):
            if abs(b) > 1e-12:
                cands.append((W1, (W1 * a - sgn * Mc) / b))
    for W2 in (0.0, cap2):
        for sgn in (-1, 1):
            if abs(a) > 1e-12:
                cands.append(((W2 * b + sgn * Mc) / a, W2))
    for W1, W2 in cands:
        if -1e-9 <= W1 <= cap1 + 1e-9 and -1e-9 <= W2 <= cap2 + 1e-9 and abs(W1 * a - W2 * b) <= Mc + 1e-9:
            best = max(best, W1 + W2)
    hi = max(best, lo)
    return dict(lo=lo, hi=hi, indeterminate=(hi - lo) > 0.02 * hi, s1=s1, s2=s2)


def r5_team_share(W, xc, x1, x2):
    """Two robots carrying one beam (pinned at x1, x2): the lever-rule loads each robot must hold."""
    L = x2 - x1
    return W * (x2 - xc) / L, W * (xc - x1) / L


# ------------------------------------------------------------------------------------------------ R6 traction
def r6_traction(N, mu, thrust):
    """Traction across parallel drives: F = sum_i min(mu_i N_i, thrust_i) (N_i normal load on drive i)."""
    N = np.asarray(N, float); mu = np.broadcast_to(np.asarray(mu, float), N.shape)
    th = np.broadcast_to(np.asarray(thrust, float), N.shape)
    return float(np.minimum(mu * np.clip(N, 0, None), th).sum())


# ------------------------------------------------------------------------------------------------ R7 stance / tip payload
def r7_stab_moment(masses, edge, g=G):
    """Stabilising moment of point masses (m, x[, z]) about a forward support edge at x = edge: g sum m (edge - x)."""
    return g * sum(m[0] * (edge - m[1]) for m in masses)


def r7_tip_payload(masses, edge, x_load, z_load=0.0, u=(0.0, -1.0), g=G):
    """Largest load W along unit u = (ux, uz) at (x_load, z_load) before the mass set tips forward about x = edge
    (overturning moment of the load about the edge: W (-uz (x_load - edge) + ux z_load), as Statics.overturn).
    inf when the load does not overturn.  With u = (0, -1) this is mech.tip_payload."""
    S = r7_stab_moment(masses, edge, g)
    o = -u[1] * (x_load - edge) + u[0] * z_load
    if S < 0:
        return 0.0
    return math.inf if o <= 1e-12 else S / o


def r7_margin(masses, edge, loads, g=G):
    """Stance margin about the forward edge: S - sum overturning moments of loads (Fx, Fz, x, z).  >= 0 stands."""
    return r7_stab_moment(masses, edge, g) - sum(-Fz * (x - edge) + Fx * z for Fx, Fz, x, z in loads)


# ------------------------------------------------------------------------------------------------ R9 anchor / brace
def r9_brace(mu, N, r, anchor=0.0):
    """Torque closure through a friction contact (normal N at lever r) or an anchor rated `anchor` [N m]:
    tau_max = mu N r + anchor."""
    return mu * max(N, 0.0) * r + anchor


def r9_yaw(contacts, iters=200):
    """Largest pure yaw torque a set of point contacts (x, y, f_max) can resist, f_max = the largest tangential force
    of the contact in any direction (mu N): min over the rotation centre c of sum f_i |r_i - c| (limit surface of
    rigid sliding; Weiszfeld iteration)."""
    P = np.array([(c[0], c[1]) for c in contacts], float); f = np.array([c[2] for c in contacts], float)
    if f.sum() <= 0:
        return 0.0
    c = (P * f[:, None]).sum(0) / f.sum()
    for _ in range(iters):
        d = np.maximum(np.hypot(*(P - c).T), 1e-12)
        w = f / d
        c = (P * w[:, None]).sum(0) / w.sum()
    return float((f * np.hypot(*(P - c).T)).sum())


def r9_roll(m_tot, bs, g=G):
    """Roll reaction torque before side tipping: m g bs (bs = distance of the CoM from the side edge)."""
    return m_tot * g * bs


# ------------------------------------------------------------------------------------------------ R10 elevation / ramp
def r10_stack(*heights):
    """Elevation stacking: heights of stacked supports add (a base on a ramp deck, a limb on a raised base)."""
    return float(sum(heights))


def r10_ramp_ok(h, L, mu, k=0.7):
    """A ramp of length L turns a step h into a slope asin(h / L); passable when it is below the traction slope
    atan(k mu) (tasks.f9: h <= 0.30 sin(atan(0.7 mu)))."""
    return h <= L * math.sin(math.atan(k * mu))


def r10_slope_two(W, x_cm, z_cm, xf, xr, mu_f, mu_r, cap_f, cap_r, driven_f=True, driven_r=True, tol=1e-6):
    """Largest slope [deg] (uphill +x) a body with two contact lines xf > xr can stand / hold on: rear tip-back
    (N_f >= 0: tan th <= (x_cm - xr) / z_cm) and R6 traction sum_i min(mu_i N_i, cap_i) >= W sin th over the
    driven lines (N from moment balance)."""
    def ok(th):
        c, s = math.cos(th), math.sin(th)
        Nf = W * (c * (x_cm - xr) - s * z_cm) / (xf - xr)
        Nr = W * c - Nf
        if Nf < -1e-9 or Nr < -1e-9:
            return False
        T = (min(mu_f * Nf, cap_f) if driven_f else 0.0) + (min(mu_r * Nr, cap_r) if driven_r else 0.0)
        return T >= W * s - 1e-9
    lo, hi = 0.0, math.radians(60.0)
    if not ok(lo):
        return 0.0
    if ok(hi):
        return 60.0
    while hi - lo > math.radians(tol):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if ok(m) else (lo, m)
    return math.degrees(lo)


# ------------------------------------------------------------------------------------------------ R16 power bus
def r16_peak(bill):
    """Peak electrical power of every actuator in a bill (mech.PEAK_W; same count as Library.valid)."""
    b = np.asarray(bill)
    peak = (mech.PEAK_W['core'] + (b[TI['JH16']] + b[TI['JH9']]) * mech.PEAK_W['JH']
            + (b[TI['JLb']] + b[TI['JLt']]) * mech.PEAK_W['JL'] + b[TI['wheel']] * mech.PEAK_W['wheel']
            + b[TI['track']] * mech.PEAK_W['track'] + b[TI['lin']] * mech.PEAK_W['lin'])
    if 'winch' in TI:
        peak = peak + b[TI['winch']] * mech.PEAK_W['winch']
    return peak


def r16_power_ok(bill, pack_power):
    """Shared power bus: sum of peak powers <= pack power (P3 E10)."""
    return bool(r16_peak(bill) <= pack_power + 1e-9)

