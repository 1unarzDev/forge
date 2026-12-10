"""Elementary quasi-static rules of the P3 catalogue that are not arm statics: step/gap, traction, grip friction,
pack power, tipping of point-mass sets, assembly timing. Each is the rule quoted in P3 s5 (E-examples)."""
import math
import numpy as np
from .params import P3


def wheel_step(r, mu):
    """Self-driven wheel step limit (P3 E9)."""
    return r * (1 - 1 / math.sqrt(1 + mu * mu))


def track_step(flipper=False, flip_deg=40.0, L=0.30, h_unit=0.10):
    return h_unit + L * math.sin(math.radians(flip_deg)) if flipper else 0.9 * h_unit


# ---- catalogue v1: step limits from statics (M0 change 2) ---------------------------------------------------------
def step_2wd(r, mu, f, rc):
    """Two driven wheels and a trailing caster carrying the weight share f.  The driven wheels climb on their own
    traction (contact force inside the friction cone: P3's formula); the caster (radius rc) is then pulled over the
    edge by the traction of the wheels that are already up: tan(alpha_c) <= mu (1 - f) / f."""
    f = np.clip(np.asarray(f, float), 1e-6, 1 - 1e-6)
    h_drive = r * (1 - 1 / math.sqrt(1 + mu * mu))
    h_cast = rc * (1 - np.cos(np.arctan(mu * (1 - f) / f)))
    return np.minimum(h_drive, h_cast)


def step_4wd(r, mu, Lw, lc, c, n=60, nk=21):
    """Four driven wheels, wheelbase Lw, CoM lc ahead of the rear axle and c above the ground (arrays).
    Front phase: front wheels on the step corner, rear wheels on the floor, body level.
    Rear phase: front wheels on top, rear wheels on the corner, body pitched by asin(h / Lw); it is feasible iff
    (1 - phi) tan(theta_mu - alpha) + mu phi >= 0, phi = front share of the weight (both axles at the friction limit).
    Returns the largest h such that every lower step is feasible in both phases."""
    lc = np.asarray(lc, float); c = np.asarray(c, float)
    best = np.zeros(np.broadcast(lc, c).shape); alive = np.ones(best.shape, bool)
    for h in np.linspace(r / n, r, n)[:-1]:
        if h >= Lw:
            break
        ca = (r - h) / r; sa = math.sqrt(1 - ca * ca)
        xf = Lw + r * sa
        front = np.zeros(best.shape, bool)
        for kf in np.linspace(-mu, mu, nk):
            fx, fy = -sa + kf * ca, ca + kf * sa
            den = xf * fy - h * fx
            if den <= 0:
                continue
            Nf = lc / den; Nr = 1 - Nf * fy
            front |= (Nr >= 0) & (np.abs(Nf * fx) <= mu * Nr + 1e-12)
        sb = h / Lw; cb = math.sqrt(1 - sb * sb)
        xr, xfr = r * sa, Lw * cb
        xc = lc * cb - (c - r) * sb
        with np.errstate(divide='ignore', invalid='ignore'):
            phi = (xc - xr) / (xfr - xr)
        rear = (xfr > xr) & (phi >= 0) & (phi <= 1) & ((1 - phi) * (mu * ca - sa) / (ca + mu * sa) + mu * phi >= 0)
        alive &= front & rear
        best = np.where(alive, h, best)
    return best


def step_track(lc, c, mu, nose):
    """Track unit: the CoM must pass over the step edge before the belt slips, h = max_th (lc - c tan th) sin th with
    th <= atan(mu); lc = CoM from the rear end of the track, c = CoM height.  The nose must also reach the edge."""
    lc = np.asarray(lc, float)[..., None]; c = np.asarray(c, float)[..., None]
    th = np.radians(np.arange(1.0, math.degrees(math.atan(mu)) + 1e-9, 1.0))
    h = ((lc - c * np.tan(th)) * np.sin(th)).max(-1)
    return np.clip(np.minimum(h, nose), 0.0, None)


# ---- A2: step limits are the CRAWL capability (D0023 F4) -------------------------------------------------------------
# (low, point, high) factors on the static rule evaluated on the body's own CoM.  From the S1 / critic crawl runs
# (0.02 m/s) over the contact time constant 0.02 .. 0.002 s and both timesteps:
#   4 wheels: 33.6, 35.1, 36.3, 36.3, 38.7 mm against a rule of 36.25 mm -> 0.93 .. 1.07
#   tracks  : 39.6, 38.7, 38.7, 27.8, 30.2 mm against a rule of 41.2 mm  -> 0.67 .. 0.96 (rule on the evaluator's
#             core + pack + track body; S1 quotes 44.6 mm with the simulated CoM)
# 2 wheels + caster has one crawl point (18.9 against 19.25 mm, 0.98) and borrows the 4-wheel band.  The flipper
# rule has no simulated point at all and borrows the track band.  A run-up is a different manoeuvre (not modelled).
STEP_CRAWL = dict(wheel=(0.93, 1.00, 1.07), track=(0.67, 0.82, 0.96))
# other measured bands (simulated / rule on the simulated body), used to label results, not to move them
BANDS = dict(traction_push=(0.85, 1.01),          # blade pusher: 2 ms .. 0.5 ms timestep
             lin_push_rubbing=(0.30, 0.69),       # L-lin pushing through a rubbing rod end (1.00 when frictionless)
             face_at_pad=(0.99, 1.015), narrow_tip=(0.83, 1.12))


# ---- skid turning (A1, task F13) -----------------------------------------------------------------------------------
def skid_turn_t0(Lw, tw, mu=0.9):
    """T0 flips.py rule [I]: per-wheel thrust 'needed' mu W Lw / (4 tw) against a per-wheel friction budget mu W / 4.
    Returns (thrust per unit weight, ratio needed / budget); ratio > 1 was read as 'cannot spot-turn'."""
    need = mu * Lw / (4 * tw)
    return need, need / (mu / 4)


def skid_turn(W, mu, Lw, tw, n=4):
    """Spot turn of a skid-steered base with n = 4 equally loaded wheels, all contacts sliding (Coulomb): each
    contact force has magnitude mu W / 4 and opposes the slip velocity, whose lateral part is Omega Lw / 2 and whose
    longitudinal part is set by the wheel speed.  Moment balance about the centre gives the slip direction
    tan = tw / Lw, so a steady turn always exists; the wheel must supply the longitudinal part
        F = mu (W / 4) Lw / hypot(Lw, tw)
    and the yaw rate is Omega = u / (tw / 2 + Lw^2 / (2 tw)) for a rim speed u.
    Returns (thrust per wheel [N], lever [m] such that Omega = u / lever, scrub power per unit yaw rate [N m])."""
    hyp = np.hypot(Lw, tw)
    F = mu * (W / n) * Lw / hyp
    lever = tw / 2 + Lw * Lw / (2 * tw)
    return F, lever, mu * W * hyp / 2


def track_turn(W, mu, Lt, tw):
    """Spot turn of a pair of tracks with uniform ground pressure: turning resistance moment mu W Lt / 4, so each
    track pulls mu W Lt / (4 tw); the friction budget per track is mu W / 2 (always enough when Lt < 2 tw)."""
    return mu * W * Lt / (4 * tw), tw / 2


def wheel_gap(r):
    return 0.7 * 2 * r


def traction(mass, mu, P=P3):
    return mu * mass * P.g


def push_mass(force, mu_obj, P=P3):
    return force / (mu_obj * P.g)


def jack_lever(P=P3):
    """Lever of an end load about the point where the rod side moment is taken, at full stroke: from the root in
    P3 (v0, A1), from the rod bearing after the S1 calibration (v1: 0.30 + 0.10 - 0.22 = 0.18 m)."""
    return P.LIN_LEN + P.LIN_STROKE - (P.LIN_BEARING if P.LIN_SIDE_AT_BEARING else 0.0)


def lin_push(reaction, P=P3):
    """Usable linear-actuator force given the reaction the anchor can supply."""
    return min(P.LIN_F, reaction)


def lin_speed(F, P=P3):
    """20 mm/s unloaded falling linearly to 15 mm/s at the rated 667 N (P3 s3.5); 0 beyond it."""
    return P.LIN_V0 - (P.LIN_V0 - P.LIN_V) * F / P.LIN_F if F <= P.LIN_F else 0.0


def grip_cmd(m, mu, fmin, SF=2.0, P=P3):
    """Commanded pinch force for mass m with pad friction mu (P3 E13)."""
    return max(SF * m * P.g / (2 * mu), fmin)


GRIP = dict(rigid=dict(mu=0.5, fmin=15.0, err=8.0, fmax=170.0), soft=dict(mu=1.2, fmin=2.0, err=1.0, fmax=25.0))


def grip_ok(m, kind, crush=float('inf'), mu=None, P=P3):
    G = GRIP[kind]
    cmd = grip_cmd(m, G['mu'] if mu is None else mu, G['fmin'], P=P)
    return cmd <= G['fmax'] and cmd + G['err'] <= crush and m <= P.GRIP_PAYLOAD, cmd + G['err']


PEAK_W = dict(core=15.0, JH=108.0, JL=40.0, wheel=30.0, track=60.0, lin=60.0, winch=30.0)   # winch = the wheel's servo


def peak_power(nJH=0, nJL=0, nW=0, nT=0, nLin=0):
    return PEAK_W['core'] + nJH * PEAK_W['JH'] + nJL * PEAK_W['JL'] + nW * PEAK_W['wheel'] + nT * PEAK_W['track'] \
        + nLin * PEAK_W['lin']


def pack_power(nE, nP, P=P3):
    return nE * P.PACK_E_W + nP * P.PACK_P_W


def tip_payload(masses, edge, x_load, P=P3):
    """Largest point load at x_load before a set of (m, x) masses tips about a support edge at x=edge."""
    if x_load <= edge:
        return float('inf')
    return sum(m * (edge - x) for m, x in masses) / (x_load - edge)


def tip_slope_deg(b, h_cm):
    return math.degrees(math.atan2(b, h_cm))


def t90(tau, pk, w0):
    return float('inf') if tau >= pk else (math.pi / 2) / (w0 * (1 - tau / pk))


def assembly_times(P=P3):
    """Re-derivation of P3 s4.2 op times from the joint speed and approach assumptions.  v1 adds fiducial servoing
    and divides by the per-attempt success probability (expected time with retries, M0 s3)."""
    t_latch = t_verify = 2.0
    fine = 0.06 / 0.010
    coarse = 3 * (math.pi / 2) / (P.JL_W0 * 0.5)
    pick = coarse + fine + t_latch + t_verify
    place = pick + t_latch + 3.0
    drive = 0.3 / 0.05 + t_latch + t_verify
    stow = t_latch + 3.0 + coarse + fine
    if P.DOCK_SERVO or P.DOCK_P != 1.0:
        pick = (pick + P.DOCK_SERVO) / P.DOCK_P; place = (place + P.DOCK_SERVO) / P.DOCK_P
        drive = (drive + P.DOCK_SERVO_DRIVE) / P.DOCK_P; stow = (stow + P.DOCK_SERVO) / P.DOCK_P
    return dict(pick=pick, place=place, attach=pick + place, drive=drive, detach=t_latch + 3.0, stow=stow)


def bridge_breakeven(detour_s, n_beams=2, carry_s=30.0, teardown=False, P=P3):
    a = assembly_times(P)
    build = n_beams * (round(a['attach']) + carry_s)
    tear = n_beams * (round(a['stow']) + carry_s)
    return (build + (tear if teardown else 0)) / detour_s
