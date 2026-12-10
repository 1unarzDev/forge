"""C-winch as a line tool: closed-form statics of hoisting and dragging on a line (catalogue v1, E18; task F12).

The winch is a cube with one port and a fairlead on the opposite (+x) face; 3 m of line end in a handling blank.
What can hang on the line: anything with an active face that latches the blank and needs no bus (the hook), or the
blank itself latched back onto a free active face of the body after the line was reeved through an eye on the load
(a 2:1 tackle).  A gripper on the line is not a body: a blank passes no power.
All functions are quasi-static and take the parameter object; nothing here is a simulation result.

Force-speed line: v = V0 (1 - T / PK).  Thermal: a line force T is allowed for t seconds from cold iff
T <= CT * P.duty(t) (first-order winding model, the same one the wheels and J-L use).  Lowering is taken at the
no-load speed with the holding force on the motor (ASSUMPTION: the controller brakes electrically; no overrun)."""
from __future__ import annotations
import math
import numpy as np
from .params import P3

SWING_DEG = 15.0        # F12 family guard: swing amplitude while travelling
CLEAR = 0.10            # m between the fairlead and the load centre at the top of the travel: hook envelope 0.08 +
                        # half a 0.10 m load, less the 0.05 m goal tolerance, rounded up (ASSUMED; instance key 'clear')
STANDOFF = (0.0, 0.3, 0.6, 1.0)   # m the body may stand back from the bar's foot point (it chooses the best)
BAR_RATED = 400.0       # N, overhead bar and edge alarm (T0 F12 / G6)


def has_winch(P=P3):
    return P.WINCH_PK > 0


def line_speed(T, P=P3, lowering=False):
    """Line speed [m/s] at line force T (array ok); 0 at and beyond stall."""
    T = np.asarray(T, float)
    if lowering:
        return np.where(T < P.WINCH_PK, P.WINCH_V0, 0.0)
    return np.clip(P.WINCH_V0 * (1 - T / P.WINCH_PK), 0.0, None)


def allowed_time(T, P=P3):
    """Seconds a line force T may be held from cold (inf at or below the continuous rating)."""
    T = np.asarray(T, float)
    x = T / P.WINCH_CT
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(x <= 1, np.inf, -P.TAU_TH * np.log(1 - 1 / np.maximum(x, 1 + 1e-12) ** 2))
    return t if P.THERMAL else np.where(T <= P.WINCH_PK, np.inf, 0.0)


def swing_factor(swing_deg):
    """Largest line tension of a pendulum swinging +-swing about the vertical, as a multiple of the weight."""
    return 3 - 2 * math.cos(math.radians(swing_deg))


def capstan(mu, wrap):
    """Tension ratio of a line bearing on a fixed bar or edge over a wrap angle [rad] (Euler-Eytelwein)."""
    return np.exp(mu * np.asarray(wrap, float))


def tackle_force(W, mu_eye=0.0, raising=True):
    """Winch-side line force of a 2:1 redirect: the line runs down through an eye on the load and back up to a dead
    end.  Without friction it is W / 2; with friction mu_eye over the half turn the pulled leg carries more when
    raising (W k / (1 + k), k = exp(mu pi)) and less when lowering."""
    k = math.exp(mu_eye * math.pi)
    return W * k / (1 + k) if raising else W / (1 + k)


def hoist(m, travel, P=P3, tackle=False, mu_eye=0.0, raising=True, pre=1.0, line_used=0.0):
    """Direct or 2:1 hoist of mass m [kg] over `travel` metres.  `pre` multiplies the winch-side force (capstan
    factor of a bar the line bears on); `line_used` is line paid out that does not shorten with the travel (fairlead
    to bar, fairlead to the top of the travel).  Returns dict(ok, why, T, v, t, t_allowed, line)."""
    W = m * P.g
    T = (tackle_force(W, mu_eye, raising) if tackle else W) * pre
    n = 2 if tackle else 1
    v = float(line_speed(T, P, lowering=not raising)) / n
    line = line_used + n * abs(travel)
    out = dict(T=T, v=v, t=float('inf'), t_allowed=float(allowed_time(T, P)), line=line, ok=False, why='')
    if not has_winch(P):
        out['why'] = 'no winch in this catalogue'
    elif T > P.WINCH_BREAK:
        out['why'] = 'line breaks'
    elif v <= 0:
        out['why'] = 'beyond stall'
    elif line > P.WINCH_LINE + 1e-9:
        out['why'] = 'line too short'
    else:
        out['t'] = abs(travel) / v
        if out['t'] > out['t_allowed'] + 1e-9:
            out['why'] = 'thermal limit'
        else:
            out['ok'] = True
    return out


def max_travel(m, P=P3, tackle=False, mu_eye=0.0):
    """Travel the thermal model and the line allow for mass m (raising), ignoring geometry."""
    W = m * P.g
    T = tackle_force(W, mu_eye) if tackle else W
    n = 2 if tackle else 1
    v = float(line_speed(T, P)) / n
    return min(v * float(allowed_time(T, P)), P.WINCH_LINE / n) if v > 0 else 0.0


def jib_payload(x, P=P3, work=1.0, jib_m=None, tip_m=0.0, root_m=None):
    """Closed-form sketch of T0 flip 2: mass [kg] that a rigid horizontal jib of overhang x carries at its tip before
    the root face reaches work * CONN_M.  jib_m = distributed jib mass (default a beam of length x), tip_m = dead
    mass at the tip (winch and hook when the winch sits there).  The body-level evaluator (tasks.f12) does not use
    this; it is here so that the hand arithmetic of experiments/T0/flips.py can be reproduced and compared."""
    jib_m = P.beam_m(x) if jib_m is None else jib_m
    lim = work * P.CONN_M if root_m is None else root_m
    return (lim - jib_m * P.g * x / 2 - tip_m * P.g * x) / (P.g * x)


def tip_mass_behind(m, x, edge=0.10):
    """Mass-equivalent that must sit at the support edge distance behind the tipping edge to hold m at overhang x
    past the body front (T0 flip 4 convention: lever of the load about the edge = x - edge... the flip quotes
    m (x - 0.10) / 0.10 with x measured from the core centre)."""
    return m * (x - edge) / edge


def drag_mass(mu, P=P3, rating='ct', tackle=False):
    """Mass the winch drags over a floor of friction mu at its continuous / 20 s / stall line force (E18)."""
    F = dict(ct=P.WINCH_CT, d20=P.WINCH_CT * P.duty(20.0), pk=P.WINCH_PK)[rating] * (2 if tackle else 1)
    return F / (mu * P.g)
