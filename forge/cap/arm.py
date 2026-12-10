"""Capability of a detachable multi-axis arm on a catalogue-v2 body (owner #17f: "a detachable multi-axis arm ...
useful on a fixed bench and on a rover"): the heaviest object it can grasp and place at a given standoff and height.

The arm ('arm' in catalog_v2.ATTACH) is a yaw + 2-pitch chain from catalogue-v1 modules (masses incl. faces):
  JLt yaw cube (XM540, 0.53 kg) on a top face -> JH16 shoulder (HEBI X8-16, 1.05 kg; axis 0.10 m above the yaw cube)
  -> B300 beam -> JH9 elbow (X8-9, 1.05 kg) -> B200 beam -> RH-P12-RN gripper (0.72 kg; load point 0.135 m past its
  port, forge/analytic/arm.py TOOLS 'G'). Link lengths L1 = 0.1 + 0.3 + 0.1 = 0.50 m (shoulder to elbow axis),
  L2 = 0.1 + 0.2 + 0.135 = 0.435 m (elbow axis to the grasp point). Joint limits are the 20 s thermal duty capped at
  the datasheet peak (catalogue-v1 convention for short holds; a grasp or place holds for T_GRASP = 20 s):
  X8-16 min(38, 16 / sqrt(1 - e^-0.1)) = 38 N·m, X8-9 min(20, 8 / ...) = 20 N·m (SOURCES: X8-9 peak 20, cont 8).
  The root (the yaw cube on the base's top face) carries the whole arm moment as bending: the limit is the smaller of
  the active connector class's bending x FACE_LOAD_FRAC (mech.connector(); f100 25 N·m, swept over the classes) and
  the JLt slew ring's off-axis bending (catalogue v1 'off_axis_bending' 20 N·m, ASSUMED 15-25).

Three limits on the payload P at horizontal distance x from the yaw axis and height z above the deck:
  chain   P <= min_j (tau_j / g - sum_i m_i dx_ij) / dx_Pj over the shoulder, elbow and root (statics of the posed
          chain; elbow-up and elbow-down inverse kinematics, the better pose counts); P <= 5 kg (gripper payload, S)
  reach   L2 - L1 <= |(x, z - z_s)| <= L1 + L2 (z_s = shoulder axis height above the deck)
  tip     (the method-exercising one) the arm and object at reach are an overturning moment on the body. About the
          support edge e along the reach direction d, with the body + posed arm of mass M0 and CoM s0 along d, and
          the object at s_P (all along d), tip margin m:
              P_tip = (M0 (e - m - s0)) / (s_P - e + m)          (s_P > e - m; unbounded otherwise)
          The other three edges must hold the loaded CoM with margin m too (they move only with lateral offsets).
          A longer or wider body moves s0 away from e: merged bodies hold heavier picks at the same standoff, and a
          single base with the 4 kg arm tips at full extension even empty.
The object stands at `standoff` m beyond the body's edge (the body parks against the bench / barrier), so
x = standoff + (edge - arm cell centre) along d. `capacity()` takes the best arm cell and direction; the closed form
(`p_tip_cf`) and the numeric tip check on forge.cap.mech (`p_tip_num`, bisection on mech.tip_margin with the posed
masses as items) are checked against each other by `check()`. Quasi-static on the flat (the body is parked; no
braking term).
"""

import math
from dataclasses import dataclass

import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.spec import catalog_v1 as v1
from forge.spec.catalog_v2 import ATTACH, BASES, G


def _m(k):
    return v1.CATALOG.variant(k).mass


@dataclass(frozen=True)
class ArmSpec:
    z_s: float = 0.20                  # shoulder axis above the deck: JLt cube 0.10 + JH16 port-to-axis 0.10 (D)
    L1: float = 0.50                   # shoulder axis -> elbow axis: 0.10 + B300 + 0.10 (D)
    L2: float = 0.435                  # elbow axis -> grasp point: 0.10 + B200 + gripper load point 0.135 (D)
    m_root: float = _m('JLt') + _m('JH16')         # yaw cube and shoulder module, on the yaw axis
    l1_masses: tuple = ((0.25, _m('B300')), (0.50, _m('JH9')))              # (distance along L1, kg)
    l2_masses: tuple = ((0.20, _m('B200')), (0.375, _m('grip')))            # gripper CoM 0.075 past its port
    tau_sh: float = 38.0               # N·m X8-16: min(peak 38, 20 s duty 51.9) (S datasheet; catalogue v1 duty20)
    tau_el: float = 20.0               # N·m X8-9: min(peak 20, 20 s duty 25.9) (S, SOURCES fix 21.4 -> 20)
    root_bend: float = 20.0            # N·m JLt slew ring off-axis bending (catalogue v1 limit, A 15-25)
    grip_payload: float = 5.0          # kg RH-P12-RN (S)

    @property
    def mass(self):
        return self.m_root + sum(m for _, m in self.l1_masses) + sum(m for _, m in self.l2_masses)


ARM = ArmSpec()


def root_limit(conn=None):
    """Bending the arm's root may carry (N·m): the face under the yaw cube and the yaw cube's slew ring."""
    return min(mech.connector(conn).bending * mech.FACE_LOAD_FRAC, ARM.root_bend)


def pose(x, dz, elbow_up=True, a=ARM):
    """Planar inverse kinematics: grasp point at (x, dz) from the shoulder axis. Returns (horizontal positions of
    the L1 masses, of the L2 masses, of the elbow) or None if out of reach."""
    r = math.hypot(x, dz)
    if r > a.L1 + a.L2 + 1e-12 or r < abs(a.L1 - a.L2) - 1e-12:
        return None
    phi = math.atan2(dz, x)
    c = max(-1.0, min(1.0, (a.L1 ** 2 + r ** 2 - a.L2 ** 2) / (2 * a.L1 * r))) if r > 0 else 1.0
    th1 = phi + (1 if elbow_up else -1) * math.acos(c)
    ex, ez = a.L1 * math.cos(th1), a.L1 * math.sin(th1)
    ux, uz = (x - ex) / a.L2, (dz - ez) / a.L2
    return ([s * math.cos(th1) for s, _ in a.l1_masses], [ex + s * ux for s, _ in a.l2_masses], ex)


def chain_payload(x, z, conn=None, a=ARM):
    """Heaviest payload (kg) the chain holds with the grasp point x m out from the yaw axis and z m above the deck,
    over both elbow poses (0 if out of reach or the arm cannot even hold itself). Also returns the pose used."""
    best, used = 0.0, None
    lim_root = root_limit(conn)
    for up in (True, False):
        p = pose(x, z - a.z_s, up, a)
        if p is None:
            continue
        x1, x2, ex = p
        m1 = [m for _, m in a.l1_masses]
        m2 = [m for _, m in a.l2_masses]
        own_sh = sum(m * xx for m, xx in zip(m1, x1)) + sum(m * xx for m, xx in zip(m2, x2))
        own_el = sum(m * (xx - ex) for m, xx in zip(m2, x2))
        lims = []
        for tau, own, arm_x in ((a.tau_sh, own_sh, x), (lim_root, own_sh, x), (a.tau_el, own_el, x - ex)):
            free = tau / G - abs(own)
            if free < 0:
                lims.append(-1.0)
            elif abs(arm_x) < 1e-9:
                lims.append(math.inf)
            else:
                # payload moment adds to the own moment when on the same side (the usual case at reach)
                lims.append(free / abs(arm_x) if own * arm_x >= 0 else (tau / G + abs(own)) / abs(arm_x))
        P = min(min(lims), a.grip_payload)
        if P > best:
            best, used = P, (up, x1, x2)
    return max(best, 0.0), used


# ------------------------------------------------------------------------------------------------ body + arm
def _dirs():
    return ((1, 0), (-1, 0), (0, 1), (0, -1))


def arm_cells(body):
    return [c for c, atts in body.attach.items() if 'arm' in atts]


def _without_arm(body, c):
    att = {k: [a for a in v if not (k == c and a == 'arm')] for k, v in body.attach.items()}
    return Body(dict(body.cells), {k: v for k, v in att.items() if v}, list(body.items), dict(body.stack))


def geometry(body, c, d, standoff):
    """(x from the yaw axis to the object, deck z of the arm cell, support edge e along d, arm axis s along d)."""
    p = body.pitch
    d = np.asarray(d, float)
    s_c = float(np.array(c) @ d) * p
    edge = max(float(np.array(k) @ d) * p for k in body.cells) + p / 2
    pts = np.array([(x, y) for x, y, _ in body.wheel_contacts()])
    e = float((pts @ d).max())
    return standoff + edge - s_c, body.deck_z(c) if 'arm' not in body.attach.get(c, []) else _arm_deck(body, c), e, s_c


def _arm_deck(body, c):
    """Height of the face the arm stands on: the deck plus whatever is mounted below it on that cell."""
    z = BASES[body.cells[c]].height
    for a in body.attach.get(c, []):
        if a == 'arm':
            break
        z += ATTACH[a].height
    return z


def posed_points(body, c, d, x, z_obj, P, up=True):
    """Point masses (m, s along d, t across d) of the posed arm and the object, in the body frame."""
    deck = _arm_deck(body, c)
    p = pose(x, z_obj - deck - ARM.z_s, up)
    if p is None:
        return None
    x1, x2, _ = p
    pp = body.pitch
    cx, cy = c[0] * pp, c[1] * pp
    d = np.asarray(d, float)
    pts = [(ARM.m_root, cx, cy)]
    pts += [(m, cx + d[0] * xx, cy + d[1] * xx) for (_, m), xx in zip(ARM.l1_masses, x1)]
    pts += [(m, cx + d[0] * xx, cy + d[1] * xx) for (_, m), xx in zip(ARM.l2_masses, x2)]
    if P:
        pts.append((P, cx + d[0] * x, cy + d[1] * x))
    return pts


def p_tip_cf(body, c, d, standoff, z_obj, up=True, m=mech.TIP_MARGIN):
    """Closed form: heaviest object the body holds at `standoff` beyond its edge along d with the arm on cell c,
    by moment balance about the four support edges (rectangular support). inf if the reach direction never binds;
    -1 if the body with the posed, empty arm already breaches the margin."""
    x, _, _, _ = geometry(body, c, d, standoff)
    pts = posed_points(body, c, d, x, z_obj, 0.0, up)
    if pts is None:
        return -1.0
    base = _without_arm(body, c).masses()
    ms = np.r_[base[:, 0], [q[0] for q in pts]]
    xs = np.r_[base[:, 1], [q[1] for q in pts]]
    ys = np.r_[base[:, 2], [q[2] for q in pts]]
    M0 = ms.sum()
    c0 = np.array([(ms * xs).sum(), (ms * ys).sum()]) / M0
    w = np.array([(x_, y_) for x_, y_, _ in body.wheel_contacts()])
    pp = body.pitch
    dd = np.asarray(d, float)
    obj = np.array([c[0] * pp, c[1] * pp]) + dd * x
    best = math.inf
    for n in _dirs():
        n = np.asarray(n, float)
        e = float((w @ n).max())
        s0, sP = float(c0 @ n), float(obj @ n)
        room = e - m - s0                   # the empty posed body's margin beyond m along n
        if room < -1e-12:
            return -1.0
        if sP - e + m > 1e-12:
            best = min(best, M0 * room / (sP - e + m))
    return best


def p_tip_num(body, c, d, standoff, z_obj, up=True, hi=1000.0, iters=60):
    """Numeric: bisection on the payload with forge.cap.mech.tip_margin on a Body carrying the posed arm and the
    object as point items (the arm attachment itself removed from cell c)."""
    x, _, _, _ = geometry(body, c, d, standoff)
    if posed_points(body, c, d, x, z_obj, 0.0, up) is None:
        return -1.0

    def ok(P):
        pts = posed_points(body, c, d, x, z_obj, P, up)
        b = _without_arm(body, c)
        for mm, px, py in pts:
            if mm > 0:
                b.items.append(Item(mm, None, 0.0, 0.0, 0.0, pos=(px, py)))
        return mech.tip_margin(b) >= mech.TIP_MARGIN - 1e-12
    if not ok(0.0):
        return -1.0
    if ok(hi):
        return math.inf
    lo = 0.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def capacity(body, standoff, z_obj, conn=None, detail=False):
    """Heaviest object (kg) the body can grasp-and-place `standoff` m beyond its edge at height z_obj (m above the
    floor): the best arm cell and direction of min(chain, tip). 0 without an arm or out of reach."""
    best, arg = 0.0, None
    for c in arm_cells(body):
        deck = _arm_deck(body, c)
        for d in _dirs():
            x, _, _, _ = geometry(body, c, d, standoff)
            Pc, used = chain_payload(x, z_obj - deck, conn)
            if used is None or Pc <= best:
                continue
            Pt = p_tip_cf(body, c, d, standoff, z_obj, used[0])
            P = min(Pc, Pt)
            if P > best:
                best, arg = P, (c, d, x, Pc, Pt)
    return (best, arg) if detail else best


def check():
    """Closed-form tip law vs the numeric tip check on mech, over rows, a block, standoffs and heights; plus the
    capacity table of the shapes the planner forms. Returns [(rule, case, closed form, numeric, agree)]."""
    out = []
    shapes = {'1': [(0, 0)], 'row2': [(0, 0), (1, 0)], 'row3': [(0, 0), (1, 0), (2, 0)],
              'block2x2': [(0, 0), (1, 0), (0, 1), (1, 1)], 'row4': [(k, 0) for k in range(4)]}
    for name, cells in shapes.items():
        for key in ('Bm312', 'Bbig'):
            arm_c = max(cells)
            b = Body({c: key for c in cells}, {arm_c: ['arm']})
            for d in ((1, 0), (0, 1), (-1, 0)):
                for so in (0.05, 0.2, 0.35, 0.5):
                    for z in (0.2, 0.5, 0.8):
                        x, _, _, _ = geometry(b, arm_c, d, so)
                        if pose(x, z - _arm_deck(b, arm_c) - ARM.z_s) is None:
                            continue
                        cf = p_tip_cf(b, arm_c, d, so, z)
                        num = p_tip_num(b, arm_c, d, so, z)
                        big = lambda v: v > 1000.0              # beyond the numeric bracket: never binds
                        agree = ((big(cf) and big(num)) or (cf < 0 and num < 0)
                                 or abs(cf - num) < 1e-6 * max(1.0, cf))
                        out.append(('ARM-tip', f'{name} {key} d={d} standoff={so} z={z}',
                                    round(float(cf), 4) if math.isfinite(cf) else cf,
                                    round(float(num), 4) if math.isfinite(num) else num, bool(agree)))
    return out


if __name__ == '__main__':
    rows = check()
    print(f'{sum(r[4] for r in rows)}/{len(rows)} agree')
    for r in rows:
        if not r[4]:
            print(r)
    for name, cells in (('1', [(0, 0)]), ('row2', [(0, 0), (1, 0)]), ('row3', [(k, 0) for k in range(3)]),
                        ('block2x2', [(0, 0), (1, 0), (0, 1), (1, 1)])):
        b = Body({c: 'Bm312' for c in cells}, {max(cells): ['arm']})
        print(name, [round(capacity(b, so, 0.5), 2) for so in (0.05, 0.15, 0.25, 0.35, 0.45, 0.55)])
