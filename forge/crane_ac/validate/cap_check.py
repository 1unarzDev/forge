"""Physics check of the analytic capability layer (forge.cap.mech) and the closed-form rules (forge.cap.rules R1-R7)
on catalogue-v2 assemblies, in CRANE-AC and in the MuJoCo twin.

    NUMBA_NUM_THREADS=8 PYTHONPATH=. .venv/bin/python -m forge.crane_ac.validate.cap_check [--only B1,B3]

Writes results/crane_ac/cap_check.csv: check, case, analytic, crane, mujoco, unit, agree, note.

B1 speed   rows of 1-4 latched Bm312 bases, centred payload 0/20/40 kg (and 10 kg on one base for R1), climbing
           0/5/10 deg at full duty (every motor on its speed-torque line).  Steady speed vs mech.speed (V_OPS
           lifted, sustained=False; R4 v_n is the same expression).  Continuous-torque flag (window-mean |tau| per
           wheel > tau_cont) per case, and the fewest bases without the flag vs R3 n_min.
B2 slope   steepest slope 1 and 3 bases climb from rest at full duty (bisection; climbing = uphill speed > 5 mm/s
           after 2.5 s), mu in {0.31, 0.6, 0.75}, vs R2 theta* = atan(mu / sqrt(2) - c).
B3 gap     rows of 1-4 bases cross a trench at 0.2 m/s (speed loop); widest gap crossed with no wheel centre more
           than r/2 below its rest height and tilt < 10 deg, vs R6 g_max(n).
B4 stack   one base and a 2-wide block (row of 2 driven along its length) with a 30 kg payload raised on a mast,
           descending a 5 / 10 deg slope and braking at 0.5 m/s^2; the downhill tip margin (centre of pressure of the
           wheel normal forces to the downhill wheel line) is measured at three CoM heights and the height where it
           falls to TIP_MARGIN is interpolated, vs R7 h_max.
B5 carry   two separate single bases carry one rigid 2.0 m, 80 kg plank at its ends (box-on-deck contact, unlatched),
           driving straight 0.5 m/s with identical commands; plank centred and 0.15 m off centre.  Deck support
           loads and wheel loads vs mech.normal_loads (each carrier with its lever-rule share), formation keeping
           (spacing change, plank slip on the decks).
B6 R1      v(n bases, n P) against v(1 base, P) from the B1 runs.

Contacts: V2_CONTACT_K / V2_CONTACT_C (CRANE), V2_MJ_SOLREF (MuJoCo); slopes tilt gravity.  Agreement tolerances are
in each row's note.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

import numpy as np

from forge.cap import mech, rules
from forge.cap.body import Body, Item
from forge.crane_ac import params as P
from forge.crane_ac import v2
from forge.crane_ac.model import BOX, Assembly, Geom, Module, Part, box_inertia, part_poses
from forge.crane_ac.validate.common import Twin, static_com, tilt_of
from forge.spec.catalog_v2 import BASES

KEY = 'Bm312'
B = BASES[KEY]
R_W = B.wheel.radius
COLS = ('check', 'case', 'analytic', 'crane', 'mujoco', 'unit', 'agree', 'note')
OUT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'crane_ac',
                                    'cap_check.csv'))
ENG = ('crane', 'mujoco')


def twin(asm, **kw):
    return Twin(asm, k=P.V2_CONTACT_K, c=P.V2_CONTACT_C, mj_solref=P.V2_MJ_SOLREF, **kw)


def g_climb(deg):
    th = math.radians(deg)                     # climbing toward +x
    return P.G * np.array([-math.sin(th), 0.0, -math.cos(th)])


def mech_speed(body, deg, mu=None):
    old = mech.V_OPS
    mech.V_OPS = 99.0
    try:
        return mech.speed(body, math.radians(deg), mu=mu, sustained=False, faces=False)   # drive only (B1)
    finally:
        mech.V_OPS = old


def mbody(n, Pk, z=0.1):
    b = Body.row(n, KEY)
    if Pk:
        b.items.append(Item(Pk, None, z))
    return b


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-9)


# ------------------------------------------------------------------------------------------------ B1 / B6 speed
B1_CASES = [(n, Pk) for n in (1, 2, 3, 4) for Pk in (0.0, 20.0, 40.0)] + [(1, 10.0)]
B1_SLOPES = (0, 5, 10)
SPEED_TOL = 0.03


def run_speed(n, Pk, deg, T=3.0):
    tw = twin(v2.row(n, KEY, payload=Pk))
    wl = v2.wheel_links(tw.comp)
    nb = len(tw.comp.links)

    def ctrl(t):
        r = np.zeros(nb)
        if t >= 0.2:
            r[wl] = v2.FULL
        return r
    g = g_climb(deg)
    rec = tw.run(T, ctrl, grav=lambda t: g, every=5)
    flag = v2.ContinuousFlag(B.motor.tau_cont, 5 * P.DT)
    out = {}
    for e in ENG:
        t, q = rec[e]['t'], rec[e]['q']
        s = t > T - 1.0
        v = float(np.polyfit(t[s], q[s, 0], 1)[0])
        tau, fl = flag(rec[e]['act'][:, wl])
        out[e] = dict(v=v, tau=tau, flag=fl, ydrift=float(q[-1, 1] - q[0, 1]))
    return out


def b1_rows(res):
    rows = []
    for (n, Pk, deg), r in res.items():
        body = mbody(n, Pk)
        a = mech_speed(body, deg)
        vn = rules.v_n(n, Pk, math.radians(deg), KEY, v_ops=99.0)
        ag = all(rel(r[e]['v'], a) <= SPEED_TOL for e in ENG)
        F = mech.required_force(body, math.radians(deg))
        tau_req = F * R_W / (4 * n)
        rows.append(dict(check='B1 speed', case=f'n={n} P={Pk:g} slope={deg}', analytic=a, crane=r['crane']['v'],
                         mujoco=r['mujoco']['v'], unit='m/s', agree=ag,
                         note=f'full duty; R4 v_n {vn:.4f}; tol {SPEED_TOL:.0%}; wheel |tau| CRANE '
                              f'{r["crane"]["tau"]:.3f} MuJoCo {r["mujoco"]["tau"]:.3f} vs F r / 4n {tau_req:.3f} N m'))
        a_fl = tau_req > B.motor.tau_cont
        rows.append(dict(check='B1 continuous', case=f'n={n} P={Pk:g} slope={deg}', analytic=int(a_fl),
                         crane=int(r['crane']['flag']), mujoco=int(r['mujoco']['flag']), unit='flag',
                         agree=(r['crane']['flag'] == a_fl and r['mujoco']['flag'] == a_fl),
                         note=f'1 = mean wheel torque above tau_cont {B.motor.tau_cont:.3f} N m (cont_frac '
                              f'{B.motor.cont_frac}); analytic from F r / 4n'))
    # R3: fewest bases without the continuous flag, per (P, slope)
    for Pk in (0.0, 20.0, 40.0):
        for deg in B1_SLOPES:
            nm = rules.n_min(Pk, math.radians(deg), KEY)
            sim = {}
            for e in ENG:
                ok = [n for n in (1, 2, 3, 4) if (n, Pk, deg) in res and not res[(n, Pk, deg)][e]['flag']]
                sim[e] = min(ok) if ok else math.inf
            ag = all((sim[e] == nm) or (nm > 4 and sim[e] == math.inf) for e in ENG)
            rows.append(dict(check='R3 n_min', case=f'P={Pk:g} slope={deg}', analytic=nm, crane=sim['crane'],
                             mujoco=sim['mujoco'], unit='bases', agree=ag,
                             note='fewest latched bases (1-4 simulated) whose wheels stay under tau_cont'))
    # R1 replication
    for (n, Pn, P1) in ((2, 20.0, 10.0), (4, 40.0, 10.0), (2, 40.0, 20.0)):
        for deg in B1_SLOPES:
            a, b = res.get((n, Pn, deg)), res.get((1, P1, deg))
            if a is None or b is None:
                continue
            d = {e: a[e]['v'] / b[e]['v'] - 1 for e in ENG}
            rows.append(dict(check='R1 replication', case=f'v(n={n} P={Pn:g}) / v(n=1 P={P1:g}) slope={deg}',
                             analytic=1.0, crane=1 + d['crane'], mujoco=1 + d['mujoco'], unit='ratio',
                             agree=all(abs(d[e]) <= 0.01 for e in ENG), note='R1: equal speeds; tol 1 %'))
    return rows


def b1():
    res = {}
    for (n, Pk) in B1_CASES:
        for deg in B1_SLOPES:
            res[(n, Pk, deg)] = run_speed(n, Pk, deg)
    return b1_rows(res)


# ------------------------------------------------------------------------------------------------ B2 slope
def climbs(n, mu, deg, engine, T=2.5):
    tw = twin(v2.row(n, KEY, mu=mu))
    wl = v2.wheel_links(tw.comp)
    nb = len(tw.comp.links)
    row = np.zeros(nb)
    row[wl] = v2.FULL
    g = g_climb(deg)
    rec = tw.run(T, lambda t: row if t >= 0.1 else np.zeros(nb), grav=lambda t: g, every=5, engines=(engine,))
    t, q = rec[engine]['t'], rec[engine]['q']
    s = t > T - 0.5
    return float(np.polyfit(t[s], q[s, 0], 1)[0]) > 0.005


def max_slope(n, mu, engine, lo=0.0, hi=40.0, iters=9):
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if climbs(n, mu, mid, engine) else (lo, mid)
    return 0.5 * (lo + hi)


def b2():
    rows = []
    for mu in (0.31, 0.6, 0.75):
        ts = math.degrees(rules.theta_star(mu, B.wheel.c_rr))
        for n in (1, 3):
            r = {e: max_slope(n, mu, e) for e in ENG}
            rows.append(dict(check='B2 max slope', case=f'n={n} mu={mu}', analytic=ts, crane=r['crane'],
                             mujoco=r['mujoco'], unit='deg', agree=all(abs(r[e] - ts) <= 0.5 for e in ENG),
                             note=f'R2 theta* = atan(mu/sqrt2) (rolling resistance c = {B.wheel.c_rr} is a wheel '
                                  f'moment, both engines); climb from rest at full duty; bisection 0.08 deg; '
                                  f'tol 0.5 deg'))
    return rows


# ------------------------------------------------------------------------------------------------ B3 gap
GAP_X0 = 0.5
GAP_V = 0.2


def gap_run(n, gap, engine):
    p = B.pitch
    x_front = (n - 1) * p + B.wx
    asm = v2.row(n, KEY, x0=GAP_X0 - 0.10 - x_front)
    tw = twin(asm, gap=(GAP_X0, GAP_X0 + gap))
    comp = tw.comp
    wl = v2.wheel_links(comp)
    nb = len(comp.links)
    dist = 0.10 + gap + (n - 1) * p + 2 * B.wx + 0.10
    T = dist / GAP_V + 1.5

    def ctrl(t):
        r = np.zeros(nb)
        r[wl] = GAP_V / R_W * min(1.0, max(0.0, (t - 0.1) / 0.5))
        return r
    rec = tw.run(T, ctrl, every=10, engines=(engine,))
    q = rec[engine]['q']
    z_rest = v2.wheel_xy(comp, q[0])[:, 2].mean()
    sink, xs = 0.0, None
    for qq in q:
        w = v2.wheel_xy(comp, qq)
        sink = max(sink, float(z_rest - w[:, 2].min()))
        xs = w[:, 0]
    tilt = float(np.degrees(tilt_of(q[:, 3:7])).max())
    crossed = bool(xs.min() > GAP_X0 + gap + 0.02)
    ok = crossed and sink < R_W / 2 and tilt < 10.0
    return ok, sink, tilt, crossed


def widest_gap(n, engine, step=0.02, refine=3):
    gmax = rules.gap_max(n, KEY)
    last_ok, info = 0.0, None
    g = step
    first_fail = None
    while g <= gmax + 0.16:
        ok, sink, tilt, cr = gap_run(n, g, engine)
        if not ok:
            first_fail = g
            info = (sink, tilt, cr)
            break
        last_ok = g
        g += step
    if first_fail is None:
        return last_ok, 'no failure in range'
    lo, hi = last_ok, first_fail
    for _ in range(refine):
        mid = 0.5 * (lo + hi)
        ok, sink, tilt, cr = gap_run(n, mid, engine)
        if ok:
            lo = mid
        else:
            hi, info = mid, (sink, tilt, cr)
    sink, tilt, cr = info
    why = 'did not cross' if not cr else ('wheel dropped' if sink >= R_W / 2 else 'tipped')
    return lo, f'first failure {hi:.3f} m: {why} (sink {1e3 * sink:.0f} mm, tilt {tilt:.1f} deg)'


def b3():
    rows = []
    for n in (1, 2, 3, 4):
        r = {e: widest_gap(n, e) for e in ENG}
        a = rules.gap_max(n, KEY)
        rows.append(dict(check='B3 gap', case=f'n={n}', analytic=a, crane=r['crane'][0], mujoco=r['mujoco'][0],
                         unit='m', agree=all(abs(r[e][0] - a) <= 0.02 for e in ENG),
                         note=f'R6 g_max = geometric term + K_GAP x D (K_GAP {mech.K_GAP}, D {2 * R_W:.2f} m); '
                              f'{GAP_V} m/s; '
                              f'tol 0.02 m. CRANE {r["crane"][1]}. MuJoCo {r["mujoco"][1]}'))
    return rows


# ------------------------------------------------------------------------------------------------ B4 stack height
B4_M = 30.0
B4_A = mech.A_BRAKE
B4_V0 = 0.4


def brake_margin(n, z_item, deg):
    """Mean downhill tip margin while braking at B4_A descending `deg` (downhill = +x), and the measured decel."""
    tw = twin(v2.row(n, KEY, payload=B4_M, z_item=z_item))
    comp = tw.comp
    wl = v2.wheel_links(comp)
    wg = v2.wheel_geoms(comp)
    nb = len(comp.links)
    th = math.radians(deg)
    g = P.G * np.array([math.sin(th), 0.0, -math.cos(th)])
    t_acc, t_b = 0.3, 0.3 + B4_V0 / B4_A + 0.5
    T = t_b + B4_V0 / B4_A + 0.5

    def vref(t):
        if t < t_acc:
            return 0.0
        if t < t_b:
            return min(B4_V0, B4_A * (t - t_acc))
        return max(0.0, B4_V0 - B4_A * (t - t_b))

    def ctrl(t):
        r = np.zeros(nb)
        r[wl] = vref(t) / R_W
        return r
    rec = tw.run(T, ctrl, grav=lambda t: g, every=2)
    # wheel contact x in the body frame: wheel centres at rest (body frame = world at t = 0, root yaw ~ 0)
    xw = v2.wheel_xy(comp, comp.q0)[:, 0] - comp.q0[0]
    x_front = xw.max()
    out = {}
    for e in ENG:
        t, q, gf = rec[e]['t'], rec[e]['q'], rec[e]['gfn'][:, wg]
        s = (t > t_b + 0.25) & (t < t_b + 0.65)
        cop = (gf[s] * xw).sum(1) / gf[s].sum(1)
        margin = float(np.mean(x_front - cop))
        acc = float(-np.polyfit(t[s], np.gradient(q[s, 0], t[s]), 1)[0])
        out[e] = (margin, acc)
    c, mt = static_com(comp, comp.q0)
    return out, float(c[2]), mt                     # CoM height above the floor


def b4():
    rows = []
    hz_deck = B.height
    for n, s_edge, lab in ((1, B.wx, '1 base'), (2, B.pitch / 2 + B.wx, '2-wide block')):
        for deg in (5, 10):
            th = math.radians(deg)
            hm = rules.h_max(s_edge, th)
            m0 = n * B.mass
            pts = {e: [] for e in ENG}
            accs = {e: [] for e in ENG}
            for f in (0.3, 0.6, 0.9):
                hc = f * hm
                zi = (hc * (m0 + B4_M) - m0 * B.com_z) / B4_M - hz_deck
                res, hc_sim, _ = brake_margin(n, zi, deg)
                for e in ENG:
                    pts[e].append((hc_sim, res[e][0]))
                    accs[e].append(res[e][1])
            hs = {}
            for e in ENG:
                x = np.array(pts[e])
                k, b0 = np.polyfit(x[:, 0], x[:, 1], 1)            # margin = b0 + k h
                hs[e] = (mech.TIP_MARGIN - b0) / k
            ag = all(rel(hs[e], hm) <= 0.05 for e in ENG)
            rows.append(dict(check='B4 stack height', case=f'{lab} slope={deg} brake={B4_A}', analytic=hm,
                             crane=hs['crane'], mujoco=hs['mujoco'], unit='m', agree=ag,
                             note=f'R7 h_max (CoM height, s = {s_edge:.3f} m, margin {mech.TIP_MARGIN} m); measured '
                                  f'margin fit through CoM heights 0.3/0.6/0.9 h_max; measured decel CRANE '
                                  f'{np.mean(accs["crane"]):.3f} MuJoCo {np.mean(accs["mujoco"]):.3f} m/s^2; tol 5 %'))
    return rows


# ------------------------------------------------------------------------------------------------ B5 coalition carry
PLANK_M, PLANK_L, PLANK_W, PLANK_H = 80.0, 2.0, 0.30, 0.05


def plank(name):
    part = Part('body', PLANK_M, (0, 0, 0), box_inertia(PLANK_M, (PLANK_L, PLANK_W, PLANK_H)),
                [Geom(BOX, size=(PLANK_L / 2, PLANK_W / 2, PLANK_H / 2), mu=P.V2_ITEM_MU, ground=False,
                      pairable=True, name='box')])
    return Module(name, [part], {}, kind='item')


def carry_run(offset, v=0.5, T=6.0):
    zc_box, hz = v2.box_z()
    span = PLANK_L - B.pitch                      # carriers centred under the plank ends
    asm = Assembly()
    asm.add(v2.vbase('A', KEY), pose=(np.eye(3), (-span / 2, 0.0, zc_box)))
    asm.add(v2.vbase('C', KEY), pose=(np.eye(3), (span / 2, 0.0, zc_box)))
    asm.add(plank('X'), pose=(np.eye(3), (offset, 0.0, B.height + PLANK_H / 2)))
    pairs = [('X', 'body', 'box', 'A', 'chassis', 'box', P.V2_ITEM_MU),
             ('X', 'body', 'box', 'C', 'chassis', 'box', P.V2_ITEM_MU)]
    tw = twin(asm, pairs=pairs)
    comp = tw.comp
    wl = v2.wheel_links(comp)
    nb = len(comp.links)

    def ctrl(t):
        r = np.zeros(nb)
        if t < 0.5:
            vv = 0.0
        elif t < 1.5:
            vv = v * (t - 0.5)
        elif t < T - 1.5:
            vv = v
        else:
            vv = max(0.0, v * (1 - (t - (T - 1.5))))
        r[wl] = vv / R_W
        return r
    rec = tw.run(T, ctrl, every=5)
    gA, gC = comp.geom_index['A/chassis/box'], comp.geom_index['C/chassis/box']
    wA = [k for k in v2.wheel_geoms(comp) if comp.geom_names[k].startswith('A/')]
    wC = [k for k in v2.wheel_geoms(comp) if comp.geom_names[k].startswith('C/')]
    out = {}
    for e in ENG:
        t, q, gf = rec[e]['t'], rec[e]['q'], rec[e]['gfn']
        st = int(np.argmax(t >= 0.45))
        cr = (t > 2.0) & (t < T - 1.6)
        sep, slipA, slipC = [], [], []
        for qq in q:
            pp = part_poses(comp, qq)
            RA, pA = pp[('A', 'chassis')]
            RC, pC = pp[('C', 'chassis')]
            px = pp[('X', 'body')][1]
            sep.append(np.linalg.norm(pC - pA))
            slipA.append(RA.T @ (px - pA))
            slipC.append(RC.T @ (px - pC))
        sep, slipA, slipC = np.array(sep), np.array(slipA), np.array(slipC)
        out[e] = dict(supA=float(gf[st, gA]), supC=float(gf[st, gC]), supA_cr=float(gf[cr, gA].mean()),
                      supC_cr=float(gf[cr, gC].mean()), wA=gf[st, wA], wC=gf[st, wC],
                      dsep=float(np.abs(sep - sep[0]).max()),
                      slip=float(max(np.linalg.norm(slipA[:, :2] - slipA[0, :2], axis=1).max(),
                                     np.linalg.norm(slipC[:, :2] - slipC[0, :2], axis=1).max())),
                      dist=float(q[-1, 0] - q[0, 0]))
    return out, span


def b5():
    rows = []
    for off in (0.0, 0.15):
        r, span = carry_run(off)
        # lever rule about the centroids of the two plank-deck contact patches (rigid plank, flat decks)
        pc = []
        for xc in (-span / 2, span / 2):
            lo, hi = max(off - PLANK_L / 2, xc - B.pitch / 2), min(off + PLANK_L / 2, xc + B.pitch / 2)
            pc.append(0.5 * (lo + hi))
        shareC = (off - pc[0]) / (pc[1] - pc[0])
        mC, mA = PLANK_M * shareC, PLANK_M * (1 - shareC)
        for nm, mm, key in (('A (rear)', mA, 'supA'), ('C (front)', mC, 'supC')):
            a = mm * P.G
            rows.append(dict(check='B5 carry support', case=f'offset={off} carrier {nm}', analytic=a,
                             crane=r['crane'][key], mujoco=r['mujoco'][key], unit='N',
                             agree=all(rel(r[e][key], a) <= 0.02 for e in ENG),
                             note=f'plank-on-deck normal force at rest; lever rule about the patch centroids '
                                  f'{pc[0]:.3f} / {pc[1]:.3f} m; cruise mean CRANE '
                                  f'{r["crane"][key + "_cr"]:.1f} MuJoCo {r["mujoco"][key + "_cr"]:.1f} N; tol 2 %'))
        for nm, mm, key, k in (('A (rear)', mA, 'wA', 0), ('C (front)', mC, 'wC', 1)):
            xc = (-span / 2, span / 2)[k]
            body = Body({(0, 0): KEY}, items=[Item(mm, None, PLANK_H / 2, pos=(pc[k] - xc, 0.0))])
            a = mech.normal_loads(body)
            dev = {e: float(np.abs(np.sort(r[e][key]) - np.sort(a)).max()) for e in ENG}
            rows.append(dict(check='B5 carry wheel loads', case=f'offset={off} carrier {nm}', analytic=float(a.max()),
                             crane=float(r['crane'][key].max()), mujoco=float(r['mujoco'][key].max()), unit='N',
                             agree=all(dev[e] <= 0.03 * a.max() for e in ENG),
                             note=f'max wheel load at rest vs mech.normal_loads(base + lever-rule share at the '
                                  f'patch centroid, Item.pos {pc[k] - xc:+.3f} m); max '
                                  f'per-wheel deviation CRANE {dev["crane"]:.2f} MuJoCo {dev["mujoco"]:.2f} N; tol 3 %'))
        rows.append(dict(check='B5 formation', case=f'offset={off} spacing change', analytic=0.0,
                         crane=1e3 * r['crane']['dsep'], mujoco=1e3 * r['mujoco']['dsep'], unit='mm',
                         agree=all(r[e]['dsep'] < 0.005 for e in ENG),
                         note=f'identical speed-loop commands 0.5 m/s, no coupling but the plank; distance driven '
                              f'CRANE {r["crane"]["dist"]:.2f} MuJoCo {r["mujoco"]["dist"]:.2f} m; holds if < 5 mm'))
        rows.append(dict(check='B5 formation', case=f'offset={off} plank slip on decks', analytic=0.0,
                         crane=1e3 * r['crane']['slip'], mujoco=1e3 * r['mujoco']['slip'], unit='mm',
                         agree=all(r[e]['slip'] < 0.005 for e in ENG), note='max plank displacement on either deck'))
    return rows


# ------------------------------------------------------------------------------------------------ driver
SECTIONS = dict(B1=b1, B2=b2, B3=b3, B4=b4, B5=b5)


def _cell(v):
    if isinstance(v, (bool, np.bool_)):
        return 'yes' if v else 'NO'
    if isinstance(v, (float, np.floating)):
        return 'inf' if math.isinf(v) else ('' if math.isnan(v) else f'{float(v):.6g}')
    return str(v)


def write(rows, path=OUT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: _cell(r.get(c, '')) for c in COLS})


def load(path=OUT):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='')
    a = ap.parse_args(argv)
    todo = [s for s in SECTIONS if not a.only or s in a.only.split(',')]
    rows = load()
    for s in todo:
        t = time.time()
        new = SECTIONS[s]()
        tag = {'B1': ('B1', 'R3', 'R1')}.get(s, (s,))
        rows = [r for r in rows if r['check'].split()[0] not in tag] + new
        order = ['B1', 'R3', 'R1', 'B2', 'B3', 'B4', 'B5']
        rows.sort(key=lambda r: order.index(r['check'].split()[0]) if r['check'].split()[0] in order else 99)
        write(rows)
        print(f'{s}: {len(new)} rows, {time.time() - t:.0f} s', flush=True)
    print(OUT)


if __name__ == '__main__':
    main()
