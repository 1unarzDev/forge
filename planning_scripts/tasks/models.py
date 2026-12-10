"""Analytic feasibility/cost models: family(p) -> {embodiment: (feasible, bill, exec_time_s)}.
Quasi-static sketches only; the simulator decides. J = exec_time + T_MOD * n_modules."""
import math
from ref import *
ceil = math.ceil
def nmod(b): return sum(b.values())
def cost(b, t): return t + T_MOD * nmod(b)
def add(*bs):
    o = {}
    for b in bs:
        for k, v in b.items(): o[k] = o.get(k, 0) + v
    return {k: v for k, v in o.items() if v}
UNIT = dict(base=1, batt=1)

# ---------- F1 elevated pick/place on a shelf: height h, depth d, mass m, object length len
def f1_terms(x, m, link, a, m_central, n_cw):
    nf = ceil(x / 0.30); mf = nf * link['m']; tip = m + GRIP['m']
    Mel = g * x * (tip + mf / 2)                                    # moment at elbow / mast top
    over = tip * (x - a) + mf * (x / 2 - a)
    stab = m_central * a + n_cw * BATT['m'] * (a + 0.13)
    return Mel, over <= stab, nf
def f1(p):
    h, d, m = p['h'], p['d'], p['m']; x = d + 0.15; o = {}
    nu = max(0, ceil((h - 0.20) / 0.30)); a0 = BASE_W['a']; a1 = a0 + OUTR['ext']
    Mel, tip_ok, nf = f1_terms(x, m, LINK, a0, MB + 2 * J['M']['m'] + nu * LINK['m'], 0)
    o['light_arm'] = (Mel <= 12 and tip_ok, add(UNIT, dict(JM=2, link=nu + nf, grip=1)), 8 + 2 * h)
    Mel, tip_ok, nf = f1_terms(x, m, LINK, a1, MB + 2 * J['M']['m'] + nu * LINK['m'] + 0.5, 0)
    o['light_arm+outr'] = (Mel <= 12 and tip_ok, add(UNIT, dict(JM=2, link=nu + nf, grip=1, outr=1)), 8 + 2 * h)
    Mel, tip_ok, nf = f1_terms(x, m, RLINK, a1, MB + J['H']['m'] + J['M']['m'] + nu * RLINK['m'] + 0.5, 1)
    o['heavy_arm+outr+cw'] = (Mel <= 40 and tip_ok, add(UNIT, dict(JH=1, JM=1, rlink=nu + nf, grip=1, outr=1, batt=1)), 14 + 2 * h)
    nt = max(1, ceil((h - 0.20) / 0.65)); reach_ok = (0.20 + 0.35 * nt <= h <= 0.20 + 0.65 * nt) and nt <= 3
    Mel, tip_ok, nf = f1_terms(x, m, LINK, a0, MB + nt * TELE['m'] + J['M']['m'], 0)
    o['mast'] = (reach_ok and Mel <= 12 and tip_ok, add(UNIT, dict(tele=nt, JM=1, link=nf, grip=1)),
                 6 + max(0, h - 0.20 - 0.35 * nt) / TELE['v'])
    Mel, tip_ok, nf = f1_terms(x, m / 2, LINK, a1, MB + 2 * J['M']['m'] + nu * LINK['m'] + 0.5, 0)
    o['dual_light+outr'] = (p.get('len', 0.3) >= 0.25 and Mel <= 12 and tip_ok,
                            add(UNIT, UNIT, dict(JM=4, link=2 * (nu + nf), grip=2, outr=2)), 12 + 2 * h)
    return o

# ---------- F2 confined reach: aperture w, depth d, lateral offset s, mass m, on floor?
def phi_max(w, c, t=0.05):
    """max inclination of a bar of section c through a slot w in a wall of thickness t: c/cos(phi)+t*tan(phi)<=w"""
    if w < c: return -1.0
    return math.acos(min(1.0, c / math.hypot(w, t))) - math.atan2(t, w)
def f2(p):
    w, d, s, m, floor = p['w'], p['d'], p['s'], p['m'], p['floor']; x = d + 0.20; o = {}
    o['scout'] = (w >= 0.32 and (m <= 1.0 or (floor and m <= 6)), add(UNIT, dict(JL=1, grip=1)), 5 + 2 * (d + 1) / 0.5)
    n = ceil(x / 0.30)
    def arm(link, tau, cs, mc, ncw, a):
        ph = phi_max(w, cs); bend = ph < 0 or s > d * math.tan(max(ph, 0))
        Msh = g * x * (m + GRIP['m'] + (0.3 if bend else 0) + n * link['m'] / 2)
        tipm = m + GRIP['m']
        ok_tip = tipm * (x - a) + n * link['m'] * (x / 2 - a) <= mc * a + ncw * (a + 0.13)
        return (w >= cs + 0.01 and Msh <= tau and ok_tip), bend
    ok, bend = arm(LINK, 12, 0.08, MB + 0.7, 0, 0.13)
    ok2, _ = arm(LINK, 12, 0.08, MB + 1.2, 0, 0.33)
    o['slender_arm'] = (ok or ok2, add(UNIT, dict(JM=1, link=n, grip=1, JL=int(bend), outr=int(not ok))), 10)
    ok, bend = arm(RLINK, 40, 0.10, MB + 1.6 + 0.5, 1, 0.33)
    o['heavy_slender'] = (ok, add(UNIT, dict(JH=1, rlink=n, grip=1, JL=int(bend), outr=1, batt=1)), 16)
    nt = ceil(d / 0.30); ph = phi_max(w, 0.08)
    straight = ph >= 0 and s <= d * math.tan(ph)
    lift_ok = floor or g * x * (m + 0.2 + nt * 1.3 / 2) <= TELE['Mlat']
    o['tele_hook'] = (w >= 0.09 and nt <= 2 and straight and lift_ok and m <= 20, add(UNIT, dict(tele=nt, hook=1)), 4 + 2 * d / TELE['v'])
    return o

# ---------- F3 heavy transport: mass M, friction mu, size, passage width wp, distance D
def f3(p):
    M, mu, size, wp, D = p['M'], p['mu'], p['size'], p['wp'], p['D']; o = {}; need = mu * M; fit = size <= wp - 0.02
    k = max(1, ceil(need / (0.8 * MB))); abreast = k * 0.30 <= min(wp, size + 0.10)
    o['push_wheel_k'] = (fit and k <= 4 and (abreast or k <= 3), dict(base=k, batt=k, plate=1), D / 0.3)
    nb = max(1, ceil(need / 0.8 - 3.0))
    o['push_ballast'] = (fit and nb <= 6, dict(base=1, batt=nb, plate=1), D / 0.3)
    kt = max(1, ceil(need / (0.9 * 5.5)))
    o['push_track_k'] = (fit and kt <= 3, dict(track=kt, batt=kt, plate=1), D / 0.2)
    mr = MB + TELE['m'] + 0.5
    wb = M / 2 * g <= TELE['F'] and (M / 2) * 0.10 <= mr * 0.13 and 0.8 * (mr + M / 2) >= mu * M / 2 and size >= 0.2
    o['wheelbarrow'] = (fit and wb, add(UNIT, dict(tele=1, fork=1)), D / 0.3 + 12)
    c2 = M / 2 * g <= TELE['F'] and (M / 2) * 0.10 <= mr * 0.13 and size >= 0.3
    o['carry2'] = (fit and c2, add(UNIT, UNIT, dict(tele=2, fork=2)), D / 0.4 + 15)
    return o

# ---------- F4 fragile grasp: mass m, crush limit Fc, friction mu, under-clearance?
ARM = add(UNIT, dict(JM=2, link=2))
def f4(p):
    m, Fc, mu, under = p['m'], p['Fc'], p['mu'], p['under']; o = {}; Fn = 1.5 * m * g / (2 * mu)
    def t(v): return 3 + 0.05 / max(min(0.3, v), 1e-4)
    o['rigid_grip'] = (max(Fn, 5) + 2 <= Fc and Fn <= 80, add(ARM, dict(grip=1)), t(Fc / math.sqrt(2e4 * 1.0)))
    o['compliant_grip'] = (max(Fn, .5) + .3 <= Fc and Fn <= 15, add(ARM, dict(cgrip=1)), t(Fc / math.sqrt(500 * 0.3)))
    o['grip+cwrist+ft'] = (max(Fn, 1) + .5 <= Fc and Fn <= 80, add(ARM, dict(grip=1, cwrist=1, ft=1)), t(Fc / math.sqrt(500 * 0.8)))
    o['fork_under'] = (under and 1.2 * m * g <= 3 * Fc and m <= 5, add(ARM, dict(fork=1)), 3 + t(3 * Fc / math.sqrt(2e4 * 1.0)))
    o['dual_plate'] = (Fn + 2 <= 3 * Fc and Fn <= 80, add(ARM, ARM, dict(plate=2)), 4 + t(3 * Fc / math.sqrt(2e4 * 2.0)))
    return o

# ---------- F5 terrain: kind in step/gap/slope, value, mu
def h_wheel(mu, r=0.05): return r * 2 * mu ** 2 / (1 + mu ** 2)           # pushed driven wheel, see doc
def h_track(mu, half=0.20): return half * math.sin(math.atan(mu))
def f5(p):
    kind, v, mu = p['kind'], p['v'], p['mu']; mut = min(1.0, mu + 0.1); o = {}
    if kind == 'step':
        ok = dict(w=v <= h_wheel(mu), t=v <= h_track(mut), a2=v <= 0.22 and mu >= 0.35, a3=v <= 0.40 and mu >= 0.35, j=v <= 0.15)
    elif kind == 'gap':
        drop = lambda gp: 0.05 - math.sqrt(max(0.05 ** 2 - (gp / 2) ** 2, 0))
        ok = dict(w=v < 0.10 and drop(v) <= h_wheel(mu), t=v <= 0.18, a2=v <= 0.30, a3=v <= 0.55, j=False)
    else:
        th = math.radians(v); ok = dict(w=math.tan(th) <= mu, t=math.tan(th) <= mut, a2=math.tan(th) <= mu, a3=math.tan(th) <= mu, j=False)
    o['wheel'] = (ok['w'], dict(base=1, batt=1), 2)
    o['track'] = (ok['t'], dict(track=1, batt=1), 4)
    o['artic2'] = (ok['a2'], dict(base=2, batt=1, JM=1), 10)
    o['artic3'] = (ok['a3'], dict(base=3, batt=1, JH=1, JM=1), 18)
    o['jack_walker'] = (ok['j'], dict(base=1, batt=1, tele=1, foot=1), 6 + 2 * v / TELE['v'])
    return o

# ---------- F6 valve: torque tau, turns, height hv, vertical axis?, free floor radius cfree
def f6(p):
    tau, turns, hv, vert, cfree = p['tau'], p['turns'], p['hv'], p['vert'], p['cfree']; o = {}
    nl = max(1, ceil(max(hv - 0.2, 0.1) / 0.30)); ang = turns * 2 * math.pi
    for jn, key in (('L', 'JL'), ('M', 'JM'), ('H', 'JH')):
        mt = MB + J[jn]['m'] + 0.7 + nl * 0.2 + 0.4
        for no in (0, 2):
            mtt = mt + no * 0.5
            react = 0.8 * mtt * g * 0.12 if vert else mtt * g * (0.13 + (0.20 if no else 0))
            if vert and no: react = 0.8 * mtt * g * 0.30
            b = add(UNIT, dict(JM=1, link=nl, grip=1, outr=no)); b[key] = b.get(key, 0) + 1
            o['wrist_%s%s' % (jn, '+outr' if no else '')] = (tau <= J[jn]['tau'] and tau <= react, b, 5 + ang / J[jn]['w'])
    for link, name, key in ((LINK, 'crank_light', 'link'), (RLINK, 'crank_reinf', 'rlink')):
        best = None
        for n in (1, 2, 3):
            L = 0.30 * n; mt = MB + n * link['m'] + 0.3
            if vert and hv <= 0.40 and cfree >= L + 0.35 and tau <= link['M'] and tau <= 0.8 * mt * g * L:
                best = (n, L); break
        b = add(UNIT, {key: best[0] if best else 1, 'hook': 1})
        o[name] = (best is not None, b, 5 + ang * (best[1] if best else 1) / 0.3)
    o['tele_ratchet+anchor'] = (tau <= TELE['F'] * 0.10 and hv <= 1.0, add(UNIT, dict(tele=1, anchor=1, hook=1)), 5 + ang * 20.0)
    return o

# ---------- F7 lift/brace: load W [N] at lift point, rise delta, under-clearance c0
def f7(p):
    W, dl, c0 = p['W'], p['delta'], p['c0']; o = {}
    o['jack_direct'] = (c0 >= 0.36 and W <= TELE['F'] and dl <= 0.30, add(UNIT, dict(tele=1, foot=1)), 5 + dl / TELE['v'])
    o['jack_pair'] = (c0 >= 0.36 and W <= 2 * TELE['F'] and dl <= 0.30, add(UNIT, UNIT, dict(tele=2, foot=2)), 8 + dl / TELE['v'])
    x = 0.30; a = 0.33; mt = MB + 1.6 + 0.55 + 0.5 + 0.5 + 1.0
    arm_ok = c0 >= 0.03 and W + g * (0.5 + 0.55 / 2) <= 40 / x and (W / g) * (x - a) <= mt * a and dl <= 0.45
    o['arm_JH_fork'] = (arm_ok, add(UNIT, dict(JH=1, rlink=1, fork=1, outr=1, batt=1)), 6 + dl / 0.3 / 0.6)
    best = None
    for Ls in (0.05, 0.10, 0.15):
        for nL in (1, 2):
            Ll = 0.30 * nL - Ls; r = Ll / Ls
            if W * Ls <= RLINK['M'] and W <= r * TELE['F'] and dl <= 0.30 / r and c0 >= 0.03:
                best = (nL, r); break
        if best: break
    o['lever+tele'] = (best is not None, add(UNIT, dict(rlink=(best[0] if best else 1) + 1, tele=1, foot=1)), 12 + (dl * (best[1] if best else 1)) / TELE['v'])
    al = math.radians(15); f = math.atan(0.3); kf = math.tan(al + f) + math.tan(f)
    kp = max(1, ceil(W * kf / (0.8 * MB * g)))
    o['wedge_push_k'] = (c0 >= 0.01 and dl <= 0.30 * math.sin(al) and kp <= 3, dict(base=kp, batt=kp, rlink=1, plate=1), 6 + dl / math.tan(al) / 0.1)
    return o

# ---------- F8 viewpoint: wall Hw, target ht at x2 behind wall, min standoff x1, Rmax, lintel on route, bypass path
def f8(p):
    Hw, ht, x2, Rmax, lint, byp, wa = p['Hw'], p['ht'], p['x2'], p['Rmax'], p['lintel'], p['bypass'], p['wa']; o = {}; x1 = 0.25
    hs = Hw + 0.05 + max(Hw - ht, 0) * x1 / x2; rng = math.hypot(x1 + x2, hs - ht); see = rng <= Rmax
    ncol = max(0, ceil((hs - 0.25) / 0.30)); nt = max(1, ceil((hs - 0.25) / 0.65))
    o['fixed_column'] = (see and hs <= 2.2 and 0.25 + 0.30 * ncol <= lint, add(UNIT, dict(link=ncol, sensor=1)), 2)
    o['tele_mast'] = (see and nt <= 3 and 0.25 + 0.35 * nt <= lint, add(UNIT, dict(tele=nt, sensor=1)), 2 + (hs - 0.25 - 0.35 * nt if hs > 0.25 + 0.35 * nt else 0) / TELE['v'])
    o['fold_arm'] = (see and ncol <= 5, add(UNIT, dict(link=max(ncol, 1), JL=2, sensor=1)), 6)
    o['scout_bypass'] = (byp > 0 and wa >= 0.32, add(UNIT, dict(sensor=1)), 2 * byp / 0.5)
    o['probe_through'] = (0.09 <= wa < 0.32 and byp > 0 and x2 <= 0.9, add(UNIT, dict(link=ceil(x2 / 0.3), JL=1, sensor=1)), 8 + byp / 0.5)
    return o

# ---------- F9 crossing infrastructure: step h, n_r robots, n_cross crossings each
def f9(p):
    h, nr, nc = p['h'], p['nr'], p['nc']; o = {}
    n = max(1, ceil(h / (0.30 * math.sin(math.atan(0.8 * 0.7))))); L = 0.30 * n; W = (MB + 2.0) * g
    bend_ok = W * L / 4 <= LINK['M']
    builder = add(UNIT, dict(JM=2, link=2, grip=1))
    o['ramp_light'] = (bend_ok and n <= 4, add(builder, dict(link=2 * n, base=nr - 1, batt=nr - 1)) if nr > 1 else add(builder, dict(link=2 * n)), 30 + 15 * 2 * n + nr * nc * 3)
    o['ramp_reinf'] = (W * L / 4 <= RLINK['M'] and n <= 6, add(builder, dict(rlink=2 * n, base=max(nr - 1, 0), batt=max(nr - 1, 0))), 30 + 15 * 2 * n + nr * nc * 3)
    o['each_artic2'] = (h <= 0.22, dict(base=2 * nr, batt=nr, JM=nr), nr * nc * 10)
    o['each_track'] = (h <= h_track(0.9), dict(track=nr, batt=nr), nr * nc * 4)
    o['each_jack'] = (h <= 0.15, dict(base=nr, batt=nr, tele=nr, foot=nr), nr * nc * (6 + 2 * h / TELE['v']))
    return o

# ---------- F10 precision insertion: radial clearance c [m], reach R, chamfer ch [m], insertion force Fi
def f10(p):
    c, R, ch, Fi = p['c'], p['R'], p['ch'], p['Fi']; o = {}; n = max(1, ceil(R / 0.30)); base_err = 0.5e-3
    eM = J['M']['eps'] * R + J['M']['eps'] * R / 2 + base_err; eH = J['H']['eps'] * R + J['M']['eps'] * R / 2 + base_err
    cap_M = 12 / R; cap_H = 40 / R
    A = add(UNIT, dict(JM=2, link=n, grip=1))
    o['plain_arm'] = (eM <= c and Fi <= cap_M, A, 6)
    o['arm+cwrist'] = (eM <= c + ch and Fi <= min(cap_M, 20), add(A, dict(cwrist=1)), 7)
    eP = J['P']['eps'] * 0.10 + 1e-4
    o['arm+JP+cam'] = (eP <= c + ch and Fi <= J['P']['tau'] / 0.10, add(A, dict(JP=1, sensor=1)), 12)
    eB = J['M']['eps'] * 0.15 + 1e-4
    o['braced_arm'] = (eB <= c + ch and Fi <= 12 / 0.15 and p['fixture'], add(A, dict(foot=1, JL=1)), 11)
    ts = 2.0 * (eM / max(c + ch, 1e-6)) ** 2
    o['arm+ft_search'] = (c >= 0.2e-3 and Fi <= cap_M and ts <= 120, add(A, dict(ft=1)), 6 + ts)
    o['heavy_arm+cwrist'] = (eH <= c + ch and Fi <= min(cap_H, 20), add(UNIT, dict(JH=1, JM=1, rlink=n, grip=1, cwrist=1, outr=1)), 10)
    return o

# ---------- F11 upend a box: mass M, base width w, height H, friction mu_o
def f11(p):
    M, w, H, mu = p['M'], p['w'], p['H'], p['mu']; o = {}
    hp = min(0.9 * H, 1.2); F = M * g * w / (2 * hp); ncol = max(1, ceil((hp - 0.1) / 0.30)); mr = MB + ncol * 0.55 + 0.3
    slip_ok = F <= mu * M * g
    def pusher(k, cw):
        m = k * mr + cw
        return F <= 0.8 * m * g and F * hp <= m * g * (0.13 + (0.15 * (k - 1))) + cw * g * 0.13
    o['push_high'] = (slip_ok and pusher(1, 0), add(UNIT, dict(rlink=ncol, plate=1)), 8)
    o['push_high+cw2'] = (slip_ok and pusher(1, 2.0), add(UNIT, dict(rlink=ncol, plate=1, batt=2)), 8)
    o['push_high+backstop'] = (pusher(1, 2.0) and 0.8 * MB * g >= F, add(UNIT, UNIT, dict(rlink=ncol, plate=2, batt=2)), 12)
    rise = w * math.sin(math.atan2(w, H)) + 0.02; mj = MB + 1.3 + 0.5
    o['edge_jack'] = (M * g / 2 <= TELE['F'] and rise <= 0.30 and (M / 2) * 0.10 <= mj * 0.13, add(UNIT, dict(tele=1, fork=1)), 6 + rise / TELE['v'])
    o['edge_jack+cw+outr'] = (M * g / 2 <= TELE['F'] and rise <= 0.30 and (M / 2) * 0.10 <= (mj + 1.5) * 0.33, add(UNIT, dict(tele=1, fork=1, outr=1, batt=1)), 6 + rise / TELE['v'])
    o['grasp_rotate_JH'] = (M * g * math.hypot(w, H) / 2 <= 40 and M <= 6, add(UNIT, dict(JH=1, JM=1, rlink=2, grip=1, outr=1)), 10)
    return o

FAM = dict(F1=f1, F2=f2, F3=f3, F4=f4, F5=f5, F6=f6, F7=f7, F8=f8, F9=f9, F10=f10, F11=f11)
def best(o):
    f = {k: cost(b, t) for k, (ok, b, t) in o.items() if ok}
    return (min(f, key=f.get), f) if f else (None, f)
