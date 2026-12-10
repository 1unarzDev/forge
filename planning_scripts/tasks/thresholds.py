"""Print the regime thresholds quoted in P4 (R0 module numbers)."""
import math
from ref import *
from models import *
print("== F1 max payload [kg] at shelf depth d (x=d+0.15); binding limit in brackets")
def f1_max(x, link, tau, a, mc, ncw, share=1):
    nf = math.ceil(x / 0.3); mf = nf * link['m']
    m_tau = tau / (g * x) - GRIP['m'] - mf / 2
    m_tip = (mc * a + ncw * (a + 0.13) - mf * (x / 2 - a)) / (x - a) - GRIP['m'] if x > a else 99
    return share * min(m_tau, m_tip), ('torque' if m_tau < m_tip else 'tip')
for d in (0.15, 0.35, 0.65):
    x = d + 0.15; nu = 4
    r = [('light', f1_max(x, LINK, 12, .13, MB + 1.4 + nu * .2, 0)), ('light+outr', f1_max(x, LINK, 12, .33, MB + 1.9 + nu * .2, 0)),
         ('heavy+outr+cw', f1_max(x, RLINK, 40, .33, MB + 2.3 + nu * .55 + .5, 1)), ('mast(2 tele)', f1_max(x, LINK, 12, .13, MB + 2.6 + .7, 0)),
         ('dual light+outr', f1_max(x, LINK, 12, .33, MB + 1.9 + nu * .2, 0, 2))]
    print(f" d={d:.2f}: " + "; ".join(f"{n} {v:.2f}[{b}]" for n, (v, b) in r))
print(" heavy joint on a mast: limit stays min(tau_JH=40, M_lat=12) = 12 N*m -> same payload as JM (trap)")
print(" mast height bands [m]:", [(n, round(.2 + .35 * n, 2), round(.2 + .65 * n, 2)) for n in (1, 2, 3)])
print("== F2 aperture thresholds: straight-through lateral reach s_max = d*tan(phi_max), wall t=0.05")
for w in (0.09, 0.11, 0.15, 0.20, 0.30):
    print(f" w={w:.2f}: phi_max(c=.08)={math.degrees(phi_max(w, .08)):5.1f} deg, s_max@d=0.5: {0.5 * math.tan(max(phi_max(w, .08), 0)):.3f} m;"
          f" c=.10: {math.degrees(phi_max(w, .10)):5.1f} deg")
for d in (0.2, 0.5, 0.8):
    x = d + .2; n = math.ceil(x / .3)
    print(f" d={d}: slender JM lift max {12 / (g * x) - .4 - n * .1:.2f} kg; heavy JH {40 / (g * x) - .4 - n * .275:.2f} kg; tele cantilever {12 / (g * x) - .2 - math.ceil(d / .3) * .65:.2f} kg")
print("== F3 push: k = ceil(mu_o*M/(mu_r*m_unit)); M_max per unit at mu_o")
for mu in (0.2, 0.5, 0.8):
    print(f" mu_o={mu}: wheel unit(4.0kg) {0.8 * 4 / mu:.1f} kg; ballast x6 (9kg) {0.8 * 9 / mu:.1f}; track unit(5.5) {0.9 * 5.5 / mu:.1f}; 4 wheel units {0.8 * 16 / mu:.1f}")
mr = MB + 1.8
print(f" wheelbarrow (m_r={mr}): tip limit M <= 2*m_r*a/x_f = {2 * mr * .13 / .10:.1f} kg; actuator limit {2 * 300 / g:.1f} kg; carry2 limit {4 * mr * .13 / .10:.1f} kg")
print("== F4 grasp number Gamma = SF*m*g/(2*mu*Fc); feasibility bands")
for Fc in (2, 5, 10, 30, 100):
    mu = 0.5
    mr = (Fc - 2) * 2 * mu / (1.5 * g) if Fc >= 7 else 0; mc = min(Fc - .3, 15) * 2 * mu / (1.5 * g); mw = (Fc - .5) * 2 * mu / (1.5 * g); mf = 3 * Fc / (1.2 * g)
    print(f" Fc={Fc:>3} N, mu=.5: m_max rigid {mr:.2f}, compliant {mc:.2f}, grip+wrist+FT {min(mw, 80 * 2 * mu / (1.5 * g)):.2f}, fork-under {min(mf, 5):.2f} kg;"
          f" v_max rigid {Fc / math.sqrt(2e4):.3f}, compliant {min(.3, Fc / math.sqrt(150)):.3f} m/s")
print("== F5 step height limits [m] vs mu: wheel r*2mu^2/(1+mu^2); track (L/2)sin(atan mu)")
for mu in (0.3, 0.5, 0.8, 1.0):
    print(f" mu={mu}: wheel {h_wheel(mu):.3f}; track {h_track(min(1, mu + .1)):.3f}; artic2 0.22; jack 0.15; artic3 0.40;  slope max {math.degrees(math.atan(mu)):.0f} deg")
print(f" pitch-joint torque to lift one unit (4.0 kg, lever .15): {4 * g * .15:.1f} N*m (>JL 4, <JM 12); two units cantilevered: {8 * g * .30:.1f} N*m (>JM, <JH 40)")
print("== F6 valve torque limits [N*m]")
for jn in 'LMH':
    mt = MB + J[jn]['m'] + .7 + .2 + .4
    print(f" wrist J{jn}: joint {J[jn]['tau']:.0f}; yaw reaction (vertical axis) {0.8 * mt * g * .12:.1f}, +outr {0.8 * (mt + 1) * g * .30:.1f}; roll tip (horizontal axis) {mt * g * .13:.1f}, +outr {(mt + 1) * g * .33:.1f}")
for n in (1, 2, 3):
    print(f" base-as-crank L={.3 * n:.1f}: traction {0.8 * (MB + n * .2 + .3) * g * .3 * n:.1f} (light dock cap 15), reinforced {0.8 * (MB + n * .55 + .3) * g * .3 * n:.1f} (cap 40); needs free radius {.3 * n + .35:.2f} m")
print(f" tele ratchet: {300 * .10:.0f} N*m, {2 * math.pi * 20:.0f} s/turn; wrist JM {2 * math.pi / 1.5:.1f} s/turn; crank L=.3 {2 * math.pi * .3 / .3:.1f} s/turn")
print("== F7 lift limits")
al = math.radians(15); f = math.atan(.3); kf = math.tan(al + f) + math.tan(f)
print(f" jack: W<=300 N, needs c0>=0.36 m, rise<=0.30; arm JH at 0.3 m: W<={40 / .3 - g * .775:.0f} N, c0>=0.03")
for Ls in (.05, .10, .15):
    for nL in (1, 2):
        r = (.3 * nL - Ls) / Ls
        print(f" lever Ls={Ls:.2f}, {nL} link(s): ratio {r:.1f}, W<=min({r * 300:.0f}, bend {40 / Ls:.0f}) N, rise<={.30 / r * 1000:.0f} mm")
print(f" wedge 15 deg, mu_w=.3: push = {kf:.2f} W; one wheel unit lifts W<={0.8 * 4 * g / kf:.0f} N, 3 units {3 * 0.8 * 4 * g / kf:.0f} N; rise<={.3 * math.sin(al) * 1000:.0f} mm")
print("== F8 required sensor height hs = Hw+.05+(Hw-ht)*x1/x2, x1=0.25")
for Hw in (0.5, 1.0, 1.6):
    for x2 in (0.3, 1.5):
        hs = Hw + .05 + Hw * .25 / x2
        print(f" Hw={Hw}, x2={x2}, ht=0: hs={hs:.2f} m -> {max(0, math.ceil((hs - .25) / .3))} links or {math.ceil((hs - .25) / .65)} tele (stowed {0.25 + .35 * math.ceil((hs - .25) / .65):.2f} m vs column {0.25 + .3 * max(0, math.ceil((hs - .25) / .3)):.2f} m)")
print("== F9 ramp: links per track n = ceil(h/(0.3*sin(atan(0.56)))), bending W*L/4 with W=(4+2)g")
for h in (0.05, 0.10, 0.15, 0.25, 0.40):
    n = math.ceil(h / (.3 * math.sin(math.atan(.56)))); W = 6 * g
    print(f" h={h}: n={n} (x2 tracks = {2 * n} links), M={W * .3 * n / 4:.1f} N*m (light cap 15, reinf 40); build {30 + 30 * n} s;"
          f" break-even crossings vs artic2 (7 s saved each): {(30 + 30 * n) / 7:.0f}; module break-even robots (2 extra each): {2 * n / 2:.0f}")
print("== F10 tip error [mm] vs reach")
for R in (0.3, 0.6, 0.9):
    print(f" R={R}: plain JM/JM {1e3 * (3.5e-3 * 1.5 * R + .5e-3):.2f}; JH shoulder {1e3 * (8.7e-3 * R + 3.5e-3 * R / 2 + .5e-3):.2f}; braced {1e3 * (3.5e-3 * .15 + 1e-4):.2f}; JP wrist+cam {1e3 * (.35e-3 * .1 + 1e-4):.3f};"
          f" insertion force cap JM {12 / R:.0f} N, JP wrist {3 / .1:.0f} N, braced {12 / .15:.0f} N")
print("== F11 upend: push-tip needs mu_o >= w/(2*hp), hp=0.9H; F = M g w/(2hp)")
for (w, H) in ((0.2, 0.6), (0.3, 0.4), (0.4, 0.3)):
    hp = .9 * H; ncol = max(1, math.ceil((hp - .1) / .3)); mr = MB + ncol * .55 + .3
    Mt = mr * .13 / hp * 2 * hp / w; Mtr = .8 * mr * 2 * hp / w
    print(f" w={w},H={H}: mu_min={w / (2 * hp):.2f}; single pusher M_max: tip-back {Mt:.1f} kg, traction {Mtr:.1f} kg; +2kg cw {(mr + 4) * .13 * 2 / w:.1f};"
          f" edge-jack rise {w * math.sin(math.atan2(w, H)) + .02:.2f} m (stroke .30), M_max {2 * 5.8 * .13 / .10:.1f} kg; grasp-rotate JH M_max {min(6, 80 / (g * math.hypot(w, H))):.1f} kg")
