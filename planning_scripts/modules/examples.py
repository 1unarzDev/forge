"""P3 worked complementarity / substitution / trap examples E1..E15.
Each prints the threshold at which the preferred embodiment flips."""
from params import *

def bisect(f, lo, hi, n=80):
    flo = f(lo)
    for _ in range(n):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == (flo > 0): lo = mid
        else: hi = mid
    return (lo + hi) / 2

# ---------------------------------------------------------------- E1
print("E1  elbow joint class vs forearm length (short-duty/peak ratings, horizontal arm)")
L1 = 0.30
def cap_E1(elbow, L2):
    me, tau_e = (M['JL'], JL_PK) if elbow == 'JL' else (M['JH'], min(JH_PK, CONN_M))
    tau_s = min(JH_PK, CONN_M)
    xe = 0.05 + L1 + 0.05                      # elbow axis from shoulder axis
    b2 = beam_m(L2)
    # moments about elbow (distances from elbow axis)
    Me0 = g * (b2 * (0.05 + L2 / 2) + M['grip'] * (0.05 + L2 + 0.075))
    arm_p_e = 0.05 + L2 + 0.12
    Ms0 = g * (beam_m(L1) * (0.05 + L1 / 2) + me * xe + b2 * (xe + 0.05 + L2 / 2)
               + M['grip'] * (xe + 0.05 + L2 + 0.075))
    return min((tau_e - Me0) / (g * arm_p_e), (tau_s - Ms0) / (g * (xe + arm_p_e)))
for L2 in (0.1, 0.2, 0.3, 0.4):
    print(f"   L2={L2:.1f} m  payload: JL elbow {cap_E1('JL',L2):.2f} kg | JH elbow {cap_E1('JH',L2):.2f} kg")
L2s = bisect(lambda L: cap_E1('JL', L) - cap_E1('JH', L), 0.1, 0.4)
print(f"   FLIP at forearm L2* = {L2s*1000:.0f} mm: shorter -> light elbow wins, longer -> heavy elbow wins")
print(f"   cost of a heavy elbow on the shoulder: {(M['JH']-M['JL'])*g*0.40:.2f} N m of 25")

# ---------------------------------------------------------------- E2
print("\nE2  shoulder gear ratio r (X8-3/9/16) vs payload at R=0.5 m; face caps tau at 25")
R = 0.5
M0 = g * (beam_m(0.3) * 0.2 + M['grip'] * 0.425)       # beam + gripper, payload at 0.5
def t90(r, m):
    pk, ct, w0 = jh(r)
    tau = M0 + m * g * R
    if tau >= pk or tau > CONN_M: return float('inf')
    return (math.pi / 2) / (w0 * (1 - tau / pk))
print(f"   arm self-moment M0 = {M0:.2f} N m")
for m in (0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 4.6):
    ts = {r: t90(r, m) for r in (3, 9, 16)}
    best = min(ts, key=ts.get)
    print(f"   m={m:.1f} kg tau={M0+m*g*R:5.1f}  t90: r3={ts[3]:5.2f}s r9={ts[9]:5.2f}s r16={ts[16]:5.2f}s  best r={best if ts[best]<1e9 else 'none'}")
m39 = bisect(lambda m: t90(3, m) - t90(9, m), 0.0, 0.85)
m916 = bisect(lambda m: t90(9, m) - t90(16, m), 0.5, 3.2)
mcap = (CONN_M - M0) / (g * R)
print(f"   FLIPS: r3->r9 at m*={m39:.2f} kg, r9->r16 at m*={m916:.2f} kg, face limit at m={mcap:.2f} kg")
print(f"   continuous optimum r* = 2*tau/2.375: r*=16 at tau={16*2.375/2:.1f} N m; r16 peak 38 > face 25 -> top 34% of its torque unusable")

# ---------------------------------------------------------------- E3
print("\nE3  tipping: narrow base vs outriggers (forward reach R from base centre)")
Mb = M['core'] + M['packE'] + 2 * M['wheel'] + M['JH'] + M['foot']      # 3.80
def m_tip(R, b, extra=0.0, x_extra=0.0):
    arm = beam_m(0.3) * 2 + M['JL'] + M['grip']                         # arm mass, CoM at R/2
    return (Mb * b + extra * (b - x_extra) - arm * (R / 2 - b)) / (R - b)
b_n, b_o = 0.10, 0.45                # wheel contact line / beam(300)+foot outrigger
out_m = 2 * (beam_m(0.3) + M['foot'])
for R in (0.3, 0.5, 0.7, 0.9):
    mo = "cannot tip (R<b)" if R <= b_o else f"{m_tip(R,b_o,out_m,0.25):5.2f} kg"
    print(f"   R={R:.1f} m  max payload: narrow b=0.10 -> {max(m_tip(R,b_n),0):5.2f} kg | outriggers b=0.45 -> {mo}")
Rn = bisect(lambda R: m_tip(R, b_n) - 1.0, 0.12, 1.0)
R0 = bisect(lambda R: m_tip(R, b_n), 0.12, 1.5)
print(f"   base mass {Mb:.2f} kg. FLIP: 1 kg payload tips the narrow base beyond R*={Rn:.2f} m; unloaded arm tips it at R={R0:.2f} m")
print(f"   outriggers cost 4 modules ({out_m:.2f} kg) and immobilise the base")

# ---------------------------------------------------------------- E4
print("\nE4  corridor: outrigger vs counterweight for a side reach R=0.6 m, m=1.5 kg")
R, m = 0.6, 1.5
arm = beam_m(0.3) * 2 + M['JL'] + M['grip']
b_req = bisect(lambda b: Mb * b - arm * (R / 2 - b) - m * (R - b), 0.05, 0.6)
print(f"   outrigger half-width needed b_req = {b_req:.3f} m -> corridor width w* = {2*b_req+0.1:.2f} m (incl. 2x50 mm feet)")
for w in (0.4, 0.5, 0.6, 0.7):
    b = 0.10; c = w / 2 - 0.05          # counterweight CoM offset on far side
    mcw = (arm * (R / 2 - b) + m * (R - b) - Mb * b) / (c + b)
    pick = "pack 0.85" if mcw <= 0.85 else ("ballast hub 2.45" if mcw <= 2.45 else "pack+ballast" if mcw <= 3.3 else "infeasible")
    print(f"   w={w:.1f} m  counterweight at c={c:.2f} m needs {mcw:.2f} kg -> {pick}")

# ---------------------------------------------------------------- E5
print("\nE5  horizontal push: traction pusher vs linear actuator + anchor (debris mu=0.6)")
Mr, mu_d = 5.0, 0.6
F_tr = MU_TRACTION * Mr * g
print(f"   pusher ({Mr} kg, mu {MU_TRACTION}): {F_tr:.0f} N -> debris m* = {F_tr/(mu_d*g):.1f} kg at {WHEEL_R*WHEEL_W0*0.5:.2f} m/s (half no-load speed)")
print(f"   omni pusher: {MU_OMNI*Mr*g:.0f} N -> {MU_OMNI*Mr/mu_d:.1f} kg ; +2.45 kg ballast (traction): {(Mr+2.45)*MU_TRACTION/mu_d:.1f} kg")
for name, Freact in (("L-lin on foot friction (5 kg robot)", MU_FOOT * Mr * g),
                     ("L-lin + gripper clamp on bar (2x170 N x mu1.0)", 2 * GRIP_F * 1.0),
                     ("L-lin + floor dock plate (shear 400 N)", CONN_SH),
                     ("L-lin + wall dock plate (compression)", CONN_C)):
    F = min(LIN_F, Freact)
    print(f"   {name}: {F:.0f} N -> {F/(mu_d*g):.0f} kg")
v_eff = LIN_STROKE / (LIN_STROKE / LIN_V + 25.0)
print(f"   inchworm speed with 25 s re-anchor per stroke: {1000*v_eff:.1f} mm/s vs pusher {1000*WHEEL_R*WHEEL_W0*0.5:.0f} mm/s")
print(f"   FLIP at debris mass {F_tr/(mu_d*g):.1f} kg; the actuator without an anchor adds nothing ({MU_FOOT*Mr*g:.0f} N ~ pusher)")

# ---------------------------------------------------------------- E6
print("\nE6  lifting one edge of a hinged slab: JH arm vs linear jack")
Rl = 0.30
F_arm_c = (JH_CT - g * (beam_m(0.2) * 0.15 + M['fork'] * 0.30)) / Rl
F_arm_p = (min(JH_PK, CONN_M) - g * (beam_m(0.2) * 0.15 + M['fork'] * 0.30)) / Rl
print(f"   arm tip force at {Rl} m: {F_arm_c:.0f} N continuous, {F_arm_p:.0f} N peak (face-capped) -> slab {2*F_arm_c/g:.1f} / {2*F_arm_p/g:.1f} kg")
print(f"   jack: {LIN_F:.0f} N -> slab {2*LIN_F/g:.0f} kg, but lift <= stroke {LIN_STROKE*1000:.0f} mm at {LIN_V*1000:.0f} mm/s; arm lifts ~{Rl*1000:.0f} mm in {(math.pi/2)/(JH_W0*0.5):.1f} s")
print(f"   FLIP at slab mass {2*F_arm_p/g:.1f} kg (arm -> jack); FLIP back to arm/cribbing if lift height > {LIN_STROKE*1000:.0f} mm")
print(f"   rigidly mounted jack tilted phi off the load line: side moment F*sin(phi)*0.3 reaches 8 N m at phi = {math.degrees(math.asin(LIN_SIDE_M/(LIN_F*0.3))):.1f} deg at full force")
print(f"   -> a ball-jointed pad foot (+-20 deg) under the jack is what makes 667 N usable: jack + foot is the unit, not the jack")

# ---------------------------------------------------------------- E7
print("\nE7  telescoping reach: linear actuator used as a horizontal forearm (trap) vs beam")
e = 0.30                                   # rod-bearing to payload distance at full extension
self_m = g * (0.35 * 0.10 + M['grip'] * 0.225)      # rod half (0.35 kg) + gripper
m_lin = (LIN_SIDE_M - self_m) / (g * e)
m_beam = (CONN_M - g * (beam_m(0.3) * 0.15 + M['grip'] * 0.375)) / (g * 0.42)
print(f"   horizontal: rod side-moment limit {LIN_SIDE_M} N m -> payload {m_lin:.2f} kg ; beam (face 25 N m) -> {m_beam:.2f} kg")
for mp in (0.5, 1.0, 2.0, 4.0):
    s = (LIN_SIDE_M) / (g * (mp * e + 0.35 * 0.10 + M['grip'] * 0.225))
    print(f"   m={mp} kg: max tilt from vertical = {math.degrees(math.asin(min(1,s))):.0f} deg")
print(f"   FLIP at payload {m_lin:.2f} kg: below it the adjustable reach is free; above it the rod must stay near-vertical (mast/jack role)")

# ---------------------------------------------------------------- E8
print("\nE8  which limit binds at the arm root: actuator or face (pitch shoulder on a yaw joint)")
def root_M(R, m, n_sh=1):
    arm = beam_m(R - 0.25) * (R - 0.15) / 2 + M['grip'] * (R - 0.075)
    return g * (arm + m * R)
for R in (0.4, 0.6, 0.8, 1.0):
    for m in (1.0, 2.0):
        Mr_ = root_M(R, m)
        b1 = "JH cont" if Mr_ > JH_CT else "ok"
        b2 = "FACE" if Mr_ > CONN_M else ("ok" if Mr_ <= 2 * JH_CT else "JH cont")
        print(f"   R={R:.1f} m m={m:.0f} kg root M={Mr_:5.1f} N m | single JH: {b1:7s} | twin JH (32 cont): {b2}")
Rs = bisect(lambda R: root_M(R, 2.0) - CONN_M, 0.3, 1.5)
Ra = bisect(lambda R: root_M(R, 2.0) - JH_CT, 0.3, 1.5)
print(f"   2 kg: single shoulder actuator-limited beyond R={Ra:.2f} m; adding the 2nd JH only buys reach to R*={Rs:.2f} m,")
print(f"   where the single yaw-joint face (25 N m) binds; past R* a ladder root (72 N m) is needed, not more torque")

# ---------------------------------------------------------------- E9
print("\nE9  wheels vs tracks over steps of height h")
for r in (0.05, 0.075, 0.10):
    for mu in (0.6, 0.9):
        print(f"   wheel r={r*1000:.0f} mm mu={mu}: h* = {1000*r*(1-1/math.sqrt(1+mu*mu)):.0f} mm", end="")
    print()
h_track, h_flip = 0.9 * 0.10, 0.10 + 0.30 * math.sin(math.radians(40))
print(f"   track unit (100 mm tall): h <= {h_track*1000:.0f} mm ; with a JH flipper at 40 deg: h <= {h_flip*1000:.0f} mm")
D = 10.0
print(f"   10 m course: wheels {D/(WHEEL_R*WHEEL_W0):.0f} s, tracks {D/TRACK_V:.0f} s; track pair +{2*M['track']-2*M['wheel']:.1f} kg")
print(f"   FLIP at h* = {1000*0.075*(1-1/math.sqrt(1+0.81)):.0f} mm (r=75, mu=0.9): below wheels are {WHEEL_R*WHEEL_W0/TRACK_V:.1f}x faster, above only tracks pass; above {h_track*1000:.0f} mm a JH must be spent as flipper")

# ---------------------------------------------------------------- E10
print("\nE10 energy pack vs power pack")
P_H, P_L, P_W, P_T, P_C = 108.0, 40.0, 30.0, 60.0, 15.0     # peak electrical W per unit
def peak(nH, nL, nW, nT=0): return P_C + nH * P_H + nL * P_L + nW * P_W + nT * P_T
for cfg in ((1, 2, 2, 0), (2, 2, 4, 0), (2, 3, 0, 2), (3, 2, 4, 0), (4, 4, 4, 0)):
    p = peak(*cfg)
    print(f"   JH={cfg[0]} JL={cfg[1]} wheels={cfg[2]} tracks={cfg[3]}: peak {p:.0f} W -> {'pack-E ok' if p<=PACK['E'][1] else 'needs pack-P or 2 packs'}")
for Pavg in (30, 60, 120):
    print(f"   avg {Pavg} W: endurance E {PACK['E'][0]/Pavg:.1f} h | P {PACK['P'][0]/Pavg:.1f} h")
print(f"   FLIP at peak demand {PACK['E'][1]:.0f} W (~{(PACK['E'][1]-P_C-2*P_L-4*P_W)/P_H:.1f} JH with 2 JL + 4 wheels); FLIP back when mission > {PACK['P'][0]/60:.1f} h at 60 W")

# ---------------------------------------------------------------- E11
print("\nE11 camera mast on a narrow base vs slope")
b = 0.15; base_m, base_h = 3.4, 0.08
def hcm(n):                                     # n beams of 0.4 m stacked on the base top (0.15 m)
    ms = [(base_m, base_h)] + [(beam_m(0.4), 0.15 + 0.4 * i + 0.2) for i in range(n)] + [(M['cam'], 0.15 + 0.4 * n + 0.05)]
    return sum(m * h for m, h in ms) / sum(m for m, _ in ms)
for n in (1, 2, 3, 4):
    print(f"   mast {n} beams (eye at {0.2+0.4*n:.1f} m): h_cm={hcm(n):.3f} m, static tip slope = {math.degrees(math.atan(b/hcm(n))):.0f} deg")
a = 2.0   # m/s^2 braking
for n in (1, 2, 3, 4):
    print(f"   n={n}: braking at {a} m/s^2 on the flat tips if b/h_cm < a/g: {b/hcm(n):.2f} vs {a/g:.2f} ; on 20 deg slope margin {math.degrees(math.atan(b/hcm(n)))-20:.0f} deg")
print("   FLIP: on a 25 deg slope masts up to 3 beams (1.4 m) stand on the narrow base, 4 beams (1.8 m) need outriggers or a wider base")
print("   second limit, the root face under lateral load:")
for n in (2, 4):
    H = 0.4 * n
    Mroot = lambda th: g * math.sin(th) * (sum(beam_m(0.4) * (0.4 * i + 0.2) for i in range(n)) + M['cam'] * (H + 0.05))
    F = (CONN_M - Mroot(math.radians(20))) / H
    print(f"   n={n}: root moment on 20 deg slope {Mroot(math.radians(20)):.1f} N m; lateral bump force at the top that breaks the root face = {F:.0f} N")
m_arm_cam = (JL_CT - g * (beam_m(0.4) * 0.25)) / (g * 0.5)
print(f"   substitution: camera ({M['cam']} kg) at the tip of an existing 0.5 m JL arm is within budget ({m_arm_cam:.2f} kg) -> mast only when eye height > arm reach")

# ---------------------------------------------------------------- E12
print("\nE12 one arm, two cooperating arms, or one twin-shoulder ladder arm (R=0.5 m)")
R = 0.5
self1 = g * (beam_m(0.3) * 0.2 + M['grip'] * 0.425)
mA_c, mA_p = (JH_CT - self1) / (g * R), (min(JH_PK, CONN_M) - self1) / (g * R)
selfL = g * (2 * beam_m(0.3) * 0.2 + M['hub'] * 0.40 + M['grip'] * 0.525)
mC = (min(2 * JH_PK, 2 * CONN_M, 72) - selfL) / (g * 0.6)
print(f"   A single JH arm: {mA_c:.2f} kg continuous, {mA_p:.2f} kg peak (face-capped)")
print(f"   B two arms sharing 60/40: {mA_c/0.6:.2f} kg cont, {mA_p/0.6:.2f} kg peak; needs 2 JH + 2 grippers (or gripper + fork)")
print(f"   C twin-JH ladder arm, one gripper: {mC:.2f} kg peak by torque, gripper rating caps at {GRIP_PAYLOAD:.1f} kg")
print(f"   FLIPS: A -> B/C at {mA_p:.2f} kg; C beats B only if grippers are scarcer than beams; above {min(mC,GRIP_PAYLOAD):.1f} kg -> fork/straddle carrier, not a gripper arm")

# ---------------------------------------------------------------- E13
print("\nE13 fragile grasp: rigid vs soft-pad gripper, and compliant wrist")
SF = 2.0
def need(m, mu): return SF * m * g / (2 * mu)
rig = dict(mu=0.5, fmin=15.0, err=8.0, fmax=170.0); soft = dict(mu=1.2, fmin=2.0, err=1.0, fmax=25.0)
for m in (0.1, 0.3, 1.0, 3.0, 5.0):
    out = []
    for nm, G in (("rigid", rig), ("soft", soft)):
        cmd = max(need(m, G['mu']), G['fmin'])
        out.append(f"{nm}: cmd {cmd:5.1f} N, worst {cmd+G['err']:5.1f} N{'' if cmd<=G['fmax'] else ' (OVER CAP)'}")
    print(f"   m={m:.1f} kg  " + " | ".join(out))
print(f"   0.3 kg object: rigid needs crush limit >= {max(need(0.3,0.5),15)+8:.0f} N, soft >= {max(need(0.3,1.2),2)+1:.1f} N -> FLIP at crush limit {max(need(0.3,0.5),15)+8:.0f} N")
print(f"   soft cap 25 N -> max mass {25*2*1.2/(SF*g):.2f} kg -> FLIP back to rigid above it")
for k, nm in ((20.0, "rigid arm 20 N/mm"), (1.0, "compliant wrist 1 N/mm")):
    print(f"   5 mm placement error with {nm}: contact force {k*5:.0f} N")

# ---------------------------------------------------------------- E14
print("\nE14 can an arm place this part? (assembler shoulder moment, part carried at reach R)")
def Rmax(tau, mpart):
    f = lambda R: tau - g * (beam_m(max(R - 0.2, 0.1)) * R / 2 + mpart * R)
    return bisect(f, 0.05, 3.0)
parts = [("foot", M['foot']), ("beam300", beam_m(0.3)), ("JL", M['JL']), ("gripper", M['grip']),
         ("packE", M['packE']), ("JH", M['JH']), ("L-lin", M['lin']), ("track", M['track']), ("ballast hub", M['hub_ballast'])]
print("   part         mass   R_max JL cont(3.5)  JL peak(10.6)  JH cont(16)")
for nm, mp in parts:
    print(f"   {nm:11s} {mp:4.2f}      {Rmax(JL_CT,mp):.2f} m           {Rmax(JL_PK,mp):.2f} m        {Rmax(JH_CT,mp):.2f} m")
mstar = bisect(lambda mp: Rmax(JL_CT, mp) - 0.4, 0.05, 3.0)
print(f"   FLIP: a JL-shouldered arm places parts at R=0.4 m only below {mstar:.2f} kg; heavier parts need drive-docking, a JH shoulder, or a closer approach")

# ---------------------------------------------------------------- E15
print("\nE15 passive infrastructure: bridge a gap vs detour")
t_arm, t_drive, t_det = 31.0, 10.0, 14.0
T_build = 2 * t_arm + 2 * 30.0            # two 400 mm beams placed by arm, 2 x 30 s carry
T_tear = 2 * (t_det + 30.0)
for det in (20.0, 60.0, 180.0):
    print(f"   detour {det:.0f} s/crossing: build {T_build:.0f} s (+{T_tear:.0f} s teardown) pays off after n* = {T_build/det:.1f} crossings ({(T_build+T_tear)/det:.1f} with teardown)")
gap_w = 0.7 * 2 * WHEEL_R
Mc = lambda w, mr: mr * g * w / 4          # simply supported, load at midspan, per 2 beams -> per beam /2
print(f"   wheels (r=75) cross gaps <= {gap_w*1000:.0f} mm unaided; 400 mm beams span up to 0.30 m")
print(f"   resting (simply supported) bridge: no face moment. Cantilevered from one bank: 5 kg robot at 0.3 m = {5*g*0.3:.1f} N m per 2 beams -> ok (< 2x25); 0.7 m span = {5*g*0.7:.1f} N m -> ok only as a pair, a single beam fails at {CONN_M/(5*g):.2f} m")
