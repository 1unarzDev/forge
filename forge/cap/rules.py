"""Closed-form design rules from the mechanics of identical mecanum bases (catalogue v2), each checked against the
numeric capability layer (forge.cap.mech) by `check()`.

Notation: n latched bases of mass m_b, 4 wheels each of radius r on gearmotors with stall torque tau_s, continuous
tau_c, no-load speed w0; payload P carried on the deck; slope theta; rolling resistance c; roller friction mu;
k(theta) = c cos(theta) + sin(theta) (force per unit weight to hold a steady climb).

R1 (replication / split dominance). Every term of the drive model (weight, motor force, traction, CoM over the
    support) scales by n when n bases each carry P. So v(n bases, nP) = v(1 base, P), and the same holds for the
    climbable slope and the tip margin. For identical bases and divisible payloads within one base's limits, a
    merged body is never faster or stronger than its parts sharing the load: merging only costs dock time and
    removes parallel routing. Merging pays only for indivisible items, geometry (gaps, footprints, reach, stacks)
    or loads above a single base's limits.

R2 (traction ceiling). The deck-loaded climb is traction-limited at tan(theta*) = mu/sqrt(2), independent of n and
    P. Rolling resistance is a moment the motors supply, not a ground force, so it does not enter the ceiling
    (corrected after CRANE-AC and MuJoCo both climbed ~2 deg steeper than atan(mu/sqrt(2) - c)). Merging raises the payload that can be climbed up to theta*, never
    theta* itself. Beyond theta* you need a different drive (conventional wheels give mu instead of mu/sqrt(2)),
    a winch anchor or a tow.

R3 (bases to climb with an indivisible load). With continuous torque binding:
        n_min(P, theta) = ceil( P k / (4 tau_c / (r g) - m_b k) ),  defined while 4 tau_c / (r g) > m_b k.
    The denominator vanishing is the slope where even an unloaded base stalls on continuous torque.

R4 (merge-for-speed break-even on a long haul). For an indivisible P over distance D, adding a base raises speed
    v_n = min(v_ops, r w0 (1 - (n m_b + P) g k r / (4 n tau_s))) and costs a dock round. Merging pays iff
    D (1/v_n - 1/v_{n+1}) > t_dock / p_dock. On flat floors (k = c) the speed gain is tiny, so merging for speed
    only pays on slopes or over very long hauls.

R6 (gap span of a latched row). For a row of n bases of pitch p with wheel half-spacing w, payload centred, the
    body tips into a gap only if the gap swallows every wheel on one side of the CoM. Hence
        g_max(n) = (n/2 - 1) p + 2 w      (n even)
        g_max(n) = (n - 1) p / 2          (n odd)
    PLUS K_GAP x D, because a wheel over the gap catches the far edge with its radius (K_GAP ~ 0.7 from CRANE-AC
    and MuJoCo, which agree within 5 mm; the point-wheel form was 0.05-0.07 m too conservative). Odd rows gain little: 2 -> 3 bases adds p/2 - 2w + ... (0.09 m
    here), 3 -> 4 adds 0.21 m. Gap tasks want even rows.

R7 (stack height vs base width). A body whose CoM rises to h keeps tip margin m on slope theta under planned
    braking a iff  h <= (s - m) / (tan(theta) + a / (g cos(theta))), where s is the CoM's distance to the nearest
    support edge in the critical direction (w for one base, (k p)/2 - (p/2 - w) for k bases across). Widening the
    base by one base column raises the allowed CoM height by p/2 / (tan(theta) + a/(g cos(theta))).

R8 (critical latch face of a loaded row). A row of n bases (pitch p, wheel half-spacing w, base mass m_b with CoM
    height h_b, faces at height z_f) carries payload pieces P_a at deck positions x_a (cell centres; a centred item
    spreads evenly over the cells it covers) with CoM heights h_a, on a climb theta with acceleration a along the row
    (planned braking: a = -+A_BRAKE). Per kg the load is (-q, -g_n), q = g sin(theta) + a, g_n = g cos(theta). The
    wheels carry it on equal-compliance normal loads, linear in x about the ZMP, and on equal ground forces M q / 4n.
    Cut the face between cells k-1 and k (m = n - k cells on the right, x_c = (k - 1/2) p, I_a = 1 if piece a is on
    the right). With S = 4 n D, D = p^2 (n^2 - 1) / 12 + w^2, x_bar the row centre, M = n m_b + sum P_a,
    W eps = g_n sum P_a (x_a - x_bar) - q (n m_b h_b + sum P_a h_a) and Q_m = 4 m [p^2 (3 n m - 2 m^2 - 1) / 12 + w^2],
    the loads the left part must supply to the right part are
        tension  T_k = q (M m / n - m m_b - sum I_a P_a)
        shear    V_k = g_n (M m / n - m m_b - sum I_a P_a) + W eps 2 p k m / S
        bending  B_k = - z_f q M m / n - g_n M p m^2 / (2 n) - W eps Q_m / S - q m m_b (h_b - z_f)
                       + g_n m_b p m^2 / 2 + sum I_a P_a [g_n (x_a - x_c) - q (h_a - z_f)]
    and the face holds iff u = max(T+/T_max + |B|/B_max, |V|/S_max) <= FACE_LOAD_FRAC (no torsion on a straight
    run). Every term is linear in the payload, so the largest payload P_max(n, theta) is the smallest positive root
    over faces and sign cases (closed form). Consequences: an evenly spread load (a litter over the whole row) leaves
    only the q terms, so a long row is limited by its faces only on slopes and in braking; a load on one cell is the
    worst case, with a static bending of |B| = g P p (m^2 / n - 1) / 2 at the face beside a centre cell of an odd
    row (n = 3: g P p / 6, so the F-100's 25 N·m holds about 51 kg on the flat); and a latched row gains nothing
    from more bases once its faces bind, while two unlatched carriers under the item (a coalition) put no load on a
    face at all.

Heterogeneous composition (R9-R13): bodies made of DIFFERENT bases and attachments. Base j has 4 gearmotors on wheels
of radius r_j: stall force F_j = 4 tau_s / r, no-load speed v0_j = r w0, speed stiffness B_j = F_j / v0_j (N per m/s),
continuous force Fc_j = 4 tau_c / r, mass m_j; k = c cos(theta) + sin(theta) as above.

R9 (mixed motors in one latched body: the joined speed-torque line). The lines add: a body's force at speed v is
    sum_j (F_j - B_j v), so with the load M g k the steady speed is
        v* = (sum_j B_j v_j° - P g k) / sum_j B_j,     v_j° = v0_j (1 - m_j g k / F_j) = base j's own unloaded speed,
    capped at the slowest member's no-load speed min_j v0_j (above it those motors would brake; mech caps there) and
    at V_OPS; zero if M g k > sum_j Fc_j (continuous) or the grade beats traction (R2). So a mixed body moves at the
    STIFFNESS-WEIGHTED MEAN of its members' solo speeds, minus payload drag over the total stiffness. Consequences:
    (a) adding base j raises the (uncapped) speed iff v_j° > v*, i.e. iff j alone would outrun the body now;
    (b) B_117 = 876 vs B_435 = 64 N s/m: one Bm117 weighs as much as 13.6 Bm435 in the mean, so strong bases set
        a mixed body's speed and fast bases donate force; a Bm117 caps any body at its 0.61 m/s no-load speed, so a
        strong base always slows an unloaded fast body, and speeds it up only once the load has dragged it below
        v_117° (~0.6 m/s);
    (c) at body speed v base j adds net force f_j(v) = F_j - m_j g k - B_j v; the two lines cross at
        v_x = (F_117 - F_435 - (m_117 - m_435) g k) / (B_117 - B_435) ~ 0.48 m/s, and both candidate speeds fall
        on the same side of v_x, so the better base to add is the strong one iff the body would still run below
        v_x with the fast one added, otherwise the fast one: 117+435 hauls 60 kg up 10 deg at 0.565 m/s where
        117+117 manages 0.525 and 435+435 cannot move;
    (d) continuous force and (mecanum) traction simply add, so the payload a mixed body can sustain is
        sum_j Fc_j / (g k) - sum_j m_j: strong bases buy feasibility, fast ones speed above v_x.
    Adding a fast base never slows a body through its motor here (v_435° > 2 m/s on any climbable slope); it can
    only through the row's faces (R8: a longer row carries less).

R10 (mixed drive: conventional big-wheel bases latched with mecanum bases). Wheel i transmits kappa_i mu N_i along
    the drive direction (kappa = 1/sqrt2 for 45-deg rollers, 1 for a conventional wheel), with N_i the equal-
    compliance loads (linear in wheel position about the ZMP). Hence
        traction  T(theta) = mu sum_i kappa_i N_i = mu g cos(theta) M kbar,  kbar = s_c + (1 - s_c)/sqrt2,
                  s_c = share of the weight on conventional wheels;
        ceiling   tan(theta*) = mu kbar(theta*)  -- between R2's mu/sqrt2 (all mecanum) and mu (all conventional);
        descent   tan(theta_d) + a / (g cos(theta_d)) = mu kbar: holding and braking at A_BRAKE downhill costs a/g
                  of traction, so the descent ceiling is lower (wet mu 0.25: mecanum 7.2 deg vs 10.0 up; a lone
                  Bbig 15.7 vs 18.4). Between the two a ramp is a ONE-WAY TRAP at any mass: a body that climbs it
                  cannot come back (the executor's home_ok then forbids going at all);
        drawbar   D_max = min(T(0), sum_j Fc_j - M g c)   (flat, sustained);
        holonomy  a strafe drags every conventional wheel sideways (scrub mu_c N_c), so the body strafes only if
                  eta mu_m N_mec / sqrt2 >= mu_c N_conv, i.e. N_mec / N_conv >= sqrt2 mu_c / (eta mu_m) = 2.36
                  (eta 0.8, mu_c / mu_m = 0.8 / 0.6): mecanum bases must carry >= 70 % of the weight (1 Bbig + 2
                  Bm312 carries 65 %: no strafe; + 3 Bm312: 74 %).
    Consequences: a Bbig is the traction donor (tows, wet ramps: 1 Bbig + 1 Bm312 climbs 15.0 deg wet where mecanum
    rows stop at 10.0 and pulls 82 N dry where two Bm312 pull 53); mecanum members keep holonomy (strafe docking)
    only above the 70 % share; a body with more Bbig than that is non-holonomic, so its docks are closed by the
    mecanum partner. Surfaces are given as the mecanum roller mu there; each tread keeps its own dry mu scaled by
    the surface factor mu / MU_REF (mech._mu_w; before 12-06 every tread got the roller mu, hiding the Bbig's 0.8).
    The closed forms hold while every wheel is loaded; past lift-off the row has tipped (R7).

R11 (attachment complementarity). (a) Reach-tip law with an offset payload: a lifter at a cell holds payload P with
    its CoM z_p above the floor, s_p from the critical support edge, on a body of mass M_b (CoM s_b from that edge,
    height z_b), with tip margin m on slope theta under braking a, alpha = tan(theta) + a / (g cos(theta)), iff
        z_p <= (M_b (s_b - alpha z_b) + P s_p - m (M_b + P)) / (alpha P),
    so reach = deck + min(stroke, z_p,max - 0.05 - deck). A lifter on the END cell of a row keeps only w = 0.105 m
    of lever toward that end (and a 1-wide row only w sideways at any length): the body mass is the counterweight.
    Widen, don't lengthen: on 15 deg a 1-wide row of 3 lifts 20 kg to 0.40 m with the lifter at the end or in the
    middle alike (one base: 0.28 m), while a 2x2 block lifts 45 kg to the full 0.54 m.
    (b) Stage law: L lifter stages (each a base + lifter at full stroke s) reach h_L = L (h_base + h_lift + s)
    = 0.54 L m; the column tips by R7 with its own CoM. One lifter reaches 0.54 m, two 1.08 m, three 1.62 m.
    (c) Slots: a base carries k = min(slots, floor((4 L_w - m_b - m_att) / m_tote)) totes (bare 1, deck 2, lifter 1,
    camera side-mounted 0 cost); merging never adds slots per base (R1), a deck doubles a base's tote rate.
    (d) Clearance: height = h_base + sum of stacked attachment heights (camera 0.06, lifter 0.12): a camera scout
    (Bm + camera, 0.18 m) passes ceilings a lifter-carrier (0.30 m) or a Bbig scout (0.26 m) cannot.

R12 (coalition vs latched merge for one rigid item). Latched n bases: ceil(log2 n) dock rounds T_d / p, then the
    item rides at v_n; a coalition of two m-rows: ceil(log2 m) rounds (m > 1) + T_form, then rides at f v_2m
    (formation keeping, f = FORM_SPEED); handling 2 T_load in both. Since ceil(log2 2m) = ceil(log2 m) + 1, the
    latched body costs exactly T_d / p - T_form (+ T_split later, if the parts are needed apart) more to build, and
    it is faster iff the loaded leg D satisfies
        D > D* = f / (1 - f) v (T_d / p - T_form)      (= 45 v m at T_d 25 s, p 0.95, T_form 15 s, f 0.8),
    and only where R8 lets the latched row hold the item at all (no face load in a coalition). If T_form >= T_d / p
    or f -> 1 the coalition always wins. Both T_form and f are ASSUMED (SOURCES), so this verdict is swept.

R13 (limp, swap a spare, or rebuild). A wheel fault turns one base into a degraded line (faults.degrade): weak(g)
    scales its stall force and no-load speed by (3 + g) / 4; coast/locked with drag x tau_s gives stall (3 - x) / 4,
    no-load speed (3 - x) / 3, traction 3/4. The limp speed is R9 with that line. With the remaining loaded leg D_r,
    a spare's trip t_s, one dock round T_d / p and a release T_split:
        swap beats limp     iff D_r (1 / v_limp - 1 / v) > t_s + T_d / p + T_split      (always if v_limp = 0)
        swap beats rebuild  iff t_s + T_split < t_drop + t_gather + 2 T_load + (ceil(log2 n) - 1) T_d / p
    A one-base edit costs one dock round where rebuilding n costs ceil(log2 n), plus the unload/reload of the item;
    so a spare wins whenever it is within ~3 T_load (~180 s) of the fault, and limping wins on flat floors unless the
    fault drops the body below R3's n_min (continuous force sum_j Fc_j < M g k) or the haul is very long.

R14 (steps: NIST E2802 hurdles, E2828 step fields). A wheel of radius r on a step corner of height h touches it at
    the angle alpha from vertical, cos(alpha) = (r - h) / r. Wheel-edge statics with the contact force inside its
    friction cone (mu_c = mu / sqrt2 along the drive for 45-deg rollers, mu for a conventional wheel):
    (a) a lone wheel carrying its own load climbs iff tan(alpha) <= mu_c: h <= r (1 - 1 / sqrt(1 + mu_c^2)) =
        0.079 r for a dry mecanum wheel (4 mm), 0.14 r for a solid wheel at the same mu;
    (b) with a partner line on level ground carrying 1 - phi of the weight and pushing (rear) or pulling (front) at
        its friction limit mu_p: alpha <= alpha* = atan(mu_c) + atan(mu_p (1 - phi) / phi); phi comes from the moment
        balance about the partner, with the corner contact point r sin(alpha) ahead of the wheel centre (it lengthens
        the lever of a front wheel and shortens that of a rear one) and the CoM shifted by z_c sin(pitch). The
        corner's tangential force is also capped by the motor, sum tau_s / r (it binds when one line carries most of
        a long row: 6 bases, 93 % on the corner line).
    (c) a latched body is rigid (F-100: 25 N·m at 1500 N·m/rad bends 0.017 rad), so it rests on its OUTERMOST
        supports, the upper hull of its wheels' ground heights: lines between them hang and neither carry nor push.
        Each line k first touches the corner at the chord height rho_k h, rho_k = (s_k - s_0)/(s_{k+1} - s_0), and
        climbs the rest h (1 - rho_k) with the rearmost line pushing or the next top line pulling, whichever side the
        CoM is on; once the CoM is past the next top line, the body rests level on top and line k is carried over.
        h_max = min over lines of (b) at contact start, plus the straddle tip test (CoM TIP_MARGIN inside the
        outermost contacts).
    Consequences (dry mu 0.6 / dusty 0.45 / wet 0.25): one mecanum base 10.8 / 6.9 / 2.6 mm, bound by its REAR phase
    (the front line pulls the rear wheel up on a lever shortened by r sin(alpha)); a latched row carries its rear
    line over the corner and climbs 16.4-16.7 / 9.2-9.9 / 2.8-3.2 mm (n = 2-4): merging raises the step by ~50 %,
    and every extra base adds little or loses (middle lines meet the corner with the CoM just behind them, phi -> 1:
    6 bases 12.3 mm, motor-bound). Faces bind rows of >= 4 on the F-100 at 8.5 mm (two supports, the middle base
    cantilevered; mech.step_ok). A big-wheel base (r 0.1 m, mu 0.8) climbs 27.8 / 22.6 / 11.2 mm alone (rear phase
    and its high CoM tip it back), and as the LEADER of a row with a mecanum base it climbs 32 / 25 / 13 mm: it
    pulls the mecanum wheels up a step they cannot climb, and with the mecanum base leading it pushes (31 mm dry).
    Wet, nothing on mecanum wheels climbs more than ~3 mm. The rule ignores tyre and face compliance (a hanging line
    within the faces' rated bend counts as a support for the face check only, mech._conforming) and belly
    clearance (50 mm in the CRANE-AC base, never binding below 25 mm steps).
"""

import math

import numpy as np

from forge.cap import mech
from forge.cap.body import Body, Item
from forge.spec.catalog_v2 import BASES, G


def params(key='Bm312', mu=None):
    b = BASES[key]
    return dict(m_b=b.mass, r=b.wheel.radius, tau_s=b.motor.tau_stall, tau_c=b.motor.tau_cont, w0=b.motor.w_nl,
                c=b.wheel.c_rr, mu=b.wheel.mu if mu is None else mu)


def k_of(theta, c):
    return c * math.cos(theta) + math.sin(theta)


def theta_star(mu, c=0.0):
    """R2: traction ceiling tan(theta*) = mu / sqrt(2) (c is a motor-side moment, not a ground force)."""
    return math.atan(mu / math.sqrt(2))


def n_min(P, theta, key='Bm312'):
    """R3: fewest latched bases that climb theta sustained with an indivisible deck load P (inf if none)."""
    q = params(key)
    k = k_of(theta, q['c'])
    den = 4 * q['tau_c'] / (q['r'] * G) - q['m_b'] * k
    if theta > theta_star(q['mu']) or den <= 0:
        return math.inf
    return max(1, math.ceil(P * k / den - 1e-12))


def v_n(n, P, theta, key='Bm312', v_ops=mech.V_OPS):
    q = params(key)
    k = k_of(theta, q['c'])
    return min(v_ops, q['r'] * q['w0'] * (1 - (n * q['m_b'] + P) * G * k * q['r'] / (4 * n * q['tau_s'])))


def merge_pays(n, P, theta, D, t_dock=25.0, p_dock=0.95, key='Bm312'):
    """R4: adding one base to an n-base body hauling P over D metres saves more time than one dock round."""
    a, b = v_n(n, P, theta, key), v_n(n + 1, P, theta, key)
    if a <= 0:
        return True
    return D * (1 / a - 1 / b) > t_dock / p_dock


def gap_max(n, key='Bm312'):
    """R6: widest gap a centred row of n bases crosses (the wheel bridging limit applies on top)."""
    b = BASES[key]
    p, w = b.pitch, b.wx
    g = (n / 2 - 1) * p + 2 * w if n % 2 == 0 else (n - 1) * p / 2
    return g + mech.K_GAP * 2 * b.wheel.radius


def h_max(s_edge, theta, a=mech.A_BRAKE, m=mech.TIP_MARGIN):
    """R7: highest CoM keeping margin m on slope theta under braking a, with the CoM s_edge from the support edge."""
    return (s_edge - m) / (math.tan(theta) + a / (G * math.cos(theta)))


def row_pieces(n, P, place='centre', item_len=0.30, z=0.10, key='Bm312'):
    """R8 payload pieces (P_a, x_a, h_a) for an item on a row: centred (evenly over the cells within (L + p) / 2 of
    the centre, the min-norm split of Body.item_pieces) or on the end cell."""
    b = BASES[key]
    p, h = b.pitch, b.height + z
    if place == 'end':
        return [(P, (n - 1) * p, h)]
    xb = (n - 1) * p / 2
    cov = [j * p for j in range(n) if abs(j * p - xb) < (item_len + p) / 2 - 1e-9]
    return [(P / len(cov), x, h) for x in cov]


def face_row(n, pieces, theta, a, key='Bm312'):
    """R8: (T_k, V_k, B_k) for k = 1..n-1, the loads across each face of a row (see the module docstring)."""
    b = BASES[key]
    p, w, mb, hb, zf = b.pitch, b.wx, b.mass, b.com_z, b.height / 2
    gn, q = G * math.cos(theta), G * math.sin(theta) + a
    M = n * mb + sum(P for P, _, _ in pieces)
    xb = (n - 1) * p / 2
    D = p * p * (n * n - 1) / 12 + w * w
    S = 4 * n * D
    Weps = gn * sum(P * (x - xb) for P, x, _ in pieces) - q * (n * mb * hb + sum(P * hh for P, _, hh in pieces))
    out = []
    for k in range(1, n):
        m = n - k
        xc = (k - 0.5) * p
        PR = sum(P for P, x, _ in pieces if x > xc)
        Qm = 4 * m * (p * p * (3 * n * m - 2 * m * m - 1) / 12 + w * w)
        T = q * (M * m / n - m * mb - PR)
        V = gn * (M * m / n - m * mb - PR) + Weps * 2 * p * k * m / S
        B = (-zf * q * M * m / n - gn * M * p * m * m / (2 * n) - Weps * Qm / S - q * m * mb * (hb - zf)
             + gn * mb * p * m * m / 2 + sum(P * (gn * (x - xc) - q * (hh - zf)) for P, x, hh in pieces if x > xc))
        out.append((T, V, B))
    return out


def face_row_u(n, pieces, theta, a, conn=None, key='Bm312'):
    """R8: highest face utilisation of the row (0 for one base)."""
    c = mech.connector(conn)
    return max([float(c.utilisation(T, V, B, 0.0, -T)) for T, V, B in face_row(n, pieces, theta, a, key)] or [0.0])


def p_max_row(n, theta, place='centre', a=None, conn=None, frac=None, key='Bm312', item_len=0.30, z=0.10):
    """R8: largest payload (kg) whose faces hold on a row of n under planned braking both ways (a = None) or the
    given acceleration. Each load is linear in P, so u(P) per face is piecewise linear and convex: the answer is the
    smallest positive root over faces, braking signs and sign cases. inf if no face ever binds."""
    c = mech.connector(conn)
    lim = mech.FACE_LOAD_FRAC if frac is None else frac
    accs = (mech.A_BRAKE, -mech.A_BRAKE) if a is None else (a,)
    best = math.inf
    for acc in accs:
        f0 = face_row(n, [], theta, acc, key)
        f1 = face_row(n, row_pieces(n, 1.0, place, item_len, z, key), theta, acc, key)
        for (T0, V0, B0), (T1, V1, B1) in zip(f0, f1):
            dT, dV, dB = T1 - T0, V1 - V0, B1 - B0
            u = lambda P: float(c.utilisation(T0 + dT * P, V0 + dV * P, B0 + dB * P, 0.0, -(T0 + dT * P)))
            if u(0.0) > lim:
                return 0.0
            cand = []
            for sv in (1, -1):                                       # |V| / S = lim
                if dV:
                    cand.append((sv * lim * c.shear - V0) / dV)
            for st in (0, 1):                                        # T+ / T_max + |B| / B_max = lim
                for sb in (1, -1):
                    k1 = st * dT / c.tension + sb * dB / c.bending
                    if k1:
                        cand.append((lim - st * T0 / c.tension - sb * B0 / c.bending) / k1)
            for P in sorted(x for x in cand if x > 0):
                if abs(u(P) - lim) < 1e-6 * max(1.0, lim):
                    best = min(best, P)
                    break
    return best


# ------------------------------------------------------------------------------------------------ R9-R13
KAPPA_MEC = 1.0 / math.sqrt(2)


def line(key):
    """R9: one base's summed speed-torque line and drive constants."""
    b = BASES[key]
    m, w = b.motor, b.wheel
    F = 4 * m.tau_stall / w.radius
    v0 = w.radius * m.w_nl
    return dict(m=b.mass, F=F, v0=v0, B=F / v0, Fc=4 * m.tau_cont / w.radius, c=w.c_rr, mu=w.mu * w.mu_scale,
                kappa=KAPPA_MEC if w.kind == 'mecanum' else 1.0, eta=w.eta_strafe, kind=w.kind)


def solo_speed(key, theta=0.0, c=None):
    """R9: v_j°, base j's own unloaded steady speed on its line (uncapped)."""
    q = line(key)
    return q['v0'] * (1 - q['m'] * G * k_of(theta, q['c'] if c is None else c) / q['F'])


def v_mix(keys, P=0.0, theta=0.0, mu=None, cap=True, sustained=True, v_ops=None):
    """R9: steady speed of a latched body of mecanum bases `keys` (any motors) carrying P: the stiffness-weighted mean
    of the members' solo speeds minus P g k / sum B, capped at min v0 and V_OPS; 0 if continuous force or (uniform
    mecanum) traction cannot hold the load."""
    L = [line(k) for k in keys]
    c = float(np.mean([q['c'] for q in L]))
    k = k_of(theta, c)
    M = sum(q['m'] for q in L) + P
    if sustained and M * G * k > sum(q['Fc'] for q in L):
        return 0.0
    mu_ = L[0]['mu'] if mu is None else mu
    if M * G * math.sin(theta) > mu_ * KAPPA_MEC * M * G * math.cos(theta):
        return 0.0
    Bt = sum(q['B'] for q in L)
    v = (sum(q['B'] * solo_speed(kk, theta, c) for kk, q in zip(keys, L)) - P * G * k) / Bt
    if cap:
        v = min(v, min(q['v0'] for q in L), mech.V_OPS if v_ops is None else v_ops)
    return max(v, 0.0)


def v_cross(strong='Bm117', fast='Bm435', theta=0.0):
    """R9(c): body speed below which adding the strong base adds more force than adding the fast one."""
    s, f = line(strong), line(fast)
    k = k_of(theta, s['c'])
    return (s['F'] - f['F'] - (s['m'] - f['m']) * G * k) / (s['B'] - f['B'])


def row_loads(keys, P=0.0, theta=0.0, item_z=0.10):
    """R10: equal-compliance wheel normal loads (N) of a row of bases along x, item P centred at item_z above the
    highest deck, climbing +x (ZMP shifted by z tan(theta)); returns (loads, wheel kinds as keys). No lift-off."""
    p = max(BASES[k].pitch for k in keys)
    pts, ms = [], []
    for i, k in enumerate(keys):
        b = BASES[k]
        ms.append((b.mass, i * p, b.com_z))
        pts += [(i * p + wx, k) for wx, _ in b.wheels_xy]
    if P:
        ms.append((P, (len(keys) - 1) * p / 2, max(BASES[k].height for k in keys) + item_z))
    M = sum(m for m, _, _ in ms)
    cx = sum(m * x for m, x, _ in ms) / M
    cz = sum(m * z for m, _, z in ms) / M
    zx = cx - cz * math.tan(theta)
    x = np.array([q[0] for q in pts])
    W = M * G * math.cos(theta)
    xb = x.mean()
    N = W / len(x) + W * (x - xb) * (zx - xb) / ((x - xb) ** 2).sum()
    return N, [q[1] for q in pts], M


def traction_mixed(keys, P=0.0, theta=0.0, mu=None, strafe=False):
    """R10: mu sum kappa_i N_i (forward), or the mecanum strafe capacity eta mu N / sqrt2 (strafe)."""
    N, ks, _ = row_loads(keys, P, theta)
    out = 0.0
    for n, k in zip(N, ks):
        q = line(k)
        mu_ = q['mu'] if mu is None else mu * q['mu'] / mech.MU_REF   # surface factor x own dry mu (mech._mu_w)
        if strafe:
            out += mu_ * KAPPA_MEC * q['eta'] * n if q['kind'] == 'mecanum' else 0.0
        else:
            out += mu_ * q['kappa'] * n
    return out


def conv_share(keys, P=0.0, theta=0.0):
    N, ks, _ = row_loads(keys, P, theta)
    return float(sum(n for n, k in zip(N, ks) if line(k)['kind'] != 'mecanum') / N.sum())


def theta_star_mixed(keys, P=0.0, mu=None):
    """R10: traction ceiling tan(theta*) = mu kbar(theta*) (fixed point, bisection on the closed form)."""
    lo, hi = 0.0, math.radians(60)
    for _ in range(60):
        th = 0.5 * (lo + hi)
        _, _, M = row_loads(keys, P, th)
        ok = M * G * math.sin(th) <= traction_mixed(keys, P, th, mu)
        lo, hi = (th, hi) if ok else (lo, th)
    return lo


def theta_desc_mixed(keys, P=0.0, mu=None, a=mech.A_BRAKE):
    """R10: steepest descent the row can hold and brake on at `a`: M (g sin + a) <= T(-theta), i.e.
    tan(theta_d) + a / (g cos(theta_d)) = mu kbar (bisection on the closed form)."""
    lo, hi = 0.0, math.radians(60)
    for _ in range(60):
        th = 0.5 * (lo + hi)
        _, _, M = row_loads(keys, P, -th)
        ok = M * (G * math.sin(th) + a) <= traction_mixed(keys, P, -th, mu)
        lo, hi = (th, hi) if ok else (lo, th)
    return lo


def drawbar_max(keys, P=0.0, mu=None):
    """R10: largest sustained drawbar (N) on the flat: min(traction, sum Fc - M g c)."""
    L = [line(k) for k in keys]
    _, _, M = row_loads(keys, P, 0.0)
    c = float(np.mean([q['c'] for q in L]))
    return max(0.0, min(traction_mixed(keys, P, 0.0, mu), sum(q['Fc'] for q in L) - M * G * c))


def strafe_ok(keys, P=0.0, mu=None):
    """R10: a mixed row strafes iff the mecanum strafe traction beats the conventional wheels' scrub and the
    mecanum motors' continuous force covers rolling resistance plus scrub."""
    N, ks, M = row_loads(keys, P, 0.0)
    L = {k: line(k) for k in set(ks)}
    scrub = sum((L[k]['mu'] if mu is None else mu * L[k]['mu'] / mech.MU_REF) * n for n, k in zip(N, ks) if L[k]['kind'] != 'mecanum')
    c = float(np.mean([line(k)['c'] for k in keys]))
    fc = sum(L[k]['eta'] * L[k]['Fc'] / 4 for k in ks if L[k]['kind'] == 'mecanum')
    return scrub <= traction_mixed(keys, P, 0.0, mu, strafe=True) + 1e-9 and M * G * c + scrub <= fc + 1e-9


def _support_rect(body):
    pts = np.array([(x, y) for x, y, _ in body.wheel_contacts()])
    return pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()


def lift_reach_cf(body, P, theta=0.0, a=mech.A_BRAKE, m=mech.TIP_MARGIN):
    """R11(a): highest deck a lifter on `body` (rectangular support, no stack) raises P to, by the reach-tip law,
    on mech.lift_reach's stroke grid (31 points)."""
    from forge.spec.catalog_v2 import ATTACH
    Lf = ATTACH['lifter']
    if P * G > Lf.lift_force:
        return 0.0
    pm = body.masses()
    Mb = pm[:, 0].sum()
    cb = (pm[:, 1:] * pm[:, :1]).sum(0) / Mb
    x0, x1, y0, y1 = _support_rect(body)
    al = math.tan(theta) + a / (G * math.cos(theta))
    best = 0.0
    for c, atts in body.attach.items():
        if 'lifter' not in atts:
            continue
        p = body.pitch
        xp, yp = c[0] * p, c[1] * p
        deck = body.deck_z(c)
        # static margins to all four edges of the combined CoM (the ZMP moves only along the braking axis)
        cx, cy = (Mb * cb[0] + P * xp) / (Mb + P), (Mb * cb[1] + P * yp) / (Mb + P)
        if min(cx - x0, x1 - cx, cy - y0, y1 - cy) < m:
            continue
        zmax = math.inf
        for sb, sp in ((cb[0] - x0, xp - x0), (x1 - cb[0], x1 - xp), (cb[1] - y0, yp - y0), (y1 - cb[1], y1 - yp)):
            zmax = min(zmax, (Mb * (sb - al * cb[2]) + P * sp - m * (Mb + P)) / (al * P))
        lmax = zmax - 0.05 - deck
        grid = np.linspace(Lf.lift_stroke, 0.0, 31)
        ok = [l for l in grid if l <= lmax + 1e-9]
        if ok:
            best = max(best, deck + ok[0])
    return best


def stage_reach(L):
    """R11(b): top deck of an L-stage lifter column at full stroke (each stage one base + lifter)."""
    from forge.spec.catalog_v2 import ATTACH
    b, Lf = BASES['Bm312'], ATTACH['lifter']
    return L * (b.height + Lf.height + Lf.lift_stroke)


def stage_column(L, ground, P=0.0, key='Bm312'):
    """R11(b): the nested cap.Body of an L-stage column on a ground body (cells dict, lifter on its first cell at
    full stroke), P on the top deck; for the mech side of the check."""
    from forge.spec.catalog_v2 import ATTACH
    s = ATTACH['lifter'].lift_stroke
    top = Body({(0, 0): key}, {(0, 0): ['lifter']}, [Item(P, (0, 0), s + 0.05)] if P else [])
    for _ in range(L - 2):
        top = Body({(0, 0): key}, {(0, 0): ['lifter']}, [], {(0, 0): (top, s)})
    c0 = sorted(ground)[0]
    g = Body({c: key for c in ground}, {c0: ['lifter']})
    if L == 1:
        if P:
            g.items.append(Item(P, c0, s + 0.05))
        return g
    g.stack[c0] = (top, s)
    return g


def stage_tip_ok(L, ground, P=0.0, theta=0.0, key='Bm312', a=mech.A_BRAKE, m=mech.TIP_MARGIN):
    """R11(b): closed-form tip check of the L-stage column (point masses per stage; R7 with the column's CoM)."""
    from forge.spec.catalog_v2 import ATTACH
    b, Lf = BASES[key], ATTACH['lifter']
    s = Lf.lift_stroke
    p = b.pitch
    c0 = sorted(ground)[0]
    ms = [(b.mass, i * p, j * p, b.com_z) for i, j in ground]
    ms.append((Lf.mass, c0[0] * p, c0[1] * p, b.height + Lf.com_z))
    z = b.height + Lf.height + s                        # floor of stage 2
    for _ in range(L - 1):
        ms.append((b.mass, c0[0] * p, c0[1] * p, z + b.com_z))
        ms.append((Lf.mass, c0[0] * p, c0[1] * p, z + b.height + Lf.com_z))
        z += b.height + Lf.height + s
    if P:                                               # on the top lifter at full stroke, CoM 0.05 above it
        ms.append((P, c0[0] * p, c0[1] * p, z + 0.05))
    M = sum(q[0] for q in ms)
    cx, cy, cz = (sum(q[0] * q[k] for q in ms) / M for k in (1, 2, 3))
    xs = [i * p + wx for i, _ in ground for wx in (-b.wx, b.wx)]
    ys = [j * p + wy for _, j in ground for wy in (-b.wy, b.wy)]
    al = math.tan(theta) + a / (G * math.cos(theta))
    return min(cx - min(xs), max(xs) - cx, cy - min(ys), max(ys) - cy) - cz * al >= m


def totes_cf(key, att, m_tote, L_w=None):
    """R11(c): totes one base carries: min(slots, wheel-rating limit)."""
    from forge.spec.catalog_v2 import ATTACH, SIDE_MOUNT, SLOTS_BARE_BASE
    b = BASES[key]
    top = [x for x in att if x not in SIDE_MOUNT]
    slots = sum(ATTACH[x].slots for x in top) if top else SLOTS_BARE_BASE
    Lw = b.wheel.load_rating if L_w is None else L_w
    m0 = b.mass + sum(ATTACH[x].mass for x in att)
    return max(0, min(slots, int(math.floor((4 * Lw - m0) / m_tote + 1e-9))))


def coalition_vs_latched(D, v_lat, v_coal, n, t_dock=None, p_dock=None, t_form=None, f=None):
    """R12: (t_latched, t_coalition, D*) for the loaded leg D (both include 2 T_load; travel to the pick excluded).
    v_coal is the coalition body's speed before the formation factor f."""
    from forge.exec import fleet as F
    t_dock = F.T_DOCK_NOM if t_dock is None else t_dock
    p_dock = F.P_DOCK if p_dock is None else p_dock
    t_form = F.T_FORM if t_form is None else t_form
    f = F.FORM_SPEED if f is None else f
    m = n // 2
    tl = math.ceil(math.log2(n)) * t_dock / p_dock + 2 * F.T_LOAD_RIGID + D / v_lat
    tc = ((math.ceil(math.log2(m)) * t_dock / p_dock) if m > 1 else 0.0) + t_form + 2 * F.T_LOAD_RIGID \
        + D / (f * v_coal)
    dstar = math.inf if f >= 1 else f / (1 - f) * v_lat * (t_dock / p_dock - t_form)
    return tl, tc, dstar


def degraded_line(key, mode, x):
    """R13: base `key` with one faulty wheel as an equivalent line (forge.exec.faults.degrade semantics):
    returns (F, v0, Fc, traction factor)."""
    q = line(key)
    if mode == 'weak':
        f = (3.0 + x) / 4.0
        return q['F'] * f, q['v0'] * f, q['Fc'] * f, 1.0
    x = min(x, 2.9)
    return q['F'] * (3 - x) / 4, q['v0'] * (3 - x) / 3, q['Fc'] * (3 - x) / 4, 0.75


def v_limp(keys, fault_idx, mode, x, P=0.0, theta=0.0, mu=None):
    """R13: R9 speed of a row of mecanum bases with base `fault_idx` degraded; traction from the R10 row loads with
    that base's tread at 3/4 for coast/locked."""
    L = [line(k) for k in keys]
    Fs = [q['F'] for q in L]
    v0 = [q['v0'] for q in L]
    Fc = [q['Fc'] for q in L]
    Fs[fault_idx], v0[fault_idx], Fc[fault_idx], tf = degraded_line(keys[fault_idx], mode, x)
    c = float(np.mean([q['c'] for q in L]))
    k = k_of(theta, c)
    M = sum(q['m'] for q in L) + P
    if M * G * k > sum(Fc):
        return 0.0
    N, _, _ = row_loads(keys, P, theta)
    mu_ = L[0]['mu'] if mu is None else mu
    tr = sum(mu_ * KAPPA_MEC * n * (tf if i // 4 == fault_idx else 1.0) for i, n in enumerate(N))
    if M * G * math.sin(theta) > tr:
        return 0.0
    v = (sum(Fs) - M * G * k) / sum(F / v for F, v in zip(Fs, v0))
    return max(0.0, min(v, min(v0), mech.V_OPS))


def swap_beats_limp(D_r, v, v_l, t_spare, t_dock=None, p_dock=None, t_split=None):
    from forge.exec import fleet as F
    t_dock = F.T_DOCK_NOM if t_dock is None else t_dock
    p_dock = F.P_DOCK if p_dock is None else p_dock
    t_split = F.T_SPLIT if t_split is None else t_split
    if v_l <= 0:
        return True
    return D_r * (1 / v_l - 1 / v) > t_spare + t_dock / p_dock + t_split


def swap_beats_rebuild(n, t_spare, t_gather, t_drop=None, t_load=None, t_dock=None, p_dock=None, t_split=None):
    from forge.exec import fleet as F
    t_load = F.T_LOAD_RIGID if t_load is None else t_load
    t_drop = t_load if t_drop is None else t_drop
    t_dock = F.T_DOCK_NOM if t_dock is None else t_dock
    p_dock = F.P_DOCK if p_dock is None else p_dock
    t_split = F.T_SPLIT if t_split is None else t_split
    return t_spare + t_split < t_drop + t_gather + 2 * t_load + (math.ceil(math.log2(n)) - 1) * t_dock / p_dock


# ------------------------------------------------------------------------------------------------ R14 steps
def wheel_step(r, mu_c):
    """R14 (a): a lone wheel carrying its own load climbs a step by friction iff tan(alpha) <= mu_c, i.e.
    h <= r (1 - cos(atan mu_c)) = r (1 - 1 / sqrt(1 + mu_c^2))  (P3 E9; mecanum mu_c = mu / sqrt2)."""
    return r * (1 - 1 / math.sqrt(1 + mu_c * mu_c))


def alpha_star(mu_c, mu_p, phi):
    """R14 (b): largest contact angle (from vertical) a wheel carrying the share phi of the weight on a step corner
    can climb when one partner line on level ground carries 1 - phi and pushes (or pulls) at its own friction limit:
    alpha* = atan(mu_c) + atan(mu_p (1 - phi) / phi)."""
    return math.atan(mu_c) + math.atan(mu_p * (1 - phi) / max(phi, 1e-12))


def step_lines(body, mu=None):
    """Axle lines across x of a body driven along +x: (s, r, mu_c, F) with mu_c the friction available along x (45-deg
    rollers mu / sqrt2, conventional mu; surface given as the mecanum roller mu, mech._mu_w) and F the line's drive
    force at stall (sum of tau_s / r: a crawl over a step is short-duty)."""
    lines = {}
    for (i, j), k in body.cells.items():
        b = BASES[k]
        w = b.wheel
        m = (w.mu if mu is None else mu * w.mu / mech.MU_REF) * w.mu_scale
        mc = m / math.sqrt(2) if w.kind == 'mecanum' else m
        for wx, _ in b.wheels_xy:
            lines.setdefault(round(i * b.pitch + wx, 6), []).append((w.radius, mc, b.motor.tau_stall / w.radius))
    return [(s, min(a[0] for a in L), float(np.mean([a[1] for a in L])), sum(a[2] for a in L))
            for s, L in sorted(lines.items())]


def _push_ok(W, xc, sp, mu_p, Fp, xk, h, a, mu_c, Fc):
    """Corner contact at (xk, h) with normal tilt a, pusher on the floor at sp. The corner's tangential force is at its
    limit T = min(mu_c N, Fc) (friction or motor). Friction-limited, the moment about the pusher gives
    F_y = W (xc - sp) / ((xk - sp) + h tan(a - atan mu_c)) and the pusher must supply
    F_y tan(a - atan mu_c) <= min(mu_p (W - F_y), Fp). Motor-limited (mu_c N > Fc), T = Fc and
    N = (W (xc - sp) - Fc ((xk - sp) sin a - h cos a)) / ((xk - sp) cos a + h sin a)."""
    dx = xk - sp
    ca, sa = math.cos(a), math.sin(a)
    Fy0 = W * (xc - sp) / dx                       # no push needed: a vertical corner force (a <= atan mu_c)
    if 0 <= Fy0 <= W and sa <= mu_c * ca and Fy0 * sa <= Fc:
        return True
    N = W * (xc - sp) / (dx * (ca + mu_c * sa) - h * (mu_c * ca - sa))
    T = mu_c * N
    if T > Fc:
        T = Fc
        N = (W * (xc - sp) - Fc * (dx * sa - h * ca)) / (dx * ca + h * sa)
    Fy, Fx = N * ca + T * sa, -N * sa + T * ca
    return N >= 0 and Fy <= W and -Fx <= min(mu_p * (W - Fy), Fp) + 1e-9


def _pull_ok(W, xc, st, mu_t, Ft, xk, a, mu_c, Fc):
    """Corner contact at (xk, h), puller on top at st (same height): the moment about the corner contact puts
    phi_t = (xc - xk) / (st - xk) of the weight on the puller, (1 - phi_t) W = N cos a + T sin a on the corner with
    T = min(mu_c N, Fc); the puller must supply N sin a - T cos a <= min(mu_t phi_t W, Ft). Friction-limited this is
    (1 - phi_t) tan(a - atan mu_c) <= mu_t phi_t."""
    phi = (xc - xk) / (st - xk)
    if not 0 <= phi <= 1:
        return False
    ca, sa = math.cos(a), math.sin(a)
    Fy = (1 - phi) * W
    N = Fy / (ca + mu_c * sa)
    T = mu_c * N
    if T > Fc:
        T = Fc
        N = (Fy - Fc * sa) / ca
    return N * sa - T * ca <= min(mu_t * phi * W, Ft) + 1e-9


def step_phases(body, h, mu=None):
    """R14 (c): every axle line k of a rigid body meets the corner once. With lines s_0 < ... < s_{A-1}, CoM at s_c
    and height z_c, the body rests on its outermost supports (the upper hull of the wheels' ground heights), so line k
    first touches the corner at the height g0 = rho_k h of the chord from the rearmost floor line to the nearest top
    line, rho_k = (s_k - s_0) / (s_{k+1} - s_0) (rho = 0 for the front and the rear line), and must climb the rest,
    h (1 - rho_k), from the contact angle cos(alpha0) = (r - h (1 - rho_k)) / r. Its partner is the rearmost line
    (push) if the CoM, shifted by z_c sin(pitch), lies behind the corner contact s_k + r sin(alpha0), else the next
    line on top (pull); if the CoM is past the next line the body rests level on top and line k is carried over.
    Each phase holds if its two-contact statics close (_push_ok / _pull_ok: friction and motor limits) and the
    CoM stays TIP_MARGIN inside the outermost contacts (else the body tips while straddling). Returns [(k, mode, ok)]."""
    c = body.com()
    return step_phases_lines(step_lines(body, mu), body.mass * G, float(c[0]), float(c[2]), h)


def step_phases_lines(L, W, sc, zc, h):
    """step_phases on explicit axle lines L = [(s, r, mu_c, F_motor)] sorted by s, weight W (N), CoM at s = sc and
    height zc (any platform: used for the datasheet anchors)."""
    if h >= min(ln[1] for ln in L):
        return [(None, 'wall', False)]
    A = len(L)
    s0, mu0, F0 = L[0][0], L[0][2], L[0][3]
    out = []

    def tip(xc, first, last):                           # CoM inside the outermost contacts by TIP_MARGIN
        return min(xc - first, last - xc) >= mech.TIP_MARGIN

    for k, (sk, r, mc, Fc) in enumerate(L):
        if k == A - 1:                                  # front line: pusher = rearmost line, body level
            a = math.acos((r - h) / r)
            xk = sk + r * math.sin(a)
            out.append((k, 'push', _push_ok(W, sc, s0, mu0, F0, xk, h, a, mc, Fc) and tip(sc, s0, xk)))
            continue
        s1 = L[k + 1][0]
        if sc > s1:                                     # level on the top lines: k hangs and is carried over
            out.append((k, 'carried', True))
            continue
        rho = 0.0 if k == 0 else (sk - s0) / (s1 - s0)
        g0 = rho * h
        a = math.acos((r - h + g0) / r)
        xk = sk + r * math.sin(a)
        if k > 0:
            xc = sc - zc * math.sin(math.atan2(g0, sk - s0))
            if xc <= xk:
                out.append((k, 'push', _push_ok(W, xc, s0, mu0, F0, xk, h, a, mc, Fc) and tip(xc, s0, L[-1][0])))
                continue
        xc = sc - zc * math.sin(math.atan2(h - g0, s1 - sk))
        ok = _pull_ok(W, xc, s1, L[k + 1][2], L[k + 1][3], xk, a, mc, Fc) and tip(xc, s0 if k else xk, L[-1][0])
        out.append((k, 'pull', ok))
    return out


def step_max_lines(L, W, sc, zc, hi=0.5):
    """R14 h_max (m) for explicit axle lines (step_phases_lines)."""
    lo = 0.0
    for _ in range(40):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if all(ok for _, _, ok in step_phases_lines(L, W, sc, zc, m)) else (lo, m)
    return lo


def step_anchor_ridgeback(mu=0.6, zc=0.15):
    """R14 for a Clearpath Ridgeback (4 mecanum wheels r 0.0759 m at x = +-0.319 m: ridgeback_description URDF;
    135 kg; motors not binding, F large; CoM centred at zc, A). Datasheet obstacle clearance: 18 mm."""
    mc = mu / math.sqrt(2)
    L = [(-0.319, 0.0759, mc, 1e9), (0.319, 0.0759, mc, 1e9)]
    return step_max_lines(L, 135.0 * G, 0.0, zc)


def step_max(body, mu=None, hi=0.15):
    """R14: highest step (m) the rigid body climbs along +x: every phase of step_phases holds (bisection on h; each
    phase condition is closed form and tightens with h)."""
    lo = 0.0
    for _ in range(40):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if all(ok for _, _, ok in step_phases(body, m, mu)) else (lo, m)
    return lo


def _check_r14():
    """R14 closed form vs the numeric layer (mech.step_climb_ok without faces: hull poses + two-contact interval
    statics with motor limits), bisection on h; rows, blocks and mixed rows, dry / dusty / wet."""
    out = []
    bodies = [('Bm312', Body.row(1)), ('Bm117', Body.row(1, 'Bm117')), ('row2', Body.row(2)), ('row3', Body.row(3)),
              ('row4', Body.row(4)), ('row6', Body.row(6)), ('block2x2', Body.block(2, 2)), ('Bbig', Body.row(1, 'Bbig')),
              ('Bbig>312', Body({(0, 0): 'Bbig', (-1, 0): 'Bm312'})), ('312>Bbig', Body({(0, 0): 'Bm312', (-1, 0): 'Bbig'})),
              ('Bbig>312x2', Body({(0, 0): 'Bbig', (-1, 0): 'Bm312', (-2, 0): 'Bm312'})),
              ('row2+20kg', Body(Body.row(2).cells, items=[Item(20.0, None, 0.1)]))]
    for mu in (None, 0.45, 0.25):
        for name, b in bodies:
            cf = step_max(b, mu)
            lo, hi = 0.0, 0.15
            for _ in range(30):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if mech.step_climb_ok(b, m, mu=mu, faces=False) else (lo, m)
            out.append(('R14', f'{name} mu={mu or "dry"}', round(cf * 1000, 2), round(lo * 1000, 2),
                        abs(cf - lo) <= max(0.0005, 0.03 * cf)))
    return out


# ------------------------------------------------------------------------------------------------ checks
def _row(n, P):
    b = Body.row(n)
    if P:
        b.items.append(Item(P, None, 0.1))
    return b


def check():
    """Rule vs numeric capability layer. Returns rows (rule, case, closed_form, numeric, agree)."""
    out = []
    # R1: replication
    for n in (2, 3, 4):
        for P in (0.0, 5.0, 15.0):
            for th in (0.0, math.radians(8)):
                a = mech.speed(_row(n, n * P), th, faces=False)
                b = mech.speed(_row(1, P), th, faces=False)
                out.append(('R1', f'n={n} P={P} th={math.degrees(th):.0f}', round(b, 4), round(a, 4),
                            abs(a - b) < 1e-6))
    # R2: traction ceiling vs numeric max slope (no-tip, sustained, zero accel), across mu
    for mu in (0.31, 0.45, 0.6, 0.75):
        q = params(mu=mu)
        ts = math.degrees(theta_star(mu, q['c']))
        for n in (1, 2, 4):
            b = _row(n, 0.0)
            ok = [s for s in np.arange(0, 40, 0.05) if mech.speed(b, math.radians(s), mu=mu, sustained=False, faces=False) > 0]
            num = max(ok)
            out.append(('R2', f'mu={mu} n={n}', round(ts, 2), round(num, 2), abs(num - ts) < 0.15))
    # R3: n_min vs numeric search
    for P in (10.0, 20.0, 30.0, 50.0):
        for deg in (5, 10, 15):
            th = math.radians(deg)
            cf = n_min(P, th)
            num = next((n for n in range(1, 13) if mech.speed(_row(n, P), th, faces=False) > 0), math.inf)
            out.append(('R3', f'P={P} th={deg}', cf, num, cf == num))
    # R4: closed-form speed vs numeric (uncapped regime)
    for n in (1, 2, 3):
        for P in (20.0, 40.0):
            for deg in (0, 8):
                th = math.radians(deg)
                cf = v_n(n, P, th, v_ops=99)
                old = mech.V_OPS
                mech.V_OPS = 99
                num = mech.speed(_row(n, P), th, sustained=False, faces=False)
                mech.V_OPS = old
                out.append(('R4', f'n={n} P={P} th={deg}', round(cf, 4), round(num, 4), abs(cf - num) < 1e-3))
    # R6: gap span vs numeric gap_ok (bisection on the numeric layer)
    for n in (1, 2, 3, 4, 5, 6):
        b = Body.row(n)
        lo, hi = 0.0, 3.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if mech.gap_ok(b, mid, n_pos=600, faces=False) else (lo, mid)
        out.append(('R6', f'n={n}', round(gap_max(n), 3), round(lo, 3), abs(lo - gap_max(n)) < 0.01))
    # R7: CoM height bound vs numeric tip margin (one base and a 2-wide block, point mass raised on the deck)
    for cells, s_edge in (({(0, 0): 'Bm312'}, BASES['Bm312'].wx),
                          ({(0, 0): 'Bm312', (0, 1): 'Bm312'}, BASES['Bm312'].pitch / 2 + BASES['Bm312'].wy)):
        for deg in (0, 5, 10):
            th = math.radians(deg)
            b0 = Body(dict(cells))
            # numeric: highest CoM (by raising a 30 kg item) with margin >= TIP_MARGIN climbing +y
            lo, hi = 0.0, 20.0
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                b = Body(dict(cells), items=[Item(30.0, None, mid)])
                lo, hi = (mid, hi) if mech.tip_margin(b, th, (0, 1), mech.A_BRAKE) >= mech.TIP_MARGIN else (lo, mid)
            b = Body(dict(cells), items=[Item(30.0, None, lo)])
            num_h = b.com()[2]
            out.append(('R7', f'{len(cells)} wide th={deg}', round(h_max(s_edge, th), 3), round(num_h, 3),
                        abs(num_h - h_max(s_edge, th)) < 0.01))
    # R8: face loads of a row, closed form vs mech.face_loads (both braking signs, centred and end-cell items), and
    # P_max vs a bisection on mech.faces_ok
    for n in (2, 3, 4, 5, 6):
        for place in ('centre', 'end'):
            for P in (10.0, 30.0, 60.0):
                for deg in (0, 5, 10, 15):
                    th = math.radians(deg)
                    b = _row_item(n, P, place)
                    for acc in (mech.A_BRAKE, -mech.A_BRAKE):
                        cf = face_row_u(n, row_pieces(n, P, place), th, acc)
                        num = mech.face_u(b, th, (1, 0), acc)
                        if min(mech.normal_loads(b, th, (1, 0), acc)) <= 0:
                            continue                       # a wheel lifts off: the linear load law no longer holds
                        out.append(('R8', f'n={n} {place} P={P} th={deg} a={acc:+g}', round(cf, 4), round(num, 4),
                                    abs(cf - num) < 1e-6 * max(1.0, num)))
        for place in ('centre', 'end'):
            for deg in (0, 10):
                th = math.radians(deg)
                cf = p_max_row(n, th, place)
                if cf > 400 or any(min(mech.normal_loads(_row_item(n, cf, place), th, (1, 0), acc)) <= 0
                                   for acc in (mech.A_BRAKE, -mech.A_BRAKE)):
                    continue                               # beyond the range, or a wheel lifts off first (tips)
                lo, hi = 0.0, 500.0
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if mech.faces_ok(_row_item(n, mid, place), th, (1, 0)) else (lo, mid)
                num = lo if lo < 499 else math.inf
                out.append(('R8', f'P_max n={n} {place} th={deg}', round(cf, 3), round(num, 3),
                            (math.isinf(cf) and math.isinf(num)) or abs(cf - num) < 1e-3 * max(1.0, cf)))
    return out + check_hetero() + _check_r14()


def _mixrow(keys, P=0.0, z=0.10):
    b = Body({(i, 0): k for i, k in enumerate(keys)})
    if P:
        b.items.append(Item(P, None, z))
    return b


def check_hetero():
    """R9-R13 vs the numeric layer (forge.cap.mech) and, for R12, the event executor (forge.exec.fleet)."""
    import itertools
    out = []
    MEC3 = ('Bm117', 'Bm312', 'Bm435')
    # R9: joined speed-torque line, every multiset of mecanum bases up to 4, payload and slope
    for n in (1, 2, 3, 4):
        for keys in itertools.combinations_with_replacement(MEC3, n):
            for P in (0.0, 20.0, 60.0):
                for deg in (0, 5, 10):
                    th = math.radians(deg)
                    cf = v_mix(list(keys), P, th)
                    num = mech.speed(_mixrow(list(keys), P), th, faces=False)
                    out.append(('R9', f'{"+".join(keys)} P={P:g} th={deg}', round(cf, 4), round(num, 4),
                                abs(cf - num) < 1e-6))
    # R9(a): sign rule -- adding base j raises the uncapped speed iff v_j° > v* (mech with the caps lifted)
    old = mech.V_OPS
    mech.V_OPS = 99.0
    try:
        for keys in (('Bm117',), ('Bm435',), ('Bm312',), ('Bm117', 'Bm435'), ('Bm435', 'Bm435')):
            for j in MEC3:
                for P in (10.0, 40.0, 80.0):
                    for deg in (0, 8):
                        th = math.radians(deg)
                        v_now = v_mix(list(keys), P, th, cap=False)
                        v_new = v_mix(list(keys) + [j], P, th, cap=False)
                        cap_now = min(line(k)['v0'] for k in keys)
                        cap_new = min(cap_now, line(j)['v0'])
                        a = mech.speed(_mixrow(list(keys), P), th, faces=False)
                        b = mech.speed(_mixrow(list(keys) + [j], P), th, faces=False)
                        if not (0 < v_now < cap_now and 0 < v_new < cap_new and a > 0 and b > 0):
                            continue                    # a cap or a continuous/traction limit binds: rule (a) is moot
                        pred = solo_speed(j, th, np.mean([line(k)['c'] for k in list(keys) + [j]])) > v_now
                        out.append(('R9', f'add {j} to {"+".join(keys)} P={P:g} th={deg}', pred, b > a,
                                    pred == (b > a)))
        # R9(c): strong vs fast base to add, by the crossover speed
        for keys in (('Bm312',), ('Bm312', 'Bm312'), ('Bm117',), ('Bm435', 'Bm435', 'Bm435')):
            for P in (5.0, 20.0, 40.0, 60.0, 90.0):
                for deg in (0, 6, 12):
                    th = math.radians(deg)
                    v_now = v_mix(list(keys), P, th, cap=False, sustained=False)
                    a = mech.speed(_mixrow(list(keys) + ['Bm117'], P), th, faces=False, sustained=False)
                    b = mech.speed(_mixrow(list(keys) + ['Bm435'], P), th, faces=False, sustained=False)
                    cap = min(line(k)['v0'] for k in keys + ('Bm117',))
                    if not (0 < a < cap - 1e-9 and 0 < b) or v_now <= 0:
                        continue
                    v_f = v_mix(list(keys) + ['Bm435'], P, th, cap=False, sustained=False)
                    pred = 'Bm117' if v_f < v_cross('Bm117', 'Bm435', th) else 'Bm435'
                    num = 'Bm117' if a > b else 'Bm435'
                    out.append(('R9', f'best add to {"+".join(keys)} P={P:g} th={deg}', pred, num, pred == num))
    finally:
        mech.V_OPS = old
    # R10: mixed drive -- traction, ceiling, drawbar, holonomy
    rows10 = (['Bbig'], ['Bbig', 'Bm312'], ['Bm312', 'Bbig'], ['Bbig', 'Bm312', 'Bm312'], ['Bm312', 'Bbig', 'Bm312'],
              ['Bbig', 'Bm312', 'Bm312', 'Bm312'], ['Bbig', 'Bbig', 'Bm312'], ['Bbig', 'Bm117'], ['Bm435', 'Bbig'],
              ['Bm312', 'Bm312'], ['Bbig', 'Bbig'])
    for keys in rows10:
        for mu in (0.25, 0.45, 0.6):
            for P in (0.0, 20.0):
                for deg in (0, 8):
                    th = math.radians(deg)
                    b = _mixrow(keys, P)
                    if min(mech.normal_loads(b, th)) <= 0:
                        continue
                    cf = traction_mixed(keys, P, th, mu)
                    num = mech.traction_cap(b, th, mu=mu)
                    out.append(('R10', f'traction {"+".join(keys)} mu={mu} P={P:g} th={deg}', round(cf, 3),
                                round(num, 3), abs(cf - num) < 1e-6 * max(1, num)))
                b = _mixrow(keys, P)
                cf = math.degrees(theta_star_mixed(keys, P, mu))
                ok = [s for s in np.arange(0, 45, 0.05)
                      if mech.speed(b, math.radians(s), mu=mu, sustained=False, faces=False) > 0]
                num = max(ok) if ok else 0.0
                # the closed form holds while every wheel is loaded; past lift-off the row has tipped (R7, and
                # mech.max_slope rejects it before traction), so those grades are not compared
                if min(row_loads(keys, P, math.radians(cf))[0]) >= 0:
                    out.append(('R10', f'ceiling {"+".join(keys)} mu={mu} P={P:g}', round(cf, 2), round(num, 2),
                                abs(cf - num) < 0.1))
                cf = math.degrees(theta_desc_mixed(keys, P, mu))
                ok = [s for s in np.arange(0.05, 45, 0.05)
                      if mech.speed(b, -math.radians(s), mu=mu, sustained=False, faces=False) > 0]
                num = max(ok) if ok else 0.0
                if min(row_loads(keys, P, -math.radians(cf))[0]) >= 0:
                    out.append(('R10', f'descent {"+".join(keys)} mu={mu} P={P:g}', round(cf, 2), round(num, 2),
                                abs(cf - num) < 0.1))
                cf = drawbar_max(keys, P, mu)
                lo, hi = 0.0, 2000.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if mech.speed(b, 0.0, mu=mu, drawbar=mid, faces=False) > 0 else (lo, mid)
                out.append(('R10', f'drawbar {"+".join(keys)} mu={mu} P={P:g}', round(cf, 2), round(lo, 2),
                            abs(cf - lo) < 0.01))
                cf = strafe_ok(keys, P, mu)
                num = mech.speed(b, 0.0, strafe=True, mu=mu, faces=False) > 0
                out.append(('R10', f'strafe {"+".join(keys)} mu={mu} P={P:g} share_c={conv_share(keys, P):.2f}',
                            cf, num, cf == num))
    # R11(a): reach-tip law (lifter on a centre / end cell, rows and a block, payload, slope) vs mech.lift_reach
    shapes = {'1': [(0, 0)], 'row3-end': [(0, 0), (1, 0), (2, 0)], 'row3-mid': [(0, 0), (1, 0), (2, 0)],
              'row2': [(0, 0), (1, 0)], 'block2x2': [(0, 0), (1, 0), (0, 1), (1, 1)]}
    lcell = {'1': (0, 0), 'row3-end': (2, 0), 'row3-mid': (1, 0), 'row2': (1, 0), 'block2x2': (1, 1)}
    for name, cells in shapes.items():
        for P in (2.0, 8.0, 20.0, 45.0):
            for deg in (0, 8, 15, 20):
                th = math.radians(deg)
                b = Body({c: 'Bm312' for c in cells}, {lcell[name]: ['lifter']})
                cf = lift_reach_cf(b, P, th)
                num = mech.lift_reach(b, P, th)
                out.append(('R11', f'reach {name} P={P:g} th={deg}', round(cf, 3), round(num, 3),
                            abs(cf - num) < 1e-6))
    # R11(b): stage law (height) and column tipping vs the nested mech body
    for L in (1, 2, 3, 4):
        for gname, ground in (('1', [(0, 0)]), ('row2', [(0, 0), (1, 0)]),
                              ('block2x2', [(0, 0), (1, 0), (0, 1), (1, 1)])):
            g = stage_column(L, ground, 0.0)
            top = g.deck_z(sorted(ground)[0]) + (ATTACH_STROKE() if L == 1 else 0.0)
            if L > 1:
                sb, lift = g.stack[sorted(ground)[0]]
                top = g.deck_z(sorted(ground)[0]) + lift + _top_deck(sb) + ATTACH_STROKE()
            out.append(('R11', f'stage height L={L} {gname}', round(stage_reach(L), 3), round(top, 3),
                        abs(top - stage_reach(L)) < 1e-9))
            for P in (0.0, 5.0):
                for deg in (0, 5, 10):
                    th = math.radians(deg)
                    cf = stage_tip_ok(L, ground, P, th)
                    gb = stage_column(L, ground, P)
                    num = all(mech.tip_margin(gb, th, d, mech.A_BRAKE) >= mech.TIP_MARGIN
                              for d in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                    out.append(('R11', f'stage tip L={L} {gname} P={P:g} th={deg}', cf, num, cf == num))
    # R11(c): totes per base (slots vs wheel rating) vs the executor's tote search on mech (fleet.Fleet._eval)
    for key in ('Bm312', 'Bm117', 'Bbig'):
        for att in ([], ['deck'], ['lifter'], ['camera'], ['deck', 'camera']):
            for mt in (2.0, 8.0, 12.0, 20.0, 30.0):
                cf = totes_cf(key, att, mt)
                bb = Body({(0, 0): key}, {(0, 0): list(att)} if att else {})
                k = bb.slots()
                while k > 0:
                    t = Body({(0, 0): key}, {(0, 0): list(att)} if att else {},
                             [Item(mt, (0, 0), 0.15, 0.4, 0.3) for _ in range(k)])
                    if mech.tip_margin(t) >= mech.TIP_MARGIN and mech.wheel_load_ok(t):
                        break
                    k -= 1
                out.append(('R11', f'totes {key}+{"/".join(att) or "bare"} m={mt:g}', cf, k, cf == k))
    # R11(d): clearance of scouts and carriers vs mech.fits
    for key in ('Bm312', 'Bbig'):
        for att in ([], ['camera'], ['lifter'], ['lifter', 'camera']):
            from forge.spec.catalog_v2 import ATTACH
            h = BASES[key].height + sum(ATTACH[a].height for a in att)
            for ceil in (0.2, 0.25, 0.3, 0.35):
                b = Body({(0, 0): key}, {(0, 0): list(att)} if att else {})
                out.append(('R11', f'fits {key}+{"/".join(att) or "bare"} ceiling={ceil}', h <= ceil,
                            mech.fits(b, 0.4, ceil), (h <= ceil) == mech.fits(b, 0.4, ceil)))
    # R12: coalition vs latched -- closed-form job times and winner vs the executor's own options
    out += _check_r12()
    # R13: limp speed after a wheel fault vs mech on faults.degrade variants
    from forge.exec.faults import degrade
    for keys in (['Bm312'], ['Bm312', 'Bm312'], ['Bm117', 'Bm435'], ['Bm312'] * 4, ['Bm117', 'Bm117', 'Bm312']):
        for fi in sorted({0, len(keys) - 1}):
            for mode, x in (('weak', 0.3), ('weak', 0.8), ('coast', 0.05), ('locked', 0.4)):
                for P in (0.0, 30.0, 60.0):
                    for deg in (0, 6, 10):
                        th = math.radians(deg)
                        cf = v_limp(keys, fi, mode, x, P, th)
                        dk = [degrade(k, mode, x) if i == fi else k for i, k in enumerate(keys)]
                        b = _mixrow(dk, P)
                        if min(mech.normal_loads(b, th)) <= 0:
                            continue
                        num = mech.speed(b, th, faces=False)
                        out.append(('R13', f'limp {"+".join(keys)} fault@{fi} {mode}{x} P={P:g} th={deg}',
                                    round(cf, 4), round(num, 4), abs(cf - num) < 1e-6))
    return out


def ATTACH_STROKE():
    from forge.spec.catalog_v2 import ATTACH
    return ATTACH['lifter'].lift_stroke


def _top_deck(sb):
    """Height of the top deck of a nested single-cell stack above its own floor (stages at their lifts)."""
    z = sb.deck_z((0, 0))
    if (0, 0) in sb.stack:
        s2, lift = sb.stack[(0, 0)]
        return z + lift + _top_deck(s2)
    return z


def _check_r12():
    """Executor on a straight two-node site: the latched pair / quad and the two-row coalition for one rigid item
    (crate 30 kg 0.6 x 0.4 or pallet 50 kg 1.2 x 0.8) over D metres; each job's t_end against the closed form
    (travel to the pick at the empty single speed + R12), and the predicted winner against the executor's."""
    from forge.exec import fleet as F
    from forge.mission.world import Edge, Task, World
    out = []
    for n in (2, 4):
        for mass, L, W in ((30.0, 0.6, 0.4), (50.0, 1.2, 0.8)):
            for D in (10.0, 30.0, 60.0, 120.0, 240.0):
                w = World(np.array([[0.0, 0.0], [D, 0.0]]), [Edge(0, 1, D)], 0,
                          [Task(0, 'move', 1, 0, 100.0, mass=mass, length=L, width=W, deadline=1e5, grace=1e5,
                                divisible=False)], horizon=1e5, inventory={'Bm312': n, 'lifter': 0, 'camera': 0})
                fl = F.Fleet(w, 'splitmerge', 0)
                opts = fl.options(w.tasks[0], list(fl.bodies), 0.0)
                lat = [o for o in opts if o.kind == 'latched' and o.n == n]
                coa = [o for o in opts if o.kind == 'coalition' and o.n == n]
                F.ROUTERS.pop(id(w), None)
                if not lat or not coa:
                    continue
                it = Item(mass, None, 0.15, L, W)
                rb = F.compose(fl.units[:n])
                rb.items.append(it)
                v_lat = mech.speed(rb, 0.0)
                cb = F.coalition_body(fl.units[:n // 2], fl.units[n // 2:n], it)
                v_coal = mech.speed(cb, 0.0)
                v1 = mech.speed(Body({(0, 0): 'Bm312'}), 0.0)
                tl, tc, dstar = coalition_vs_latched(D, v_lat, v_coal, n)
                tl += D / v1
                tc += D / v1
                out.append(('R12', f't_latched n={n} m={mass:g} D={D:g}', round(tl, 3), round(lat[0].t_end, 3),
                            abs(tl - lat[0].t_end) < 1e-6))
                out.append(('R12', f't_coalition n={n} m={mass:g} D={D:g}', round(tc, 3), round(coa[0].t_end, 3),
                            abs(tc - coa[0].t_end) < 1e-6))
                pred = 'latched' if D > dstar else 'coalition'
                num = 'latched' if lat[0].t_end < coa[0].t_end else 'coalition'
                out.append(('R12', f'winner n={n} m={mass:g} D={D:g} (D*={dstar:.1f})', pred, num, pred == num))
    return out


def _row_item(n, P, place):
    b = Body.row(n)
    if place == 'end':
        b.items.append(Item(P, (n - 1, 0), 0.1))
    else:
        b.items.append(Item(P, None, 0.1))
    return b


if __name__ == '__main__':
    import csv
    import os
    rows = check()
    os.makedirs('results/rules', exist_ok=True)
    with open('results/rules/rules_check.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rule', 'case', 'closed_form', 'numeric', 'agree'])
        w.writerows(rows)
    for r in sorted({r[0] for r in rows}):
        sub = [x for x in rows if x[0] == r]
        print(r, f'{sum(x[4] for x in sub)}/{len(sub)} agree', [x for x in sub if not x[4]][:4])
