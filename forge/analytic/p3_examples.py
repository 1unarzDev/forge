"""Re-derivation of the flip thresholds of P3's 15 worked examples (E1..E15) with the analytic evaluator.
rows() returns (example, quantity, P3 value, evaluator value, level).  level 'geom' = computed from an evaluator body
(ArmModel statics with the evaluator's own geometry); 'rule' = the evaluator's elementary rule fed P3's lumped
numbers.  The reference values are the printed output of planning_scripts/modules/examples.py."""
import math
import numpy as np
from .params import P3
from .arm import ArmModel
from . import mech


def bisect(f, lo, hi, n=60):
    flo = f(lo) > 0
    for _ in range(n):
        mid = (lo + hi) / 2
        if (f(mid) > 0) == flo: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def payload(arm, rating='pk', th=None, P=P3, tilt=0.0):
    return float(arm.fk(th, tilt=tilt).cap(0, -1, rating)[0]) / P.g


def rows(P=P3):
    g = P.g
    MASS = P.mass_table
    third = 'caster' if P.CASTER else 'foot'
    # lumped masses of P3's examples, from the catalogue (v0: 3.65 kg base, 1.44 kg arm, 0.72 kg outrigger pair)
    m_base = round(MASS['core'] + MASS['packE'] + MASS['JH16'] + 2 * MASS['wheel'] + MASS[third], 6)
    m_arm = round(2 * MASS['B300'] + MASS['JLb'] + MASS['grip'], 6)
    m_out = round(2 * (MASS['B300'] + MASS['foot']), 6)
    R = []
    add = lambda *a: R.append(a)
    # E1 light vs heavy elbow
    e1 = lambda elbow, L2: payload(ArmModel([('JH', 16), ('B', 0.3), elbow, ('B', L2)], 'G', 'F', P), P=P)
    add('E1', 'forearm length where heavy elbow overtakes light [m]', 0.256,
        bisect(lambda L: e1(('JLb',), L) - e1(('JH', 16), L), 0.1, 0.4), 'geom')
    # E2 gear ratio vs payload at R = 0.5 m
    def t90(r, m):
        a = ArmModel([('JH', r), ('B', 0.3)], 'G', 'F', P); s = a.fk()
        M = s.moments(0, -m * g)
        return float(s.tmove(M)[0]) if s.ok(0, -m * g, M=M)[0] else float('inf')
    fin = lambda v: min(v, 1e6)
    add('E2', 'r3->r9 payload [kg]', 0.48, bisect(lambda m: fin(t90(3, m)) - fin(t90(9, m)), 0.0, 0.85), 'geom')
    add('E2', 'r9->r16 payload [kg]', 2.18, bisect(lambda m: fin(t90(9, m)) - fin(t90(16, m)), 0.5, 3.2), 'geom')
    add('E2', 'face limit payload [kg]', 4.49, payload(ArmModel([('JH', 16), ('B', 0.3)], 'G', 'F', P), P=P), 'geom')
    # E3 tipping, narrow base; P3 lumps the 3.65 kg base at the centre
    base = [(m_base, 0.0)]
    def tip_m(Rr, b, lump=True, extra=()):
        if lump:
            arm = [(m_arm, Rr / 2)]
        else:   # evaluator body: top-mounted JH16 (its mass is in P3's base), B, JLb, B, gripper; straight, tilted to reach Rr
            a = ArmModel([('JH', 16), ('B', 0.3), ('JLb',), ('B', 0.3)], 'G', 'T', P)
            phi = -math.asin(min(1.0, Rr / 1.00)); s = a.fk([[phi, 0.0]])
            arm = [(s.mass - MASS['JH16'], float(s.Sx[0]) / (s.mass - MASS['JH16']))]
            Rr = float(s.tipx[0])
        return mech.tip_payload([(m_base - MASS['JH16'], 0.0), (MASS['JH16'], 0.0)] + arm + list(extra), b, Rr, P)
    add('E3', 'reach where 1 kg tips the narrow base [m]', 0.35, bisect(lambda r: tip_m(r, 0.10) - 1.0, 0.12, 1.0), 'rule')
    add('E3', 'same, evaluator arm geometry [m]', 0.35, bisect(lambda r: tip_m(r, 0.10, False) - 1.0, 0.12, 0.99), 'geom')
    add('E3', 'unloaded arm tips narrow base at [m]', 0.71, bisect(lambda r: tip_m(r, 0.10), 0.12, 1.5), 'rule')
    add('E3', 'outrigger payload at R=0.7 [kg]', 7.72, tip_m(0.7, 0.45, True, [(m_out, 0.25)]), 'rule')
    # E4 corridor: outrigger half-width and counterweight for a 0.6 m, 1.5 kg side reach
    add('E4', 'outrigger half-width needed [m]', 0.202,
        bisect(lambda b: mech.tip_payload(base + [(m_arm, 0.3)], b, 0.6, P) - 1.5, 0.05, 0.59), 'rule')
    add('E4', 'counterweight at w=0.5 m [kg]', 2.24,
        bisect(lambda mc: mech.tip_payload(base + [(m_arm, 0.3), (mc, -0.20)], 0.10, 0.6, P) - 1.5, 0.0, 10.0), 'rule')
    # E5 push
    F = mech.traction(5.0, P.MU_TRACTION, P)
    add('E5', 'pusher debris mass [kg]', 7.5, mech.push_mass(F, 0.6, P), 'rule')
    add('E5', 'L-lin + gripper clamp debris mass [kg]', 58, mech.push_mass(mech.lin_push(2 * P.GRIP_F * P.CLAMP_MU, P), 0.6, P), 'rule')
    add('E5', 'L-lin + floor dock plate [kg]', 68, mech.push_mass(mech.lin_push(P.CONN_SH, P), 0.6, P), 'rule')
    add('E5', 'L-lin + wall dock plate [kg]', 113, mech.push_mass(mech.lin_push(P.CONN_C, P), 0.6, P), 'rule')
    # E6 arm vs jack: tip force of a JH16 + 200 mm beam + fork at 0.3 m
    a6 = ArmModel([('JH', 16), ('B', 0.2)], 'FK', 'F', P)
    add('E6', 'arm tip force continuous [N]', 49, payload(a6, 'ct', P=P) * g, 'geom')
    add('E6', 'arm tip force peak [N]', 79, payload(a6, 'pk', P=P) * g, 'geom')
    add('E6', 'arm->jack slab mass [kg]', 16.1, 2 * payload(a6, 'pk', P=P), 'geom')
    add('E6', 'jack tilt at which side moment binds [deg]', 2.3, math.degrees(math.asin(P.LIN_SIDE_M / (P.LIN_F * mech.jack_lever(P)))), 'rule')
    # E7 linear actuator as a horizontal forearm (full extension)
    a7 = ArmModel([('LIN',)], 'G', 'F', P)
    add('E7', 'horizontal rod payload [kg]', 2.14, float(a7.fk(ext=[[0.10]]).cap(0, -1)[0]) / g, 'geom')
    add('E7', 'beam forearm payload [kg]', 5.44, payload(ArmModel([('B', 0.3)], 'G', 'F', P), P=P), 'geom')
    def lin_tilt_ok(deg, m=4.0):       # rod tilted deg from vertical carrying m
        a = ArmModel([('JH', 16), ('LIN',)], 'G', 'T', P)
        s = a.fk([[-math.radians(deg)]], [[0.10]]); M = s.moments(0, -m * g)
        return P.LIN_SIDE_M - abs(M[0, s.kind == 2][0])
    add('E7', 'max rod tilt from vertical at 4 kg [deg]', 36, bisect(lin_tilt_ok, 1, 89), 'geom')
    # E8 root limit: pitch shoulder on a yaw (twist) joint, 2 kg
    def root(Rr, twin=False):
        sh = ('TW', 16, 16, 'H') if twin else ('JH', 16)
        a = ArmModel([('JLt',), sh, ('B', Rr - 0.10 - 2 * P.JH_HALF)], 'G', 'T', P)
        s = a.fk([[-math.pi / 2]]); M = np.abs(s.moments(0, -2.0 * g))[0]
        return M[s.kind == 1][0], M[1]          # shoulder torque, moment on the yaw joint's output face
    add('E8', 'single JH continuous-limited beyond [m]', 0.62, bisect(lambda r: root(r)[0] - P.JH_CT16, 0.3, 1.5), 'geom')
    add('E8', 'twin JH: yaw face binds at [m]', 0.94, bisect(lambda r: root(r, True)[1] - P.CONN_M, 0.3, 1.5), 'geom')
    # E9 steps
    add('E9', 'wheel step r=75 mu=0.9 [mm]', 19, 1000 * mech.wheel_step(0.075, 0.9), 'rule')
    add('E9', 'wheel step r=75 mu=0.6 [mm]', 11, 1000 * mech.wheel_step(0.075, 0.6), 'rule')
    add('E9', 'track + JH flipper step [mm]', 293, 1000 * mech.track_step(True), 'rule')
    add('E9', '10 m course wheels [s]', 21, 10 / (P.WHEEL_R * P.WHEEL_W0), 'rule')
    # E10 pack power
    add('E10', 'peak W, 2 JH + 2 JL + 4 wheels', 431, mech.peak_power(2, 2, 4), 'rule')
    add('E10', 'JH count at the E-pack limit (2 JL, 4 wheels)', 1.6,
        bisect(lambda n: mech.peak_power(n, 2, 4) - P.PACK_E_W, 0, 4), 'rule')
    # E11 mast: P3 base 3.4 kg at 0.08 m, half-width 0.15
    def mast(nb, tilt=0.0):
        return ArmModel([('B', 0.4)] * nb, 'CAM', 'T', P).fk(tilt=tilt)
    def slope(nb):
        mb = round(m_base - MASS['JH16'] + (0.60 if P.VERSION == 'v0' else 0.0), 6)   # P3: 3.4 kg base at 0.08 m
        zb = 0.08 if P.VERSION == 'v0' else 0.09
        s = mast(nb); return mech.tip_slope_deg(0.15, (mb * zb + float(s.Sz[0])) / (mb + s.mass))
    add('E11', 'static tip slope, 2-beam mast [deg]', 40, slope(2), 'geom')
    add('E11', 'static tip slope, 4-beam mast [deg]', 24, slope(4), 'geom')
    t = math.radians(20)
    add('E11', 'bump force breaking 4-beam root on 20 deg [N]', 13,
        float(mast(4, t).cap(-math.cos(t), -math.sin(t))[0]), 'geom')
    # E12 single arm vs twin-shoulder ladder arm at R = 0.5 / 0.6 m
    a12 = ArmModel([('JH', 16), ('B', 0.3)], 'G', 'F', P)
    add('E12', 'single JH arm continuous [kg]', 2.65, payload(a12, 'ct', P=P), 'geom')
    add('E12', 'single JH arm peak [kg]', 4.49, payload(a12, 'pk', P=P), 'geom')
    add('E12', 'twin-JH ladder arm peak [kg]', 7.51, payload(ArmModel([('TW', 16, 16, 'H'), ('LAD', 0.3)], 'G', 'F', P), P=P), 'geom')
    # E13 grip
    add('E13', 'rigid pads: crush limit needed for 0.3 kg [N]', 23, mech.grip_ok(0.3, 'rigid', P=P)[1], 'rule')
    add('E13', 'soft pads: max mass [kg]', 3.06, bisect(lambda m: mech.GRIP['soft']['fmax'] - mech.grip_cmd(m, 1.2, 2.0, P=P), 0.1, 6), 'rule')
    # E14 can a JL-shouldered arm place this part
    def rmax(mp, tau=None):
        def f(Rr):
            a = ArmModel([('JLb',), ('B', max(Rr - 0.20, 0.005))], 'CARRY', 'F', P)   # shoulder axis at 0.10 m
            return float(a.fk().cap(0, -1, 'ct')[0]) - mp * g
        return bisect(f, 0.16, 3.0)
    for nm, mp, ref in (('beam300', 0.21, 0.94), ('gripper', 0.62, 0.49), ('JH', 0.85, 0.38), ('L-lin', 1.10, 0.30),
                        ('track', 1.60, 0.21)):
        add('E14', f'JL-shoulder max reach placing {nm} [m]', ref, rmax(mp), 'geom')
    add('E14', 'part mass a JL shoulder places at 0.4 m [kg]', 0.80,
        float(ArmModel([('JLb',), ('B', 0.20)], 'CARRY', 'F', P).fk().cap(0, -1, 'ct')[0]) / g, 'geom')
    # E15 bridge
    add('E15', 'crossings to pay off, 20 s detour', 6.1, mech.bridge_breakeven(20.0, P=P), 'rule')
    add('E15', 'crossings to pay off, 60 s detour', 2.0, mech.bridge_breakeven(60.0, P=P), 'rule')
    add('E15', 'wheel gap limit [mm]', 105, 1000 * mech.wheel_gap(P.WHEEL_R), 'rule')
    add('E15', 'single cantilever beam fails under 5 kg at [m]', 0.51,
        bisect(lambda L: float(ArmModel([('B', L)], 'NONE', 'F', P).fk().cap(0, -1)[0]) - 5 * g, 0.1, 1.5), 'geom')
    return R


def table(P=P3):
    return [(e, q, ref, val, lvl, 100 * (val - ref) / ref) for e, q, ref, val, lvl in rows(P)]
