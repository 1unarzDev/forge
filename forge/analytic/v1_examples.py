"""Worked-example thresholds re-derived on catalogue v1 (run under FORGE_CATALOG=v1).

table() returns rows (example, quantity, P3/v0 value, v1 value, note).  E1-E15 reuse the evaluator calls of
p3_examples.rows(); the corrected examples (E5, E9, E15) and the new ones (E16 torsion, E17 boom, E18 winch,
E19 docking) are computed here.  Everything is analytic and exploratory."""
import math
import numpy as np
from .params import P3, PARAMS_V0
from .arm import ArmModel
from .base import BaseSpec, base_props, TYRE_RIM
from . import mech
from .p3_examples import rows, bisect, payload


def table(P=P3):
    g = P.g
    R = []
    add = lambda *a: R.append(a)
    drop = ('wheel step', 'track + JH flipper', 'crossings to pay off', 'single cantilever')
    for ex, q, ref, val, lvl in rows(P):
        if any(q.startswith(d) for d in drop):
            continue
        if ex == 'E14' and 'max reach' in q and val > 2.9:
            val = 0.0                      # the bisection found no reach at which the shoulder holds the part
        add(ex, q, ref, val, lvl)
    # E5 corrected: clamp anchor with rigid pads (mu 0.5), inchworm speed on the fixed L-lin curve
    inch = lambda Q: Q.LIN_STROKE / (Q.LIN_STROKE / mech.lin_speed(P.LIN_F, Q) + 25.0)
    add('E5', 'inchworm speed, 25 s re-anchor per stroke [mm/s]', 3.2, 1000 * inch(P), 'rule')
    # E9 corrected: 4WD statics, caster, CoM-over-edge
    add('E9', 'wheel step, 2 wheels + caster (20 % on the caster) [mm]', 19, 1000 * float(mech.step_2wd(P.WHEEL_R, 0.9, 0.2, P.CASTER_R)), 'rule')
    add('E9', 'wheel step, 2 wheels + caster (45 % on the caster) [mm]', 19, 1000 * float(mech.step_2wd(P.WHEEL_R, 0.9, 0.45, P.CASTER_R)), 'rule')
    add('E9', 'wheel step, 4WD 0.20 m wheelbase, CoM mid at 0.10 m [mm]', 19, 1000 * float(mech.step_4wd(P.WHEEL_R, 0.9, P.W4_BASE, P.W4_BASE / 2, 0.10)), 'rule')
    add('E9', 'wheel step, 4WD, CoM mid at 0.20 m (arm on top) [mm]', 19, 1000 * float(mech.step_4wd(P.WHEEL_R, 0.9, P.W4_BASE, P.W4_BASE / 2, 0.20)), 'rule')
    add('E9', 'wheel step, 4WD, mu 0.6 [mm]', 11, 1000 * float(mech.step_4wd(P.WHEEL_R, 0.6, P.W4_BASE, P.W4_BASE / 2, 0.10)), 'rule')
    add('E9', 'track step, bare pair, CoM mid at 0.075 m [mm]', 90, 1000 * float(mech.step_track(0.15, P.TRACK_Z, 1.0, P.TRACK_NOSE)), 'rule')
    add('E9', 'track step, body CoM at 0.15 m [mm]', 90, 1000 * float(mech.step_track(0.15, 0.15, 1.0, P.TRACK_NOSE)), 'rule')
    add('E9', 'track step, flipper forward, CoM 0.25 m from rear at 0.10 m [mm]', 293, 1000 * float(mech.step_track(0.25, 0.10, 1.0, np.inf)), 'rule')
    # E9 on the evaluator's own bodies, as CRAWL capability (A2, D0023): static rule on the body CoM x point factor,
    # with the contact-stiffness band of mech.STEP_CRAWL
    def crawl(drive):
        b = base_props(BaseSpec(drive, 1, 0), P); x, z = b['Sx'] / b['m'], b['Sz'] / b['m']
        if drive == 'T2':
            return 1000 * float(mech.step_track(x + 0.15, z, 1.0, P.TRACK_NOSE)), 'track', P.STEP_K_T
        if drive == 'W2':
            return 1000 * float(mech.step_2wd(P.WHEEL_R, 0.9, -x / b['caster_x'], P.CASTER_R)), 'wheel', P.STEP_K_W
        return 1000 * float(mech.step_4wd(P.WHEEL_R, 0.9, P.W4_BASE, x + P.W4_BASE, z)), 'wheel', P.STEP_K_W
    for drive, name in (('W4h', '4 wheels'), ('W2', '2 wheels + caster'), ('T2', 'track pair')):
        h, kind, k = crawl(drive); lo, _, hi = mech.STEP_CRAWL[kind]
        add('E9', f'crawl step, {name}, core + E pack body [mm]', float('nan'), h * k, 'geom')
        add('E9', f'crawl step, {name}: low end of the contact band [mm]', float('nan'), h * lo, 'geom')
        add('E9', f'crawl step, {name}: high end of the contact band [mm]', float('nan'), h * hi, 'geom')
    # E3 corrected (A2, S1): side reach from a 2-wheel + caster base.  Tipping edge from the tyre rim to the caster,
    # J-H spring sag included (Statics.overturn).  Payload at the side reach where the P3-convention rule gives 1 kg.
    def e3_side(Rr, tri=True, sag=True):
        b = base_props(BaseSpec('W2', 1, 0), P)
        Q = P if sag else P.scaled(JH_SPRING=0.0)
        a = ArmModel([('JH', 16), ('B', 0.3), ('JLb',), ('B', 0.3)], 'G', 'T', Q)
        s = a.fk([[-math.asin(min(1.0, Rr / 1.00)), 0.0]])
        if tri:
            cx = b['caster_x']; Ld = math.hypot(cx, TYRE_RIM)
            S = g * sum(m * TYRE_RIM * (cx + x) for m, x, _ in b['masses']) / Ld; edge, k = TYRE_RIM, cx / Ld
        else:
            S = g * b['m'] * 0.10; edge, k = 0.10, 1.0
        return bisect(lambda m: S - k * float(s.overturn(edge, 0.0, -m * g)[0]), 0.0, 20.0)
    r1 = next(v for e, q, _, v, _ in R if q.startswith('same, evaluator arm geometry'))
    add('E3', 'side payload at that reach: triangle edge + J-H sag [kg]', 1.0, e3_side(r1), 'geom')
    add('E3', 'side payload at that reach: triangle edge, rigid joint [kg]', 1.0, e3_side(r1, sag=False), 'geom')
    add('E3', 'side payload at that reach: 0.10 m edge, J-H sag [kg]', 1.0, e3_side(r1, tri=False), 'geom')
    # E15 corrected: blades as a deck (a tyre cannot use a 40 mm tube whose end faces stand 30 mm proud)
    add('E15', 'crossings to pay off, 20 s detour', 6.1, mech.bridge_breakeven(20.0, P=P), 'rule')
    add('E15', 'crossings to pay off, 60 s detour', 2.0, mech.bridge_breakeven(60.0, P=P), 'rule')
    add('E15', 'deck span of a 300 mm blade, 50 mm bearing per bank [m]', 0.30, 0.300 - 2 * 0.050, 'rule')
    add('E15', 'lip a wheel meets on a blade deck [mm] (2-wheel limit 19)', 30, 8.0, 'rule')
    add('E15', 'single cantilever beam fails under 5 kg at [m]', 0.51,
        bisect(lambda L: float(ArmModel([('B', L)], 'NONE', 'F', P).fk().cap(0, -1)[0]) - 5 * g, 0.1, 1.5), 'geom')
    # E16 torsion: laterally offset load on an L-shaped arm (combined rule M/25 + T/15 <= 1)
    off = lambda m, Rr: (1 - m * g * Rr / P.CONN_M) * P.CONN_T / (m * g)
    add('E16', 'lateral offset at which 2 kg at 0.5 m reach breaks the root face [m]', float('nan'), off(2.0, 0.5), 'rule')
    add('E16', 'same, 1 kg at 0.5 m reach [m]', float('nan'), off(1.0, 0.5), 'rule')
    # E17 boom on a pivot against a heavy joint, same link and tool
    boom = ArmModel(['BOOM', 'B300'], 'FK', 'F', P); jh = ArmModel(['JH16', 'B300'], 'FK', 'F', P)
    add('E17', 'boom: sustained payload, 300 mm link + fork [kg]', float('nan'), payload(boom, 'ct', P=P), 'geom')
    add('E17', 'J-H r16: sustained payload, same link [kg]', float('nan'), payload(jh, 'ct', P=P), 'geom')
    add('E17', 'J-H r16: short-duty payload, same link [kg]', float('nan'), payload(jh, 'pk', P=P), 'geom')
    sb, sj = boom.fk(), jh.fk()
    t = lambda s, m: float(s.tmove(s.moments(0, -m * g), math.radians(25))[0])
    add('E17', 'boom: time to raise 2 kg by 25 deg [s]', float('nan'), t(sb, 2.0), 'geom')
    add('E17', 'J-H r16: time to raise 2 kg by 25 deg [s]', float('nan'), t(sj, 2.0), 'geom')
    add('E17', 'boom torque about the hinge, shear-capped strut [N m]', float('nan'), P.boom()[0], 'rule')
    add('E17', 'boom sweep [deg]', float('nan'), math.degrees(P.boom_range()[1] - P.boom_range()[0]), 'rule')
    # E18 winch (catalogue family, not in the analytic body grammar)
    from forge.spec import catalog_v1 as C
    w = C.CATALOG.variant('winch').act[0]
    add('E18', 'winch hoist at the continuous rating [kg]', float('nan'), w.cont / g, 'rule')
    add('E18', 'winch hoist for 20 s [kg]', float('nan'), w.duty20 / g, 'rule')
    add('E18', 'winch line speed at 5 kg [mm/s]', float('nan'), 1000 * w.speed(5 * g), 'rule')
    # A2: geometry from the body (the winch is a 100 mm cube on the jib's end: line 0.40 m out, winch CoM at 0.35 m)
    jib = ArmModel(['B300'], 'WN', 'F', P).fk()
    add('E18', 'root face moment, 5 kg under a 0.3 m jib [N m]', float('nan'), float(np.abs(jib.moments(0, -5 * g))[0, 0]), 'geom')
    add('E18', 'debris the winch drags at the continuous rating, mu 0.6 [kg]', float('nan'), w.cont / (0.6 * g), 'rule')
    # E19 docking: seating force left at the tip while holding a part (R3')
    def seat(elems, tool='NONE'):
        s = ArmModel(elems, tool, 'F', P).fk()
        if not s.ok(rating='ct')[0]:
            return 0.0
        return float(min(s.cap(ux, uz, 'ct')[0] for ux, uz in ((1.0, 0.0), (0.0, 1.0), (0.0, -1.0))))
    add('E19', 'seating force left: J-L shoulder, 200 mm link, holding a 300 mm beam [N]', 5.8, seat(['JLb', 'B200', 'B300']), 'geom')
    add('E19', 'seating force left: J-L shoulder, no link, holding a 300 mm beam [N]', float('nan'), seat(['JLb', 'B300']), 'geom')
    add('E19', 'seating force left: J-L shoulder, no link, holding the gripper [N]', float('nan'), seat(['JLb'], 'G'), 'geom')
    add('E19', 'seating force left: J-H shoulder, 200 mm link, holding the gripper [N]', float('nan'), seat(['JH16', 'B200'], 'G'), 'geom')
    add('E19', 'seating force left: J-H shoulder, 200 mm link, holding an L-lin [N]', float('nan'), seat(['JH16', 'B200', 'LIN']), 'geom')
    add('E19', 'arm attach time, expected [s]', 31, P.T_ARM_ATTACH, 'rule')
    add('E19', 'drive-dock time, expected [s]', 10, P.T_DRIVE_DOCK, 'rule')
    add('E19', 'draw-in work per latch [J] (free 4.3 J in v0)', 4.3, C.CATALOG.dock.drawin_work, 'rule')
    return R


def fmt(P=P3):
    out = []
    for ex, q, ref, val, lvl in table(P):
        r = '   -  ' if ref != ref else f'{ref:6.3g}'
        ch = '' if ref != ref or not ref else f'{100 * (val - ref) / ref:+6.0f} %'
        out.append(f'{ex:4} {q:72} v0 {r}  v1 {val:8.3g} {ch:>9}  {lvl}')
    return '\n'.join(out)


if __name__ == '__main__':
    print(fmt())
