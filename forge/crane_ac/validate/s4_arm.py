"""Scenario 4: a 2-joint arm (J-H16 shoulder, B300, J-L elbow, B100, gripper) holds and lifts a 2 kg payload on a
merged base (two M-bases side by side, wheels held); then the shoulder sweeps out until the base tips.

4a hold : (q_sh, q_el) = (0.2, 0.6) rad, 2 s settle.  Joint torques vs statics (gravity torques of everything
          distal of each joint, computed from link poses and masses, independent of the dynamics code).
4b lift : (0.0, 1.4) -> (0.2, 0.2) rad over 3 s (cosine ramp) and 1 s hold.  Payload path and joint torques.
4c tip  : elbow straight, shoulder sweeps from 0 at 0.1 rad/s; the arm reaches out over A's outer wheels.
          Tip = base tilt > 2 deg; lift-off = A's inner wheels (the last line inside the tip line) unloaded.
          Static prediction: the shoulder angle at which the total CoM crosses the outer-wheel contact line.
"""
from __future__ import annotations

import math

import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.model import Assembly, link_poses, part_poses
from forge.crane_ac.modules import ARM_L2, arm2, mbase
from forge.crane_ac.validate.common import Twin, fmt_rows, static_com, tilt_of

POSE_HOLD = (0.2, 0.6)                           # CoM 18 mm inside the tip line (statics)
LIFT_FROM, LIFT_TO, T_LIFT = (0.0, 1.4), (0.2, 0.2), 3.0   # payload rises ~0.19 m, CoM stays inside
SWEEP_RATE = 0.1
TIP_LINE_Y = P.WHEEL_Y                            # A's outer wheel contact line (A centred at y = 0, B at -0.2)


def make(q_sh=0.0, q_el=0.0, payload=P.PAYLOAD_M):
    asm = Assembly()
    asm.add(mbase('A', wheel_kv=P.WHEEL_KV_HOLD), pose=(np.eye(3), (0.0, 0.0, P.BASE_Z)))
    asm.add(mbase('B', wheel_kv=P.WHEEL_KV_HOLD))
    asm.latch('A', 'y-', 'B', 'y+')
    asm.add(arm2('R', payload=payload, q_sh=q_sh, q_el=q_el))
    asm.latch('A', 'z+', 'R', 'x-', roll=3)        # shoulder axis along world -x: +q reaches toward +y
    return asm


def static_torques(comp, q, grav=(0, 0, -P.G)):
    """Gravity torque each arm joint must supply at q: tau_j = -sum_{distal} ((c_b - o_j) x m_b g) . axis_j."""
    lp = link_poses(comp, q)
    g = np.asarray(grav, float)
    anc = comp.arrays['anc'][0]
    out = {}
    for j, L in enumerate(comp.links):
        if L.joint is None or not L.jname.startswith('R/'):
            continue
        Rp, pp = lp[L.parent]
        o = pp + Rp @ L.jpos
        ax = Rp @ L.jrot @ np.asarray(L.joint.axis, float)
        tq = 0.0
        for b, Lb in enumerate(comp.links):
            if anc[b, j]:
                R, p = lp[b]
                c = R @ Lb.com + p
                tq += np.dot(np.cross(c - o, Lb.mass * g), ax)
        out[j] = -tq
    return out


def payload_pos(comp, q):
    R, p = part_poses(comp, q)[('R', 'l2')]
    return R @ np.array([ARM_L2, 0, 0]) + p


def run_hold(every=10):
    tw = Twin(make(*POSE_HOLD))
    nb = len(tw.comp.links)
    js, je = tw.link['R/l1'], tw.link['R/l2']
    row = np.zeros(nb)
    row[js], row[je] = POSE_HOLD
    rec = tw.run(2.0, lambda t: row, every=every)
    return tw, rec


def run_lift(every=5):
    tw = Twin(make(*LIFT_FROM))
    nb = len(tw.comp.links)
    js, je = tw.link['R/l1'], tw.link['R/l2']

    def ctrl(t):
        s = 0.0 if t < 0.5 else min(1.0, (t - 0.5) / T_LIFT)
        a = 0.5 - 0.5 * math.cos(math.pi * s)
        row = np.zeros(nb)
        row[js] = LIFT_FROM[0] + a * (LIFT_TO[0] - LIFT_FROM[0])
        row[je] = LIFT_FROM[1] + a * (LIFT_TO[1] - LIFT_FROM[1])
        return row
    rec = tw.run(0.5 + T_LIFT + 1.0, ctrl, every=every)
    return tw, rec


def run_sweep(every=10, q_max=1.0):
    tw = Twin(make(0.0, 0.0))
    nb = len(tw.comp.links)
    js = tw.link['R/l1']

    def ctrl(t):
        row = np.zeros(nb)
        row[js] = SWEEP_RATE * max(0.0, t - 0.3)
        return row
    rec = tw.run(0.3 + q_max / SWEEP_RATE, ctrl, every=every)
    return tw, rec


def static_tip_angle(comp, q_max=1.5):
    qs = np.linspace(0.0, q_max, 3001)
    js = comp.link('R', 'l1')
    for qq in qs:
        q = comp.q0.copy()
        q[comp.arrays['qadr'][0, js]] = qq
        c, _ = static_com(comp, q)
        if c[1] >= TIP_LINE_Y:
            return qq
    return float('nan')


def rows_hold(tw, rec):
    comp = tw.comp
    rows = []
    q_c = rec['crane']['q'][-1]
    q_m = rec['mujoco']['q'][-1]
    st_c, st_m = static_torques(comp, q_c), static_torques(comp, q_m)
    for nm, jn in (('shoulder', 'R/l1'), ('elbow', 'R/l2')):
        j = tw.link[jn]
        rows.append(dict(scenario='s4 arm hold', metric=f'{nm}_torque', crane=float(rec['crane']['act'][-1, j]),
                         mujoco=float(rec['mujoco']['act'][-1, j]), unit='N m',
                         note=f'actuator torque after 2 s; statics {st_c[j]:.3f} (CRANE pose) / {st_m[j]:.3f} '
                              f'(MuJoCo pose) N m'))
        qa = comp.arrays['qadr'][0, j]
        rows.append(dict(scenario='s4 arm hold', metric=f'{nm}_angle_err', crane=math.degrees(q_c[qa] - POSE_HOLD[0 if nm == 'shoulder' else 1]),
                         mujoco=math.degrees(q_m[qa] - POSE_HOLD[0 if nm == 'shoulder' else 1]), unit='deg',
                         note='servo sag under the payload (PD gains ARM_KP / ARM_KV)'))
    pc, pm = payload_pos(comp, q_c), payload_pos(comp, q_m)
    rows.append(dict(scenario='s4 arm hold', metric='payload_pos_err', crane=1e3 * float(np.linalg.norm(pc - pm)),
                     mujoco='', unit='mm', note='payload position, CRANE vs MuJoCo'))
    return rows


def rows_lift(tw, rec):
    comp = tw.comp
    rows = []
    pc = np.array([payload_pos(comp, q) for q in rec['crane']['q']])
    pm = np.array([payload_pos(comp, q) for q in rec['mujoco']['q']])
    d = np.linalg.norm(pc - pm, axis=1)
    rows.append(dict(scenario='s4 arm lift', metric='payload_rmse', crane=1e3 * float(np.sqrt(np.mean(d ** 2))),
                     mujoco='', unit='mm', note='payload path RMSE over the lift'))
    rows.append(dict(scenario='s4 arm lift', metric='payload_rise', crane=1e3 * float(pc[-1, 2] - pc[0, 2]),
                     mujoco=1e3 * float(pm[-1, 2] - pm[0, 2]), unit='mm', note='payload height gained'))
    for nm, jn in (('shoulder', 'R/l1'), ('elbow', 'R/l2')):
        j = tw.link[jn]
        tc, tm = rec['crane']['act'][:, j], rec['mujoco']['act'][:, j]
        rows.append(dict(scenario='s4 arm lift', metric=f'{nm}_torque_rmse', crane=float(np.sqrt(np.mean((tc - tm) ** 2))),
                         mujoco='', unit='N m', note=f'peak |tau| CRANE {np.abs(tc).max():.2f}, MuJoCo {np.abs(tm).max():.2f}'))
    return rows


def rows_sweep(tw, rec):
    comp = tw.comp
    js = tw.link['R/l1']
    qa = comp.arrays['qadr'][0, js]
    th = math.degrees(static_tip_angle(comp))
    inner_a = [k for k, n in enumerate(comp.geom_names) if n in ('A/w_fr/tyre', 'A/w_rr/tyre')]
    out = {}
    for e in ('crane', 'mujoco'):
        q = rec[e]['q']
        tilt = np.degrees(tilt_of(q[:, 3:7]))
        g = rec[e]['gfn']
        W = sum(L.mass for L in comp.links) * P.G
        lift = g[:, inner_a].sum(1) < 0.01 * W
        qs = np.degrees(q[:, qa])
        out[e] = (qs[np.argmax(lift)] if lift.any() else float('nan'), qs[np.argmax(tilt > 2.0)] if (tilt > 2.0).any()
                  else float('nan'))
    return [dict(scenario='s4 arm tip', metric='liftoff_shoulder_angle', crane=out['crane'][0], mujoco=out['mujoco'][0],
                 unit='deg', note=f"A's inner wheels unloaded; static prediction {th:.2f} deg (CoM over the outer "
                                  f"wheel line y = {TIP_LINE_Y:.3f} m)"),
            dict(scenario='s4 arm tip', metric='tip_shoulder_angle', crane=out['crane'][1], mujoco=out['mujoco'][1],
                 unit='deg', note='base tilt > 2 deg; sweep 0.1 rad/s, elbow straight, 2 kg payload'),
            dict(scenario='s4 arm tip', metric='tip_shoulder_angle_static', crane=th, mujoco=th, unit='deg',
                 note='statics on the compiled mass properties')]


def run():
    rows = rows_hold(*run_hold())
    rows += rows_lift(*run_lift())
    rows += rows_sweep(*run_sweep())
    return rows


if __name__ == '__main__':
    print(fmt_rows(run()))
