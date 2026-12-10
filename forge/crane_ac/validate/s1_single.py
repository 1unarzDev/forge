"""Scenario 1: one 4-mecanum M-base drives forward, strafes and rotates on a dry and a wet floor.

Drive runs: 0.3 s settle, 2.0 s of a step body-twist command through the nominal (45 deg) inverse kinematics, 0.5 s
of zero command (braking).  The step makes the wheels slip while the body accelerates (the wheel servo asks for far
more than traction), so the friction model is exercised as well as rolling kinematics.
Push runs: wheels braked, a horizontal force on the chassis ramps 0 -> 25 N; breakaway when the chassis has moved
5 mm.  Rollers resist only along their axes, so the static x capacity is mu W cos(45 deg).
"""
from __future__ import annotations

import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.model import Assembly
from forge.crane_ac.modules import mbase
from forge.crane_ac.validate.common import Twin, fmt_rows, group_wheels, mecanum_ik, root_pose, traj_errors, yaw_of

CASES = (('forward', (0.2, 0.0, 0.0)), ('strafe', (0.0, 0.2, 0.0)), ('rotate', (0.0, 0.0, 1.0)))
FLOORS = (('dry', P.MU_DRY), ('wet', P.MU_WET))
T_SETTLE, T_CMD, T_STOP = 0.3, 2.0, 0.5


def make(mu, wheel_kv=P.WHEEL_KV):
    asm = Assembly()
    asm.add(mbase("A", mu=mu, wheel_kv=wheel_kv), pose=(np.eye(3), (0.0, 0.0, P.BASE_Z)))
    return asm


def run_case(mu, twist, every=5):
    tw = Twin(make(mu))
    ik = mecanum_ik(tw.comp, group_wheels(tw.comp, 0), *twist)
    nb = len(tw.comp.links)

    def ctrl(t):
        row = np.zeros(nb)
        if T_SETTLE <= t < T_SETTLE + T_CMD:
            for li, w in ik.items():
                row[li] = w
        return row
    return tw, tw.run(T_SETTLE + T_CMD + T_STOP, ctrl, every=every)


def smooth(a, k):
    if k <= 1:
        return a
    return np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, mode='same'), 0, a)


def metrics(tw, rec, label, kind):
    comp = tw.comp
    qc, qm = rec['crane']['q'], rec['mujoco']['q']
    t = rec['crane']['t']
    err = traj_errors(comp, qc, qm)
    rows = []

    def add(m, c, mj, u, note=''):
        rows.append(dict(scenario=label, metric=m, crane=c, mujoco=mj, unit=u, note=note))
    add('pose_rmse_pos', err['pos_rmse_mm'], '', 'mm', 'root position RMSE, CRANE vs MuJoCo')
    add('pose_rmse_ang', err['ang_rmse_deg'], '', 'deg', 'root orientation RMSE')
    add('final_pos_err', err['pos_final_mm'], '', 'mm', 'after 2.0 s command + 0.5 s braking')
    add('final_ang_err', err['ang_final_deg'], '', 'deg', '')
    pc, oc = root_pose(comp, qc)
    pm, om = root_pose(comp, qm)
    d0 = int(np.argmin(np.abs(t - T_SETTLE)))
    add('disp_x', 1e3 * (pc[-1, 0] - pc[d0, 0]), 1e3 * (pm[-1, 0] - pm[d0, 0]), 'mm', 'net displacement')
    add('disp_y', 1e3 * (pc[-1, 1] - pc[d0, 1]), 1e3 * (pm[-1, 1] - pm[d0, 1]), 'mm', '')
    yc, ym = np.unwrap(yaw_of(oc)), np.unwrap(yaw_of(om))
    add('yaw', np.degrees(yc[-1] - yc[d0]), np.degrees(ym[-1] - ym[d0]), 'deg', 'net heading change')
    s = (t >= T_SETTLE + 1.0) & (t <= T_SETTLE + T_CMD)
    key = {'forward': (pc[:, 0], pm[:, 0], 1e3, 'mm/s'), 'strafe': (pc[:, 1], pm[:, 1], 1e3, 'mm/s'),
           'rotate': (yc, ym, 1.0, 'rad/s')}[kind]
    sc = np.polyfit(t[s], key[0][s], 1)[0] * key[2]
    sm = np.polyfit(t[s], key[1][s], 1)[0] * key[2]
    add('steady_speed', sc, sm, key[3], 'slope over the last 1 s of command (commanded 200 mm/s or 1 rad/s)')
    # traction-limited rise: command step -> 90 % of the engine's own steady speed
    t90 = []
    for a, ss in ((key[0], sc), (key[1], sm)):
        sp = np.gradient(a, t) * key[2]
        i = int(np.argmax((t > T_SETTLE) & (np.abs(sp) >= 0.9 * abs(ss))))
        t90.append(1e3 * (t[i] - T_SETTLE))
    add('t90', t90[0], t90[1], 'ms', 'command step -> 90 % of steady speed (traction-limited)')
    g, gm = rec['crane']['gfn'], rec['mujoco']['gfn']
    wheels = [k for k, n in enumerate(comp.geom_names) if n.endswith('tyre')]
    st = t < T_SETTLE
    add('wheel_load_static', float(np.mean(g[st][-1, wheels])), float(np.mean(gm[st][-1, wheels])), 'N',
        'mean wheel normal force at rest')
    dyn = (t >= T_SETTLE) & (t < T_SETTLE + T_CMD)
    add('wheel_load_rmse_raw', float(np.sqrt(np.mean((g[dyn][:, wheels] - gm[dyn][:, wheels]) ** 2))), '', 'N',
        'per-wheel normal force RMSE during the command (MuJoCo: summed over its rollers)')
    k = max(1, int(round(0.05 / (t[1] - t[0]))))
    gf, gmf = smooth(g[:, wheels], k), smooth(gm[:, wheels], k)
    add('wheel_load_rmse_50ms', float(np.sqrt(np.mean((gf[dyn] - gmf[dyn]) ** 2))), '', 'N',
        'same after a 50 ms moving average (removes MuJoCo roller hand-over spikes)')
    return rows


def run_push(mu, fmax=25.0, T=6.0, every=5):
    tw = Twin(make(mu, wheel_kv=P.WHEEL_KV_HOLD))
    nb = len(tw.comp.links)
    body = tw.mj.body_of_part[('A', 'chassis')]
    T0 = 0.3

    def hook(tw_, t, k):
        f = fmax * max(0.0, t - T0) / (T - T0)
        tw_.b.xfrc[0, 0, 0] = f
        tw_.mj.data.xfrc_applied[body, 0] = f
    rec = tw.run(T, lambda t: np.zeros(nb), every=every, hook=hook)
    out = []
    for e in ('crane', 'mujoco'):
        x = rec[e]['q'][:, 0] - rec[e]['q'][0, 0]
        t = rec[e]['t']
        moved = np.abs(x) > 0.005
        out.append(fmax * max(0.0, t[int(np.argmax(moved))] - T0) / (T - T0) if moved.any() else float('nan'))
    return out


def push_rows(label, mu):
    fc, fm = run_push(mu)
    est = mu * P.MODULE_M * P.G * np.cos(P.ROLLER_ANGLE)  # rollers resist only along their axes
    return [dict(scenario=label, metric='breakaway_force_x', crane=fc, mujoco=fm, unit='N',
                 note=f'wheels held (servo gain WHEEL_KV_HOLD), ramped push; static estimate mu W cos(45 deg) = {est:.2f} N')]


def run(every=5):
    rows = []
    for fl, mu in FLOORS:
        for cn, twist in CASES:
            tw, rec = run_case(mu, twist, every)
            rows += metrics(tw, rec, f's1 {fl} {cn}', cn)
        rows += push_rows(f's1 {fl} push', mu)
    return rows


if __name__ == '__main__':
    print(fmt_rows(run()))
