"""Scenario 2: two M-bases latched side by side (A y- to B y+, welded) drive as one rigid group.

Runs: forward 0.2 m/s, strafe 0.2 m/s, rotate 1 rad/s about the pair's centre, each 0.3 s settle + 2 s command +
0.5 s braking, through the group's own inverse kinematics (wheel positions read from the compiled group).
Load sharing: the 8 wheel normal forces and the share carried by B's wheels.  Face load: the wrench on the latch,
CRANE from the group dynamics (latch.face_load), MuJoCo from a force/torque sensor at B's port (B is a jointless
child body of A there).  Merge cost: the recompile time of the group (and of longer rows of modules), against
MuJoCo's XML compile of the same assembly.
"""
from __future__ import annotations

import time

import mujoco
import numpy as np

from forge.crane_ac import mjcf
from forge.crane_ac import params as P
from forge.crane_ac.latch import LowPass, face_load, utilisation
from forge.crane_ac.model import Assembly, compile_assembly, transfer
from forge.crane_ac.modules import mbase
from forge.crane_ac.validate.common import Twin, fmt_rows, group_wheels, mecanum_ik, root_pose, traj_errors, yaw_of

T_SETTLE, T_CMD, T_STOP = 0.3, 2.0, 0.5
CASES = (('forward', (0.2, 0.0, 0.0)), ('strafe', (0.0, 0.2, 0.0)), ('rotate', (0.0, 0.0, 1.0)))
PORT = ('B', 'y+')


def make(mu=P.MU_DRY, welded=True, n=2):
    asm = Assembly()
    names = [chr(ord('A') + i) for i in range(n)]
    for i, nm in enumerate(names):
        asm.add(mbase(nm, mu=mu), pose=(np.eye(3), (0.0, -P.BASE_W * i, P.BASE_Z)))
    for a, b in zip(names[:-1], names[1:]):
        asm.latch(a, 'y-', b, 'y+', state='welded' if welded else 'open')
    return asm


def run_case(twist, mu=P.MU_DRY, every=5):
    tw = Twin(make(mu), sensor_ports=[PORT])
    ik = mecanum_ik(tw.comp, group_wheels(tw.comp, 0), *twist, about=(0.0, -P.BASE_W / 2))
    nb = len(tw.comp.links)
    fs, ts = tw.mj.sensors[PORT]
    face = {'crane': [], 'mujoco': []}

    def ctrl(t):
        row = np.zeros(nb)
        if T_SETTLE <= t < T_SETTLE + T_CMD:
            for li, w in ik.items():
                row[li] = w
        return row

    def post(tw_, t, k):
        b = tw_.b
        _, _, _, _, Fp, Mp = face_load(tw_.comp, tw_.asm, tw_.q_pre, tw_.v_pre, b.vdot[0, :tw_.comp.nv],
                                       b.gw[0, :tw_.ng], b.grav[0], PORT)
        face['crane'].append(np.concatenate([Fp, Mp]))
        sd = tw_.mj.data.sensordata
        # MuJoCo's force/torque sensor reports the force the child exerts on the parent; negate to get the load
        # the parent side exerts on the child side (CRANE's convention)
        face['mujoco'].append(-np.concatenate([sd[fs:fs + 3], sd[ts:ts + 3]]))
    rec = tw.run(T_SETTLE + T_CMD + T_STOP, ctrl, every=every, post=post)
    rec['face'] = {k: np.array(v) for k, v in face.items()}
    return tw, rec


def metrics(tw, rec, label, kind):
    comp = tw.comp
    qc, qm = rec['crane']['q'], rec['mujoco']['q']
    t = rec['crane']['t']
    rows = []

    def add(m, c, mj, u, note=''):
        rows.append(dict(scenario=label, metric=m, crane=c, mujoco=mj, unit=u, note=note))
    err = traj_errors(comp, qc, qm)
    add('pose_rmse_pos', err['pos_rmse_mm'], '', 'mm', 'group root position RMSE, CRANE vs MuJoCo')
    add('pose_rmse_ang', err['ang_rmse_deg'], '', 'deg', '')
    add('final_pos_err', err['pos_final_mm'], '', 'mm', '')
    add('final_ang_err', err['ang_final_deg'], '', 'deg', '')
    pc, oc = root_pose(comp, qc)
    pm, om = root_pose(comp, qm)
    yc, ym = np.unwrap(yaw_of(oc)), np.unwrap(yaw_of(om))
    s = (t >= T_SETTLE + 1.0) & (t <= T_SETTLE + T_CMD)
    if kind == 'rotate':
        add('steady_speed', np.polyfit(t[s], yc[s], 1)[0], np.polyfit(t[s], ym[s], 1)[0], 'rad/s', 'commanded 1')
        # the rotation centre should be the pair's centre (A frame y = -0.1): drift of that point
        cen = lambda p, o: p + np.array([[-np.sin(a) * -0.1, np.cos(a) * -0.1, 0] for a in yaw_of(o)])
        cc, cm = cen(pc, oc), cen(pm, om)
        add('centre_drift', 1e3 * np.linalg.norm(cc[-1, :2] - cc[0, :2]), 1e3 * np.linalg.norm(cm[-1, :2] - cm[0, :2]),
            'mm', 'drift of the pair centre over the run (ideal 0)')
    else:
        ax = 0 if kind == 'forward' else 1
        add('steady_speed', 1e3 * np.polyfit(t[s], pc[s, ax], 1)[0], 1e3 * np.polyfit(t[s], pm[s, ax], 1)[0], 'mm/s',
            'commanded 200')
    g, gm = rec['crane']['gfn'], rec['mujoco']['gfn']
    wa = [k for k, n in enumerate(comp.geom_names) if n.endswith('tyre') and n.startswith('A/')]
    wb = [k for k, n in enumerate(comp.geom_names) if n.endswith('tyre') and n.startswith('B/')]
    st = int(np.argmax(t >= T_SETTLE)) - 1
    W = 2 * P.MODULE_M * P.G
    add('share_B_static', g[st, wb].sum() / W, gm[st, wb].sum() / W, '-', "share of the weight on B's wheels at rest")
    add('wheel_load_static_max_dev', np.abs(g[st, wa + wb] - W / 8).max(), np.abs(gm[st, wa + wb] - W / 8).max(), 'N',
        'max deviation of a wheel load from W/8 at rest')
    dyn = (t >= T_SETTLE) & (t < T_SETTLE + T_CMD)
    k = max(1, int(round(0.05 / (t[1] - t[0]))))
    sm = lambda a: np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, mode='same'), 0, a)
    add('wheel_load_rmse_50ms', float(np.sqrt(np.mean((sm(g[:, wa + wb])[dyn] - sm(gm[:, wa + wb])[dyn]) ** 2))), '',
        'N', '8 wheels, 50 ms moving average')
    # face load (every step), low-passed 30 ms
    fc, fm = rec['face']['crane'], rec['face']['mujoco']
    lpc, lpm = LowPass(), LowPass()
    fcl = np.array([lpc(x) for x in fc])
    fml = np.array([lpm(x) for x in fm])
    u = lambda y: np.array([utilisation(r[0], np.hypot(r[1], r[2]), r[3], np.hypot(r[4], r[5])) for r in y])
    add('face_u_peak', u(fcl).max(), u(fml).max(), '-', 'peak utilisation F/720+M/25+T/15 on the 30 ms low-passed '
        'face load')
    add('face_shear_peak', np.hypot(fcl[:, 1], fcl[:, 2]).max(), np.hypot(fml[:, 1], fml[:, 2]).max(), 'N', '')
    add('face_bending_peak', np.hypot(fcl[:, 4], fcl[:, 5]).max(), np.hypot(fml[:, 4], fml[:, 5]).max(), 'N m', '')
    add('face_torsion_peak', np.abs(fcl[:, 3]).max(), np.abs(fml[:, 3]).max(), 'N m', '')
    add('face_force_rmse', float(np.sqrt(np.mean(np.sum((fcl[:, :3] - fml[:, :3]) ** 2, 1)))), '', 'N',
        'RMSE of the low-passed face force vector, CRANE vs MuJoCo sensor')
    add('face_moment_rmse', float(np.sqrt(np.mean(np.sum((fcl[:, 3:] - fml[:, 3:]) ** 2, 1)))), '', 'N m', '')
    return rows


def merge_rows(reps=50):
    """Recompile cost: CRANE compile of the merged group + state transfer, vs MuJoCo XML compile."""
    rows = []
    for n in (2, 4, 8, 16, 32):
        sep = make(n=n, welded=False)
        csep = compile_assembly(sep)
        q, v = csep.q0.copy(), np.zeros(csep.nv)
        tc, tt = [], []
        for _ in range(reps):
            asm = make(n=n, welded=True)
            t0 = time.perf_counter()
            c = compile_assembly(asm)
            t1 = time.perf_counter()
            transfer(csep, q, v, c, asm)
            t2 = time.perf_counter()
            tc.append(t1 - t0)
            tt.append(t2 - t1)
        tm = []
        for _ in range(3):
            asm = make(n=n, welded=True)
            c = compile_assembly(asm)
            t0 = time.perf_counter()
            mjcf.build(c, asm)
            tm.append(time.perf_counter() - t0)
        rows.append(dict(scenario=f's2 merge {n} modules', metric='recompile_time', crane=1e6 * np.median(tc),
                         mujoco=1e6 * np.median(tm), unit='us',
                         note=f'CRANE group compile (Python); + state transfer {1e6 * np.median(tt):.0f} us. MuJoCo: '
                              f'MJCF build + MjModel.from_xml_string (rollers included, nv {c.nv + 9 * 4 * n})'))
    return rows


def run(every=5):
    rows = []
    for cn, twist in CASES:
        tw, rec = run_case(twist, every=every)
        rows += metrics(tw, rec, f's2 pair {cn}', cn)
    rows += merge_rows()
    return rows


if __name__ == '__main__':
    print(fmt_rows(run()))
