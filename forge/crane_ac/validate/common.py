"""Shared harness: one assembly, two engines, lockstep runs, metrics.

    tw = Twin(asm, pairs=..., sensor_ports=...)
    rec = tw.run(T, ctrl=lambda t: row, grav=lambda t: g, every=5, hook=fn)   # both engines, same commands
    rec['crane']['q'], rec['mujoco']['q']    # [n, nq] in CRANE's q layout; ['gfn'] normal force per CRANE geom

The command is a CRANE control row (one entry per link: wheel speed target, joint position target, ...); it is
mapped onto MuJoCo actuators by name.  Gravity can be a function of time (slope ramps tilt gravity, which for a
plane through the origin is the same as tilting the floor).
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

from forge.crane_ac import engine as En
from forge.crane_ac import mjcf
from forge.crane_ac import params as P
from forge.crane_ac.model import A_DCM, Assembly, compile_assembly, link_poses, quat2mat, set_gap


class Twin:
    def __init__(self, asm: Assembly, pairs=(), sensor_ports=(), weld_pairs=(), dt=P.DT, qinit=None, gap=None,
                 mj_solref=P.MJ_SOLREF, **solver_kw):
        self.asm = asm
        self.comp = compile_assembly(asm, qinit=qinit, pairs=pairs)
        terr = ''
        if gap is not None:
            set_gap(self.comp, *gap)
            terr = mjcf.gap_terrain_xml(*gap)
        self.b = En.Batch([self.comp], E=1, dt=dt, **solver_kw)
        self.mj = mjcf.build(self.comp, asm, dt=dt, sensor_ports=sensor_ports, weld_pairs=weld_pairs,
                             floor=gap is None, terrain_xml=terr, solref=mj_solref)
        # DC gearmotors (duty from the speed loop, evaluated here for MuJoCo) and rolling resistance (MuJoCo: the
        # wheel joint's frictionloss set each step to c_rr N r from the previous step's roller normal forces)
        self.dcm = []
        for i, L in enumerate(self.comp.links):
            if L.joint is not None and L.joint.act is not None and L.joint.act.kind == A_DCM:
                a = L.joint.act
                self.dcm.append((i, self.mj.ctrl_of_link[i], self.mj.dadr_of_link[i], a.fmax, a.kv, a.kp))
        self.rr = []
        for k, (g, mn, pn, gn) in enumerate([x for L in self.comp.links for x in L.geoms]):
            if g.kind == 2 and g.crr > 0:
                li = self.comp.arrays['gbody'][0, k]
                self.rr.append((k, self.mj.dadr_of_link[li], g.crr, g.size[0]))
        self.dt = dt
        self.link = {L.jname: i for i, L in enumerate(self.comp.links)}
        self.ng = len(self.comp.geom_names)

    def mj_ctrl(self, row, act_on=None):
        u = np.zeros(self.mj.model.nu)
        for i, a in self.mj.ctrl_of_link.items():
            u[a] = row[i]
        qv = self.mj.data.qvel
        for (i, a, dof, ts, w0, kp) in self.dcm:
            u[a] = min(1.0, max(-1.0, row[i] / w0 + kp * (row[i] - qv[dof])))
        return u

    def mj_rolling(self):
        if not self.rr:
            return
        N = mjcf.wheel_normal_forces(self.mj, self.ng)
        for (k, dof, crr, r) in self.rr:
            self.mj.model.dof_frictionloss[dof] = crr * N[k] * r

    def crane_q(self):
        return self.b.q[0, :self.comp.nq].copy()

    def mj_q(self):
        return mjcf.crane_q(self.mj, self.comp)

    def run(self, T, ctrl, grav=None, every=5, hook=None, engines=('crane', 'mujoco'), post=None):
        n = int(round(T / self.dt))
        out = {e: {'q': [], 'gfn': [], 't': [], 'act': []} for e in engines}
        m, d = self.mj.model, self.mj.data
        wall = {e: 0.0 for e in engines}
        t0 = self.b.time
        for k in range(n):
            t = t0 + k * self.dt
            row = ctrl(t)
            g = np.array([0, 0, -P.G]) if grav is None else np.asarray(grav(t), float)
            if hook is not None:
                hook(self, t, k)
            if 'crane' in engines:
                self.b.ctrl[0, :len(row)] = row
                self.b.grav[0] = g
                self.q_pre = self.b.q[0, :self.comp.nq].copy()
                self.v_pre = self.b.v[0, :self.comp.nv].copy()
                w = time.perf_counter()
                self.b.step(1)
                wall['crane'] += time.perf_counter() - w
            if 'mujoco' in engines:
                d.ctrl[:] = self.mj_ctrl(row)
                self.mj_rolling()
                m.opt.gravity[:] = g
                w = time.perf_counter()
                mujoco.mj_step(m, d)
                wall['mujoco'] += time.perf_counter() - w
            if post is not None:
                post(self, t, k)
            if (k + 1) % every == 0:
                tt = t + self.dt
                if 'crane' in engines:
                    out['crane']['q'].append(self.crane_q())
                    out['crane']['gfn'].append(self.b.gfn[0, :self.ng].copy())
                    out['crane']['t'].append(tt)
                    out['crane']['act'].append(self.crane_act_forces())
                if 'mujoco' in engines:
                    out['mujoco']['q'].append(self.mj_q())
                    out['mujoco']['gfn'].append(mjcf.wheel_normal_forces(self.mj, self.ng))
                    out['mujoco']['t'].append(tt)
                    out['mujoco']['act'].append(self.mj_act_forces())
        for e in engines:
            for kk in ('q', 'gfn', 't', 'act'):
                out[e][kk] = np.array(out[e][kk])
            out[e]['wall'] = wall[e]
        return out

    def crane_act_forces(self):
        """Actuator force per link (NaN where none), from the state after the step (the servo law)."""
        A = self.b.MA
        q, v, u = self.b.q[0], self.b.v[0], self.b.ctrl[0]
        f = np.full(len(self.comp.links), np.nan)
        for i, L in enumerate(self.comp.links):
            if L.joint is None or L.joint.act is None:
                continue
            a = L.joint.act
            qa, va = A.qadr[0, i], A.vadr[0, i]
            if not self.b.act_on[0, i]:
                f[i] = 0.0
                continue
            if a.kind == 1:
                t = a.kv * (u[i] - v[va])
            elif a.kind == 2:
                t = a.kp * (u[i] - q[qa]) - a.kv * v[va]
            elif a.kind == A_DCM:
                duty = min(1.0, max(-1.0, u[i] / a.kv + a.kp * (u[i] - v[va])))
                t = a.fmax * (duty - v[va] / a.kv)
            else:
                t = u[i]
            f[i] = min(max(t, -a.fmax), a.fmax)
        return f

    def mj_act_forces(self):
        f = np.full(len(self.comp.links), np.nan)
        for i, a in self.mj.ctrl_of_link.items():
            f[i] = self.mj.data.actuator_force[a]
        return f


# ---------------------------------------------------------------------------------------------------- metrics
def root_pose(comp, q, link=0):
    qa = comp.arrays['qadr'][0, link]
    return q[..., qa:qa + 3], q[..., qa + 3:qa + 7]


def yaw_of(quat):
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_angle(qa, qb):
    """Rotation angle between two orientation arrays [..., 4] (rad)."""
    d = np.abs(np.sum(qa * qb, axis=-1))
    return 2 * np.arccos(np.clip(d, -1, 1))


def tilt_of(quat):
    """Angle between the body z axis and world z (rad)."""
    R = np.array([quat2mat(qq) for qq in np.atleast_2d(quat)])
    return np.arccos(np.clip(R[:, 2, 2], -1, 1))


def traj_errors(comp, qa, qb, link=0):
    pa, oa = root_pose(comp, qa, link)
    pb, ob = root_pose(comp, qb, link)
    dp = np.linalg.norm(pa - pb, axis=-1)
    da = quat_angle(oa, ob)
    return dict(pos_rmse_mm=1e3 * math.sqrt(np.mean(dp ** 2)), pos_final_mm=1e3 * dp[-1],
                ang_rmse_deg=math.degrees(math.sqrt(np.mean(da ** 2))), ang_final_deg=math.degrees(da[-1]))


def mecanum_ik(comp, module_wheels, vx, vy, wz, about=(0.0, 0.0), angle=P.ROLLER_ANGLE, r=P.WHEEL_R):
    """Morphology-aware inverse kinematics of a rigid group: wheel speed targets [rad/s] for a body twist given in
    the group frame about the point `about` (x, y in the group frame).  module_wheels: [(link index, wheel x, y in
    the group frame, axle direction (2D, group frame), handedness)].  Nominal roller angle (the firmware's)."""
    out = {}
    for (li, x, y, ax, h) in module_wheels:
        rx, ry = x - about[0], y - about[1]
        vcx, vcy = vx - wz * ry, vy + wz * rx
        a = np.asarray(ax, float) / np.linalg.norm(ax)
        f = np.array([a[1], -a[0]])                      # a x z
        roll = math.cos(angle) * a + h * math.sin(angle) * f
        out[li] = (roll[0] * vcx + roll[1] * vcy) / (r * h * math.sin(angle))
    return out


def group_wheels(comp, group_link=0):
    """[(link, x, y, axle 2D, handedness)] of every mecanum wheel whose joint hangs from group_link, in its frame."""
    res = []
    for i, L in enumerate(comp.links):
        if L.parent != group_link or L.joint is None:
            continue
        for (g, mn, pn, gn) in L.geoms:
            if g.kind == 2:                              # MECANUM
                ax = L.jrot @ np.asarray(L.joint.axis, float)
                res.append((i, L.jpos[0], L.jpos[1], (ax[0], ax[1]), g.size[1]))
    return res


def static_com(comp, q):
    """Total CoM (world) of the assembly at q, numpy."""
    lp = link_poses(comp, q)
    mt, s = 0.0, np.zeros(3)
    for i, L in enumerate(comp.links):
        R, p = lp[i]
        s += L.mass * (R @ L.com + p)
        mt += L.mass
    return s / mt, mt


def fmt_rows(rows):
    def f(v):
        return f'{v:12.5g}' if isinstance(v, (float, int, np.floating, np.integer)) else f'{v!s:>12}'
    return '\n'.join(f"{r['scenario']:24s} {r['metric']:24s} {f(r['crane'])} {f(r['mujoco'])} {r['unit']:6s} "
                     f"{r['note']}" for r in rows)
