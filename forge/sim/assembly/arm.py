"""Sagittal-plane arm control for assembly: joint-space moves, a resolved-rate tip servo, and a scratch IK.

The task coordinates of a port site are f (distance ahead of the core along the body heading), z (world height) and
pitch (elevation of the port's outward normal).  The servo closes the loop on the measured site pose, so servo
droop and the series spring of a J-H are corrected the way the catalogue's fiducial servo would; only joint
position setpoints are written."""
from __future__ import annotations
import math
import numpy as np
import mujoco


class Arm:
    def __init__(self, sim, core='core'):
        self.sim, self.core = sim, core
        self._hash, self._scratch = None, None

    def joints(self):
        """Pitch joints (powered position hinges about the module y axis) of the body, in morphology order."""
        c = self.sim.c
        if self._hash != c.hash:
            self._hash = c.hash
            mem = self.sim.members(self.core)
            js = []
            for u in mem:
                for k, dr in enumerate(c.spec(u).drives):
                    if dr.kind == 'hinge' and dr.mode == 'pos' and abs(dr.axis[1]) > 0.9 and c.acts.get((u, k), (None,))[0] is not None:
                        name, sign = c.joints[(u, k)]
                        j = c.model.joint(name)
                        js.append((u, k, int(j.dofadr[0]), int(j.qposadr[0]), sign, dr.lo, dr.hi, dr.w0))
            self.js = js
            self._scratch = mujoco.MjData(c.model)
        return self.js

    def q(self):
        return {j[0]: self.sim.c.q(self.sim.d, j[0], j[1]) for j in self.joints()}

    def cmd(self):
        c, d = self.sim.c, self.sim.d
        return {j[0]: c.acts[(j[0], j[1])][1] * d.ctrl[c.acts[(j[0], j[1])][0]] for j in self.joints()}

    def set(self, q):
        c, d = self.sim.c, self.sim.d
        for j in self.joints():
            if j[0] in q:
                c.ctrl(d, j[0], float(np.clip(q[j[0]], j[5] + 0.01, j[6] - 0.01)), j[1])

    def _task(self, d, site, want):
        """Current (f, z, pitch) of a site and its Jacobian w.r.t. the pitch joints, rows selected by `want`."""
        m = self.sim.c.model
        sid = m.site(site).id
        cb = self.sim.body(self.core)
        Rc = d.xmat[cb].reshape(3, 3)
        yaw = math.atan2(Rc[1, 0], Rc[0, 0])
        u = np.array([math.cos(yaw), math.sin(yaw), 0.0]); l = np.array([-u[1], u[0], 0.0])
        p = d.site_xpos[sid]; n = d.site_xmat[sid].reshape(3, 3)[:, 0]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        cur = dict(f=float(u @ (p - d.xpos[cb])), z=float(p[2]), pitch=math.atan2(n[2], n @ u))
        rows = dict(f=u @ jp, z=jp[2], pitch=-(l @ jr))
        js = self.joints()
        J = np.array([[rows[k][j[2]] * j[4] for j in js] for k in want]).reshape(len(want), len(js))
        return cur, J

    def error(self, site, **want):
        cur, _ = self._task(self.sim.d, site, list(want))
        return {k: want[k] - cur[k] for k in want}

    def servo(self, site, gain=0.05, dq_max=0.004, **want):
        """One tick of the tip servo: move the joint setpoints so that the site's task coordinates approach `want`."""
        js = self.joints()
        if not js or not want:
            return
        keys = list(want)
        cur, J = self._task(self.sim.d, site, keys)
        e = np.array([want[k] - cur[k] for k in keys])
        W = np.array([1.0 if k != 'pitch' else 0.15 for k in keys])          # 1 rad of pitch error ~ 0.15 m
        A = J * W[:, None]
        dq = A.T @ np.linalg.solve(A @ A.T + 1e-5 * np.eye(len(keys)), W * e) * gain
        dq = np.clip(dq, -dq_max, dq_max)
        c = self.cmd()
        self.set({j[0]: c[j[0]] + dq[i] for i, j in enumerate(js)})

    def solve(self, site, seeds=None, tol=(0.001, math.radians(0.5)), avoid=True, **want):
        """Joint angles that put the site at `want` (scratch kinematics on the live base pose).  None if no seed
        converges inside the joint limits without a collision of the body with itself or the world."""
        js = self.joints()
        m, d, s = self.sim.c.model, self.sim.d, self._scratch
        keys = list(want)
        q0 = np.array([self.sim.c.q(d, j[0], j[1]) for j in js])
        if not js:
            cur, _ = self._task(d, site, keys)
            ok = all(abs(want[k] - cur[k]) <= (tol[1] if k == 'pitch' else tol[0] * 5) for k in keys)
            return {} if ok else None
        lo = np.array([j[5] for j in js]) + 0.02; hi = np.array([j[6] for j in js]) - 0.02
        rng = np.random.default_rng(0)
        cand = [q0, np.zeros(len(js))] + list(seeds or []) + [rng.uniform(lo, hi) * 0.8 for _ in range(12)]
        mem = set(self.sim.members(self.core))
        mine = np.array([m.body(i).name.split('/')[0] in mem for i in range(m.nbody)])
        wheel = np.array([any(dr.mode == 'vel' for dr in self.sim.c.spec(m.body(i).name.split('/')[0]).drives)
                          if m.body(i).name.split('/')[0] in mem else False for i in range(m.nbody)])
        best = None
        for q in cand:
            q = np.clip(np.array(q, float), lo, hi)
            for it in range(80):
                s.qpos[:] = d.qpos
                for i, j in enumerate(js):
                    s.qpos[j[3]] = j[4] * q[i]
                mujoco.mj_kinematics(m, s); mujoco.mj_comPos(m, s)
                cur, J = self._task(s, site, keys)
                e = np.array([want[k] - cur[k] for k in keys])
                if all(abs(e[i]) <= (tol[1] if k == 'pitch' else tol[0]) for i, k in enumerate(keys)):
                    break
                W = np.array([1.0 if k != 'pitch' else 0.15 for k in keys])
                A = J * W[:, None]
                q = np.clip(q + 0.6 * A.T @ np.linalg.solve(A @ A.T + 1e-6 * np.eye(len(keys)), W * e), lo, hi)
            else:
                continue
            if avoid:
                mujoco.mj_collision(m, s)
                bad = False
                for i in range(s.ncon):
                    k = s.contact[i]
                    b1, b2 = m.geom_bodyid[k.geom1], m.geom_bodyid[k.geom2]
                    if k.dist < -0.002 and ((mine[b1] and not wheel[b1]) or (mine[b2] and not wheel[b2])):
                        bad = True; break
                if bad:
                    continue
            cost = float(np.abs(q - q0).max())
            if best is None or cost < best[0]:
                best = (cost, q)
        if best is None:
            return None
        return {j[0]: float(best[1][i]) for i, j in enumerate(js)}

    def move(self, target, speed=0.5, settle=0.3):
        """Joint-space move with a smooth profile; duration from the largest joint travel at `speed` rad/s (never
        above 40 % of a drive's no-load speed)."""
        js = [j for j in self.joints() if j[0] in target]
        if not js:
            return 0.0
        c0 = self.cmd()
        T = max(0.4, max(abs(target[j[0]] - c0[j[0]]) / min(speed, 0.4 * j[7]) for j in js) * 1.5)
        t0 = self.sim.d.time

        def ctl(sim):
            a = min(1.0, (sim.d.time - t0) / T); a = a * a * (3 - 2 * a)
            self.set({j[0]: c0[j[0]] + a * (target[j[0]] - c0[j[0]]) for j in js})
        self.sim.run(T + settle, ctl)
        return T + settle

    def hold(self):
        """Freeze the setpoints at the measured joint angles (used after a merge changed the load)."""
        self.set(self.q())


def folded(c, core='core', level=0.02):
    """A start pose that carries the appendage over the base instead of straight ahead: {(uid, drive): angle} for the
    pitch joints of the body rooted at `core` in the compiled scene `c`, or {} when the straight pose is already the
    best.  Candidates: each single pitch joint at +-90 deg (inside its limits), the others at zero; a candidate is
    rejected when the body would touch itself or the ground; the one whose centre of mass lies least far ahead of the
    core wins, if it gains more than `level` m.  Kinematics only (a scratch MjData); used for the initial condition
    of a sequence whose start body cannot stand with its arm held straight and level."""
    m = c.model
    s = mujoco.MjData(m)
    mo = c.scene.morph
    mem = next(set(comp) for comp in mo.components() if core in comp)
    js = []
    for u in mo.units:
        if u not in mem:
            continue
        for k, dr in enumerate(c.spec(u).drives):
            if dr.kind == 'hinge' and dr.mode == 'pos' and abs(dr.axis[1]) > 0.9 and c.acts.get((u, k), (None,))[0] is not None:
                js.append((u, k, dr.lo, dr.hi))
    if not js:
        return {}
    cb = m.body(f'{core}/p0').id
    mine = np.array([m.body(i).name.split('/')[0] in mem for i in range(m.nbody)])
    drive = np.array([m.body(i).name.split('/')[0] in mem and any(dr.mode == 'vel' for dr in c.spec(m.body(i).name.split('/')[0]).drives)
                      for i in range(m.nbody)])
    mass = m.body_mass * mine

    def ahead(q):
        mujoco.mj_resetData(m, s)
        for (u, k), v in q.items():
            c.set_q(s, u, v, k)
        mujoco.mj_forward(m, s)
        for i in range(s.ncon):
            con = s.contact[i]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            if con.dist < -0.002 and ((mine[b1] and not drive[b1]) or (mine[b2] and not drive[b2])):
                return None
        R = s.xmat[cb].reshape(3, 3)
        com = (mass[:, None] * s.xipos).sum(0) / mass.sum()
        return float(R[:, 0] @ (com - s.xpos[cb]))
    x0 = ahead({})
    best = (x0 if x0 is not None else np.inf, {})
    for (u, k, lo, hi) in js:
        for v in (-math.pi / 2, math.pi / 2):
            v = float(np.clip(v, lo + 0.02, hi - 0.02))
            x = ahead({(u, k): v})
            if x is not None and abs(x) < abs(best[0]) - level:
                best = (x, {(u, k): v})
    return best[1]
