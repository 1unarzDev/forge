"""Contact-force sums between sets of geoms, and the traction budget they imply.

Convention checked in tests/validate: mj_contactForce returns the force on geom2 in the contact frame, whose first
axis (the normal) points from geom1 to geom2."""
from __future__ import annotations
import numpy as np
import mujoco


def robot_geoms(c, uids=None):
    """Geoms of the bodies of the given units (default: every unit of the morphology) that collide with the
    environment (contact bit 1; the capsule proxies of wheels and rollers, SimOptions.roll_proxy, collide with robot
    parts only, lie inside their cylinders and are left out: they carry no ground contact)."""
    m = c.model
    uids = set(c.scene.morph.units if uids is None else uids)
    bodies = {b for b in range(m.nbody) if m.body(b).name.split('/')[0] in uids and '/p' in m.body(b).name}
    return {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and ((m.geom_contype[g] | m.geom_conaffinity[g]) & 1)}


def body_geoms(model, body):
    """Geoms of a named body and of all its descendants."""
    root = model.body(body).id
    keep = set()
    for b in range(model.nbody):
        k = b
        while k > 0 and k != root:
            k = model.body_parentid[k]
        if k == root and root > 0:
            keep.add(b)
    return {g for g in range(model.ngeom) if model.geom_bodyid[g] in keep}


def named_geoms(model, prefix):
    return {g for g in range(model.ngeom) if model.geom(g).name.startswith(prefix)}


def pair_force(m, d, A, B):
    """Contacts between geom sets A and B: (net world force on B from A, sum of normal forces, sum of mu_i N_i, n)."""
    F, N, muN, n = np.zeros(3), 0.0, 0.0, 0
    f6 = np.zeros(6)
    for i in range(d.ncon):
        k = d.contact[i]
        if k.geom1 in A and k.geom2 in B:
            sg = 1.0
        elif k.geom2 in A and k.geom1 in B:
            sg = -1.0
        else:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        F += sg * (k.frame.reshape(3, 3).T @ f6[:3])
        N += f6[0]; muN += k.friction[0] * f6[0]; n += 1
    return F, N, muN, n


def lowest_point(m, d, geoms, axis=(0, 0, -1)):
    """Largest extent of a set of primitive geoms along `axis` (world): support function of box/cylinder/capsule/sphere."""
    a = np.asarray(axis, float)
    best = -np.inf
    for g in geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        al = R.T @ a
        s = m.geom_size[g]
        t = int(m.geom_type[g])
        if t == mujoco.mjtGeom.mjGEOM_BOX:
            ext = float(np.abs(al) @ s)
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            ext = s[0]
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            ext = s[0] + s[1] * abs(al[2])
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            ext = s[0] * float(np.hypot(al[0], al[1])) + s[1] * abs(al[2])
        else:
            ext = float(m.geom_rbound[g])
        best = max(best, float(d.geom_xpos[g] @ a) + ext)
    return best


class Traction:
    """Outcome-based traction audit. Each step: horizontal force the robot puts on the object geoms (along `axis`),
    against what its ground contacts could give. `static_budget` = mu_max * m g is the rule a planner would assume;
    a sustained push above it means the body found normal force elsewhere (wedging, hooking, climbing).
    `push_peak` is the peak of the push low-passed at tau (default 0.25 s), i.e. a sustained level, not an impact."""

    def __init__(self, c, obj, axis=(1, 0, 0), tau=0.25, robot=None, t_min=0.0):
        m = c.model
        self.m, self.axis, self.tau, self.t_min = m, np.asarray(axis, float), tau, t_min
        self.R = robot_geoms(c) if robot is None else set(robot)
        self.O = set(obj)
        self.G = {g for g in range(m.ngeom) if g not in self.R and g not in self.O}
        bodies = {int(m.geom_bodyid[g]) for g in self.R}
        self.mass = float(sum(m.body_mass[b] for b in bodies))
        self.weight = self.mass * float(np.linalg.norm(m.opt.gravity))
        self.mu = max(float(m.geom_friction[g, 0]) for g in self.R)
        self.static_budget = self.mu * self.weight
        self.f = self.raw = 0.0
        self.peak = self.peak_ratio_dyn = self.n_ground_peak = self.sumf = self.sumN = self.sumB = 0.0
        self.n = 0
        self.obj_vert_peak = 0.0

    def step(self, d):
        """Call after mj_step (forces belong to the state the step left)."""
        F, _, _, _ = pair_force(self.m, d, self.R, self.O)
        Fg, N, muN, _ = pair_force(self.m, d, self.G, self.R)
        a = self.m.opt.timestep / (self.tau + self.m.opt.timestep)
        self.raw = float(F @ self.axis)
        self.f += a * (self.raw - self.f)
        self._N = getattr(self, '_N', self.weight); self._N += a * (float(Fg[2]) - self._N)
        if d.time >= self.t_min:
            self.peak = max(self.peak, self.f)
            self.n_ground_peak = max(self.n_ground_peak, self._N)
            self.obj_vert_peak = max(self.obj_vert_peak, abs(float(F[2])))
            self.sumf += self.f; self.sumN += self._N; self.sumB += muN; self.n += 1

    def summary(self):
        n = max(self.n, 1)
        return dict(mass=self.mass, mu=self.mu, static_budget=self.static_budget, push_peak=self.peak,
                    push_mean=self.sumf / n, ground_normal_mean=self.sumN / n, ground_normal_peak=self.n_ground_peak,
                    ground_muN_mean=float(self.sumB / n), peak_over_static=self.peak / self.static_budget,
                    mean_over_static=self.sumf / n / self.static_budget, weight=self.weight)
