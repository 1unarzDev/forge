"""Minimal scripted control helpers for the S0 experiments."""
from __future__ import annotations
import math
import numpy as np
import mujoco


def ik_2r_down(x, z, l1, l2, elbow=+1):
    """Shoulder / elbow / wrist angles of a planar 3R arm mounted pointing +z (zero pose straight up), pitch joints
    positive towards +x, with the wrist joint centre at (x, z) from the shoulder and the last link pointing down."""
    r2 = x * x + z * z
    c2 = (r2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    c2 = max(-1.0, min(1.0, c2))
    q2 = elbow * math.acos(c2)
    phi = math.atan2(x, z)                       # angle of the target from +z towards +x
    q1 = phi - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))
    q3 = math.pi - q1 - q2                       # total = pi  (pointing straight down)
    return q1, q2, q3


class SkidDrive:
    """Fixed-contact track approximation: the track unit is a low-friction skid; each step a thrust along the unit's
    x axis is applied at its centre, on the force-speed line, capped by mu x (normal load on the skid).
    Needs a Python callback every step, so it cannot use the threaded rollout path."""

    def __init__(self, c, uids, F=150.0, v0=0.25, mu=1.0):
        self.c, self.F, self.v0, self.mu = c, F, v0, mu
        m = c.model
        self.bodies = [m.body(f'{u}/p0').id for u in uids]
        self.geoms = [set(np.where(m.geom_bodyid == b)[0]) for b in self.bodies]
        self.sign = [1.0] * len(uids)
        self.cmd = 1.0

    def step(self, d):
        m = self.c.model
        d.xfrc_applied[self.bodies] = 0
        f6 = np.zeros(6)
        for b, gs, sg in zip(self.bodies, self.geoms, self.sign):
            N = 0.0
            for i in range(d.ncon):
                k = d.contact[i]
                if k.geom1 in gs or k.geom2 in gs:
                    mujoco.mj_contactForce(m, d, i, f6)
                    N += f6[0]
            R = d.xmat[b].reshape(3, 3)
            ax = R[:, 0] * sg
            v = float(d.cvel[b][3:] @ ax)
            line = self.F * (self.cmd - v / self.v0)
            thrust = float(np.clip(line, -self.mu * N, self.mu * N))
            d.xfrc_applied[b, :3] = thrust * ax
