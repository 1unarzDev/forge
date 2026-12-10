"""Batch: a set of envs over a padded model table, stepped by the numba kernel.

    comp = compile_assembly(asm)
    b = Batch([comp], E=1000)                 # every env uses model row 0
    b.ctrl[:, link] = target                  # per-link joint command (velocity, position or torque by actuator kind)
    b.step(500)                               # 500 steps of dt in every env (CPU threads over envs)
    b.recompile(e, new_comp, q, v)            # topology change of env e: new model row, state transferred
"""
from __future__ import annotations

import numpy as np

from forge.crane_ac import kernel as K
from forge.crane_ac import params as P
from forge.crane_ac.model import Compiled, pad_arrays, set_row


def solver(dt=P.DT, k=P.CONTACT_K, c=P.CONTACT_C, eps=P.FRICTION_EPS, iters=P.NEWTON_ITERS, tol=P.NEWTON_TOL):
    return K.Solver(float(dt), float(k), float(c), float(eps), float(P.LIMIT_K), float(P.LIMIT_C), int(iters), float(tol))


class Batch:
    def __init__(self, comps: list[Compiled], E=1, midx=None, NB=None, NV=None, NG=None, NP=None, **solver_kw):
        self.comps = list(comps)
        rows = [c.arrays for c in self.comps]
        self.MA = pad_arrays(rows, NB, NV, NG, NP)
        self.NB = self.MA.parent.shape[1]
        self.NV = self.MA.dof_body.shape[1]
        self.NG = self.MA.gbody.shape[1]
        self.NQ = self.NV + self.NB                  # quaternions add one coordinate per free root at most
        self.E = E
        self.midx = np.zeros(E, np.int64) if midx is None else np.asarray(midx, np.int64)
        self.sv = solver(**solver_kw)
        self.q = np.zeros((E, self.NQ))
        self.v = np.zeros((E, self.NV))
        for e in range(E):
            c = self.comps[self.midx[e]]
            self.q[e, :c.nq] = c.q0
        self.ctrl = np.zeros((E, self.NB))
        self.act_on = np.ones((E, self.NB), np.int32)
        self.grav = np.tile(np.array([0.0, 0.0, -P.G]), (E, 1))
        self.xfrc = np.zeros((E, self.NB, 6))
        self.gfn = np.zeros((E, self.NG))
        self.gw = np.zeros((E, self.NG, 6))
        self.vdot = np.zeros((E, self.NV))
        self.time = 0.0

    def step(self, n=1, ctrl_tl=None, rec_every=0, nrec=0):
        """n steps.  ctrl_tl [E or 1, T, NB] overrides self.ctrl (held at its last row).  Returns (qrec, gfnrec)."""
        tl = self.ctrl[:, None, :] if ctrl_tl is None else np.ascontiguousarray(ctrl_tl, float)
        nrec = nrec or (n // rec_every if rec_every else 0)
        qrec = np.zeros((self.E, max(nrec, 1), self.NQ))
        grec = np.zeros((self.E, max(nrec, 1), self.NG))
        K.rollout(self.MA, self.midx, self.q, self.v, tl, self.act_on, self.grav, self.xfrc, self.sv, int(n),
                  int(rec_every), qrec, grec, self.gfn, self.gw, self.vdot)
        if ctrl_tl is not None:
            self.ctrl[:] = tl[:, -1] if tl.shape[0] == self.E else tl[0, -1]
        self.time += n * self.sv.dt
        return qrec[:, :nrec], grec[:, :nrec]

    def recompile(self, e, comp: Compiled, q, v, row=None):
        """Point env e at a model row holding comp (a new row, or overwrite `row`), with state (q, v)."""
        if row is None:
            self.comps.append(comp)
            rows = [c.arrays for c in self.comps]
            self.MA = pad_arrays(rows, self.NB, self.NV, self.NG, self.MA.pair.shape[1])
            row = len(self.comps) - 1
        else:
            self.comps[row] = comp
            set_row(self.MA, row, comp.arrays)
        self.midx[e] = row
        self.q[e] = 0
        self.v[e] = 0
        self.q[e, :comp.nq] = q
        self.v[e, :comp.nv] = v
        self.ctrl[e] = 0
        self.act_on[e] = 1
        self.xfrc[e] = 0
