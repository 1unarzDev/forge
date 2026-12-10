"""Mixed-topology batches on CPU threads. Each episode is one compiled model + an open-loop control sequence, rolled
out entirely in C (mujoco.rollout, GIL released), one episode per pool task; sensors come back as arrays, so the
connector break rule and thermal trips are evaluated after the fact on the returned trajectories."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
import mujoco
from mujoco import rollout as _ro

FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS


def run_one(model, ctrl, data=None, qpos=None):
    """ctrl: (nstep, nu). Returns (states (nstep, nstate), sensordata (nstep, nsensordata))."""
    d = data or mujoco.MjData(model)
    if qpos is not None:
        d.qpos[:] = qpos
    s0 = np.zeros(mujoco.mj_stateSize(model, FULL))
    mujoco.mj_getState(model, d, s0, FULL)
    st, sd = _ro.rollout(model, d, s0[None], ctrl[None], nstep=ctrl.shape[0])
    return st[0], sd[0]


def run_batch(models, ctrls, threads=4):
    """Heterogeneous batch: models[i] with ctrls[i]. Returns list of (states, sensordata)."""
    if threads == 1:
        return [run_one(m, u) for m, u in zip(models, ctrls)]
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(lambda mu: run_one(*mu), zip(models, ctrls)))


def filtered_utilisation(c, sensordata, tau=0.02):
    """Post-hoc break rule on a rollout: per-mate peak of the low-passed utilisation. Returns dict key -> peak."""
    from .connector import utilisation
    dt = c.model.opt.timestep
    a = dt / (tau + dt)
    out = {}
    for k, r in c.mates.items():
        w = np.concatenate([sensordata[:, r['f']:r['f'] + 3], sensordata[:, r['t']:r['t'] + 3]], 1)
        f = np.zeros(6); pk = 0.0
        # exact one-pole filter, vectorised over time with a cumulative form would lose clarity; n is small
        for row in w:
            f += a * (row - f)
            pk = max(pk, float(utilisation(f, bend=r['bend'])))
        out[k] = pk
    return out
