"""Throughput: env-steps per second (E x steps / wall) of CRANE and MuJoCo on the same assemblies, same dt, same
open-loop command (forward drive at 0.2 m/s; arm joints held).

CRANE      : engine.Batch, numba prange over envs, NUMBA_NUM_THREADS threads (8 here), one call of n steps.
MuJoCo CPU : the roller twin (the reference model of scenarios 1-5) through mujoco.rollout (C++ loop, no Python per
             step), 1 thread at E = 1, 8 threads (persistent pool) at E >= 1000; nstep chunked to bound memory.
MuJoCo Warp: mujoco_warp on the GPU (RTX 4070 Ti SUPER), nworld = E, one step captured as a CUDA graph.
             Same MJCF; reported N/A with the reason if the model is not supported.

Both engines start from a state settled for N_SETTLE steps under the command.  The machine is shared (load average
reported in the note): numbers are best-of-3, engines interleaved per batch size.
"""
from __future__ import annotations

import math
import os
import time

import mujoco
import numpy as np

from forge.crane_ac import engine as En
from forge.crane_ac import params as P
from forge.crane_ac.validate.common import Twin, fmt_rows, group_wheels, mecanum_ik

THREADS = int(os.environ.get('NUMBA_NUM_THREADS', '8'))
BATCHES = (1, 1000, 10000)
WALL = 1.5                                         # s of stepping per measurement (approximate)
N_SETTLE = 150                                     # steps run before timing (both engines): the drop-in transient
#   costs extra solver iterations and would bias whichever engine is timed over fewer steps


def models():
    from forge.crane_ac.validate import s1_single, s2_pair, s4_arm
    out = {}
    out['s1 single M-base'] = Twin(s1_single.make(P.MU_DRY))
    out['s2 merged pair'] = Twin(s2_pair.make())
    out['s4 pair + arm'] = Twin(s4_arm.make(0.0, 0.0))
    return out


def command(tw):
    row = np.zeros(len(tw.comp.links))
    for li, w in mecanum_ik(tw.comp, group_wheels(tw.comp, 0), 0.2, 0.0, 0.0).items():
        row[li] = w
    return row


def _settle_mj(tw, d, row):
    m = tw.mj.model
    mujoco.mj_resetData(m, d)
    d.ctrl[:] = tw.mj_ctrl(row)
    for _ in range(N_SETTLE):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)


def crane_rate(tw, E, row):
    b = En.Batch([tw.comp], E=E)
    b.ctrl[:, :len(row)] = row
    b.step(N_SETTLE)                                  # JIT warm-up + settle
    n = 20
    while True:
        t = time.perf_counter()
        b.step(n)
        w = time.perf_counter() - t
        if w > 0.2 or n > 10 ** 6:
            break
        n *= 4
    n = max(1, int(n * WALL / w))
    best = 0.0
    for _ in range(3):
        t = time.perf_counter()
        b.step(n)
        best = max(best, E * n / (time.perf_counter() - t))
    ok = bool(np.isfinite(b.q).all())
    return best, ok


def mj_cpu_rate(tw, E, row):
    from mujoco import rollout
    m = tw.mj.model
    d = tw.mj.data
    _settle_mj(tw, d, row)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    s0 = np.zeros(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, s0, spec)
    nthread = 1 if E == 1 else THREADS
    datas = [mujoco.MjData(m) for _ in range(nthread)]
    u = tw.mj_ctrl(row)[None, None, :]
    chunk = int(max(1, min(500, 2e8 / (8 * E * s0.size))))  # <= 200 MB of state output per call
    st = np.zeros((E, chunk, s0.size))
    init = np.tile(s0, (E, 1))
    with rollout.Rollout(nthread=0 if nthread == 1 else nthread) as ro:
        def go(k):
            nonlocal init
            for _ in range(k):
                ro.rollout(m if nthread == 1 else [m] * E, datas, init, u, nstep=chunk, state=st, skip_checks=False)
                init = st[:, -1].copy()
        go(1)
        t = time.perf_counter()
        go(1)
        w = time.perf_counter() - t
        k = max(1, int(WALL / w))
        best = 0.0
        for _ in range(3):
            t = time.perf_counter()
            go(k)
            best = max(best, E * chunk * k / (time.perf_counter() - t))
    return best, bool(np.isfinite(init).all())


def mj_warp_rate(tw, E, row):
    os.environ.setdefault('TMPDIR', os.path.expanduser('~/.cache/warp/tmp'))   # NVRTC writes PCH files there
    os.makedirs(os.environ['TMPDIR'], exist_ok=True)
    try:
        import mujoco_warp as mjw
        import warp as wp
    except Exception as ex:                       # pragma: no cover
        return float('nan'), f'mujoco_warp unavailable: {ex}'
    try:
        wp.config.quiet = True
        m = tw.mj.model
        d = mujoco.MjData(m)
        _settle_mj(tw, d, row)
        wm = mjw.put_model(m)
        wd = mjw.put_data(m, d, nworld=E, nconmax=48, njmax=192)
        mjw.step(wm, wd)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            mjw.step(wm, wd)
        g = cap.graph
        n = 50
        best = 0.0
        for _ in range(4):
            t = time.perf_counter()
            for _ in range(n):
                wp.capture_launch(g)
            wp.synchronize()
            w = time.perf_counter() - t
            best = max(best, E * n / w)
            n = max(n, int(n * WALL / w))
        qp = wd.qpos.numpy()
        msg = '' if np.isfinite(qp).all() else 'non-finite state'
        if int(wd.nacon.numpy()[0]) > wd.naconmax or int(wd.nefc.numpy().max()) > wd.njmax:
            msg += ' contact/constraint buffer overflow'
        return best, msg.strip() or f'max {int(wd.nefc.numpy().max())} constraint rows / world'
    except Exception as ex:
        return float('nan'), f'N/A: {type(ex).__name__}: {str(ex).splitlines()[0][:120]}'


def run(batches=BATCHES, warp=True):
    load = os.getloadavg()[0]
    rows = []
    for name, tw in models().items():
        row = command(tw)
        nv_c, nv_m = tw.comp.nv, tw.mj.model.nv
        for E in batches:
            c, ok = crane_rate(tw, E, row)
            mc, okm = mj_cpu_rate(tw, E, row)
            rows.append(dict(scenario=f'speed {name}', metric=f'steps_per_s_E{E}', crane=c, mujoco=mc, unit='env-steps/s',
                             note=f'CPU; CRANE {THREADS} numba threads (nv {nv_c}); MuJoCo rollout '
                                  f'{1 if E == 1 else THREADS} thread(s), roller twin (nv {nv_m}); load avg {load:.0f} '
                                  f'on 20 cores' + ('' if ok and okm else '; NON-FINITE STATE')))
            if warp:
                wr, msg = mj_warp_rate(tw, E, row)
                rows.append(dict(scenario=f'speed {name}', metric=f'steps_per_s_E{E}_gpu', crane='', mujoco=wr,
                                 unit='env-steps/s', note=f'MuJoCo Warp, RTX 4070 Ti SUPER, CUDA graph; {msg}'.rstrip('; ')))
    return rows


if __name__ == '__main__':
    print(fmt_rows(run()))
