"""Shared bits of the S1 experiments, ported from docs/experiments/S1/s1_common.py (c64e876) for forge.validate.xfid.
Changes: nothing is set in os.environ here (the job sets FORGE_CATALOG=v1; forge.validate.xfid refuses another
catalogue); FINE (T1 at dt 0.5 ms) is replaced by the pin's T2 object; bisect() records every final bracket in
BRACKETS so a row can report the bracket of the bisection that produced its value."""
import json, os, sys, time
import numpy as np
import mujoco
from forge.sim import spec as _spec
assert _spec.default_version() == 'v1', 'forge.validate.xfid runs on catalogue v1 only (FORGE_CATALOG=v1)'
from forge.sim.compile import SimOptions, T1, T2
I4 = (1, 0, 0, 0)
G = 9.81
BRACKETS = []          # (returned midpoint, final bracket width) of every bisect() call since the last clear


def mem_ok(gb=3.0):
    kb = int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1])
    assert kb > gb * 1e6, f'MemAvailable {kb / 1e6:.1f} GB < {gb} GB: not running'
    return kb / 1e6


def tilt_deg(d, body):
    return float(np.degrees(np.arccos(np.clip(d.xmat[body].reshape(3, 3)[2, 2], -1, 1))))


def warns(d):
    return int(sum(w.number for w in d.warning))


def bisect(ok, lo, hi, n=9):
    """Largest x in [lo, hi] with ok(x), assuming ok is monotone (true below the threshold). Returns (x, lo, hi)."""
    for _ in range(n):
        mid = (lo + hi) / 2
        if ok(mid): lo = mid
        else: hi = mid
    BRACKETS.append(((lo + hi) / 2, hi - lo))
    return (lo + hi) / 2


def bisect_checked(ok, lo, hi, n=8, probes=3):
    """Bisection plus a contiguity check: after the search, `probes` points evenly inside [start lo, threshold] must
    pass and `probes` inside [threshold, start hi] must fail. Returns (threshold, n_violations)."""
    lo0, hi0 = lo, hi
    thr = bisect(ok, lo, hi, n)
    bad = 0
    for k in range(1, probes + 1):
        bad += not ok(lo0 + (thr - lo0) * k / (probes + 1))
        bad += bool(ok(thr + (hi0 - thr) * k / (probes + 1)))
    return thr, bad


def run_steps(c, d, n):
    for _ in range(n):
        mujoco.mj_step(c.model, d)
    return d
