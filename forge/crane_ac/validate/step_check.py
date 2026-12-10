"""Physics check of R14 (step climbing, forge.cap.rules.step_max / forge.cap.mech.step_ok) in the MuJoCo twin.

    PYTHONPATH=. .venv/bin/python -m forge.crane_ac.validate.step_check [--mu 0.6]

CRANE-AC's ground is a plane with an optional trench (kernel.contacts); it has no raised step, so this check runs the
MuJoCo twin only (explicit passive rollers on hinges, forge.crane_ac.mjcf), on a terrain of two boxes: floor z = 0
for x < X_STEP, top z = h beyond. A row of n Bm312 bases starts with its front wheel 5 cm before the step and crawls
at 0.1 m/s (DC gearmotor speed loop, duty saturating at stall, as the analytic F = tau_s / r); it climbs if every
wheel centre ends on the top (x > X_STEP + r, z > h + r / 2) within the time. The highest h climbed (bisection) is
compared with R14 (step_max: hull poses, two-contact statics, friction mu / sqrt2 per roller line) and the numeric
layer (mech.step_climb_ok, faces off: the twin's latches are rigid welds).

Writes results/crane_ac/step_check.csv: case, mu, analytic_mm, numeric_mm, mujoco_mm, note.

Controller sensitivity (12-06): at 0.1 m/s the default speed loop (V2_KP_DUTY 0.5) saturates the duty when a wheel
stalls, so the motors reach tau_s as R14 assumes, but the crawl carries some momentum; MuJoCo then climbs 1-4 mm
higher than R14 at every mu (single 14.1 vs 10.8 mm dry; it fails a 20 mm step in the rear phase, as R14 predicts).
At 0.03 m/s the same loop reaches only ~32 % duty at stall (row of 2 stalls at 12 mm with the middle line on the
corner, R14's phase c); a stiffer loop (kp 1.5-5) chatters at the corner and climbs almost nothing. So the MuJoCo
numbers here are the 0.1 m/s default-loop runs, an upper reference, not a quasi-static measurement.
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from forge.cap import mech, rules
from forge.cap.body import Body
from forge.crane_ac import mjcf, params as P, v2
from forge.crane_ac.validate import common as C
from forge.spec.catalog_v2 import BASES

KEY = 'Bm312'
B = BASES[KEY]
R_W = B.wheel.radius
X_STEP = 0.5
V = 0.10
OUT = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'results', 'crane_ac',
                                    'step_check.csv'))


def step_terrain_xml(x0, h, half=20.0, depth=0.5):
    out = []
    for nm, lo, hi, top in (('ground_a', x0 - 2 * half, x0, 0.0), ('ground_b', x0, x0 + 2 * half, h)):
        c, hx = 0.5 * (lo + hi), 0.5 * (hi - lo)
        out.append(f'<geom name="{nm}" type="box" size="{hx:.10g} {half} {depth / 2}" '
                   f'pos="{c:.10g} 0 {top - depth / 2:.10g}" contype="1" conaffinity="1" friction="0 0 0"/>')
    return '\n'.join(out)


def twin_step(asm, h):
    orig = mjcf.build

    def build(*a, **k):
        k['floor'] = False
        k['terrain_xml'] = step_terrain_xml(X_STEP, h)
        return orig(*a, **k)
    mjcf.build = build
    try:
        return C.Twin(asm, k=P.V2_CONTACT_K, c=P.V2_CONTACT_C, mj_solref=P.V2_MJ_SOLREF)
    finally:
        mjcf.build = orig


def climb(n, h, mu):
    x_front = (n - 1) * B.pitch + B.wx
    asm = v2.row(n, KEY, mu=mu, x0=X_STEP - 0.05 - R_W - x_front)
    tw = twin_step(asm, h)
    comp = tw.comp
    wl = v2.wheel_links(comp)
    nb = len(comp.links)
    T = (0.05 + R_W + (n - 1) * B.pitch + 2 * B.wx + R_W + 0.10) / V + 2.0

    def ctrl(t):
        r = np.zeros(nb)
        r[wl] = V / R_W * min(1.0, max(0.0, (t - 0.1) / 0.5))
        return r
    rec = tw.run(T, ctrl, every=25, engines=('mujoco',))
    w = v2.wheel_xy(comp, rec['mujoco']['q'][-1])
    return bool((w[:, 0] > X_STEP + R_W).all() and (w[:, 2] > h + R_W / 2).all())


def highest(n, mu, lo=0.0, hi=None, iters=7):
    hi = hi or 0.9 * R_W
    for _ in range(iters):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if climb(n, m, mu) else (lo, m)
    return lo, hi


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mu', type=float, nargs='*', default=[B.wheel.mu])
    ap.add_argument('--n', type=int, nargs='*', default=[1, 2, 3])
    a = ap.parse_args(argv)
    rows = []
    for mu in a.mu:
        for n in a.n:
            body = Body.row(n)
            cf = rules.step_max(body, mu)
            lo, hi = 0.0, 0.15
            for _ in range(30):
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if mech.step_climb_ok(body, m, mu=mu, faces=False) else (lo, m)
            mj_lo, mj_hi = highest(n, mu)
            rows.append(dict(case=f'row n={n}', mu=mu, analytic_mm=round(1e3 * cf, 2), numeric_mm=round(1e3 * lo, 2),
                             mujoco_mm=round(1e3 * mj_lo, 2),
                             note=f'MuJoCo climbs {1e3 * mj_lo:.1f} mm, fails {1e3 * mj_hi:.1f} mm'))
            print(rows[-1], flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == '__main__':
    main()
