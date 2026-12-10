"""Sensitivity of CRANE results to its two assumed solver parameters, CONTACT_K (penalty stiffness) and FRICTION_EPS
(regularised-Coulomb velocity scale).  CRANE only; each metric is compared with its static / MuJoCo value elsewhere in
validation.csv.

Metrics: static sink of one module, steady forward speed (0.2 m/s command), box-on-box slide angle (s3c set-up),
lift-off angle of the raised lifter stack (s3b set-up).  One parameter is varied at a time around the defaults.
"""
from __future__ import annotations

import math

import numpy as np

from forge.crane_ac import engine as En
from forge.crane_ac import params as P
from forge.crane_ac.model import compile_assembly, part_poses
from forge.crane_ac.validate import s3_stack as S3
from forge.crane_ac.validate.common import fmt_rows, group_wheels, mecanum_ik, static_com
from forge.crane_ac.validate.s1_single import make as make_single

K_VALUES = (1.0e4, 2.0e4, 5.0e4, 1.0e5)
EPS_VALUES = (1.0e-5, 1.0e-4, 1.0e-3)
CHUNK = 10                                        # steps between gravity updates on the ramps (0.02 s)


def drive(**kw):
    comp = compile_assembly(make_single(P.MU_DRY))
    b = En.Batch([comp], E=1, **kw)
    b.step(250)
    sink = P.BASE_Z - b.q[0, 2]
    for li, w in mecanum_ik(comp, group_wheels(comp, 0), 0.2, 0.0, 0.0).items():
        b.ctrl[0, li] = w
    b.step(250)
    x0 = b.q[0, 0]
    b.step(500)
    return 1e3 * sink, 1e3 * (b.q[0, 0] - x0) / 1.0


def box_slide(**kw):
    asm, pairs = S3.make_box()
    comp = compile_assembly(asm, pairs=pairs)
    b = En.Batch([comp], E=1, **kw)
    g_of = lambda th: P.G * np.array([0.0, math.sin(th), -math.cos(th)])
    for k in range(25):
        b.grav[0] = g_of(S3.TH0 * min(1.0, (k + 1) / 20))
        b.step(CHUNK)
    rel = lambda: (lambda pp: pp[('A', 'chassis')][0].T @ (pp[('X', 'body')][1] - pp[('A', 'chassis')][1]))(
        part_poses(comp, b.q[0, :comp.nq]))
    r0 = rel()
    th = S3.TH0
    while th < math.radians(35.0):
        th += S3.RATE * CHUNK * P.DT
        b.grav[0] = g_of(th)
        b.step(CHUNK)
        if np.linalg.norm((rel() - r0)[:2]) > 0.005:
            return math.degrees(th)
    return float('nan')


def stack_liftoff(**kw):
    comp = compile_assembly(S3.make_stack())
    b = En.Batch([comp], E=1, **kw)
    li = comp.link('L', 'rod')
    b.step(int(S3.T_SETTLE / P.DT))
    b.ctrl[0, li] = P.LIN_V0
    b.step(int(S3.T_RAISE / P.DT))
    b.ctrl[0, li] = 0.0
    _, mt = static_com(comp, b.q[0, :comp.nq])
    rear = [k for k, n in enumerate(comp.geom_names) if n.startswith('A/w_r') and n.endswith('tyre')]
    th = 0.0
    while th < math.radians(20.0):
        th += S3.RATE * CHUNK * P.DT
        b.grav[0] = P.G * np.array([math.sin(th), 0.0, -math.cos(th)])
        b.step(CHUNK)
        if b.gfn[0, rear].sum() < 0.01 * mt * P.G * math.cos(th):
            return math.degrees(th)
    return float('nan')


def run():
    rows = []
    sets = [('k', v, dict(k=v)) for v in K_VALUES] + [('eps', v, dict(eps=v)) for v in EPS_VALUES]
    for nm, val, kw in sets:
        sink, vx = drive(**kw)
        lab = f'sens {nm}={val:g}'
        rows.append(dict(scenario=lab, metric='static_sink', crane=sink, mujoco='', unit='mm',
                         note='one module at rest (MuJoCo twin sinks 0.4 mm at its solref/solimp)'))
        rows.append(dict(scenario=lab, metric='forward_speed', crane=vx, mujoco='', unit='mm/s', note='command 200'))
        rows.append(dict(scenario=lab, metric='box_slide_angle', crane=box_slide(**kw), mujoco='', unit='deg',
                         note=f'static atan(mu) {math.degrees(math.atan(P.MU_BOX)):.2f}'))
        rows.append(dict(scenario=lab, metric='stack_liftoff_angle', crane=stack_liftoff(**kw), mujoco='', unit='deg',
                         note='s3b set-up; see s3 stack liftoff_angle_static'))
    return rows


if __name__ == '__main__':
    print(fmt_rows(run()))
