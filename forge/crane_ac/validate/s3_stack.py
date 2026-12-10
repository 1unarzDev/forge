"""Scenario 3: an M-base carries a second M-base on an L-lin lifter, raises it, then a slope ramps until it tips;
and a box-on-box stacking check.

3a raise : A (wheels held) + lifter latched on A's top face + module U latched on the rod.  The lifter runs at its
           no-load speed (9.4 mm/s) to the 100 mm stroke.  Lifter force vs the static load (U + rod) g.
3b tip   : gravity tilts at 1 deg/s about the world y axis (a slope descending toward +x, the same as tilting the
           floor), wheels held.  Lift-off = the uphill (rear) wheels' normal force falls below 1 % of the weight;
           tip = chassis pitch above 3 deg.  Static prediction tan(theta) = (x_front - x_com) / z_com from the
           compiled mass properties at the raised pose.
3c box   : a 2 kg, 150 mm box rests (unlatched, box-box contact) on A's top face of a side-by-side merged pair.
           Gravity tilts about x from 15 deg at 1 deg/s; slide = box moves 5 mm relative to A.  Static: atan(mu_box).
"""
from __future__ import annotations

import math

import numpy as np

from forge.crane_ac import params as P
from forge.crane_ac.model import BOX, Assembly, Geom, Module, Part, box_inertia, part_poses
from forge.crane_ac.modules import lifter, mbase
from forge.crane_ac.validate.common import Twin, fmt_rows, static_com, tilt_of, traj_errors

T_SETTLE = 0.3
T_RAISE = P.LIN_STROKE / (P.LIN_V0 - (P.MODULE_M + P.LIN_ROD_M) * P.G / P.LIN_KV) + 1.0   # s to full stroke at the
#   loaded servo speed (no-load speed minus load / servo gain), plus margin
RATE = math.radians(1.0)                         # slope ramp rate, rad/s


def make_stack():
    asm = Assembly()
    asm.add(mbase('A', wheel_kv=P.WHEEL_KV_HOLD), pose=(np.eye(3), (0.0, 0.0, P.BASE_Z)))
    asm.add(lifter('L'))
    asm.add(mbase('U', wheel_kv=P.WHEEL_KV_HOLD))
    asm.latch('A', 'z+', 'L', 'x-')
    asm.latch('L', 'x+', 'U', 'z-')
    return asm


def run_stack(every=10, tip_max=math.radians(20.0)):
    tw = Twin(make_stack())
    comp = tw.comp
    nb = len(comp.links)
    li = tw.link['L/rod']

    def ctrl_raise(t):
        row = np.zeros(nb)
        row[li] = P.LIN_V0 if T_SETTLE <= t < T_SETTLE + T_RAISE else 0.0
        return row
    rec_a = tw.run(T_SETTLE + T_RAISE, ctrl_raise, every=every)
    q_raised = tw.crane_q()
    t0 = tw.b.time
    grav = lambda t: P.G * np.array([math.sin(RATE * (t - t0)), 0.0, -math.cos(RATE * (t - t0))])
    rec_b = tw.run(tip_max / RATE, lambda t: np.zeros(nb), grav=grav, every=every)
    return tw, rec_a, rec_b, q_raised, t0


def stack_rows(tw, rec_a, rec_b, q_raised, t0):
    comp = tw.comp
    rows = []

    def add(m, c, mj, u, note=''):
        rows.append(dict(scenario='s3 stack', metric=m, crane=c, mujoco=mj, unit=u, note=note))
    li = tw.link['L/rod']
    qa_l = comp.arrays['qadr'][0, li]
    t = rec_a['crane']['t']
    m_up = P.MODULE_M + P.LIN_ROD_M
    s = (t > T_SETTLE + 1.0) & (t < T_SETTLE + T_RAISE - 1.0)
    add('lifter_force_raise', float(np.mean(rec_a['crane']['act'][s, li])), float(np.mean(rec_a['mujoco']['act'][s, li])),
        'N', f'mean actuator force while raising; static (U + rod) g = {m_up * P.G:.2f} N')
    add('lift_final', 1e3 * rec_a['crane']['q'][-1, qa_l], 1e3 * rec_a['mujoco']['q'][-1, qa_l], 'mm',
        'lifter extension at the end of the raise (stroke 100 mm)')
    # U chassis world position error during the raise (root of the tree is A; U rides the lifter)
    pu = lambda q: np.array([part_poses(comp, qq)[('U', 'chassis')][1] for qq in q])
    puc, pum = pu(rec_a['crane']['q']), pu(rec_a['mujoco']['q'])
    add('U_pos_rmse_raise', 1e3 * float(np.sqrt(np.mean(np.sum((puc - pum) ** 2, 1)))), '', 'mm',
        'stacked module position RMSE, CRANE vs MuJoCo')
    err = traj_errors(comp, rec_a['crane']['q'], rec_a['mujoco']['q'])
    add('base_pos_rmse_raise', err['pos_rmse_mm'], '', 'mm', 'base (root) position RMSE')
    # tipping
    c, mt = static_com(comp, q_raised)
    xf = P.WHEEL_X
    zc = c[2] + 0.5 * P.MODULE_M * 0 + 0.0
    th_static = math.degrees(math.atan2(xf - c[0], c[2]))
    tb = rec_b['crane']['t']
    rear = [k for k, n in enumerate(comp.geom_names) if n.startswith('A/w_r') and n.endswith('tyre')]
    out = {}
    for e in ('crane', 'mujoco'):
        g = rec_b[e]['gfn']
        ang = np.degrees(RATE * (rec_b[e]['t'] - t0))
        W = mt * P.G * np.cos(np.radians(ang))
        lift = g[:, rear].sum(1) < 0.01 * W
        tilt = np.degrees(tilt_of(rec_b[e]['q'][:, 3:7]))
        tip = tilt > 3.0
        out[e] = (ang[np.argmax(lift)] if lift.any() else float('nan'), ang[np.argmax(tip)] if tip.any() else float('nan'))
    add('liftoff_angle', out['crane'][0], out['mujoco'][0], 'deg',
        f'rear wheels unloaded (< 1 % W); static prediction {th_static:.2f} deg (CoM x {1e3 * c[0]:.1f} mm, '
        f'z {1e3 * c[2]:.1f} mm, front contact x {1e3 * xf:.0f} mm)')
    add('tip_angle', out['crane'][1], out['mujoco'][1], 'deg', 'base tilt > 3 deg (ramp 1 deg/s)')
    add('liftoff_angle_static', th_static, th_static, 'deg', 'atan((x_front - x_com) / z_com), same mass properties')
    return rows


# ---------------------------------------------------------------------------------------------------- box on box
BOX_M, BOX_S = 2.0, 0.150
TH0 = math.radians(15.0)


def box_module(name):
    h = BOX_S / 2
    part = Part('body', BOX_M, (0, 0, 0), box_inertia(BOX_M, (BOX_S,) * 3),
                [Geom(BOX, size=(h, h, h), mu=P.MU_BOX, pairable=True, name='box')])
    return Module(name, [part], {}, kind='box')


def make_box():
    asm = Assembly()
    asm.add(mbase('A', wheel_kv=P.WHEEL_KV_HOLD), pose=(np.eye(3), (0.0, 0.0, P.BASE_Z)))
    asm.add(mbase('B', wheel_kv=P.WHEEL_KV_HOLD))
    asm.latch('A', 'y-', 'B', 'y+')
    asm.add(box_module('X'), pose=(np.eye(3), (0.0, 0.0, P.BASE_Z + P.BASE_H / 2 - P.BOX_RECESS + BOX_S / 2)))
    pairs = [('X', 'body', 'box', 'A', 'chassis', 'box', P.MU_BOX)]
    return asm, pairs


def run_box(every=5, th_max=math.radians(32.0)):
    asm, pairs = make_box()
    tw = Twin(asm, pairs=pairs)
    nb = len(tw.comp.links)
    zero = lambda t: np.zeros(nb)
    # settle under a gravity already tilted to TH0 (ramped over 0.5 s), then ramp
    g_of = lambda th: P.G * np.array([0.0, math.sin(th), -math.cos(th)])
    rec0 = tw.run(0.5, zero, grav=lambda t: g_of(TH0 * min(1.0, t / 0.4)), every=every)
    t0 = tw.b.time
    rec = tw.run((th_max - TH0) / RATE, zero, grav=lambda t: g_of(TH0 + RATE * (t - t0)), every=every)
    return tw, rec0, rec, t0


def box_rows(tw, rec0, rec, t0):
    comp = tw.comp
    rows = []

    def add(m, c, mj, u, note=''):
        rows.append(dict(scenario='s3 box-on-box', metric=m, crane=c, mujoco=mj, unit=u, note=note))
    gx = comp.geom_index['X/body/box']
    add('box_normal_force_15deg', float(rec0['crane']['gfn'][-1, gx]), float(rec0['mujoco']['gfn'][-1, gx]), 'N',
        f'box-on-base normal force at 15 deg; static m g cos(15 deg) = {BOX_M * P.G * math.cos(TH0):.2f} N')
    out = {}
    lx = comp.link('X', 'body')
    for e in ('crane', 'mujoco'):
        rel = []
        for qq in rec[e]['q']:
            pp = part_poses(comp, qq)
            RA, pA = pp[('A', 'chassis')]
            rel.append(RA.T @ (pp[('X', 'body')][1] - pA))
        rel = np.array(rel)
        d = np.linalg.norm(rel[:, :2] - rel[0, :2], axis=1)
        ang = np.degrees(TH0 + RATE * (rec[e]['t'] - t0))
        out[e] = ang[np.argmax(d > 0.005)] if (d > 0.005).any() else float('nan')
    add('slide_angle', out['crane'], out['mujoco'], 'deg',
        f'box slides 5 mm on the base; static atan(mu_box) = {math.degrees(math.atan(P.MU_BOX)):.2f} deg')
    return rows


def run(every=10):
    tw, ra, rb, qr, t0 = run_stack(every=every)
    rows = stack_rows(tw, ra, rb, qr, t0)
    tw, r0, r, t0 = run_box(every=5)
    rows += box_rows(tw, r0, r, t0)
    return rows


if __name__ == '__main__':
    print(fmt_rows(run()))
