"""CE validation layer 3: three hand-statics cases per combining rule (R5, R6, R7, R9, R10, R16), analytic tier v2.
Each number below is worked by hand in the comment next to it; the composition LP cases are checked against a closed form
computed here from the masses / arm.Statics (rigid limbs, JH_SPRING = 0, as the S1LP export)."""
import math
import os
os.environ.setdefault('FORGE_CATALOG', 'v1')
from dataclasses import replace
import numpy as np
import pytest
from forge.analytic.params import P3, TI, TYPES
from forge.analytic.base import BaseSpec
from forge.ce import rules, statics as S, body as Bd

P = replace(P3, JH_SPRING=0.0)
g = P.g
pytestmark = pytest.mark.skipif(P3.VERSION != 'v1', reason='catalogue v1 (FORGE_CATALOG=v1)')


def _masses(body, P=P):
    ms = [(m, x) for _, m, x, _ in S.base_masses(body.base, P)]
    for l in body.limbs:
        s = S.limb_fk(l, P)
        ms += [(float(m), float(x)) for m, x in zip(s.m, s.MX[0])]
    return ms


# ----------------------------------------------------------------------------------------------- R5
def test_r5_symmetric_pinned():
    # W at mid-span, shares 1/2 each, caps 50 / 50 -> W = 100 N; no grasp moment -> hi = lo
    r = rules.r5_carry(0.5, 0.0, 1.0, 50, 50)
    assert r['lo'] == pytest.approx(100) and r['hi'] == pytest.approx(100) and not r['indeterminate']


def test_r5_offcentre_rigid_bounds():
    # xc = 0.25: lever shares 0.75 / 0.25 -> lo = min(30 / 0.75, 30 / 0.25) = 40 N.
    # rigid grasps 5 + 5 N m: W1 = 30, W2 = (30 * 0.25 + 10) / 0.75 = 23.33 -> hi = 53.33 N, indeterminate
    r = rules.r5_carry(0.25, 0.0, 1.0, 30, 30, 5, 5)
    assert r['lo'] == pytest.approx(40)
    assert r['hi'] == pytest.approx(30 + 17.5 / 0.75)
    assert r['indeterminate']


def test_r5_two_robot_lp_equals_lever_rule():
    # two identical robots facing each other, one horizontal JLb + gripper each at q = 0 (every constraint point at the
    # tip height, so an internal squeeze changes no moment): ball grasps, object com mid-way -> M = 2 cap / g with
    # cap = arm.Statics.cap downwards; lo = hi (the split is the lever rule)
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    s = S.limb_fk(l, P)
    cap = float(s.cap(0.0, -1.0)[0])
    x0 = float(s.tipx[0]); X = 2 * x0 + 0.5
    q = dict(type='carry', attachments=[dict(id='a0', limb='r0/L0', type='ball'), dict(id='a1', limb='r1/L0', type='ball')],
             com=[X / 2, 0.0, float(s.tipz[0])], rating='pk')
    out = S.run(S.Case([S.Robot(b, 0.0, 0, 'r0'), S.Robot(b, X, 180, 'r1')], q, 't'), P)
    assert out['value'] == pytest.approx(2 * cap / g, rel=1e-6)
    assert out['bounds'][0] == pytest.approx(out['bounds'][1], rel=1e-6) and not out['indeterminate']
    assert out['binding']['class'] == 'joint'


# ----------------------------------------------------------------------------------------------- R6
def test_r6_sum_of_mins():
    # min(0.9 * 10, 100) + min(0.9 * 20, 5) = 9 + 5 = 14
    assert rules.r6_traction([10, 20], 0.9, [100, 5]) == pytest.approx(14)


def test_r6_reduces_to_f3_single_drive():
    # f3 push: bmu * mt * g >= F and thrust > F: one drive line -> F_max = min(mu m g, thrust)
    m, mu, th = 5.0, 0.9, 30.0
    assert rules.r6_traction([m * g], mu, [th]) == pytest.approx(min(mu * m * g, th))


def test_r6_lp_two_wheels_and_caster():
    # W2 + caster, no limb, pull at the core (z = 0.10).  Caster load from moments about the axle:
    # N_c cx = 0.10 P - g Sx  ->  P = mu (W + g Sx / cx) / (1 + 0.10 mu / cx)   (caster has no traction)
    spec = BaseSpec('W2', 1, 0, 0)
    b = Bd.BodySpec(spec, ())
    bp = Bd.base(spec, P)
    W, Sx, cx, mu = bp['m'] * g, bp['Sx'], bp['caster_x'], P.MU_TRACTION
    hand = mu * (W + g * Sx / cx) / (1 + 0.10 * mu / cx)
    out = S.run(S.Case([S.Robot(b)], dict(type='traverse', rating='pk'), 't'), P)
    assert out['value'] == pytest.approx(hand, rel=1e-6)
    assert out['binding']['class'] == 'slip'


# ----------------------------------------------------------------------------------------------- R7
def test_r7_tip_payload_hand():
    # masses 2 kg at -0.1, 1 kg at 0; edge 0.1; load at 0.5: g (2 * 0.2 + 1 * 0.1) / 0.4 = 12.2625 N
    assert rules.r7_tip_payload([(2, -0.1), (1, 0.0)], 0.1, 0.5) == pytest.approx(g * 0.5 / 0.4)
    from forge.analytic import mech
    assert rules.r7_tip_payload([(2, -0.1), (1, 0.0)], 0.1, 0.5) / g == pytest.approx(mech.tip_payload([(2, -0.1), (1, 0.0)], 0.1, 0.5, P))


def test_r7_horizontal_load_at_height():
    # horizontal pull +x at z = 0.3 about the same edge: overturning W * 0.3 -> W = g * 0.5 / 0.3
    assert rules.r7_tip_payload([(2, -0.1), (1, 0.0)], 0.1, 0.5, 0.3, (1.0, 0.0)) == pytest.approx(g * 0.5 / 0.3)


def test_r7_lp_two_limbs_tip_equals_closed_form():
    # tracked base, gripper arm forward on F and a second limb riding on T: tipping about the front road roller with
    # EVERY mass (base + both limbs) = the composition LP's value when the tip row binds
    lF = Bd.Limb(('JH16', 'B400', 'JLb'), 'G', 'F', (10.0, -20.0))
    lT = Bd.Limb(('B300', 'JLb'), 'CAM', 'T', (-60.0,))
    b = Bd.BodySpec(BaseSpec('T2', 2, 1, 1), (lF, lT))
    s = S.limb_fk(lF, P)
    edge = max(c['x'] for c in S.contacts(b.base, P))
    hand = rules.r7_tip_payload(_masses(b), edge, float(s.tipx[0]))
    out = S.run(S.Case([S.Robot(b)], dict(type='hold', limb='r0/L0'), 't'), P)
    assert out['binding']['class'] == 'tip'
    assert out['value'] == pytest.approx(hand, rel=1e-6)


# ----------------------------------------------------------------------------------------------- R9
def test_r9_brace_closure():
    # tau = mu N r (+ anchor): 0.8 * 50 * 0.1 = 4 N m; with a 3 N m anchor 7 N m
    assert rules.r9_brace(0.8, 50, 0.1) == pytest.approx(4.0)
    assert rules.r9_brace(0.8, 50, 0.1, anchor=3.0) == pytest.approx(7.0)


def test_r9_yaw_square():
    # four contacts at (+-a, +-a), each f: the rotation centre is the middle, tau = 4 f a sqrt 2
    a, f = 0.1, 5.0
    c = [(a, a, f), (a, -a, f), (-a, a, f), (-a, -a, f)]
    assert rules.r9_yaw(c) == pytest.approx(4 * f * a * math.sqrt(2), rel=1e-6)


def test_r9_lp_brace_limb_limit():
    # brace torque tau a; the tool carries -tau a (S1LP s4, D0173 fix 1).  a = -y: the tool carries a nose-down
    # moment, every constraint carries A_j - tau (arm sign); the JLb joint (6.87 N m at pk) binds first:
    # tau = 6.87 + A_joint (A < 0: the distal weight loads the joint the same way).  a = +y: nose-up on the tool,
    # the same body tips backward first (rear roller): tip class, tau = g sum m (x - x_rear) (R7 about the rear edge).
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    s = S.limb_fk(l, P)
    j = int(np.flatnonzero(s.kind == 1)[0])
    lim = s.lim_pk
    hand = min(lim[k] + s.A[0, k] for k in range(len(lim)))
    out = S.run(S.Case([S.Robot(b)], dict(type='brace', limb='r0/L0', axis=[0, -1, 0]), 't'), P)
    assert hand == pytest.approx(lim[j] + s.A[0, j])
    assert out['value'] == pytest.approx(hand, rel=1e-6) and out['binding']['class'] == 'joint'
    xr = min(c['x'] for c in S.contacts(b.base, P))
    back = g * sum(m * (x - xr) for m, x in _masses(b))
    out = S.run(S.Case([S.Robot(b)], dict(type='brace', limb='r0/L0', axis=[0, 1, 0]), 't'), P)
    assert out['value'] == pytest.approx(back, rel=1e-6) and out['binding']['class'] == 'tip'


# ----------------------------------------------------------------------------------------------- R10
def test_r10_stack():
    assert rules.r10_stack(0.10, 0.25) == pytest.approx(0.35)


def test_r10_ramp_matches_f9():
    # 0.30 sin(atan(0.7 * 0.9)) = 0.1599 m: 0.15 passes, 0.17 does not (tasks.f9's ramp condition)
    lim = 0.30 * math.sin(math.atan(0.7 * P.MU_TRACTION))
    assert lim == pytest.approx(0.1599, abs=1e-4)
    assert rules.r10_ramp_ok(0.15, 0.30, P.MU_TRACTION) and not rules.r10_ramp_ok(0.17, 0.30, P.MU_TRACTION)


def test_r10_lp_slope_equals_two_line_closed_form():
    # 4WD base, no limb: two driven axle lines; slope limit from tip-back and R6 traction (closed form, bisection) =
    # the composition LP's slope query
    spec = BaseSpec('W4h', 1, 0, 0)
    b = Bd.BodySpec(spec, ())
    bp = Bd.base(spec, P)
    cs = S.contacts(spec, P)
    xf, xr = cs[0]['x'], cs[1]['x']
    cap = 2 * cs[0]['cap']
    hand = rules.r10_slope_two(bp['m'] * g, bp['Sx'] / bp['m'], bp['Sz'] / bp['m'], xf, xr, P.MU_TRACTION, P.MU_TRACTION, cap, cap)
    out = S.run(S.Case([S.Robot(b)], dict(type='slope', rating='pk'), 't'), P)
    assert out['value'] == pytest.approx(hand, abs=0.02)


# ----------------------------------------------------------------------------------------------- R16
def _bill(**kw):
    v = np.zeros(len(TYPES), int)
    for k, n in kw.items():
        v[TI[k]] = n
    return v


def test_r16_peak_hand():
    # core 15 + 2 wheels 60 + JH 108 + JL 40 = 223 W <= 384 (one E pack)
    b = _bill(core=1, wheel=2, JH16=1, JLb=1)
    assert rules.r16_peak(b) == pytest.approx(223) and rules.r16_power_ok(b, P.PACK_E_W)


def test_r16_four_jh_needs_power_pack():
    # 15 + 60 + 4 * 108 = 507 W: over one E pack (384), under one P pack (960)
    b = _bill(core=1, wheel=2, JH16=2, JH9=2)
    assert rules.r16_peak(b) == pytest.approx(507)
    assert not rules.r16_power_ok(b, P.PACK_E_W) and rules.r16_power_ok(b, P.PACK_P_W)


def test_r16_union_of_limbs_fails_where_each_passes():
    # W2 + 1E (384 W): F limb JH16-B300-JH9 (216 W), T limb B300-JLb (40 W), S1 limb B200-JLb-JLb (80 W).
    # each limb alone: 15 + 60 + 216 = 291 / 115 / 155 W pass; together 15 + 60 + 336 = 411 W > 384 -> the body is
    # invalid
    spec = BaseSpec('W2', 1, 0, 0)
    lF = Bd.Limb(('JH16', 'B300', 'JH9'), 'G', 'F'); lT = Bd.Limb(('B300', 'JLb'), 'CAM', 'T')
    lS = Bd.Limb(('B200', 'JLb', 'JLb'), 'HK', 'S1')
    for l in (lF, lT, lS):
        assert Bd.validity(Bd.BodySpec(spec, (l,)), P3)[0]
    body = Bd.BodySpec(spec, (lF, lT, lS))
    assert rules.r16_peak(Bd.bill(body, P3)) == pytest.approx(411)
    assert Bd.validity(body, P3) == (False, 'power')


def test_r5_team_mirror_symmetry():
    # two DIFFERENT robots facing each other, rigid grasps, com off-centre: mirroring the scene (swap the robots, mirror
    # the com about the middle) must give the same carry value and bounds (checks the yaw-180 force / moment transform)
    lA = Bd.Limb(('JH16', 'B300'), 'G', 'F', (20.0,)); lB = Bd.Limb(('JLb', 'B200'), 'G', 'F', (10.0,))
    bA = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (lA,)); bB = Bd.BodySpec(BaseSpec('W4b', 1, 1, 0), (lB,))
    sA, sB = S.limb_fk(lA, P), S.limb_fk(lB, P)
    X = float(sA.tipx[0] + sB.tipx[0]) + 0.6
    xa, xb = float(sA.tipx[0]), X - float(sB.tipx[0])
    xc = xa + 0.35 * (xb - xa); zc = 0.5 * float(sA.tipz[0] + sB.tipz[0])
    att = lambda: [dict(id='a0', limb='r0/L0', type='rigid'), dict(id='a1', limb='r1/L0', type='rigid')]
    o1 = S.run(S.Case([S.Robot(bA, 0.0, 0, 'r0'), S.Robot(bB, X, 180, 'r1')],
                      dict(type='carry', attachments=att(), com=[xc, 0, zc]), 't'), P)
    o2 = S.run(S.Case([S.Robot(bB, 0.0, 0, 'r0'), S.Robot(bA, X, 180, 'r1')],
                      dict(type='carry', attachments=att(), com=[X - xc, 0, zc]), 't'), P)
    assert o1['value'] > 0
    assert o1['value'] == pytest.approx(o2['value'], rel=1e-6)
    assert o1['bounds'][0] == pytest.approx(o2['bounds'][0], rel=1e-6, abs=1e-9)


def test_r9_lp_yaw_brace_equals_limit_surface():
    # yaw torque (axis z) at the tool of a horizontal JLb arm on a tracked base (no twist joint, so no roll row; the
    # out-of-plane bending at every face stays far below 25 N m): the base's friction binds.  Planar statics fixes the
    # load of each track line (two unknowns, two equations); each of its two points carries half; the largest yaw
    # torque is the rigid-sliding limit surface min_c sum mu N_i |r_i - c| (rules.r9_yaw); the track caps (75 N per
    # point) do not bind.
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    cs = S.contacts(b.base, P)
    xf, xr = cs[0]['x'], cs[1]['x']
    ms = _masses(b); Wt = g * sum(m for m, _ in ms); Sx = g * sum(m * x for m, x in ms)
    Nf = (Sx - Wt * xr) / (xf - xr); Nr = Wt - Nf                 # moments about the rear line
    pts = [(xf, y, P.MU_TRACK * Nf / 2) for y in cs[0]['ys']] + [(xr, y, P.MU_TRACK * Nr / 2) for y in cs[1]['ys']]
    hand = rules.r9_yaw(pts)
    out = S.run(S.Case([S.Robot(b)], dict(type='brace', limb='r0/L0', axis=[0, 0, 1]), 't'), P)
    assert out['value'] == pytest.approx(hand, rel=1e-3)
    assert out['binding']['class'] == 'slip'
