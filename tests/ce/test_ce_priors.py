"""S1 rule priors R5 / R6 / R9 / R10 (forge.rules @73dbfe3d) wired into the CE as annotations (D0048: no pruning).
Each test checks (a) the annotation never changes the CE answer and (b) the prior's number against a hand value or
against the CE LP where the prior is a known bound of it."""
import math
import os
os.environ.setdefault('FORGE_CATALOG', 'v1')
from dataclasses import replace
import pytest
from forge.analytic.params import P3
from forge.analytic.base import BaseSpec
from forge.rules import REGISTRY
from forge.ce import statics as S, body as Bd, rules, priors

P = replace(P3, JH_SPRING=0.0)
g = P.g
pytestmark = pytest.mark.skipif(P3.VERSION != 'v1', reason='catalogue v1 (FORGE_CATALOG=v1)')


def _strip(d):
    return {k: v for k, v in d.items() if k != 'priors'}


def _check_readonly(case):
    a = S.run(case, P)
    b = priors.annotated_run(case, P)
    assert _strip(b) == a                                          # annotation leaves every CE field unchanged
    for n in b['priors'].values():
        assert n['status'] == 'prior' and n['prune'] is False
    return a, b['priors']


def test_registry_ce_rules_are_priors():
    for rid in priors.CE_RULES:
        assert REGISTRY[rid].status == 'prior' and REGISTRY[rid].tier == 'CE'


# ----------------------------------------------------------------------------------------------- R5
def test_r5_prior_two_robot_carry_equals_ce():
    # two robots facing each other, ball grasps, com mid-way: beam statics with each limb's CE hold capacity gives
    # W = 2 cap (pinned, lo = hi), the same as the composition LP
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    s = S.limb_fk(l, P)
    x0 = float(s.tipx[0]); X = 2 * x0 + 0.5
    q = dict(type='carry', attachments=[dict(id='a0', limb='r0/L0', type='ball'), dict(id='a1', limb='r1/L0', type='ball')],
             com=[X / 2, 0.0, float(s.tipz[0])], rating='pk')
    out, pr = _check_readonly(S.Case([S.Robot(b, 0.0, 0, 'r0'), S.Robot(b, X, 180, 'r1')], q, 't'))
    lo, hi = pr['R5']['value']
    assert lo == pytest.approx(out['value'], rel=1e-6) and hi == pytest.approx(lo)


def test_r5_prior_not_applicable_single_attachment():
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    s = S.limb_fk(l, P)
    q = dict(type='carry', attachments=[dict(id='a0', limb='r0/L0', type='rigid')], com=[float(s.tipx[0]), 0, float(s.tipz[0])])
    _, pr = _check_readonly(S.Case([S.Robot(b)], q, 't'))
    assert pr['R5']['applicable'] is False and pr['R5']['value'] is None


# ----------------------------------------------------------------------------------------------- R6
def test_r6_prior_w2_caster_hand_and_bounds_ce():
    # W2 + caster, no limb.  Static split: caster load N_c = -g Sx / cx, axle N_w = W - N_c; caster does not drive:
    # R6 = min(mu N_w, 2 cap).  The LP also moves load to the caster through the pull height (z = 0.10), so
    # CE = mu (W + g Sx / cx) / (1 + 0.10 mu / cx) <= R6
    spec = BaseSpec('W2', 1, 0, 0)
    b = Bd.BodySpec(spec, ())
    bp = Bd.base(spec, P)
    W, Sx, cx, mu = bp['m'] * g, bp['Sx'], bp['caster_x'], P.MU_TRACTION
    cap = S.contacts(spec, P)[0]['cap']
    hand = min(mu * (W + g * Sx / cx), 2 * cap)
    out, pr = _check_readonly(S.Case([S.Robot(b)], dict(type='traverse', rating='pk'), 't'))
    assert pr['R6']['value'] == pytest.approx(hand, rel=1e-9)
    assert out['value'] <= pr['R6']['value'] + 1e-9


def test_r6_prior_not_applicable_hold():
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    _, pr = _check_readonly(S.Case([S.Robot(b)], dict(type='hold', limb='r0/L0'), 't'))
    assert pr['R6']['applicable'] is False


# ----------------------------------------------------------------------------------------------- R9
def test_r9_prior_yaw_brace_bounds_ce():
    # yaw torque at the tool of a horizontal JLb arm on T2: the CE (friction limit surface, best rotation centre)
    # is <= the R9 closure sum mu N r about the tool tip, so the prior says 'holds'
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    out, pr = _check_readonly(S.Case([S.Robot(b)], dict(type='brace', limb='r0/L0', axis=[0, 0, 1]), 't'))
    lo, hi = pr['R9']['value']
    assert out['value'] <= lo + 1e-9 and pr['R9']['holds'] is True
    # hand: lines tf / tr, two points each, N per line from the static split
    cs = S.contacts(b.base, P); s = S.limb_fk(l, P); tx = float(s.tipx[0])
    sp = dict((c['id'], N) for c, N in priors.ground_split(S.Robot(b), P))
    fr = sum(c['mu'] * sp[c['id']] / 2 * math.hypot(c['x'] - tx, y) for c in cs for y in c['ys'])
    assert lo == pytest.approx(fr, rel=1e-12)


def test_r9_prior_pitch_brace_not_applicable():
    l = Bd.Limb(('JLb',), 'G', 'F', (0.0,))
    b = Bd.BodySpec(BaseSpec('T2', 1, 1, 1), (l,))
    _, pr = _check_readonly(S.Case([S.Robot(b)], dict(type='brace', limb='r0/L0', axis=[0, -1, 0]), 't'))
    assert pr['R9']['applicable'] is False


# ----------------------------------------------------------------------------------------------- R10
def test_r10_prior_slope_ramp_check():
    # 4WD, no limb: the CE slope angle as a unit ramp; holds iff tan(angle) <= 0.7 mu (= atan 0.63 = 32.2 deg)
    spec = BaseSpec('W4h', 1, 0, 0)
    b = Bd.BodySpec(spec, ())
    out, pr = _check_readonly(S.Case([S.Robot(b)], dict(type='slope', rating='pk'), 't'))
    assert pr['R10']['value'] == out['value']
    assert pr['R10']['holds'] == (math.tan(math.radians(out['value'])) <= 0.7 * P.MU_TRACTION + 1e-9)


def test_r10_ground_split_sums_to_weight():
    spec = BaseSpec('W4h', 1, 0, 0)
    r = S.Robot(Bd.BodySpec(spec, ()))
    bp = Bd.base(spec, P)
    sp = priors.ground_split(r, P)
    assert sum(N for _, N in sp) == pytest.approx(bp['m'] * g, rel=1e-9)
    assert sum(N * c['x'] for c, N in sp) == pytest.approx(bp['Sx'] * g, rel=1e-9, abs=1e-12)


