"""S1 rules (forge.rules): hand-statics cases (three per CE rule, derived in the docstrings) and the exact dominance
rules.  The library-level checks (forge.rules.checks) were built on the quarantined forge.analytic.library and are not
carried over."""
import math
import numpy as np
import pytest
from forge.rules import REGISTRY, physics as ph, exact as ex

A = pytest.approx


def test_registry():
    assert len(REGISTRY) == 16 and list(REGISTRY) == [f'R{i}' for i in range(1, 17)]     # R17 dropped
    for r in REGISTRY.values():
        assert set(r.use) <= {'E', 'P', 'Pr', 'X'} and r.tier in ('I', 'CE', 'I/CE', 'EXACT')
        assert r.status == ('exact-prune' if r.id in ('R12', 'R13', 'R14', 'R15') else 'prior')
    assert {k for k, r in REGISTRY.items() if r.tier == 'CE'} == {'R5', 'R6', 'R9', 'R10'}


# ------------------------------------------------------------------------------------------- R1 (CE part: limbs)
def test_r1_hand():
    """(a) links 0.30 + 0.20: annulus [0.30 - 0.20, 0.50] = [0.10, 0.50]; a target 0.05 m away is in the hole, 0.45 m
    is reachable.
    (b) two limbs: A on the port (0,0,0) as (a), B on (0,0,0.2) one rigid 0.40 link (sphere r = 0.40).  Target
    (0,0,0.6): A at 0.6 > 0.5 fails, B at exactly 0.40 reaches -> True through limb 1.
    (c) serial composition (a limb on a limb's end): links 0.30, 0.20, 0.15 and a prismatic 0.20..0.30 m:
    longest sum 0.95; the hole is max(0.30 - 0.65, 0.20 - 0.75, ...) < 0 -> [0, 0.95]: 0.96 fails, 0.90 reaches."""
    assert ph.annulus([0.30, 0.20]) == A((0.10, 0.50))
    assert not ph.r1_limbs([((0, 0, 0), [0.30, 0.20])], (0.05, 0, 0))[0]
    assert ph.r1_limbs([((0, 0, 0), [0.30, 0.20])], (0.45, 0, 0))[0]
    ok, why = ph.r1_limbs([((0, 0, 0), [0.30, 0.20]), ((0, 0, 0.2), [0.40])], (0, 0, 0.6))
    assert ok and why.startswith('limb 1')
    segs = [0.30, 0.20, 0.15, (0.20, 0.30)]
    assert ph.annulus(segs) == A((0.0, 0.95))
    assert not ph.r1_limbs([((0, 0, 0), segs)], (0.96, 0, 0))[0] and ph.r1_limbs([((0, 0, 0), segs)], (0.90, 0, 0))[0]


def test_r1_arm_segments():
    """JH16 + B300 + gripper on the front port: port -> axis JH_HALF, axis -> tool point JH_HALF + 0.3 + 0.135."""
    from forge.analytic.params import P3
    s = ph.arm_segments(('JH16', 'B300'), 'G', P3)
    assert s[0] == A((P3.JH_HALF, P3.JH_HALF)) and s[1] == A((P3.JH_HALF + 0.3 + 0.135,) * 2)
    lo, hi = ph.annulus(ph.arm_segments(('LIN',), 'NONE', P3))
    assert (lo, hi) == A((P3.LIN_LEN, P3.LIN_LEN + P3.LIN_STROKE))


# ------------------------------------------------------------------------------------------- R2-R4, R8, R11
def test_r2_r3_r4_r8_r11_formulas():
    """R2: face (25-5)/0.5 = 40 N, joint (38-6)/0.45 = 71.1 N, rod 8/0.1 = 80 N -> 40 N, face binds.
    R3: JH16 38 N m behind two 25 N m latches -> 25 effective, 13 wasted; JH9 21.375 -> nothing wasted.
    R4: strong 38 / weak 10.6 N m, levers 0.6 / 0.3 m: strong proximal min(63.3, 35.3) = 35.3 N, weak proximal
        min(17.7, 126.7) = 17.7 N -> holds.
    R8: base 5 kg at x = 0, edge 0.1, 2 kg at 0.6: overturning 2 * 0.5 - 5 * 0.1 = 0.5 kg m -> 0.5 / 0.3 = 1.667 kg
        at x = -0.2; 0.5 kg load: 0.25 - 0.5 < 0 -> tipping does not bind, 0 kg.
    R11: |10|/1500 * 0.5 + |-5|/1500 * 0.2 = 3.333 + 0.667 = 4.000 mm."""
    v, why = ph.r2_weakest_link([(25, 5, 0.5, 'face'), (38, 6, 0.45, 'joint'), (8, 0, 0.1, 'rod')])
    assert v == A(40.0) and 'face' in why
    assert ph.r2_weakest_link([(25, 30, 0.5, 'face')])[0] == 0.0
    assert ph.r3_effective_torque(38.0, [25.0, 25.0])[0] == 25.0 and ph.r3_effective_torque(21.375, [25.0])[0] == 21.375
    ok, (sp, wp) = ph.r4_proximal(38.0, 10.6, 0.6, 0.3)
    assert ok and sp == A(10.6 / 0.3) and wp == A(10.6 / 0.6)
    assert ph.r8_counterweight([(5.0, 0.0)], 0.1, 0.6, 2.0, -0.2)[0] == A(0.5 / 0.3)
    assert ph.r8_counterweight([(5.0, 0.0)], 0.1, 0.6, 0.5, -0.2)[0] == 0.0
    assert ph.r11_sag([10.0, -5.0], [0.5, 0.2], 1500.0)[0] == A(0.004)


# ------------------------------------------------------------------------------------------- R5 (CE)
def test_r5_hand():
    """Beam statics, supports at 0 and 1 m, capacities 20 N each.
    (a) load at 0.5: R_a = R_b = W/2 <= 20 -> W = 40 N.
    (b) load at 0.25: R_a = 0.75 W <= 20 -> W <= 26.667; R_b = 0.25 W <= 20 -> W <= 80 -> 26.667 N (support a binds).
    (c) (b) with both grips rigid (closed loop, indeterminate): bounds [26.667 (pinned), 40 (sum of capacities)].
    Outside the span (x = 1.2) a pinned support would have to pull down: 0."""
    assert ph.r5_carry(0, 1, 0.5, 20, 20)[0] == A((40.0, 40.0))
    assert ph.r5_carry(0, 1, 0.25, 20, 20)[0] == A((80 / 3, 80 / 3))
    (lo, hi), why = ph.r5_carry(0, 1, 0.25, 20, 20, rigid=True)
    assert (lo, hi) == A((80 / 3, 40.0)) and 'indeterminate' in why
    assert ph.r5_carry(0, 1, 1.2, 20, 20)[0] == (0.0, 0.0)


# ------------------------------------------------------------------------------------------- R6 (CE)
def test_r6_hand():
    """(a) one drive mu 0.6, N 50 N, thrust 20 N: min(30, 20) = 20 N (motor-limited).
    (b) plus a second drive mu 0.6, N 30, thrust 40: min(18, 40) = 18 -> 38 N (one motor-, one friction-limited).
    (c) reduction to f3 (one drive carries the whole weight): 5 kg body, mu 0.9, thrust 60 N: min(44.145, 60) =
        44.145 N; pushing 10 kg at mu_obj 0.4 needs 39.24 N (feasible), 12 kg needs 47.09 N (infeasible)."""
    assert ph.r6_traction([(0.6, 50, 20)])[0] == A(20.0)
    assert ph.r6_traction([(0.6, 50, 20), (0.6, 30, 40)])[0] == A(38.0)
    F = ph.r6_traction([(0.9, 5 * 9.81, 60)])[0]
    assert F == A(44.145) and 0.4 * 10 * 9.81 <= F < 0.4 * 12 * 9.81


# ------------------------------------------------------------------------------------------- R7 (I/CE)
def test_r7_hand():
    """(a) tip payload: 5 kg at x = 0, edge 0.1, load at 0.6: 5 * 0.1 / 0.5 = 1.0 kg (mech.tip_payload agrees).
    (b) unit-square support, CoM (0.9, 0.5): nearest edge x = 1 -> margin 0.1 m; CoM (1.2, 0.5) -> -0.2 (tips).
    (c) two robots, footprints [0, 0.2] x [0, 0.2] and [1.0, 1.2] x [0, 0.2], rigidly joined: support polygon =
        hull = [0, 1.2] x [0, 0.2]; joint CoM (0.6, 0.1) -> margin 0.1 m (the narrow side binds), although the CoM is
        over neither footprint."""
    from forge.analytic import mech
    assert ph.r7_tip_payload([(5.0, 0.0)], 0.1, 0.6)[0] == A(1.0) == mech.tip_payload([(5.0, 0.0)], 0.1, 0.6)
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert ph.r7_margin((0.9, 0.5), sq)[0] == A(0.1) and ph.r7_margin((1.2, 0.5), sq)[0] == A(-0.2)
    two = [(0, 0), (0.2, 0), (0.2, 0.2), (0, 0.2), (1.0, 0), (1.2, 0), (1.2, 0.2), (1.0, 0.2)]
    assert ph.r7_margin((0.6, 0.1), two)[0] == A(0.1)


# ------------------------------------------------------------------------------------------- R9 (CE)
def test_r9_hand():
    """(a) friction only, mu 0.6, N 50 N, r 0.1 m: 3 N m; tau 2.5 closes.
    (b) anchor only, rated 25 N m: tau 5 closes.
    (c) friction 3 + anchor 4 N m together: indeterminate split, bounds [max 4, sum 7]: tau 5 undecided (None),
        tau 8 fails, tau 3.5 closes."""
    assert ph.r9_closure(2.5, [(0.6, 50, 0.1)])[:2] == (True, A((3.0, 3.0)))
    assert ph.r9_closure(5.0, (), [25.0])[:2] == (True, (25.0, 25.0))
    assert ph.r9_closure(5.0, [(0.6, 50, 0.1)], [4.0])[:2] == (None, A((4.0, 7.0)))
    assert ph.r9_closure(8.0, [(0.6, 50, 0.1)], [4.0])[0] is False
    assert ph.r9_closure(3.5, [(0.6, 50, 0.1)], [4.0])[0] is True


# ------------------------------------------------------------------------------------------- R10 (CE)
def test_r10_hand():
    """(a) 0.10 m step, 0.30 m ramp: slope asin(1/3) = 19.47 deg, tan 0.354 <= 0.7 * 0.9 = 0.63 -> climbs.
    (b) 0.20 m step: asin(2/3) = 41.8 deg, tan 0.894 > 0.63 -> does not (f9's threshold is
        0.30 sin(atan 0.63) = 0.160 m).
    (c) stacking: platforms 0.20 + 0.10 m and a tool 0.85 m above its own platform -> 1.15 m."""
    assert ph.r10_ramp(0.10, 0.30, 0.9)[0] and not ph.r10_ramp(0.20, 0.30, 0.9)[0]
    h = 0.30 * math.sin(math.atan(0.63))
    assert ph.r10_ramp(h - 1e-6, 0.30, 0.9)[0] and not ph.r10_ramp(h + 1e-6, 0.30, 0.9)[0]
    assert ph.r10_stack([0.20, 0.10], 0.85)[0] == A(1.15)


# ------------------------------------------------------------------------------------------- R16 (I/CE)
def test_r16_hand():
    """(a) P3 E10: core 15 + 2 JH 216 + 2 JL 80 + 4 wheels 120 = 431 W > one E pack (384 W) -> fails.
    (b) the same on an E + P pack (384 + PACK_P_W) -> holds.
    (c) multi-limb core: limbs add: two limbs of one JH each on 2 wheels: 15 + 216 + 60 = 291 W <= 384 holds; a third
        such limb: 399 W > 384 fails."""
    from forge.analytic.params import P3
    assert not ph.r16_power(nJH=2, nJL=2, nW=4, nE=1, P=P3)[0]
    assert ph.r16_power(nJH=2, nJL=2, nW=4, nE=1, nP=1, P=P3)[0]
    assert ph.r16_power(nJH=2, nW=2, nE=1, P=P3)[0] and not ph.r16_power(nJH=3, nW=2, nE=1, P=P3)[0]


# ------------------------------------------------------------------------------------------- R12-R15
def test_exact_rules_small():
    """R12: A = {core, wheel x2} at 30 s is a sub-multiset of B = A + gripper at 31 s -> B never useful.
    R13: B300-B200 run -> the excluded ascending order is B200-B300.
    R14: columns (t, bill): (10, [1,1]), (12, [1,0]), (11, [1,1]) dominated by the first, (10, [1,1]) duplicate
        of the first (one copy survives) -> keep [T, T, F, F].
    R15: singles (10 s, [1,0]), (20 s, [0,1]); pair (10 s, [1,1]) -> the first single is within the bill and as fast:
        pruned; a cooperative pair at 8 s is kept."""
    assert ex.r12_dominated(31, [1, 2, 1], 30, [1, 2, 0])[0]
    assert not ex.r12_dominated(29, [1, 2, 1], 30, [1, 2, 0])[0]
    assert ex.r13_beam_variants(('JH16', 'B300', 'B200')) == [('JH16', 'B200', 'B300')]
    assert ex.r13_beam_variants(('JH16', 'B300')) == []
    keep = ex.r14_pareto(np.array([[1, 1], [1, 0], [1, 1], [1, 1]]), np.array([10, 12, 11, 10]))
    assert keep.tolist() == [True, True, False, False]
    assert not ex.r15_pair_useful(10, [1, 1], [10, 20], [[1, 0], [0, 1]])[0]
    assert ex.r15_pair_useful(8, [1, 1], [10, 20], [[1, 0], [0, 1]])[0]
    assert ex.r15_prune_pairs(dict(t=np.array([10., 20.]), bill=np.array([[1, 0], [0, 1]]))) == (1, 1)


def test_need_order():
    """alloc_v2 need codes: NONE is easiest, HELP hardest; PROP and RAIL are incomparable; EITHER <= PROP, RAIL <= BOTH;
    a higher lift level is harder for anything that a helper may realize."""
    NONE, PROP, RAIL, EITHER, BOTH, HELP = range(6)
    le = lambda a, b: ex.need_le(a, 0, b, 0)
    assert le(NONE, HELP) and not le(HELP, NONE)
    assert le(EITHER, PROP) and le(PROP, BOTH) and le(RAIL, BOTH) and le(BOTH, HELP)
    assert not le(PROP, RAIL) and not le(RAIL, PROP) and not le(PROP, EITHER)
    assert ex.need_le(HELP, 0, HELP, 1) and not ex.need_le(HELP, 1, HELP, 0)


def test_aa_keep_condition():
    """AAContext (6): a lower-bill witness cannot replace c if another task's column could hand c a part (T_DETACH)."""
    from types import SimpleNamespace
    from forge.analytic.params import TYPES, TI
    from forge.rules.exact import AAContext
    nb = len(TYPES); arm = next(i for i, t in enumerate(TYPES) if t != 'core')

    def col(bills):
        b = np.array(bills, int); return dict(bill=b, t=np.array([5.0, 4.0][:len(b)]), a=np.arange(1, len(b) + 1), b=np.zeros(len(b), int))
    one = np.zeros(nb, int); one[TI['core']] = 1
    c = one.copy(); c[arm] = 2; w = one.copy(); w[arm] = 1
    asm = SimpleNamespace(L=SimpleNamespace(bbill=np.zeros((1, nb), int)),
                          first=lambda T: (np.zeros(len(T['t']), int), np.zeros(len(T['t']), int)),
                          strip=lambda T: [None] * len(T['t']), helper_level=lambda T: np.zeros(len(T['t']), int),
                          need=lambda a, b: (0, 0))
    x = one.copy(); x[arm] = 2
    ctx = AAContext(asm, [col([c, w]), col([x])])
    assert ctx.why_not(0, 0, 1) == 'keep'
    ctx = AAContext(asm, [col([c, w]), col([one])])          # no other column carries that part: dominance holds
    assert ctx.why_not(0, 0, 1) is None
