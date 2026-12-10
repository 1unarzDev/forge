"""Registry of the S1 rules R1-R16 (DEEP_PLAN_GEN_V2 s3) with their metadata.

R17 (time composition, which the research loop's CE evaluator used as "a multi-limb body is worth its best single
limb", i.e. min over limbs) was dropped in the 2026-12 consolidation (docs/LESSONS.md: drop R17).  The `check` /
`test` fields still name forge.rules.checks functions of the research loop, which are not carried over.

use   E evaluator term, P pruning, Pr prior, X explanation (the plan's Use column)
tier  I  = implicit in the current single-arm evaluator (forge.analytic); CE = needs the compositional evaluator
      (branch s1-ce); I/CE = both parts; EXACT = combinatorial rule on column tables
status 'prior'       physics rule: prior / annotation only (D0048: no pruning licence before held-out sim validation)
       'exact-prune' may prune, because its dominance is exact w.r.t. tasks.evaluate (scope in forge.rules.exact)
check the plan's Check column; the implemented test is named in `test`.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Tuple
from . import physics as ph, exact as ex


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    use: Tuple[str, ...]
    tier: str
    status: str
    fn: Callable
    check: str
    test: str
    note: str = ''


_R = [
    Rule('R1', 'reach composition (Minkowski sum of link annuli)', ('E', 'P', 'X'), 'I/CE', 'prior', ph.r1_reach,
         'pose_grid vs sum elem_len', 'checks.check_r1 + hand cases r1_limbs', 'CE part: ph.r1_limbs'),
    Rule('R2', 'weakest link payload, faces capped at CONN_M', ('E', 'X'), 'I', 'prior', ph.r2_weakest_link,
         'Statics.cap vs p3_examples E1/E7', 'checks.check_r2'),
    Rule('R3', 'strong joint behind a weak latch is wasted', ('P', 'Pr', 'X'), 'I', 'prior', ph.r3_effective_torque,
         'cat11 TW rule + swap test', 'checks.check_r3'),
    Rule('R4', 'proximal placement exchange (stronger joint proximal)', ('P', 'Pr', 'X'), 'I', 'prior', ph.r4_proximal,
         'pairwise swaps in library', 'checks.check_r4'),
    Rule('R5', 'two-limb / two-robot carry (beam statics; closed loop -> bounds)', ('E', 'X'), 'CE', 'prior',
         ph.r5_carry, 'hand cases', 'tests/test_rules_s1.py::test_r5_hand'),
    Rule('R6', 'traction across parallel drives F = sum min(mu N_i, thrust_i)', ('E', 'X'), 'CE', 'prior',
         ph.r6_traction, 'reduces to f3', 'hand cases + checks.check_r6_f3'),
    Rule('R7', 'stance stability margin / tip payload', ('E', 'P', 'X'), 'I/CE', 'prior', ph.r7_tip_payload,
         'mech.tip_payload', 'checks.check_r7 + hand cases r7_margin', 'CE part: ph.r7_margin'),
    Rule('R8', 'counterweight helps only when tipping binds', ('Pr', 'X'), 'I', 'prior', ph.r8_counterweight,
         'step_limit monotone', 'checks.check_r8 (ballast pairs on the reach families)'),
    Rule('R9', 'anchor / brace closure tau <= mu N r or anchor rating', ('E', 'X'), 'CE', 'prior', ph.r9_closure,
         'f6 base circle', 'hand cases + checks.check_r9_f6'),
    Rule('R10', 'elevation stacking; ramp turns a step into a slope', ('E', 'X'), 'CE', 'prior', ph.r10_ramp,
         'f5, f9', 'hand cases + checks.check_r10_f9', 'also ph.r10_stack'),
    Rule('R11', 'sag additivity', ('E', 'X'), 'I', 'prior', ph.r11_sag, 'Statics.sag', 'checks.check_r11'),
    Rule('R12', 'attachment dominance (sub-multiset no worse -> never useful)', ('P', 'X'), 'EXACT', 'exact-prune',
         ex.r12_dominated, 'brute force on library vs J', 'checks.check_instance (R12) + J extra-column test'),
    Rule('R13', 'symmetry classes (types, beam order, mirrors, rotations, identical robots)', ('P',), 'EXACT',
         'exact-prune', ex.r13_same_class, 'canon.py, dedup', 'canon key collisions + beam-order variant test'),
    Rule('R14', 'column Pareto dominance (t, bill, easier assembly)', ('P',), 'EXACT', 'exact-prune', ex.r14_pareto,
         'frontier.py vs J on all columns', 'checks.check_instance (R14 completeness + minimality, need witnesses)'),
    Rule('R15', 'team necessity (pair useful only if no single serves as fast)', ('P',), 'EXACT', 'exact-prune',
         ex.r15_pair_useful, 'enumerate pairs on MT families', 'checks.check_instance (R15 on F families)',
         'MT families do not exist before S2'),
    Rule('R16', 'shared power bus sum peak <= pack power', ('E', 'P'), 'I/CE', 'prior', ph.r16_bill,
         'mech.pack_power', 'checks.check_r16'),
]
REGISTRY = {r.id: r for r in _R}
assert len(REGISTRY) == 16
