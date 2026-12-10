"""Compositional evaluator (CE) of multi-limb modular bodies -- analytic tier v2 (no simulated result).

DEEP_PLAN_GEN_V2 s3: BodySpec -> core + supports + limbs; every limb is scored with the existing arm.Statics at its
port; limbs and supports are combined by the rules R5 (two-limb / two-robot carry), R6 (traction), R7 (stance /
tip payload), R9 (anchor / brace closure), R10 (elevation, ramp), R16 (power bus).  R17 is dropped (see
forge.rules.registry).

  forge.ce.body       BodySpec / Limb / Team, ports, base contacts and masses, R16 power bus, validity
  forge.ce.rules      the combining rules as standalone closed-form functions (hand-checkable, layer 3)
  forge.ce.statics    planar composition LP behind the S1LP queries hold / carry / brace / traverse / slope
  forge.ce.priors     closed-form rule annotations next to the statics answer
(evaluator, export and reduction were built on the quarantined forge.analytic.library / tasks and are not carried.)

Nothing here may prune (D0048): until a family-scoped sim tag exists every CE output is labelled TIER."""
TIER = 'analytic tier v2'
VERSION = 'ce-v2.0'
