"""forge.analytic -- quasi-static analytic tier over the module catalogue (study 14, gate G0.5).

Catalogue version: FORGE_CATALOG=v0 (P3, default) or v1 (forge/spec/catalog_v1.py), read once at import by params.
Modules: params (catalogue + inventories), arm (planar chain kinematics/statics), base, mech (elementary rules),
frontier (column skylines), alloc (MIP / DP / greedy; column values via alloc.column_value), alloc_v2 (CP-SAT
realizable planner), assembly, spectrum, plans, p3_examples (P3 thresholds, v0) and v1_examples (thresholds re-derived
on v1).  The research loop's library (body enumeration), tasks (11 families, PEN value) and campaign_v2 are
quarantined and not part of this package.
Everything is exploratory analytic evidence: nothing here is simulation or hardware validation."""
