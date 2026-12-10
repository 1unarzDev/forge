"""forge.sim -- prototype multibody tier (study 14, phase 3 / S0).

One module-spec source (`spec.catalog`, built from forge.analytic.params) compiles to MJCF (`compile.build`).
Topology changes go through the morphology graph (`morph.Morph`) and `topology.transfer`; connector wrenches and
the break rule live in `connector`; terrain and mechanisms in `env`; headless PNGs in `render`.
Everything here is simulation evidence only; nothing is hardware validation."""
