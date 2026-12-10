"""forge.tasks -- the task families of study 14 in simulation (phase 4 item 4, experiment TK1).

Spec: docs/experiments/T0/task_catalog_draft.md as amended by D0020, D0021, D0023, D0024, D0025.

  splits      sealed-split metadata; the gate in front of every held-out region; the access log
  guards      success guards as Episode hooks: G1 operability, G6 force alarms, crush, motion limits, G5 audit, G3 settle
  core        Task (instance x body in an enforcing Episode), run / Stop, evaluate -> outcome dict
  registry    Family records; registry.get('F3'); reference feasible / must-fail pairs per family
  bodies      reference bodies by name ('B4+blade', 'B2c', 'B4+top:JH16-B300-JLb-grip', ...)
  rig         scripted-control helpers; the one speed policy (crawl at edges) of D0023
  f01..f13    one module per family: ranges, parametrised scene builder, success test, family guards, controllers
  flips       parameter sweeps across an embodiment flip (forge.validate.finder) against the analytic rule
  run         CLI: reference pairs, flips, renders -> docs/experiments/TK1

Built on forge.sim's public API and forge.sim.episode.Episode only.  Everything here is simulation evidence; nothing
is hardware validation.  Reference controllers show solvability only; label controllers are a later item."""
from . import splits, registry                                   # noqa: F401
from .splits import instance, heldout_instance, SealedError      # noqa: F401
from .core import evaluate, brief                                # noqa: F401
