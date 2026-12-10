"""forge.control -- label controllers of study 14 (phase 4 item 5, experiment C1; goal.md N3, criterion 6b).

A *label* is the outcome of one (task instance, body) pair under a stated controller.  Three controllers:

  scripted     the family's fixed reference controller from forge.tasks (one parameter set for every body)
  primary      the same primitive sequence with its parameters optimised per (instance, body) by CEM, every candidate
               rolled out in the simulator as the model (episodic sampling MPC over primitive parameters)
  specialist   per-body audit reference: a wider action space (speed profile, run-up, every joint free, no IK),
               more rollouts, warm-started from the primary's solution, so specialist >= primary by construction

  programs    per-family parametrised primitive programs (primary space, specialist space, the lift between them)
  search      CEM in the unit cube; deterministic for a given seed
  score       value of an outcome (the label) and the shaped search fitness
  label       label(family, params, body, mode) -> record; amortisation gap; embodiment ranking per controller
  pilot       CLI of the C1 pilot (python -m forge.control.pilot)
  audit       C2: per-family kill line primary vs specialist, sealed-family sanity (python -m forge.control.audit)

Built on forge.tasks and forge.sim public APIs only.  Simulation evidence, never hardware validation."""
from . import label as _label                           # noqa: F401  (forge.control.label is the MODULE; the function is label.label)
MODES = _label.MODES
