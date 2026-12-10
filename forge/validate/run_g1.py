"""CLI: the probe runner of forge.validate.run with the G1 add-on probes of forge.validate.probes_g1 registered.

  nice -n 15 env OMP_NUM_THREADS=2 FORGE_CATALOG=v1 python -m forge.validate.run_g1 --out DIR --exact \\
      --only tipping_mass,force_injection,settings_mutation

Same arguments, same output files, same registry (probes.PROBES / probes.ORDER) as forge.validate.run; the import
below is the only difference, and it goes away once probes.py imports probes_g1 itself."""
from . import probes_g1  # noqa: F401  (registers latch_held, latch_chain_held, tipping_mass, gen_canary, grip_force_declared)
from . import probes_edit  # noqa: F401  (registers edit_rest_teleport; SIM-D ticket T9)
from . import probes_support  # noqa: F401  (registers support_creep; SIM-D ticket T13b, D0077)
from . import probes_g1b  # noqa: F401  (round 2: latch_held_d2, recompile_continuity, assembly_teleport)
from . import probes_g1c  # noqa: F401  (cargo_ride, D0064 item 5)
from . import probes_need_a  # noqa: F401  (NEED rows 5 and 7: need_pair_*, need_latch_cycles_t1/_t2; D0097 item 4)
from . import probes_topo  # noqa: F401  (NEED rows 10, 11: topo_mate_all, topo_attach_seq; NEED_PROBES_TOPO.md)
from . import probes_need_c  # noqa: F401  (NEED-C, D0097 item 4: task_pair_<F>, xfid_<group>)
from .run import main

if __name__ == '__main__':
    raise SystemExit(main())
