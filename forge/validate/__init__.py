"""forge.validate -- simulator-readiness (G1) harness. Judges the simulator independently of any planner.

  finder     threshold finder: coarse pass set + bisection + edge verification; flags non-contiguous pass sets
  audit      per-episode bookkeeping around mj_step: solver iterations and warnings, energy/work balance,
             force-injection audit (qfrc_applied / xfrc_applied outside sanctioned sources), model fingerprint
  contact    contact-force sums between geom sets; traction budget (mu N) against the measured push
  scan       static scan of the source tree for writes to applied-force arrays and to model settings
  scenes     catalogue-parametrised probe scenes built only through forge.sim's public API
  probes     the G1 probes (monotonicity, convergence, exploit probes); each returns a Result
  run        CLI: run probes, write JSON + a markdown table

The catalogue is whatever forge.analytic.params exposes (FORGE_CATALOG=v0|v1); no number of a catalogue is
written in this package: masses, radii, friction and ratings are read from the specs or the compiled model.
Everything here is simulation evidence only."""
