"""CRANE-AC on the GPU (NVIDIA Warp).

warp_step.GpuBatch: the full step (fk, CRBA + RNEA, contacts incl. gap edges, rolling resistance and box-box clipping,
joint actuators incl. the DC gearmotor line, limits, linearly-implicit Newton passes with the limiter and the force-law
check, contact report, integration), one thread per env, nstep steps per launch, over the CPU kernel's padded model
table (envs pick distinct assemblies through midx), float32 for speed or float64 for checks.  Merge / split between
launches: GpuBatch.recompile(_many), as engine.Batch.recompile.  float64 matches the CPU kernel to ~1e-11 over 1000
steps (tests/crane_ac).  warp_dyn.WarpDynamics: the dynamics terms alone (M, C), float64.
"""
