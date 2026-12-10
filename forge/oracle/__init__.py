"""External optimality anchor (Service & Adams, JAAMAS 22:225-248, 2011).

  columns  the executor's own job model as a coalition-utility table: for every task and every type-count vector
           (base types x attachments) the job's core duration, items and value, from forge.exec.fleet._eval /
           _coalitions on ghost bodies (so the oracle scores exactly what the executor scores)
  sa_dp    Service-Adams type dynamic program: exact optimal coalition structure for the single-stage problem
           (every agent in at most one coalition, every coalition on one task), polynomial for a fixed number of
           types; brute force for tests
  bound    mission-level upper bound: a time-indexed, flow-coupled relaxation of the whole mission over the same
           columns, solved by CP-SAT with a proven objective bound
"""
