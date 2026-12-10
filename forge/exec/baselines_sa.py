"""Service-Adams k-bounded greedy coalition formation as a frozen-body baseline (same interface as
forge/exec/baselines.py: run() -> result dict, tuned frozen partition).

Service & Adams, "Coalition formation for task allocation: theory and algorithms", JAAMAS 22:225-248 (2011), s5.2.3,
Algorithm 5.2 (resource model; the selection rule of their O(n^{3/2} m) service-model Algorithm 5.3 is the same):
repeatedly add the coalition-task pair of greatest utility among coalitions of at most k agents, remove its agents
and task, recompute; Theorem 5.3: within a factor k + 1 of the optimal coalition structure of that single stage.

Mapping onto the executor: agents = the idle frozen bodies of a fixed partition (built at t = 0, never re-latched);
a coalition of <= k = 2 bodies is one body or an unlatched pair under a rigid item (the executor's coalition, the only
multi-body job frozen bodies can do); utility = the executor's graded value of the job (Task.value_at(t_end) x items),
exactly the objective the oracle bounds. Run at every event (arrival or completion), i.e. Algorithm 5.2 applied to
the single-stage problem of each decision epoch. Tuned: partition (same grid and budget as ssi)."""

from forge.exec.baselines import _Loop
from forge.exec.fleet import Fleet


class SAKFleet(_Loop, Fleet):
    def __init__(self, world, partition=None, k=2, seed=0, sampled=False, kit=None, order=None):
        partition = list(partition or [1] * sum(v for kk, v in world.inventory.items() if kk.startswith('B')))
        super().__init__(world, 'menu', seed, sampled, menu=partition, kit=kit, order=order)
        self.partition, self.k = partition, k

    def step(self, t):
        while True:
            idle = [b for b, s in self.bodies.items() if s.free <= t]
            open_ = self.open_tasks(t)
            if not idle or not open_:
                return
            best = None
            for tk in open_:
                for o in self.options(tk, idle, t):           # frozen bodies + unlatched pairs (rigid items)
                    if len(o.members) > self.k:
                        continue
                    if best is None or o.value > best.value:
                        best = o
            if best is None:
                return
            self.commit(best, t)
