"""Cross-entropy search in the unit cube [0, 1]^n.  Deterministic for a given seed; every evaluation is kept.

Generation 0 = the given start points (default / warm start) + half of the rest drawn around the first start point
(sigma0) + the other half uniform, so a poor default does not decide where the search looks.  Later generations are
drawn from the diagonal Gaussian of the elites.  Elitist: the best point ever evaluated is returned."""
from __future__ import annotations
import numpy as np


def cem(f, n, budget, *, starts=(), pop=4, elite=2, sigma0=0.25, sigma_min=0.03, seed=0):
    """Maximise f(u) -> (fitness, payload) over u in [0, 1]^n with exactly `budget` evaluations.
    Returns dict(best=(fit, u, payload), evals=[(fit, u, payload)])."""
    rng = np.random.default_rng(seed)
    evals = []

    def ev(u):
        u = np.clip(np.asarray(u, float), 0.0, 1.0)
        fit, payload = f(u)
        evals.append((float(fit), u, payload))

    first = [np.asarray(s, float) for s in starts][:budget]
    centre = first[0] if first else np.full(n, 0.5)
    n0 = max(len(first), min(budget, max(pop, len(first))))
    for s in first:
        ev(s)
    k = 0
    while len(evals) < n0:
        ev(centre + sigma0 * rng.standard_normal(n) if k % 2 == 0 else rng.random(n))
        k += 1
    while len(evals) < budget:
        top = sorted(evals, key=lambda e: -e[0])[:elite]
        U = np.array([e[1] for e in top])
        mu, sd = U.mean(0), np.maximum(U.std(0), sigma_min)
        for _ in range(min(pop, budget - len(evals))):
            ev(mu + sd * rng.standard_normal(n))
    return dict(best=max(evals, key=lambda e: e[0]), evals=evals)
