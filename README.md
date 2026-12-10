# forge

Planning a modular robot fleet that merges for capability and splits for parallelism.

![Replay of a forge mission](paper/fig/replay_panels.png)

A fleet of self-docking mecanum bases with lifters, an arm and grippers can latch into larger bodies for heavy,
rigid or gap-bound work and split again to work in parallel. forge simulates that fleet and provides two online
planners that decide, as tasks arrive, when to merge, when to split and which body carries what. Capability is
priced from closed-form composition rules checked against a numerical model and two physics engines, and execution
charges every dock, split and watt-hour.

On 96 new missions built from warehouse orders, disaster-response test apparatus and datasheets, both planners
deliver more of the offered mission value than an equally tuned auction on fixed bodies. The gain comes from
reshaping, not search.

## Layout

| Path | Contents |
|---|---|
| `forge/` | modules and composition rules (`cap`, `rules`, `analytic`), simulator (`sim`, `exec`), tasks and missions, planners (`plan`, `baselines`, `oracle`), generator (`gen`) |
| `tests/` | tests |
| `scripts/` | benchmarks, mission generation and analysis |
| `planning_scripts/` | early toy models and module studies |
| `results/` | final runs and the data the paper reads |
| `paper/` | paper source, figure scripts and PDF |

## Setup

Python 3.11+ with `numpy scipy pandas matplotlib mujoco ortools numba`. Optional extras: `requirements-cad.txt`
(CAD bodies) and `requirements-scout.txt` (physics-engine checks).

```sh
make test          # core tests
make dev           # development benchmark (12 seeds)
make dashboard     # results dashboard
bash paper/build.sh
```

The Makefile expects a virtualenv at `.venv/`.

## Paper

*Forged on Demand: Planning a Modular Robot Fleet to Merge for Capability and Split for Parallelism* — Liam Kenji
Bray. PDF: [`paper/main.pdf`](paper/main.pdf).
