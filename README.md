# Courant–Friedrichs–Lewy-aware edge design for graph neural solvers of hyperbolic transport

Code, data and results for the paper **“Courant–Friedrichs–Lewy-aware edge design for graph
neural solvers of hyperbolic transport”**
([arXiv:2610.33769](https://arxiv.org/abs/2610.33769)).

A graph neural solver that takes a large time step has to know how far information travels
along each edge in one update. The paper makes this scale explicit as an **edge-local CFL
number**, CFL<sub>ij</sub> = a<sub>ij</sub> Δt / d<sub>ij</sub>, and asks when a network can use
it. The answer depends on the edge representation, not on the number of edge features: CFL
conditioning helps when the edge input exposes the direction and length of the interaction
that the CFL value measures, and each value stays attached to its own directed edge.

All models share one encoder–processor–decoder and differ only in the edge input:

| Edge family | Edge input (Table 2) | Effect of + \|CFL\| (scalar Burgers, larger-step evaluation) |
|---|---|---|
| Raw-edge | u<sub>i</sub>, u<sub>j</sub>, r<sub>ij</sub>, d<sub>ij</sub> | 2.8 % lower final-step MSE (3/6 settings) |
| Geometry-organized | u<sub>i</sub>, u<sub>j</sub>, n<sub>ij</sub>, d<sub>ij</sub> | 10.4 % lower (5/6), lowest absolute error |
| Flux-organized | ū<sub>ij</sub>, δu<sub>ij</sub>, n<sub>ij</sub>, d<sub>ij</sub>, a<sub>ij</sub>, s<sub>ij</sub> | 14.4 % lower (6/6) |

![Overview](assets/figures/overview.png)

Rollout animations: [scalar Burgers](assets/videos/scalar_burgers_rollout.mp4),
[shallow water](assets/videos/shallow_water_rollout.mp4).

## Install

Python 3.10 or later with PyTorch. The reported runs used Python 3.11, NumPy 2.4 and
PyTorch 2.10 with CUDA 12.8 (`environment/`). Install the PyTorch build for your machine,
then:

```bash
python -m pip install -e ".[test]"
python scripts/smoke_test.py          # loads the packaged sample weights and runs 30-step rollouts
python -m pytest                      # checks the paper's definitions (Table 2, Eqs. 6-17, splits)
```

## Where the paper is in the code

| Paper | Code |
|---|---|
| Governing law, reference solver, snapshot CFL (Section 2.1–2.2, Eqs. 1–5) | `hyperbolic_gnn/generate_data.py`, `hyperbolic_gnn/weno.py` |
| Periodic point cloud and symmetrized KNN graph (Section 2.3, Eq. 6) | `generate_data.jittered_point_cloud`, `generate_data.periodic_knn` |
| Edge-local quantities and CFL (Eqs. 6–9) | `model.edge_transport` |
| Edge families and CFL channels, shuffled and noise controls (Table 2, Eq. 10) | `model.edge_features` |
| Node input and update (Eqs. 11–12) | `model.EdgeLocalCFLGNN` |
| Shared encoder–processor–decoder (Section 3.2) | `hyperbolic_gnn/nn.py` |
| Training, checkpoint selection, rollout (Section 4.1) | `hyperbolic_gnn/workflow.py`, `train.py`, `evaluate.py` |
| Metrics: final-step and average MSE, shock region, overshoot and undershoot, flagged rollouts (Eqs. 13–17) | `hyperbolic_gnn/metrics.py` |
| Paired comparisons and statistics (Section 4, Appendix A.1) | `hyperbolic_gnn/analysis/statistics.py` |
| Transport-stratified analysis (Table 10) | `analysis/transport_stratified.py` |
| Evaluation-time \|CFL\| intervention (Section 5.3) | `analysis/intervention.py` |
| Shallow-water system and wave-family CFL (Appendix A.2, Eqs. A.1–A.3) | `hyperbolic_gnn/shallow_water/` |
| Solver checks, graph-mean audits, overshoot audit, wall clock, unseen graphs (Appendices A.1–A.4) | `analysis/solver_checks.py`, `graph_mean_audit.py`, `overshoot_audit.py`, `runtime.py`, `cross_graph.py` |
| Every reported number | `analysis/paper_numbers.py` |

Model names follow the paper (`raw_no_cfl`, `geometry_abs_cfl`, `flux_shuffled_signed_cfl`,
…). [`docs/NAMING.md`](docs/NAMING.md) lists every model with its edge input and the identifier
used by the original experiments, which the loaders still accept.

## Reproduce the paper

**1. Check every reported number against the released tables (seconds).**

```bash
python -m hyperbolic_gnn.analysis.paper_numbers --check
```

This recomputes every table entry and in-text number (288 values) from the setting-level
tables in `results/`, writes them to `results/paper_numbers.csv`, and compares them with the
223 values printed in the manuscript (`results/manuscript_values.csv`): 221 agree at the printed
precision, and the remaining two, the convergence orders of the scalar reference solver, are
explained in [`results/README.md`](results/README.md), which also says where each table comes from.

**2. Re-evaluate the released checkpoints.** Download the
[release assets](docs/RELEASE_ASSETS.md), then

```bash
python scripts/extract_release_assets.py --archive-dir downloads
python scripts/reproduce_from_release.py --device cuda   # or cpu
```

This reruns all larger-step rollouts of the released checkpoints, rebuilds the setting tables,
Table 10, the intervention, Table A.1 and the appendix audits under `outputs/`, and checks
them against the manuscript in the same way.

**3. Rerun everything.** `scripts/run_scalar_experiments.sh` and
`scripts/run_shallow_water_experiments.sh` generate the data, train every model of the
experiment matrix (Table 3) and evaluate it. Each script skips work that already exists.
Single commands:

```bash
python -m hyperbolic_gnn.generate_data --output-root generated_data/seed42/data_scalar_knn4 --seed 42 --knn 4
python -m hyperbolic_gnn.train --data-dir generated_data/seed42/data_scalar_knn4 \
    --output-dir runs/scalar_burgers/seed42/scalar_knn4/geometry_abs_cfl_L4 --model geometry_abs_cfl --seed 42
python -m hyperbolic_gnn.evaluate --data-dir generated_data/seed42/data_scalar_knn4 --splits probe,probe_ood \
    --checkpoint runs/scalar_burgers/seed42/scalar_knn4/geometry_abs_cfl_L4/best.pt
```

Training minimizes the one-step MSE with AdamW (learning rate 10<sup>-3</sup>, weight decay
10<sup>-5</sup>, gradient clipping 1, 120 epochs) and keeps the checkpoint with the lowest
validation one-step MSE plus validation 8-step rollout MSE. Evaluation is a 30-step
autoregressive rollout. Retraining on another GPU can give slightly different weights.

## Data

Each of the six graph settings (graph seeds 42, 43, 44 × KNN4, KNN6) has 28 training,
4 validation, 8 in-distribution probe and 8 larger-step evaluation trajectories. The split is
by trajectory: every trajectory has its own initial-condition seed, the evaluation
trajectories use a larger snapshot CFL (0.85, and 1.0 and 1.2 for Table 11), only the training
and validation splits are read during training, and no normalization statistics exist.
`python -m hyperbolic_gnn.analysis.data_audit` checks this on any data tree;
[`docs/DATA.md`](docs/DATA.md) describes the data and the audit result.

## Repository map

```text
hyperbolic_gnn/                 models, data generation, training, evaluation, metrics
hyperbolic_gnn/shallow_water/   coupled shallow-water extension (Appendix A.2)
hyperbolic_gnn/analysis/        analyses behind every table, and the number check
configs/                        experiment settings; cross-graph protocol
scripts/                        smoke test, experiment matrices, release reproduction
results/                        setting-level result tables and the recomputed numbers
data/samples/, checkpoints/samples/   one trajectory and one checkpoint per system
docs/                           names, data, release assets
tests/                          checks of the paper's definitions
```

## Citation and license

Please cite the paper (metadata in [`CITATION.cff`](CITATION.cff)). The code is released under
the [MIT License](LICENSE).
