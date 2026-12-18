# Courant–Friedrichs–Lewy-aware edge design for graph neural solvers of hyperbolic transport

[![arXiv: 2610.33769](https://img.shields.io/badge/arXiv-2610.33769-b31b1b.svg)](https://arxiv.org/abs/2610.33769)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#quick-start)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)

**Graph neural solvers benefit more from edge-local CFL conditioning when edge direction and length are represented separately.**

[Quick start](#quick-start) · [Results](#at-a-glance) · [Reproduce the paper](#reproduce-the-paper)

<p align="center">
  <img src="assets/gifs/shallow_water_rollout.gif" width="900" alt="Shallow water: reference depth and Geometry predictions without and with CFL magnitudes, depth error maps, and mean squared error over all three state components.">
</p>

**Coupled shallow water.** We add three edge-local |CFL| channels to the Geometry model, one per wave family.
The maps show water depth and its absolute error; the curves show mean squared error (MSE) over <i>h</i>, <i>hu</i> and <i>hv</i>.
In this [example](assets/README.md), final-step MSE falls by **57.8%** (median across 48 rollouts: 55.7%).

## At a glance

We train models with four message-passing layers at snapshot CFL 0.55 and evaluate
30-step rollouts at 0.85. Each comparison uses the no-CFL model in the same edge family as its baseline.

- **Scalar Burgers:** Final-step MSE falls by **2.8%** for Raw-edge, **10.4%** for Geometry and **14.4%** for Flux, averaging paired reductions over six graph settings.
- **Shallow water:** For Geometry, the mean final-step MSE across the six settings falls from **0.0158 to 0.00708** (**55.2%**).
- **Scalar controls:** Relative to Geometry without CFL, shuffled |CFL| reduces final-step MSE by **1.9%** and a dimension-matched noise channel by **4.6%**, compared with **10.4%** for correctly paired |CFL|.

<p align="center">
  <img src="assets/figures/results_at_a_glance.png" width="680" alt="Scalar Burgers: mean final-step MSE reductions with six settings per edge family. Raw-edge improves at KNN6 but not at KNN4.">
</p>

<details>
<summary><strong>Scalar Burgers rollout: shock formation</strong></summary>

<p align="center">
  <img src="assets/gifs/scalar_rollout.gif" width="900" alt="Scalar Burgers: reference field, Geometry predictions without and with the edge-local CFL magnitude, absolute errors and MSE over 30 steps.">
</p>

In this [KNN6 example](assets/README.md), final-step MSE falls by **10.0%**, close to the median of **9.7%** across 48 rollouts.

</details>

## The idea

<p align="center">
  <img src="assets/figures/overview.png" width="760" alt="From a point-cloud graph to edge-local transport features and a learned node update.">
</p>

For scalar Burgers, CFL<sub>ij</sub> = a<sub>ij</sub> Δt / d<sub>ij</sub> measures signed
transport over one snapshot interval in units of edge length. Its magnitude is an input
feature, not a stability constraint. We keep the encoder–processor–decoder fixed and vary
how each edge represents the local state and geometry.

| Edge family | Edge input (Table 2) | Effect of + \|CFL\| (scalar Burgers, larger-step evaluation) |
|---|---|---|
| Raw-edge | u<sub>i</sub>, u<sub>j</sub>, r<sub>ij</sub>, d<sub>ij</sub> | 2.8% lower final-step MSE (3/6 settings) |
| Geometry-organized | u<sub>i</sub>, u<sub>j</sub>, n<sub>ij</sub>, d<sub>ij</sub> | 10.4% lower (5/6), lowest mean final-step MSE |
| Flux-organized | ū<sub>ij</sub>, δu<sub>ij</sub>, n<sub>ij</sub>, d<sub>ij</sub>, a<sub>ij</sub>, s<sub>ij</sub> | 14.4% lower (6/6) |

Percentages average paired reductions over three graph seeds and two connectivities.
For Raw-edge, MSE rises by 2.4% on average at KNN4 and falls by 8.0% at KNN6.

Rollout animations: [scalar Burgers](assets/videos/scalar_burgers_rollout.mp4),
[shallow water](assets/videos/shallow_water_rollout.mp4).

## Quick start

From the repository root, use Python 3.10+ and PyTorch 2.5+. The sample checkpoints
and trajectories are included. No GPU or release download is needed for these commands.

**Security:** Use a PyTorch release with the latest security patches. Load checkpoints
and data only from trusted sources, even with `weights_only=True`. For release downloads,
[verify the SHA-256 checksums](docs/RELEASE_ASSETS.md) before use.

```bash
python -m pip install -e ".[test]"
python scripts/smoke_test.py                             # one 30-step rollout per system
python -m hyperbolic_gnn.analysis.paper_numbers --check   # check 246 values against stored results
```

Run `python -m pytest` for the test suite and `python scripts/verify_checksums.py` for
file integrity. The [reported runs](environment/) used Python 3.11, NumPy 2.4 and
PyTorch 2.10 with CUDA 12.8.

## Where the paper is in the code

| Paper | Code |
|---|---|
| Governing law, reference solver, snapshot CFL (Section 2.1–2.2, Eqs. 1–5) | `hyperbolic_gnn/generate_data.py`, `hyperbolic_gnn/weno.py` |
| Periodic point cloud and symmetrized KNN graph (Section 2.3, Eq. 6) | `generate_data.jittered_point_cloud`, `generate_data.periodic_knn` |
| Edge-local quantities and CFL (Eqs. 6–9) | `model.edge_transport` |
| Edge families and CFL channels (Table 2), shuffled controls (Eq. 10), and random-noise control (Section 3.1) | `model.edge_features` |
| Node input and update (Eqs. 11–12) | `model.EdgeLocalCFLGNN` |
| Shared encoder–processor–decoder (Section 3.2) | `hyperbolic_gnn/nn.py` |
| Training, checkpoint selection, rollout (Section 4.1) | `hyperbolic_gnn/workflow.py`, `train.py`, `evaluate.py` |
| Final-step and average MSE, shock region, overshoot and undershoot (Eqs. 13–17); flagged rollouts (Table A.1 note) | `hyperbolic_gnn/metrics.py` |
| Paired comparisons and statistics (Section 4, Appendix A.1) | `hyperbolic_gnn/analysis/statistics.py` |
| Transport-stratified analysis (Table 10) | `analysis/transport_stratified.py` |
| Evaluation-time \|CFL\| intervention (Section 5.3) | `analysis/intervention.py` |
| Shallow-water system and wave-family CFL (Appendix A.2, Eqs. A.1–A.3) | `hyperbolic_gnn/shallow_water/` |
| Solver checks, graph-mean audits, overshoot audit, wall clock, unseen graphs (Appendices A.1–A.4) | `analysis/solver_checks.py`, `graph_mean_audit.py`, `overshoot_audit.py`, `runtime.py`, `cross_graph.py` |
| Manuscript value checks | `analysis/paper_numbers.py` |

Model names follow the paper (`raw_no_cfl`, `geometry_abs_cfl`, `flux_shuffled_signed_cfl`,
…). [`docs/NAMING.md`](docs/NAMING.md) lists every model with its edge input and the identifier
used by the original experiments, which the loaders still accept.

## Reproduce the paper

**1. Check the manuscript values against the included results.**

The last [quick start](#quick-start) command aggregates the included measurements and
checks 246 targets at the precision printed in the manuscript.
See [results](results/README.md) for the inputs and definitions. This check
does not run inference. To repeat just the smooth-grid solver checks in Appendices A.1–A.2:

```bash
python -m hyperbolic_gnn.analysis.solver_checks --output-dir outputs/solver_checks
```

**2. Re-evaluate the released checkpoints.** Download the
[release assets](docs/RELEASE_ASSETS.md), then

```bash
python scripts/extract_release_assets.py --archive-dir downloads
python -m hyperbolic_gnn.analysis.data_audit --scalar-data data/scalar_burgers --shallow-water-data data/shallow_water
python scripts/reproduce_from_release.py --device cuda   # or cpu
```

The replay starts in an empty `outputs/reproduction/` (use `--output` to select a new directory).
It evaluates 264 scalar checkpoints, 36 independent training repeats and 42 shallow-water
checkpoints. It also runs the intervention, solver and cross-graph checks and writes
`results/paper_numbers.csv` beneath that directory. The four v0.2.0 archives support
230 of the 246 targets. No archived measurements fill gaps: the other 16 are marked
`not replayed`. Ten require the shuffled-magnitude controls (Table 7(a) and the ranking
over all L4 variants); six are hardware-specific timings (Appendix A.3).

**3. Train from scratch.** `scripts/run_scalar_experiments.sh` and
`scripts/run_shallow_water_experiments.sh` generate the data, train every model of the
experiment matrix and evaluate it. The scripts check completion before skipping a run.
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
For scalar Burgers the four primary splits give 144 physical trajectories, each sampled
on both connectivities (288 graph–trajectory pairs). The [data audit](docs/DATA.md)
checks split boundaries, reconstructs periodic KNN connectivity and verifies that the
snapshot-CFL sweep uses the same eight initial states per setting.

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
