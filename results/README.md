# Results

Check the manuscript targets against the stored tables and measurements:

```bash
python -m hyperbolic_gnn.analysis.paper_numbers --check
```

recomputes each reported value from the tables below, writes `paper_numbers.csv` (key,
recomputed value, printed value, status, location in the paper), and fails if a value differs
from the manuscript (`manuscript_values.csv`) at the printed precision. Of 316 computed
quantities, 246 have a manuscript target. The rest are supporting diagnostics, including
the direction of the Raw effect by connectivity and the excursion counts by family.

For independent inference use [the checkpoint replay](../README.md#reproduce-the-paper).
Its output is separate. Without the shuffled-magnitude weights, nine Table 7(a) entries
and the all-variant L4 ranking are not replayed. Six timings come from separate measurements.
The replay checks the other 230 targets, including the 36 training-seed checkpoints.
Skipping the cross-graph evaluation also omits Table A.2.

Field MSE is averaged across nodes and, for shallow water, state components.
A *setting* is one graph seed (42, 43,
44) with one connectivity (KNN4, KNN6); each setting value is the mean over its eight evaluation
trajectories, and the paper's mean ± std, wins and relative gains are taken over the six settings.

| File | Paper | Contents |
|---|---|---|
| `scalar_burgers/setting_metrics.csv` | Tables 5–9, 11; Figures 6–7; Section 5.3 TV ratio; Appendix A.1 | every scalar model, depth and split: final-step and average rollout MSE, shock-region MSE, overshoot, undershoot, final-step graph total variation (predicted and reference), flagged rollouts |
| `scalar_burgers/trajectory_metrics.csv` | | the same metrics for each of the 4224 rollouts |
| `scalar_burgers/stepwise_mse_l4_probe_ood.csv` | Figure 2, Appendix A.1 | MSE at steps 0–30, six core L4 models, paired snapshot CFL 0.85 and 1.2 |
| `scalar_burgers/transport_stratified_*` | Table 10 | per-setting and summary values |
| `scalar_burgers/intervention_*` | Section 5.3 | final-step MSE with no, highest-\|CFL\| and random-edge replacement, per rollout |
| `scalar_burgers/graph_mean_*` | Appendix A.1 | graph-mean drift of the 48 Geometry + \|CFL\| rollouts |
| `training_seed_robustness/run_level.csv` | Appendix A.1 | Geometry no CFL and + \|CFL\| retrained with training seeds 101, 202, 303 |
| `shallow_water/setting_metrics.csv` | Table A.1 | the seven shallow-water models at snapshot CFL 0.85 (and the probe) |
| `shallow_water/graph_mean_audit*`, `overshoot_audit.json` | Appendix A.2 | graph-mass drift and positivity; nodewise location of depth excursions |
| `solver_checks/solver_checks.json` | Appendices A.1–A.2 | nested-grid convergence, conservation and positivity of the reference solvers |
| `runtime/runtime.json` | Appendix A.3 | the wall-clock measurement reported in the paper |
| `cross_graph/` | Appendix A.4, Table A.2 | 384 rollouts of the frozen Geometry models (96 on the original graphs and 288 on unseen graphs) and their summaries |
| `data_audit.json` | | split, seed and graph checks of the released data (see `docs/DATA.md`) |

## How the tables were produced

* **Scalar rollouts.** All metrics were recomputed with `hyperbolic_gnn.analysis.collect` from
  the rollout states saved by the original experiments (30 steps, GPU), for every model and
  depth of the experiment matrix. Re-running the 36 released L4 checkpoints of the six core
  models on a CPU with the current code reproduces these rows to a relative difference below
  10<sup>-5</sup>, with identical flagged-rollout counts.
* **Shuffled-\|CFL\| controls** (`*_shuffled_abs_cfl`, Table 7(a)). These models were trained in
  a separate run whose rollout states were not kept; their rows come from that run's evaluation
  summary (column `source`) and have no shock-region value. Their checkpoints are not released.
* **Shallow water, Table 10, intervention, audits.** Recomputed with the current code from the
  released checkpoints and data (CPU).
* **Training-seed repeats and unseen graphs.** Trajectory- or run-level measurements of the
  original evaluation; the summaries are recomputed from them by the analysis code.
* **Runtime.** Hardware-specific; `runtime.json` is the original measurement (GPU learned
  update, CPU WENO). `python -m hyperbolic_gnn.analysis.runtime` repeats it on your hardware.

## Interpretation and replay scope

* **Matched physical time.** Compare step 24 at snapshot CFL 0.85 with step 17 at
  1.2 (24 × 0.85 = 17 × 1.2). The comparison requires paired trajectories and
  checks the elapsed time from the stored snapshot intervals. Each MSE uses
  its own reference field. Average over eight trajectories before computing
  each setting's relative gain.
* **Seed summaries.** For the repeat study, average the three training seeds
  within each graph setting before computing the relative reduction. The two
  connectivities share the same physical trajectories. Results by graph seed
  are descriptive comparisons, not six independent graph-seed replicates.

* **Random-edge intervention control.** The original experiment drew the random edges with a
  seed taken from Python's per-process string hash, so its draw cannot be replayed. The current
  code seeds it from the setting and trajectory: the highest-|CFL| replacement reproduces the
  reported +101.0 % and +128.2 % exactly, and the random-edge control gives +5.9 % and +6.5 %
  (originally +5.3 % and +6.4 %).
* **Solver convergence orders.** Each smooth initial field is sampled on a 256 × 256 grid
  and subsampled at coincident points. Grids evolve independently at solver CFL 0.25.
  For seeds 42–44, let E(N) be the RMS difference between N and 2N grids at common points.
  Appendix A.1 reports log₂[E(64)/E(128)] at T = 0.004 for scalar Burgers (4.1–4.6).
  Appendix A.2 uses log₂[E(32)/E(128)]/2 at T = 0.02 across all three shallow-water
  components (4.93–5.03). These rates concern smooth fields, not shocks.
* **Shallow-water flagged rollouts.** A rollout is flagged if any step is non-finite, exceeds 10
  in magnitude or has MSE above 0.05; flagged rollouts are run to step 30 and included in all
  means, as stated in the Table A.1 note.
