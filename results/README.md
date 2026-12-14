# Results

Setting-level tables behind every number in the paper, and the check that recomputes them.

```bash
python -m hyperbolic_gnn.analysis.paper_numbers --check
```

recomputes each reported value from the tables below, writes `paper_numbers.csv` (key,
recomputed value, printed value, status, location in the paper), and fails if a value differs
from the manuscript (`manuscript_values.csv`) at the printed precision.

All errors are per-node MSE in normalized field units. A *setting* is one graph seed (42, 43,
44) with one connectivity (KNN4, KNN6); each setting value is the mean over its eight evaluation
trajectories, and the paper's mean ± std, wins and relative gains are taken over the six settings.

| File | Paper | Contents |
|---|---|---|
| `scalar_burgers/setting_metrics.csv` | Tables 5–9, 11; Figures 6–7; Section 5.3 TV ratio; Appendix A.1 | every scalar model, depth and split: final-step and average rollout MSE, shock-region MSE, overshoot, undershoot, final-step graph total variation (predicted and reference), flagged rollouts |
| `scalar_burgers/trajectory_metrics.csv` | | the same metrics for each of the 4224 rollouts |
| `scalar_burgers/stepwise_mse_l4_probe_ood.csv` | Figure 2 | MSE at every rollout step, six core models, L4 |
| `scalar_burgers/transport_stratified_*` | Table 10 | per-setting and summary values |
| `scalar_burgers/intervention_*` | Section 5.3 | final-step MSE with no, highest-\|CFL\| and random-edge replacement, per rollout |
| `scalar_burgers/graph_mean_*` | Appendix A.1 | graph-mean drift of the 48 Geometry + \|CFL\| rollouts |
| `training_seed_robustness/run_level.csv` | Appendix A.1 | Geometry no CFL and + \|CFL\| retrained with training seeds 101, 202, 303 |
| `shallow_water/setting_metrics.csv` | Table A.1 | the seven shallow-water models at snapshot CFL 0.85 (and the probe) |
| `shallow_water/graph_mean_audit*`, `overshoot_audit.json` | Appendix A.2 | graph-mass drift and positivity; nodewise location of depth excursions |
| `solver_checks/solver_checks.json` | Appendices A.1–A.2 | nested-grid convergence, conservation and positivity of the reference solvers |
| `runtime/runtime.json` | Appendix A.3 | the wall-clock measurement reported in the paper |
| `cross_graph/` | Appendix A.4, Table A.2 | 384 rollouts of the frozen Geometry models on unseen graphs, and their summaries |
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

## Notes on three reported items

* **Random-edge intervention control.** The original experiment drew the random edges with a
  seed taken from Python's per-process string hash, so its draw cannot be replayed. The current
  code seeds it from the setting and trajectory: the highest-|CFL| replacement reproduces the
  reported +101.0 % and +128.2 % exactly, and the random-edge control gives +5.9 % and +6.5 %
  (originally +5.3 % and +6.4 %).
* **Solver convergence orders.** The script behind the convergence orders quoted in Appendix A.1
  (4.3–4.9) and A.2 (about fifth order) was not preserved. `solver_checks.json` is a documented
  nested-grid re-check (grids refined by a factor of three and compared at coinciding points;
  smooth initial states; three seeds). It gives observed orders of 4.8–4.9 for the shallow-water
  solver (L1 and L2 norms), consistent with the paper, and 4.1–4.7 for the scalar solver, which
  overlaps but does not match the printed 4.3–4.9; `paper_numbers --check` lists this difference.
* **Shallow-water flagged rollouts.** A rollout is flagged if any step is non-finite, exceeds 10
  in magnitude or has MSE above 0.05; flagged rollouts are run to step 30 and included in all
  means, as stated in the Table A.1 note.
