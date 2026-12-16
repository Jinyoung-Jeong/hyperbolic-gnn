# Media assets

## Rollout examples

The README animations compare Geometry without CFL and Geometry + |CFL| on the
same evaluation trajectory. Each shows the initial state and 30 predictions at
snapshot CFL 0.85 after training at 0.55. The percentage in the final frame
compares that example's final-step MSE with its no-CFL baseline, rounded to a
whole percent. It is not the reduction for the full benchmark.

| Animation | Graph seed | Connectivity | Trajectory | Final-step MSE reduction | Median of 48 rollouts |
|---|---|---|---|---:|---:|
| [Shallow water](gifs/shallow_water_rollout.gif) | 44 | KNN6 | `traj_007` | 57.8% | 55.7% |
| [Scalar Burgers](gifs/scalar_rollout.gif) | 42 | KNN6 | `ScalarBurgers_traj045` | 10.0% | 9.7% |

Both examples are near their respective medians. For each system, pair the
depth-4 `geometry_no_cfl` and `geometry_abs_cfl` rows by seed, connectivity and
trajectory in the [shallow-water](../results/shallow_water/trajectory_metrics.csv)
(`ood_cfl_085`) or [scalar](../results/scalar_burgers/trajectory_metrics.csv)
(`probe_ood`) results. The shallow-water maps show depth, but the MSE includes
depth and both momentum components.

## Figures and videos

- `figures/overview.png`: project overview image.
- [Scalar results](figures/results_at_a_glance.png): each marker is a paired reduction
  in final-step MSE for one graph setting, computed from the
  [setting means](../results/scalar_burgers/setting_metrics.csv). Bars average
  the six reductions within each edge family.
- `videos/scalar_burgers_rollout.mp4`: scalar Burgers rollout comparison.
- `videos/shallow_water_rollout.mp4`: shock-dominated shallow-water rollout comparison.
