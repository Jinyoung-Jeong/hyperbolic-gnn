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

Each example uses fixed field and error scales across both models and all
31 states. The triangular tip on the error color scale marks the 99.5th percentile
of absolute nodal errors pooled over both models and all states (0.508 for
scalar u and 0.561 for water depth h, rounded). Larger errors share the top
color. The MSE curves use the original values without clipping.

The maps interpolate colors between graph nodes. The GIFs and 1080p videos
show the same 31 states without interpolation between time steps.

## Figures and videos

- `figures/overview.png`: project overview image.
- [Scalar results](figures/results_at_a_glance.png): each marker is a paired reduction
  in final-step MSE for one graph setting, computed from the
  [setting means](../results/scalar_burgers/setting_metrics.csv). Bars average
  the six reductions within each edge family.
- [Scalar Burgers (MP4)](videos/scalar_burgers_rollout.mp4): scalar field, absolute errors and MSE.
- [Shallow water (MP4)](videos/shallow_water_rollout.mp4): water depth, absolute depth errors and three-component MSE.
