# Data

The [release archives](RELEASE_ASSETS.md) contain trajectories for both systems.
The audit checks the contents of the files; it is not a regeneration of every reference trajectory.

## Scalar Burgers (Section 2)

* PDE: u<sub>t</sub> + ∇·f(u) = 0 with f(u) = (u²/2)(1, α), α = 0.5, on the periodic unit square.
* Initial condition (Eq. 3): ten random Fourier modes with wavenumbers up to 5, normalized to
  unit standard deviation, drawn from the trajectory's own seed.
* Reference solver: WENO5 with Lax–Friedrichs flux splitting and SSP-RK3 on a 128 × 128 grid at
  solver CFL 0.25 (Eq. 5); 64 snapshots spaced by the snapshot interval Δt of Eq. (4).
* Graph: 1024 nodes on a jittered 32 × 32 lattice (each coordinate moved by up to 0.35 lattice
  spacings, graph seed 42, 43 or 44) with a symmetrized periodic KNN4 or KNN6 graph.
  Snapshots are sampled on the nodes by periodic bilinear interpolation.
* Six settings: graph seeds 42, 43, 44 × KNN4, KNN6.

| Split | Trajectories | Index | Snapshot CFL | Used for |
|---|---|---|---|---|
| `train` | 28 | 0–27 | 0.55 | training pairs (t, t + Δt) |
| `val` | 4 | 28–31 | 0.55 | checkpoint selection |
| `probe` | 8 | 32–39 | 0.55 | in-distribution evaluation |
| `probe_ood` | 8 | 40–47 | 0.85 | larger-step evaluation (all main results) |
| `probe_ood_cfl_100`, `probe_ood_cfl_120` | 8 each | 40–47 | 1.0, 1.2 | snapshot-CFL sweep (Table 11) |

Trajectory index *k* of graph seed *s* uses the initial-condition seed *s* + 1009 *k*. KNN4 and
KNN6 of the same graph seed share their trajectories and point cloud and differ only in the
edges; they are separate settings, each with its own models. The sweep splits use the same eight
initial states as `probe_ood` with a larger snapshot interval.

Each trajectory is a PyTorch file `ScalarBurgers_trajNNN.pt` with `pos` [1024, 2], `edge_index`
[2, E], `field` [64, 1024, 1], `dt`, `alpha`, `trajectory_seed`, `cfl_reference` (snapshot CFL),
`sample_indices` (training pairs) and the solver settings. `metadata.json` records the
arguments of the generator and the realized snapshot CFL of every trajectory.

## Shallow water (Appendix A.2)

* State [h, hu, hv] with g = 1 on the periodic unit square; WENO5 with global Lax–Friedrichs
  splitting and SSP-RK3 on a 128 × 128 grid at solver CFL 0.25.
* Shock-dominated initial condition: three circular depth humps (radius 0.10–0.20, height
  1.0–2.0, tanh width 0.015) over a background depth of 0.5, fluid at rest.
* Graph: the same 1024-node construction with graph seed 1000 + s; KNN4 and KNN6.

| Split | Trajectories | Trajectory seeds | Snapshot CFL |
|---|---|---|---|
| `train` | 28 | 10000 s + 1 … 28 | 0.55 |
| `val` | 4 | 10000 s + 29 … 32 | 0.55 |
| `probe` | 8 | 10000 s + 33 … 40 | 0.55 |
| `ood_cfl_085`, `ood_cfl_100`, `ood_cfl_120` | 8 each | 10000 s + 41 … 48 | 0.85, 1.0, 1.2 |

Table A.1 reports `ood_cfl_085`. Each trajectory is a NumPy file `traj_NNN.npz` with `pos`,
`edge_index`, `field` [64, 1024, 3], `dt`, `cfl`, `trajectory_seed` and `amplitude`.

## No leakage between training and evaluation

* **Split by trajectory, not by frame.** Training, validation, probe and larger-step evaluation
  use disjoint initial states. The three larger-step splits share initial states by design.
* **Different time step at evaluation.** The larger-step trajectories use a larger snapshot CFL
  than any training trajectory, and no evaluation initial state is a training initial state.
* **Training reads training data only.** `train` reads only `train/` and `val/`; the checkpoint
  is selected on `val/` alone; `probe` and the evaluation splits are read only by `evaluate`.
* **No statistics computed from data.** The models use no normalization constants, so no
  quantity computed from evaluation data enters training.
* **Across settings.** No trajectory seed appears under two graph seeds.

Check the files for split overlap, repeated seeds or initial states within a split,
and consistency across the paired CFL values and graph connectivities. The audit
reconstructs each symmetrized periodic KNN graph from its node positions and checks
for duplicate directed edges as well as missing or unexpected neighbors:

```bash
python -m hyperbolic_gnn.analysis.data_audit --scalar-data data/scalar_burgers \
    --shallow-water-data data/shallow_water --output outputs/data_audit.json
```

On the released data every check passes ([`results/data_audit.json`](../results/data_audit.json)):
the split sizes, seeds, snapshot CFL values and graphs of all six settings of both systems
match the design above. All fields are finite, and every shallow-water depth is positive.
For a v0.1.0 scalar tree without either sweep, add `--allow-missing-scalar-sweep`.

## Changes from release v0.1.0

* The shallow-water archive of v0.1.0 stored the KNN4 data directly in `seedNN/` and the KNN6
  data in `seedNN/data_swe_knn6/`. From v0.2.0 both are in `seedNN/data_swe_knnK/`.
* The scalar archive adds the snapshot-CFL sweep splits of Table 11.
* The files keep the released arrays bit for bit; the scalar trajectories were rewritten by the
  current generator (identical `field`, `pos`, `edge_index`, `dt`), so their metadata use the
  current key names.
