# Names used in the code, the paper and the original experiments

Every command, file and table of this repository uses the paper's names. The
identifiers of the original experiments (in the released checkpoints, old run
folders and earlier tables) are still accepted wherever a model name is read,
and are mapped by `hyperbolic_gnn/names.py`, the single source of these tables.

## Scalar Burgers models (Tables 2-3)

| Code name | Paper label | Edge input (Table 2) | Extra channel (Eqs. 9-10) | Edge dim. | Depths | Original identifier |
|---|---|---|---|---|---|---|
| `raw_no_cfl` | Raw-edge no CFL | u_i, u_j, r_ij, d_ij | - | 5 | L1, L2, L4, L6 | `field_only` |
| `raw_signed_cfl` | Raw-edge + CFL | u_i, u_j, r_ij, d_ij | CFL_ij | 6 | L1, L2, L4, L6 | `field_cfl` |
| `raw_abs_cfl` | Raw-edge + \|CFL\| | u_i, u_j, r_ij, d_ij | \|CFL_ij\| | 6 | L1, L2, L4, L6 | `field_abs_cfl` |
| `raw_shuffled_signed_cfl` | Raw-edge + shuffled CFL | u_i, u_j, r_ij, d_ij | CFL_pi(ij) | 6 | L2, L4 | `field_shuffled_cfl` |
| `raw_shuffled_abs_cfl` | Raw-edge + shuffled \|CFL\| | u_i, u_j, r_ij, d_ij | \|CFL\|_pi(ij) | 6 | L4 | `field_abs_shuffled_cfl` |
| `geometry_no_cfl` | Geometry-organized no CFL | u_i, u_j, n_ij, d_ij | - | 5 | L1, L2, L4, L6 | `primitive_edge` |
| `geometry_signed_cfl` | Geometry-organized + CFL | u_i, u_j, n_ij, d_ij | CFL_ij | 6 | L1, L2, L4, L6 | `primitive_cfl` |
| `geometry_abs_cfl` | Geometry-organized + \|CFL\| | u_i, u_j, n_ij, d_ij | \|CFL_ij\| | 6 | L1, L2, L4, L6 | `primitive_abs_cfl` |
| `geometry_shuffled_signed_cfl` | Geometry-organized + shuffled CFL | u_i, u_j, n_ij, d_ij | CFL_pi(ij) | 6 | L2, L4 | `primitive_shuffled_cfl` |
| `geometry_shuffled_abs_cfl` | Geometry-organized + shuffled \|CFL\| | u_i, u_j, n_ij, d_ij | \|CFL\|_pi(ij) | 6 | L4 | `primitive_abs_shuffled_cfl` |
| `flux_no_cfl` | Flux-organized no CFL | ubar_ij, du_ij, n_ij, d_ij, a_ij, s_ij | - | 7 | L1, L2, L4, L6 | `flux_ingredient` |
| `flux_signed_cfl` | Flux-organized + CFL | ubar_ij, du_ij, n_ij, d_ij, a_ij, s_ij | CFL_ij | 8 | L1, L2, L4, L6 | `cfl_aware` |
| `flux_abs_cfl` | Flux-organized + \|CFL\| | ubar_ij, du_ij, n_ij, d_ij, a_ij, s_ij | \|CFL_ij\| | 8 | L1, L2, L4, L6 | `flux_abs_cfl` |
| `flux_shuffled_signed_cfl` | Flux-organized + shuffled CFL | ubar_ij, du_ij, n_ij, d_ij, a_ij, s_ij | CFL_pi(ij) | 8 | L2, L4 | `shuffled_cfl` |
| `flux_shuffled_abs_cfl` | Flux-organized + shuffled \|CFL\| | ubar_ij, du_ij, n_ij, d_ij, a_ij, s_ij | \|CFL\|_pi(ij) | 8 | L4 | `flux_abs_shuffled_cfl` |
| `geometry_noise_control` | Geometry-organized + random-noise control | u_i, u_j, n_ij, d_ij | uninformative value (Section 3.1) | 6 | L2, L4 | `primitive_random_noise_control` |

Node input (Eq. 11): u_i, alpha, log dt. All models share the encoder-processor-decoder of Section 3.2.
The six core models are `raw_no_cfl`, `raw_abs_cfl`, `geometry_no_cfl`, `geometry_abs_cfl`, `flux_no_cfl` and `flux_abs_cfl`.

## Shallow-water models (Appendix A.2, Table A.1)

The table uses the paper's notation `q` for the state vector `[h, hu, hv]` (Eq. A.2), denoted by `U` in the code.

| Code name | Paper label | Edge input | Edge dim. | Original identifier |
|---|---|---|---|---|
| `raw_no_cfl` | Raw-edge (no CFL) | q_i, q_j, r_ij, d_ij | 9 | `field_only` |
| `raw_abs_cfl` | Raw-edge + \|CFL\| | q_i, q_j, r_ij, d_ij, \|CFL_ij\| for the three wave families (Eq. A.3) | 12 | `field_abscfl` |
| `geometry_no_cfl` | Geometry-organized (no CFL) | q_i, q_j, n_ij, d_ij | 9 | `geo_edge` |
| `geometry_abs_cfl` | Geometry-organized + \|CFL\| | q_i, q_j, n_ij, d_ij, \|CFL_ij\| for the three wave families (Eq. A.3) | 12 | `geo_abscfl` |
| `flux_no_cfl` | Flux-organized (no CFL) | qbar_ij, dq_ij, n_ij, d_ij, u_n, c | 11 | `flux_diag` |
| `flux_abs_cfl` | Flux-organized + \|CFL\| | qbar_ij, dq_ij, n_ij, d_ij, u_n, c, \|CFL_ij\| for the three wave families (Eq. A.3) | 14 | `flux_abscfl` |
| `mgn_style` | Matched MeshGraphNet-style baseline | r_ij, d_ij | 3 | `mgn_style` |

Node input: h, hu, hv, log dt.

## Data splits

| System | Split folder | Snapshot CFL | Use | Original name |
|---|---|---|---|---|
| both | `train` | 0.55 | training (28 trajectories) | - |
| both | `val` | 0.55 | checkpoint selection (4) | - |
| both | `probe` | 0.55 | in-distribution evaluation (8) | - |
| scalar | `probe_ood` | 0.85 | larger-step evaluation reported in the paper (8) | `-` |
| scalar | `probe_ood_cfl_100` | 1.0 | snapshot-CFL sweep, Table 11 (8, same initial states) | `probe_oodcfl10` |
| scalar | `probe_ood_cfl_120` | 1.2 | snapshot-CFL sweep, Table 11 (8, same initial states) | `probe_oodcfl12` |
| shallow water | `ood_cfl_085` | 0.85 | evaluation reported in Table A.1 (8) | - |
| shallow water | `ood_cfl_100` | 1.0 | additional evaluation (8, same initial states) | - |
| shallow water | `ood_cfl_120` | 1.2 | additional evaluation (8, same initial states) | - |

## Other renamed terms

| Current | Earlier |
|---|---|
| `--message-passing-steps` | `--processor-steps` |
| `--learning-rate` | `--lr` |
| `--validation-rollout-steps` | `--val-horizon` |
| `--output-dir` | `--out-dir` |
| `--training-snapshot-cfl`, `--evaluation-snapshot-cfl` | `--cfl`, `--ood-cfl` (scalar); `--cfl-id`, `--cfl-ood-list` (shallow water) |
| `--solver-cfl` | `--reference-internal-cfl` |
| `--initial-condition shock_dominated` | `--ic-mode hard` |
| `final_step_mse`, `average_rollout_mse` | `final_mse`, `mean_mse` |
| `shock_region_mse` | `shock_region_mse_final` |
| `flagged` rollout (Table A.1 note) | `failed` |
