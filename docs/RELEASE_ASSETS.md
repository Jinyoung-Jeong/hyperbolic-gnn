# Release assets

Use the four **v0.2.0** archives from
[GitHub Releases](https://github.com/Jinyoung-Jeong/hyperbolic-gnn/releases).
The smaller v0.1.0 archives cannot run this full replay.
Put the four archives and `SHA256SUMS.txt` in `downloads/`, then run

```bash
python scripts/extract_release_assets.py --archive-dir downloads
```

which verifies every checksum and extracts `data/` and `checkpoints/` into the repository:

```text
data/scalar_burgers/seed{42,43,44}/data_scalar_knn{4,6}/{train,val,probe,probe_ood,probe_ood_cfl_100,probe_ood_cfl_120}/
data/shallow_water/seed{42,43,44}/data_swe_knn{4,6}/{train,val,probe,ood_cfl_085,ood_cfl_100,ood_cfl_120}/
checkpoints/scalar_burgers/seed{42,43,44}/scalar_knn{4,6}/<model>_L<depth>/best.pt
checkpoints/training_seed_robustness/seed{42,43,44}/scalar_knn{4,6}/train_seed{101,202,303}/<model>_L4/best.pt
checkpoints/shallow_water/seed{42,43,44}/swe_knn{4,6}/<model>_L4/best.pt
```

| Archive | Contents |
|---|---|
| `scalar_burgers_data.zip` | 64 scalar trajectories for each of the six settings (384 in all): training, validation, probe and larger-step evaluation splits, and the snapshot-CFL sweep splits of Table 11 |
| `scalar_burgers_checkpoints.zip` | 300 checkpoints: 264 across the six graph settings and four depths, plus 36 Geometry training-seed repeats (Appendix A.1) |
| `shallow_water_data.zip` | 384 shock-dominated shallow-water trajectories across the six settings |
| `shallow_water_checkpoints.zip` | the seven shallow-water models of Table A.1 for the six settings (42 models) |

Every checkpoint holds the trained weights (`model_state`), the training settings with the
paper's model name (`args`), the selected epoch, the selection metric and the SHA-256
of the original checkpoint. The optimizer state and the data paths of the
original runs were removed; the weights are bit-identical to the original files. Load one with
`hyperbolic_gnn.model.load_checkpoint` or `hyperbolic_gnn.shallow_water.model.load_checkpoint`.

The 18 shuffled-\|CFL\| checkpoints (`*_shuffled_abs_cfl`, Table 7(a)) are not in these
archives. Their original evaluation summaries are included in
`results/scalar_burgers/setting_metrics.csv`. A replay can use a complete set of these
additional L4 checkpoints in the same directory structure. It rejects a partial set.
The training repeats keep the graph and data fixed and vary the training seed
(101, 202, 303) for both Geometry L4 variants. In their metadata, `seed` denotes
the training seed; `graph_seed` and `knn` identify the data.

For Table 7(b), `hyperbolic_gnn/shuffle_indices.npz` stores the permutation of
directed edge indices for each of the six graph sizes. These are the index vectors
obtained by the original sine-key sort on CUDA during replay, not model predictions.
Using the same indices avoids device-dependent ordering of tied keys. For other
edge counts the original rule is evaluated on the selected device.

## Earlier release

[v0.1.0](https://github.com/Jinyoung-Jeong/hyperbolic-gnn/releases/tag/v0.1.0) contains the
six core scalar models and four shallow-water models in their original file format, with the
original identifiers. Its shallow-water archive stores the KNN4 data of each seed directly in
`seedNN/` (and KNN6 in `seedNN/data_swe_knn6/`); v0.2.0 corrects this layout. The current code
can load earlier checkpoints, but full replay requires the v0.2.0 archives.
