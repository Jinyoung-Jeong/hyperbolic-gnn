# Release assets

The data and trained weights are distributed as archives attached to the
[v0.2.0 release](https://github.com/Jinyoung-Jeong/hyperbolic-gnn/releases/tag/v0.2.0).
Put the four archives and `SHA256SUMS.txt` in `downloads/`, then run

```bash
python scripts/extract_release_assets.py --archive-dir downloads
```

which verifies every checksum and extracts `data/` and `checkpoints/` into the repository:

```text
data/scalar_burgers/seed{42,43,44}/data_scalar_knn{4,6}/{train,val,probe,probe_ood,probe_ood_cfl_100,probe_ood_cfl_120}/
data/shallow_water/seed{42,43,44}/data_swe_knn{4,6}/{train,val,probe,ood_cfl_085,ood_cfl_100,ood_cfl_120}/
checkpoints/scalar_burgers/seed{42,43,44}/scalar_knn{4,6}/<model>_L<depth>/best.pt
checkpoints/shallow_water/seed{42,43,44}/swe_knn{4,6}/<model>_L4/best.pt
```

| Archive | Contents |
|---|---|
| `scalar_burgers_data.zip` | 64 scalar trajectories for each of the six settings (384 in all): training, validation, probe and larger-step evaluation splits, and the snapshot-CFL sweep splits of Table 11 |
| `scalar_burgers_checkpoints.zip` | 264 scalar models: the full experiment matrix of Table 3 (L1, L2, L4, L6) for the six settings, except the shuffled-\|CFL\| controls (see below) |
| `shallow_water_data.zip` | shock-dominated shallow-water trajectories of the six settings |
| `shallow_water_checkpoints.zip` | the seven shallow-water models of Table A.1 for the six settings (42 models) |

Every checkpoint holds the trained weights (`model_state`), the training settings with the
paper's model name (`args`), the selected epoch, the selection metric, and its provenance (the
identifier and SHA-256 of the original file). The optimizer state and the data paths of the
original runs were removed; the weights are bit-identical to the original files. Load one with
`hyperbolic_gnn.model.load_checkpoint` or `hyperbolic_gnn.shallow_water.model.load_checkpoint`.

The shuffled-\|CFL\| control models (`*_shuffled_abs_cfl`, Table 7(a)) were trained in a
separate run whose weights were not kept; their evaluation summaries are in
`results/scalar_burgers/setting_metrics.csv`. The training-seed repeats (Appendix A.1) are
released as run-level results only.

## Earlier release

[v0.1.0](https://github.com/Jinyoung-Jeong/hyperbolic-gnn/releases/tag/v0.1.0) contains the
six core scalar models and four shallow-water models in their original file format, with the
original identifiers. Its shallow-water archive stores the KNN4 data of each seed directly in
`seedNN/` (and KNN6 in `seedNN/data_swe_knn6/`); v0.2.0 corrects this layout. The current code
reads both releases.
