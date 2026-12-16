# Checkpoints

`samples/` holds one trained Geometry-organized + |CFL| model of each system (L4), used by
`scripts/smoke_test.py`:

* `scalar_geometry_abs_cfl_seed42_knn4.pt` (scalar Burgers, graph seed 42, KNN4);
* `shallow_water_geometry_abs_cfl_seed43_knn6.pt` (shallow water, graph seed 43, KNN6).

They are in the release format: trained weights, training settings under the paper's model
name, and provenance (see [`docs/RELEASE_ASSETS.md`](../docs/RELEASE_ASSETS.md)). The other
distributed checkpoints are release assets
([`docs/RELEASE_ASSETS.md`](../docs/RELEASE_ASSETS.md)), extracted into
`checkpoints/scalar_burgers/`, `checkpoints/training_seed_robustness/` and
`checkpoints/shallow_water/`.
