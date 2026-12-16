# Data

`samples/` holds one larger-step evaluation trajectory of each system, used by
`scripts/smoke_test.py`:

* `scalar_burgers_seed42_knn4_ood.pt`: scalar Burgers, graph seed 42, KNN4, trajectory 040 (snapshot CFL 0.85);
* `shallow_water_shock_seed43_knn6_ood.npz`: shock-dominated shallow water, graph seed 43, KNN6, trajectory 000 (snapshot CFL 0.85).

The complete datasets are release assets ([`docs/RELEASE_ASSETS.md`](../docs/RELEASE_ASSETS.md)),
described in [`docs/DATA.md`](../docs/DATA.md); `scripts/extract_release_assets.py` places them in
`data/scalar_burgers/` and `data/shallow_water/`.
