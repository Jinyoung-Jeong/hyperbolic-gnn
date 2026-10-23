# Training-seed robustness protocol

The appendix robustness comparison fixes each of the six graph/data settings
(`data seed 42/43/44 × KNN4/KNN6`) and retrains `geometry_no_cfl` and
`geometry_abs_cfl` with independent training seeds 101, 202, and 303.

Use the scalar training and evaluation commands in the root README, changing
only `--seed` and the output directory for each training seed. The primary
statistical unit remains the six graph/data settings: average the three
training-seed repetitions within each setting before comparing the two models.
The machine-readable outputs are in `results/training_seed_robustness/`.
