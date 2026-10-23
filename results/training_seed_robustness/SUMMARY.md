# Scalar training-seed robustness

- Fresh model runs: 36
- Graph settings: 6 (3 data/graph seeds x KNN4/6)
- Independent training seeds per setting: 3
- Models: Geometry-organized (no CFL) and Geometry-organized + |CFL|
- OOD rollout: 30 steps

## Primary result

The primary unit is each graph setting after averaging its independent
training-seed repetitions.

- Mean relative gain from |CFL| conditioning: 12.897%
- Setting wins: 6/6
- Two-sided exact sign-test p: 0.031250
- Two-sided Wilcoxon p: 0.03125

`paired_runs.csv` retains all nested training-repeat results. These 18 pairs
are reported as a training-robustness diagnostic, not as 18 independent graph
settings.
