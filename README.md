# CFL-aware edge design for graph neural solvers of hyperbolic transport

This repository accompanies the paper **“CFL-aware edge design for graph neural
solvers of hyperbolic transport.”** It provides readable, checkpoint-compatible code for
the scalar Burgers benchmark and the coupled two-dimensional shallow-water
extension, together with representative weights, data, results, and the exact
experimental configurations.

The central question is simple: when a graph neural solver takes a larger time
step, does an edge-local CFL magnitude help only when the edge representation
explicitly exposes the direction and spatial scale of the same local transport
interaction? The released model families isolate that question while sharing
one encoder–processor–decoder architecture.

Across the six matched scalar graph settings, Geometry-organized and
Flux-organized representations obtain 10.4% and 14.4% mean paired reductions
in final-step error from \|CFL\| conditioning, compared with 2.8% for the
Raw-edge representation. The coupled shallow-water extension shows the same
design benefit: Geometry-organized + \|CFL\| reduces final-state error relative
to both its no-CFL parent and the matched MeshGraphNet-style baseline.

![Project overview](assets/figures/overview.png)

Representative rollout animations are available for the
[`scalar Burgers benchmark`](assets/videos/scalar_burgers_rollout.mp4) and the
[`coupled shallow-water system`](assets/videos/shallow_water_rollout.mp4).

## Key evidence

- [`results/key_results.csv`](results/key_results.csv) collects the compact
  numerical results supporting the headline comparisons.
- [`results/scalar_burgers/rollout_summary.csv`](results/scalar_burgers/rollout_summary.csv)
  contains the setting-level scalar rollout measurements.
- [`results/training_seed_robustness/setting_summary.csv`](results/training_seed_robustness/setting_summary.csv)
  reports the independent training-seed repetitions.
- [`results/shallow_water/model_summary_L4_ood_cfl_085.csv`](results/shallow_water/model_summary_L4_ood_cfl_085.csv)
  contains the coupled-system comparison used in the appendix.
- [`results/cross_graph/cross_graph_summary.csv`](results/cross_graph/cross_graph_summary.csv)
  contains the frozen-checkpoint evaluation on unseen graphs in Table A2.

Recompute and verify the compact summary from these machine-readable sources:

```bash
python scripts/summarize_results.py
```

## Repository map

```text
hyperbolic_gnn/              Scalar Burgers implementation
hyperbolic_gnn/shallow_water Coupled shallow-water implementation
configs/                     Paper configurations and random seeds
scripts/                     Smoke test and numerical-result verification
data/samples/                Small sample trajectory
checkpoints/samples/         Small representative checkpoint
results/                     Compact evidence and source result summaries
assets/                      Final project figure and rollout videos
docs/                        Naming and release-asset documentation
```

Primary datasets and checkpoints are kept outside normal Git history and
distributed as [release assets](https://github.com/Jinyoung-Jeong/hyperbolic-gnn/releases/tag/v0.1.0).
See [`docs/RELEASE_ASSETS.md`](docs/RELEASE_ASSETS.md) for extraction instructions.

## Model names

The public interface follows the manuscript:

| Identifier | Representation |
|---|---|
| `raw_no_cfl` | Raw-edge, no CFL |
| `raw_abs_cfl` | Raw-edge + \|CFL\| |
| `geometry_no_cfl` | Geometry-organized, no CFL |
| `geometry_abs_cfl` | Geometry-organized + \|CFL\| |
| `flux_no_cfl` | Flux-organized, no CFL |
| `flux_abs_cfl` | Flux-organized + \|CFL\| |

Historical identifiers remain only as loader aliases for the original
checkpoints. See [`docs/NAMING.md`](docs/NAMING.md).

## Installation

The reported runs used Python 3.11.15 and PyTorch 2.10.0+cu128. Install a
PyTorch build suitable for the target machine, then install the package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Smoke test

The smoke test loads an original paper checkpoint and performs a two-step
rollout on the packaged scalar sample:

```bash
python scripts/smoke_test.py
```

## Scalar Burgers benchmark

Generate one data setting:

```bash
python -m hyperbolic_gnn.generate_data \
  --output-root generated_data/seed42/data_scalar_knn4 \
  --nx 128 --ny 128 --num-nodes 1024 --num-frames 64 \
  --reference-solver weno5_ssprk3 --reference-internal-cfl 0.25 \
  --knn 4 --cfl 0.55 --ood-cfl 0.85 --alpha 0.5 \
  --init-max-mode 5 --jitter 0.35 \
  --num-trajectories 48 --num-ood-trajectories 8 \
  --num-val-trajectories 4 --num-probe-trajectories 8 \
  --split-mode trajectory --seed 42
```

Train and evaluate Geometry-organized + \|CFL\|:

```bash
python -m hyperbolic_gnn.train \
  --train-dir generated_data/seed42/data_scalar_knn4/train \
  --validation-dir generated_data/seed42/data_scalar_knn4/val \
  --output-dir outputs/scalar_geometry_abs_cfl \
  --model geometry_abs_cfl --epochs 120 --message-passing-steps 4 \
  --seed 42 --device cuda

python -m hyperbolic_gnn.evaluate \
  --data-dir generated_data/seed42/data_scalar_knn4/probe_ood \
  --checkpoint outputs/scalar_geometry_abs_cfl/best.pt \
  --output-dir outputs/scalar_geometry_abs_cfl_ood \
  --steps 30 --device cuda
```

Training uses one-step MSE. The validation checkpoint criterion combines
one-step MSE with an eight-step rollout MSE; the rollout term is not part of
the training loss. Evaluation uses a 30-step autoregressive rollout.

## Shallow-water extension

The shallow-water state is `[h, hu, hv]`. Geometry-organized + \|CFL\| adds
the magnitudes associated with the three edge-normal characteristic speeds
`u_n-c`, `u_n`, and `u_n+c`. The public commands accept the same model names as
the scalar experiment. The matched MeshGraphNet-style comparison is exposed as
`mgn_style`; it is a same-backbone baseline, not a reproduction of an official
MeshGraphNet implementation.

```bash
python -m hyperbolic_gnn.shallow_water.reference --selftest
python -m hyperbolic_gnn.shallow_water.data \
  --out-root generated_data/shallow_water --seed 42 --knn 4 \
  --ic-mode shock_dominated
python -m hyperbolic_gnn.shallow_water.train \
  --data-dir generated_data/shallow_water/seed42/data_swe_knn4 \
  --out-dir outputs/shallow_water_geometry_abs_cfl \
  --model geometry_abs_cfl --epochs 120 --seed 42 --device cuda
python -m hyperbolic_gnn.shallow_water.evaluate \
  --data-dir generated_data/shallow_water/seed42/data_swe_knn4 \
  --run-dir outputs/shallow_water_geometry_abs_cfl \
  --model geometry_abs_cfl --rollout-steps 30 --device cuda
```

Exact settings are recorded in `configs/scalar_burgers.json` and
`configs/shallow_water.json`.

## Reproducibility and release safety

- Paper graph seeds are 42, 43, and 44; both KNN4 and KNN6 are evaluated.
- Dataset and checkpoint archives have SHA-256 checksums.
- Run `python scripts/verify_checksums.py` to verify the repository files.
- All public commands use relative paths.
- No credentials are required; `.env`, private keys, logs, and local outputs
  are ignored.
- CUDA retraining can show small platform-dependent differences.

### Frozen-checkpoint evaluation on unseen graphs

The final appendix also evaluates the two Geometry-organized models on unseen
periodic graphs with 576, 1024, and 2304 nodes, without retraining. The original
1024-node graph is included as a reproduction check. The released case-level
results cover all 384 rollouts; see `results/cross_graph/README.md`.

After extracting the scalar data and checkpoint archives at the repository root:

```bash
python scripts/evaluate_cross_graph.py --device cpu
python scripts/check_cross_graph_results.py
```

The first command reruns the frozen models and saves new results under
`outputs/cross_graph/`. The second checks the released table against its
case-level results without running inference. Use `--device cuda` for GPU
evaluation on an available device. No GPU index is hard-coded.

## Citation and license

Citation metadata are provided in `CITATION.cff`. A public-use license has not
yet been selected; see `LICENSE`. The authors must approve the license before
the repository is made public.
