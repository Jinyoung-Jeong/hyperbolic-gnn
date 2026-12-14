"""Generate the shallow-water trajectories of one graph setting (Appendix A.2).

For one (seed, KNN) setting this builds a jittered periodic point cloud and a
symmetrized KNN graph, simulates training, validation and probe trajectories
at snapshot CFL 0.55 and evaluation trajectories at snapshot CFL 0.85, 1.0 and
1.2, and samples [h, hu, hv] onto the nodes. Every trajectory has its own
initial-condition seed; the evaluation seeds follow the probe seeds, so no
evaluation trajectory shares an initial state with a training one. The same
evaluation seeds are reused at every evaluation CFL.

    python -m hyperbolic_gnn.shallow_water.data --output-root generated_data/shallow_water --seed 42 --knn 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import reference


def jittered_point_cloud(side: int, seed: int, jitter: float = 0.35) -> np.ndarray:
    """Square lattice with each node displaced uniformly by up to ``jitter`` lattice spacings."""
    rng = np.random.default_rng(1000 + seed)
    centers = (np.arange(side) + 0.5) / side
    xx, yy = np.meshgrid(centers, centers, indexing="xy")
    positions = np.stack([xx.ravel(), yy.ravel()], axis=1)
    positions = positions + rng.uniform(-1, 1, positions.shape) * jitter / side
    return (positions % 1.0).astype(np.float64)


def periodic_knn(positions: np.ndarray, k: int) -> np.ndarray:
    """Symmetrized periodic K-nearest-neighbor graph as a [2, edges] array."""
    delta = positions[:, None, :] - positions[None, :, :]
    delta = delta - np.round(delta)
    distance = np.sqrt((delta ** 2).sum(-1))
    np.fill_diagonal(distance, np.inf)
    neighbors = np.argsort(distance, axis=1)[:, :k]
    edges = set()
    for i in range(len(positions)):
        for j in neighbors[i]:
            edges.add((i, int(j)))
            edges.add((int(j), i))
    edges = sorted(edges)
    return np.array([[a for a, _ in edges], [b for _, b in edges]], dtype=np.int64)


def sample_to_nodes(frames: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Periodic bilinear interpolation from [T, 3, ny, nx] grids to [T, nodes, 3]."""
    T, C, ny, nx = frames.shape
    x = (positions[:, 0] % 1.0) * nx - 0.5
    y = (positions[:, 1] % 1.0) * ny - 0.5
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    fx = (x - x0)[None, :]
    fy = (y - y0)[None, :]
    x0m, x1m, y0m, y1m = x0 % nx, (x0 + 1) % nx, y0 % ny, (y0 + 1) % ny
    out = np.empty((T, len(positions), C), np.float32)
    for c in range(C):
        f = frames[:, c]
        out[:, :, c] = (f[:, y0m, x0m] * ((1 - fx) * (1 - fy)) + f[:, y0m, x1m] * (fx * (1 - fy))
                        + f[:, y1m, x0m] * ((1 - fx) * fy) + f[:, y1m, x1m] * (fx * fy))
    return out


def evaluation_split_name(cfl: float) -> str:
    return f"ood_cfl_{int(round(100 * float(cfl))):03d}"


def _save(path: Path, positions, edge_index, field, dt, cfl, seed, amplitude) -> None:
    np.savez_compressed(path, pos=positions.astype(np.float32), edge_index=edge_index, field=field,
                        dt=np.float32(dt), cfl=np.float32(cfl), trajectory_seed=np.int64(seed),
                        amplitude=np.float32(amplitude))


def generate_setting(output_dir: Path, seed: int, knn: int, initial_condition: str = "shock_dominated",
                     nx: int = 128, num_frames: int = 64, side: int = 32, jitter: float = 0.35,
                     training_snapshot_cfl: float = 0.55, evaluation_snapshot_cfls=(0.85, 1.0, 1.2),
                     num_train: int = 28, num_validation: int = 4, num_probe: int = 8, num_evaluation: int = 8,
                     amplitude: float = 0.25) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    positions = jittered_point_cloud(side, seed, jitter)
    edge_index = periodic_knn(positions, knn)
    counts = {}
    trajectory_seed = 10_000 * seed
    for split, count in (("train", num_train), ("val", num_validation), ("probe", num_probe)):
        (output_dir / split).mkdir(exist_ok=True)
        for index in range(count):
            trajectory_seed += 1
            frames, dt, _ = reference.simulate(initial_condition, nx, nx, trajectory_seed, num_frames,
                                               training_snapshot_cfl, amplitude=amplitude)
            _save(output_dir / split / f"traj_{index:03d}.npz", positions, edge_index,
                  sample_to_nodes(frames, positions), dt, training_snapshot_cfl, trajectory_seed, amplitude)
        counts[split] = count
    evaluation_seeds = [trajectory_seed + index + 1 for index in range(num_evaluation)]
    for cfl in evaluation_snapshot_cfls:
        split = evaluation_split_name(cfl)
        (output_dir / split).mkdir(exist_ok=True)
        for index, evaluation_seed in enumerate(evaluation_seeds):
            frames, dt, _ = reference.simulate(initial_condition, nx, nx, evaluation_seed, num_frames, cfl,
                                               amplitude=amplitude)
            _save(output_dir / split / f"traj_{index:03d}.npz", positions, edge_index,
                  sample_to_nodes(frames, positions), dt, cfl, evaluation_seed, amplitude)
        counts[split] = num_evaluation
    metadata = dict(system="shallow_water", seed=seed, knn=knn, initial_condition=initial_condition, nx=nx,
                    num_frames=num_frames, num_nodes=len(positions), edge_count=int(edge_index.shape[1]),
                    jitter=jitter, training_snapshot_cfl=training_snapshot_cfl,
                    evaluation_snapshot_cfls=[float(c) for c in evaluation_snapshot_cfls], amplitude=amplitude,
                    evaluation_trajectory_seeds=evaluation_seeds, splits=counts,
                    reference_solver="weno5_lax_friedrichs_ssprk3", solver_cfl=0.25)
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", "--out-root", default="generated_data/shallow_water",
                        help="data are written to OUTPUT_ROOT/seed<SEED>/data_swe_knn<KNN>")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--knn", type=int, required=True)
    parser.add_argument("--initial-condition", "--ic-mode", default="shock_dominated",
                        choices=["shock_dominated", "smooth", "hard"],
                        help="shock_dominated is the reported regime ('hard' is its old name)")
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--num-frames", type=int, default=64)
    parser.add_argument("--jitter", type=float, default=0.35)
    parser.add_argument("--training-snapshot-cfl", "--cfl-id", type=float, default=0.55)
    parser.add_argument("--evaluation-snapshot-cfls", "--cfl-ood-list", default="0.85,1.0,1.2")
    parser.add_argument("--num-train", "--n-train", type=int, default=28)
    parser.add_argument("--num-validation", "--n-val", type=int, default=4)
    parser.add_argument("--num-probe", "--n-probe", type=int, default=8)
    parser.add_argument("--num-evaluation", "--n-ood", type=int, default=8)
    parser.add_argument("--amplitude", "--amp-id", type=float, default=0.25, help="depth amplitude of the smooth regime")
    arguments = parser.parse_args(argv)
    regime = "shock_dominated" if arguments.initial_condition == "hard" else arguments.initial_condition
    output_dir = Path(arguments.output_root) / f"seed{arguments.seed}" / f"data_swe_knn{arguments.knn}"
    cfls = [float(value) for value in arguments.evaluation_snapshot_cfls.split(",") if value.strip()]
    metadata = generate_setting(output_dir, arguments.seed, arguments.knn, regime, arguments.nx, arguments.num_frames,
                                jitter=arguments.jitter, training_snapshot_cfl=arguments.training_snapshot_cfl,
                                evaluation_snapshot_cfls=cfls, num_train=arguments.num_train,
                                num_validation=arguments.num_validation, num_probe=arguments.num_probe,
                                num_evaluation=arguments.num_evaluation, amplitude=arguments.amplitude)
    print(json.dumps(metadata["splits"]), "->", output_dir)


if __name__ == "__main__":
    main()
