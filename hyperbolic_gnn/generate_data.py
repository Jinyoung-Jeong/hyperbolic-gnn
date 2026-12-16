"""Generate the scalar Burgers trajectories of one graph setting (Section 2).

The reference solution of u_t + div f(u) = 0 with f(u) = (u^2 / 2) (1, alpha)
is advanced on a periodic 128 x 128 grid with WENO5, Lax-Friedrichs flux
splitting and SSP-RK3 at solver CFL 0.25. Snapshots are saved every dt, set by
the snapshot CFL of Eq. (4), and interpolated onto one jittered periodic point
cloud with a symmetrized KNN graph.

Trajectories are split by trajectory, never by frame: each trajectory has its
own initial-condition seed, so training, validation, probe and evaluation
trajectories never share an initial state. The larger-step evaluation
trajectories use the larger snapshot CFL.

Example (one of the six paper settings):

    python -m hyperbolic_gnn.generate_data --output-root generated_data/seed42/data_scalar_knn4 \
        --seed 42 --knn 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .weno import flux_derivative

SPLITS = ("train", "val", "probe", "probe_ood")


def weno5_rhs(u: np.ndarray, dx: float, dy: float, alpha: float) -> np.ndarray:
    """Right-hand side of u_t = -(u^2/2)_x - (alpha u^2/2)_y."""
    max_abs_u = max(float(np.max(np.abs(u))), 1e-12)
    dfdx = flux_derivative(u, 0.5 * u * u, max_abs_u, dx, axis=1)
    dgdy = flux_derivative(u, 0.5 * float(alpha) * u * u, abs(float(alpha)) * max_abs_u, dy, axis=0)
    return -(dfdx + dgdy)


def ssprk3_step(u: np.ndarray, dt: float, dx: float, dy: float, alpha: float) -> np.ndarray:
    """Third-order strong-stability-preserving Runge-Kutta step."""
    u1 = u + dt * weno5_rhs(u, dx, dy, alpha)
    u2 = 0.75 * u + 0.25 * (u1 + dt * weno5_rhs(u1, dx, dy, alpha))
    return (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * weno5_rhs(u2, dx, dy, alpha))


def dt_from_cfl(u: np.ndarray, dx: float, dy: float, alpha: float, cfl: float) -> float:
    """Time step with max|u| (1/dx + |alpha|/dy) dt = cfl (Eqs. 4-5)."""
    max_u = max(float(np.max(np.abs(u))), 1e-12)
    return float(cfl) / (max_u / float(dx) + abs(float(alpha)) * max_u / float(dy))


def initial_condition(nx: int, ny: int, seed: int, amplitude: float, max_mode: int) -> np.ndarray:
    """Random Fourier field of Eq. (3), normalized to unit standard deviation."""
    rng = np.random.default_rng(seed)
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    field = np.zeros((ny, nx), dtype=np.float64)
    for _ in range(max(4, 2 * max_mode)):
        kx = rng.integers(1, max_mode + 1)
        ky = rng.integers(0, max_mode + 1)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        coefficient = rng.normal()
        field += coefficient * np.sin(2.0 * np.pi * (kx * xx + ky * yy) + phase)
    std = float(field.std())
    if std > 1e-12:
        field = field / std
    return amplitude * field


def simulate_reference(nx: int, ny: int, seed: int, num_frames: int, alpha: float, snapshot_cfl: float,
                       amplitude: float = 1.0, max_mode: int = 5, solver_cfl: float = 0.25,
                       max_substeps: int = 10_000) -> tuple[np.ndarray, float, dict]:
    """Return [frames, ny, nx] snapshots, the snapshot interval and solver statistics."""
    if solver_cfl <= 0.0:
        raise ValueError("solver_cfl must be positive")
    dx, dy = 1.0 / nx, 1.0 / ny
    u = initial_condition(nx, ny, seed, amplitude, max_mode)
    frame_dt = dt_from_cfl(u, dx, dy, alpha, snapshot_cfl)
    frames = [u.copy()]
    substeps = []
    for _ in range(1, num_frames):
        remaining = float(frame_dt)
        count = 0
        while remaining > 1e-14:
            sub_dt = min(remaining, dt_from_cfl(u, dx, dy, alpha, solver_cfl))
            u = ssprk3_step(u, sub_dt, dx, dy, alpha)
            remaining -= sub_dt
            count += 1
            if count > max_substeps:
                raise RuntimeError("Exceeded the solver substep limit in one snapshot interval.")
        substeps.append(count)
        frames.append(u.copy())
    info = {
        "reference_solver": "weno5_lax_friedrichs_ssprk3",
        "solver_cfl": float(solver_cfl),
        "snapshot_interval": float(frame_dt),
        "mean_substeps_per_snapshot": float(np.mean(substeps)) if substeps else 0.0,
        "max_substeps_per_snapshot": int(max(substeps)) if substeps else 0,
    }
    return np.stack(frames, axis=0).astype(np.float32), frame_dt, info


def realized_cfl(frames: np.ndarray, dt: float, alpha: float) -> dict:
    """Snapshot CFL max|u| dt (1/dx + |alpha|/dy) of every saved frame."""
    _, ny, nx = frames.shape
    max_abs_u = np.max(np.abs(frames), axis=(1, 2)).astype(np.float64)
    cfl = max_abs_u * float(dt) * (nx + abs(float(alpha)) * ny)
    return {"max": float(np.max(cfl)), "mean": float(np.mean(cfl)), "p95": float(np.quantile(cfl, 0.95))}


def jittered_point_cloud(num_nodes: int, seed: int, jitter: float) -> np.ndarray:
    """Square lattice with each node displaced uniformly by up to ``jitter`` lattice spacings (Section 2.3)."""
    side = int(round(np.sqrt(num_nodes)))
    if side * side != num_nodes:
        raise ValueError("num_nodes must be a perfect square")
    rng = np.random.default_rng(seed)
    centers = (np.arange(side) + 0.5) / side
    yy, xx = np.meshgrid(centers, centers, indexing="ij")
    points = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1)
    points += rng.uniform(-jitter, jitter, size=points.shape) / side
    points %= 1.0
    return points.astype(np.float32)


def bilinear_sample(frames: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Periodic bilinear interpolation from [T, ny, nx] grids to [T, nodes, 1]."""
    _, ny, nx = frames.shape
    x = (positions[:, 0] % 1.0) * nx - 0.5
    y = (positions[:, 1] % 1.0) * ny - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    tx = (x - x0).astype(np.float32)
    ty = (y - y0).astype(np.float32)
    x0m, x1m, y0m, y1m = x0 % nx, (x0 + 1) % nx, y0 % ny, (y0 + 1) % ny
    values = [
        (1 - tx) * (1 - ty) * frame[y0m, x0m] + tx * (1 - ty) * frame[y0m, x1m]
        + (1 - tx) * ty * frame[y1m, x0m] + tx * ty * frame[y1m, x1m]
        for frame in frames
    ]
    return np.stack(values, axis=0)[..., None].astype(np.float32)


def periodic_knn(positions: np.ndarray, k: int) -> np.ndarray:
    """Symmetrized periodic K-nearest-neighbor graph as a [2, edges] array."""
    delta = positions[None, :, :] - positions[:, None, :]
    delta -= np.round(delta)
    distance2 = np.sum(delta * delta, axis=-1)
    np.fill_diagonal(distance2, np.inf)
    neighbors = np.argpartition(distance2, kth=int(k), axis=1)[:, : int(k)]
    source = np.repeat(np.arange(positions.shape[0]), int(k))
    edges = {(int(i), int(j)) for i, j in zip(source, neighbors.reshape(-1)) if i != j}
    edges |= {(j, i) for i, j in list(edges)}
    return np.array(sorted(edges), dtype=np.int64).T


def trajectory_plan(num_train: int, num_validation: int, num_probe: int, num_evaluation: int) -> list[str]:
    """Split of trajectory indices: training, validation, probe, then larger-step evaluation."""
    return ["train"] * num_train + ["val"] * num_validation + ["probe"] * num_probe + ["probe_ood"] * num_evaluation


def parse_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", required=True, help="folder for one (seed, KNN) setting")
    parser.add_argument("--seed", type=int, default=42, help="graph seed; trajectory seeds derive from it")
    parser.add_argument("--knn", type=int, default=6)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--num-nodes", type=int, default=1024)
    parser.add_argument("--num-frames", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--max-mode", type=int, default=5, help="largest Fourier wavenumber in Eq. (3)")
    parser.add_argument("--jitter", type=float, default=0.35, help="node jitter in lattice spacings")
    parser.add_argument("--solver-cfl", type=float, default=0.25)
    parser.add_argument("--training-snapshot-cfl", type=float, default=0.55)
    parser.add_argument("--evaluation-snapshot-cfl", type=float, default=0.85)
    parser.add_argument("--num-train", type=int, default=28)
    parser.add_argument("--num-validation", type=int, default=4)
    parser.add_argument("--num-probe", type=int, default=8, help="in-distribution evaluation trajectories")
    parser.add_argument("--num-evaluation", type=int, default=8, help="larger-step evaluation trajectories")
    parser.add_argument("--max-substeps", type=int, default=10_000)
    parser.add_argument("--evaluation-split-name", default="probe_ood",
                        help="folder name of the larger-step evaluation split; the sweep of Table 11 uses "
                             "probe_ood_cfl_100 and probe_ood_cfl_120")
    parser.add_argument("--splits", default=",".join(SPLITS),
                        help="comma-separated splits to write; e.g. probe_ood alone for the snapshot-CFL sweep "
                             "(Table 11), whose evaluation trajectories keep their initial conditions")
    # Names used by earlier versions of this script.
    aliases = {"--cfl": "training_snapshot_cfl", "--ood-cfl": "evaluation_snapshot_cfl",
               "--reference-internal-cfl": "solver_cfl", "--init-max-mode": "max_mode",
               "--num-val-trajectories": "num_validation", "--num-probe-trajectories": "num_probe",
               "--num-ood-trajectories": "num_evaluation", "--max-reference-substeps-per-frame": "max_substeps"}
    for flag, destination in aliases.items():
        kind = float if "cfl" in flag else int
        parser.add_argument(flag, dest=destination, type=kind, help=argparse.SUPPRESS)
    parser.add_argument("--num-trajectories", type=int, help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    unknown = set(arguments.splits.split(",")) - set(SPLITS)
    if unknown:
        parser.error(f"unknown split(s): {', '.join(sorted(unknown))}")
    if arguments.num_trajectories is not None:  # old interface: total count
        arguments.num_train = (arguments.num_trajectories - arguments.num_evaluation
                               - arguments.num_validation - arguments.num_probe)
    return arguments


def main(argv: list[str] | None = None) -> None:
    arguments = parse_arguments(argv)
    root = Path(arguments.output_root)
    selected = arguments.splits.split(",")
    folders = {split: split for split in SPLITS}
    folders["probe_ood"] = arguments.evaluation_split_name
    for split in selected:
        (root / folders[split]).mkdir(parents=True, exist_ok=True)
    positions = jittered_point_cloud(arguments.num_nodes, arguments.seed, arguments.jitter)
    edge_index = periodic_knn(positions, arguments.knn)
    plan = trajectory_plan(arguments.num_train, arguments.num_validation, arguments.num_probe, arguments.num_evaluation)
    cases = []
    for index, split in enumerate(plan):
        if split not in selected:
            continue
        snapshot_cfl = arguments.evaluation_snapshot_cfl if split == "probe_ood" else arguments.training_snapshot_cfl
        trajectory_seed = arguments.seed + 1009 * index
        frames, dt, info = simulate_reference(
            arguments.nx, arguments.ny, trajectory_seed, arguments.num_frames, arguments.alpha, snapshot_cfl,
            arguments.amplitude, arguments.max_mode, arguments.solver_cfl, arguments.max_substeps,
        )
        field = bilinear_sample(frames, positions)
        name = f"ScalarBurgers_traj{index:03d}"
        payload = {
            "case_name": name,
            "split_name": folders[split],
            "trajectory_index": index,
            "trajectory_seed": trajectory_seed,
            "pos": torch.from_numpy(positions),
            "edge_index": torch.from_numpy(edge_index),
            "field": torch.from_numpy(field),
            "sample_indices": torch.arange(field.shape[0] - 1, dtype=torch.long),
            "dt": float(dt),
            "alpha": float(arguments.alpha),
            "knn": int(arguments.knn),
            "cfl_reference": float(snapshot_cfl),
            "reference_info": info,
            "pde": "u_t + (u^2/2)_x + (alpha*u^2/2)_y = 0",
        }
        torch.save(payload, root / folders[split] / f"{name}.pt")
        cases.append({"case_name": name, "split": folders[split], "trajectory_seed": trajectory_seed,
                      "snapshot_cfl": float(snapshot_cfl), "snapshot_interval": float(dt),
                      "realized_snapshot_cfl": realized_cfl(frames, dt, arguments.alpha)})
        print(f"{name} -> {folders[split]}", flush=True)
    metadata = {**vars(arguments), "edge_count": int(edge_index.shape[1]), "cases": cases}
    metadata.pop("num_trajectories", None)
    metadata["output_root"] = root.name
    # A partial run (e.g. the sweep splits alone) keeps the metadata of the full setting intact.
    name = "metadata.json" if set(selected) == set(SPLITS) else "metadata_" + "_".join(folders[s] for s in selected) + ".json"
    (root / name).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
