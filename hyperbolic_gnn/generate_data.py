#!/usr/bin/env python3
"""Generate the graph trajectories used by the paper's primary experiment.

The reference solution is advanced on a periodic Cartesian grid with WENO5,
Lax--Friedrichs flux splitting, and SSP-RK3. Each saved snapshot is then
interpolated onto one irregular periodic point cloud.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def flux_x(u: np.ndarray) -> np.ndarray:
    return 0.5 * u * u


def flux_y(u: np.ndarray, alpha: float) -> np.ndarray:
    return 0.5 * float(alpha) * u * u


def _weno5_left(v: np.ndarray, axis: int, eps: float = 1e-6) -> np.ndarray:
    """Fifth-order WENO reconstruction to i+1/2 from the left."""
    fm2 = np.roll(v, 2, axis=axis)
    fm1 = np.roll(v, 1, axis=axis)
    f0 = v
    fp1 = np.roll(v, -1, axis=axis)
    fp2 = np.roll(v, -2, axis=axis)

    q0 = (2.0 * fm2 - 7.0 * fm1 + 11.0 * f0) / 6.0
    q1 = (-fm1 + 5.0 * f0 + 2.0 * fp1) / 6.0
    q2 = (2.0 * f0 + 5.0 * fp1 - fp2) / 6.0

    b0 = (13.0 / 12.0) * (fm2 - 2.0 * fm1 + f0) ** 2 + 0.25 * (fm2 - 4.0 * fm1 + 3.0 * f0) ** 2
    b1 = (13.0 / 12.0) * (fm1 - 2.0 * f0 + fp1) ** 2 + 0.25 * (fm1 - fp1) ** 2
    b2 = (13.0 / 12.0) * (f0 - 2.0 * fp1 + fp2) ** 2 + 0.25 * (3.0 * f0 - 4.0 * fp1 + fp2) ** 2

    a0 = 0.1 / (eps + b0) ** 2
    a1 = 0.6 / (eps + b1) ** 2
    a2 = 0.3 / (eps + b2) ** 2
    asum = a0 + a1 + a2
    return (a0 * q0 + a1 * q1 + a2 * q2) / asum


def _weno5_right(v: np.ndarray, axis: int, eps: float = 1e-6) -> np.ndarray:
    """Fifth-order WENO reconstruction to i+1/2 from the right."""
    fm1 = np.roll(v, 1, axis=axis)
    f0 = v
    fp1 = np.roll(v, -1, axis=axis)
    fp2 = np.roll(v, -2, axis=axis)
    fp3 = np.roll(v, -3, axis=axis)

    q0 = (11.0 * fp1 - 7.0 * fp2 + 2.0 * fp3) / 6.0
    q1 = (2.0 * f0 + 5.0 * fp1 - fp2) / 6.0
    q2 = (-fm1 + 5.0 * f0 + 2.0 * fp1) / 6.0

    b0 = (13.0 / 12.0) * (fp1 - 2.0 * fp2 + fp3) ** 2 + 0.25 * (3.0 * fp1 - 4.0 * fp2 + fp3) ** 2
    b1 = (13.0 / 12.0) * (f0 - 2.0 * fp1 + fp2) ** 2 + 0.25 * (f0 - fp2) ** 2
    b2 = (13.0 / 12.0) * (fm1 - 2.0 * f0 + fp1) ** 2 + 0.25 * (fm1 - 4.0 * f0 + 3.0 * fp1) ** 2

    a0 = 0.1 / (eps + b0) ** 2
    a1 = 0.6 / (eps + b1) ** 2
    a2 = 0.3 / (eps + b2) ** 2
    asum = a0 + a1 + a2
    return (a0 * q0 + a1 * q1 + a2 * q2) / asum


def weno5_flux_derivative(
    u: np.ndarray,
    flux: np.ndarray,
    max_speed: float,
    spacing: float,
    axis: int,
) -> np.ndarray:
    """Return dF/dx from finite-difference WENO5 with LF flux splitting."""
    a = max(float(max_speed), 1e-12)
    f_plus = 0.5 * (flux + a * u)
    f_minus = 0.5 * (flux - a * u)
    interface_flux = _weno5_left(f_plus, axis=axis) + _weno5_right(f_minus, axis=axis)
    return (interface_flux - np.roll(interface_flux, 1, axis=axis)) / float(spacing)


def weno5_rhs(u: np.ndarray, dx: float, dy: float, alpha: float) -> np.ndarray:
    """Return RHS for u_t = rhs using WENO5 finite differences."""
    max_abs_u = max(float(np.max(np.abs(u))), 1e-12)
    dfdx = weno5_flux_derivative(u, flux_x(u), max_abs_u, dx, axis=1)
    dgdy = weno5_flux_derivative(u, flux_y(u, alpha), abs(float(alpha)) * max_abs_u, dy, axis=0)
    return -(dfdx + dgdy)


def ssprk3_step(u: np.ndarray, dt: float, dx: float, dy: float, alpha: float) -> np.ndarray:
    """Third-order strong-stability-preserving Runge-Kutta step."""
    u1 = u + dt * weno5_rhs(u, dx, dy, alpha)
    u2 = 0.75 * u + 0.25 * (u1 + dt * weno5_rhs(u1, dx, dy, alpha))
    return (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * weno5_rhs(u2, dx, dy, alpha))


def reference_dt_from_cfl(u: np.ndarray, dx: float, dy: float, alpha: float, cfl: float) -> float:
    max_u = max(float(np.max(np.abs(u))), 1e-12)
    return float(cfl) / (max_u / float(dx) + abs(float(alpha)) * max_u / float(dy))


def make_initial_condition(nx: int, ny: int, seed: int, mean: float, amplitude: float, max_mode: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    field = np.zeros((ny, nx), dtype=np.float64)
    terms = max(4, 2 * max_mode)
    for _ in range(terms):
        kx = rng.integers(1, max_mode + 1)
        ky = rng.integers(0, max_mode + 1)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        coeff = rng.normal()
        field += coeff * np.sin(2.0 * np.pi * (kx * xx + ky * yy) + phase)
    std = float(field.std())
    if std > 1e-12:
        field = field / std
    return mean + amplitude * field


def simulate_reference(args: argparse.Namespace, seed: int) -> tuple[np.ndarray, float, dict]:
    nx = int(args.nx)
    ny = int(args.ny)
    dx = 1.0 / nx
    dy = 1.0 / ny
    u = make_initial_condition(nx, ny, seed, float(args.mean), float(args.amplitude), int(args.init_max_mode))
    frame_dt = reference_dt_from_cfl(u, dx, dy, float(args.alpha), float(args.cfl))
    internal_cfl = float(args.reference_internal_cfl)
    if internal_cfl <= 0.0:
        raise ValueError("--reference-internal-cfl must be positive")
    frames = [u.copy()]
    substep_counts = []
    for _frame in range(1, int(args.num_frames)):
        remaining = float(frame_dt)
        count = 0
        while remaining > 1e-14:
            sub_dt = min(
                remaining,
                reference_dt_from_cfl(u, dx, dy, float(args.alpha), internal_cfl),
            )
            u = ssprk3_step(u, sub_dt, dx, dy, float(args.alpha))
            remaining -= sub_dt
            count += 1
            if count > int(args.max_reference_substeps_per_frame):
                raise RuntimeError(
                    "Exceeded the maximum number of solver substeps in one "
                    "snapshot interval. Increase the limit or solver CFL."
                )
        substep_counts.append(count)
        frames.append(u.copy())
    info = {
        "reference_solver": "weno5_ssprk3",
        "reference_internal_cfl": internal_cfl,
        "frame_dt": float(frame_dt),
        "substeps_per_saved_frame": substep_counts,
        "mean_substeps_per_saved_frame": float(np.mean(substep_counts)) if substep_counts else 0.0,
        "max_substeps_per_saved_frame": int(max(substep_counts)) if substep_counts else 0,
    }
    return np.stack(frames, axis=0).astype(np.float32), frame_dt, info


def effective_cfl_stats(frames: np.ndarray, dt: float, alpha: float) -> dict:
    _t, ny, nx = frames.shape
    dx = 1.0 / nx
    dy = 1.0 / ny
    max_abs_u = np.max(np.abs(frames), axis=(1, 2)).astype(np.float64)
    effective_cfl = max_abs_u * float(dt) * (1.0 / dx + abs(float(alpha)) / dy)
    return {
        "max_abs_u_per_frame": max_abs_u.tolist(),
        "effective_cfl_per_frame": effective_cfl.tolist(),
        "max_effective_cfl": float(np.max(effective_cfl)),
        "mean_effective_cfl": float(np.mean(effective_cfl)),
        "p95_effective_cfl": float(np.quantile(effective_cfl, 0.95)),
    }


def jittered_point_cloud(num_nodes: int, seed: int, jitter: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    side = int(round(np.sqrt(num_nodes)))
    if side * side != num_nodes:
        pts = rng.random((num_nodes, 2))
        return pts.astype(np.float32)
    xs = (np.arange(side) + 0.5) / side
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=-1)
    pts += rng.uniform(-jitter, jitter, size=pts.shape) / side
    pts %= 1.0
    return pts.astype(np.float32)


def bilinear_sample(frames: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Periodic bilinear sample from [T, ny, nx] to [T, N, 1]."""
    t, ny, nx = frames.shape
    x = (pos[:, 0] % 1.0) * nx - 0.5
    y = (pos[:, 1] % 1.0) * ny - 0.5
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    tx = (x - x0).astype(np.float32)
    ty = (y - y0).astype(np.float32)
    x0m = x0 % nx
    x1m = (x0 + 1) % nx
    y0m = y0 % ny
    y1m = (y0 + 1) % ny
    vals = []
    for frame in frames:
        v00 = frame[y0m, x0m]
        v10 = frame[y0m, x1m]
        v01 = frame[y1m, x0m]
        v11 = frame[y1m, x1m]
        val = (1 - tx) * (1 - ty) * v00 + tx * (1 - ty) * v10 + (1 - tx) * ty * v01 + tx * ty * v11
        vals.append(val)
    return np.stack(vals, axis=0)[..., None].astype(np.float32)


def periodic_knn(pos: np.ndarray, k: int, symmetrize: bool = True) -> np.ndarray:
    delta = pos[None, :, :] - pos[:, None, :]
    delta -= np.round(delta)
    dist2 = np.sum(delta * delta, axis=-1)
    np.fill_diagonal(dist2, np.inf)
    nn = np.argpartition(dist2, kth=int(k), axis=1)[:, : int(k)]
    src = np.repeat(np.arange(pos.shape[0]), int(k))
    dst = nn.reshape(-1)
    edges = {(int(i), int(j)) for i, j in zip(src, dst) if i != j}
    if symmetrize:
        edges |= {(j, i) for i, j in list(edges)}
    edge_arr = np.array(sorted(edges), dtype=np.int64).T
    return edge_arr


def split_indices(num_pairs: int, modulo: int = 5) -> dict[str, list[int]]:
    splits = {"train": [], "val": [], "probe": []}
    for t in range(num_pairs):
        r = t % modulo
        if r in {0, 1, 2}:
            splits["train"].append(t)
        elif r == 3:
            splits["val"].append(t)
        else:
            splits["probe"].append(t)
    return splits


def save_case(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--ny", type=int, default=128)
    parser.add_argument("--num-nodes", type=int, default=1024)
    parser.add_argument("--num-frames", type=int, default=64)
    parser.add_argument("--steps-per-frame", type=int, default=4, help=argparse.SUPPRESS)
    parser.add_argument(
        "--reference-solver",
        choices=["weno5_ssprk3"],
        default="weno5_ssprk3",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--reference-internal-cfl",
        type=float,
        default=0.25,
        help="Solver CFL used for adaptive WENO5/SSP-RK3 substeps (default: 0.25).",
    )
    parser.add_argument("--max-reference-substeps-per-frame", type=int, default=10000)
    parser.add_argument("--knn", type=int, default=6)
    parser.add_argument("--directed-knn", action="store_true", help="Do not symmetrize the kNN graph")
    parser.add_argument("--cfl", type=float, default=0.55, help="Training snapshot CFL.")
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--mean", type=float, default=0.0)
    parser.add_argument("--amplitude", type=float, default=1.0)
    parser.add_argument("--init-max-mode", type=int, default=5)
    parser.add_argument("--jitter", type=float, default=0.35)
    parser.add_argument("--num-trajectories", type=int, default=5)
    parser.add_argument("--num-ood-trajectories", type=int, default=1)
    parser.add_argument("--ood-amplitude", type=float, default=1.0)
    parser.add_argument(
        "--ood-cfl",
        type=float,
        default=0.85,
        help="Larger-step evaluation snapshot CFL (default: 0.85).",
    )
    parser.add_argument("--split-mode", choices=["frame", "trajectory"], default="trajectory")
    parser.add_argument("--num-val-trajectories", type=int, default=1)
    parser.add_argument("--num-probe-trajectories", type=int, default=1)
    parser.add_argument("--split-modulo", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.output_root)
    for split in ["full", "train", "val", "probe", "probe_ood"]:
        (root / split).mkdir(parents=True, exist_ok=True)
        for old in (root / split).glob("*.pt"):
            old.unlink()

    base_pos = jittered_point_cloud(int(args.num_nodes), int(args.seed), float(args.jitter))
    edge_index = periodic_knn(base_pos, int(args.knn), symmetrize=not bool(args.directed_knn))
    train_count = max(1, int(args.num_trajectories) - int(args.num_ood_trajectories))
    num_val_traj = min(max(0, int(args.num_val_trajectories)), max(0, train_count - 1))
    num_probe_traj = min(max(0, int(args.num_probe_trajectories)), max(0, train_count - num_val_traj - 1))
    num_train_traj = train_count - num_val_traj - num_probe_traj
    records = []
    for traj in range(int(args.num_trajectories)):
        is_ood = traj >= train_count
        local_args = argparse.Namespace(**vars(args))
        if is_ood:
            local_args.amplitude = float(args.ood_amplitude)
            if args.ood_cfl is not None:
                local_args.cfl = float(args.ood_cfl)
        seed = int(args.seed) + 1009 * traj
        dense, dt, reference_info = simulate_reference(local_args, seed)
        cfl_stats = effective_cfl_stats(dense, dt, float(args.alpha))
        field = bilinear_sample(dense, base_pos)
        name = f"ScalarBurgers_traj{traj:03d}"
        all_indices = list(range(field.shape[0] - 1))
        frame_splits = split_indices(field.shape[0] - 1, int(args.split_modulo))
        payload = {
            "case_name": name,
            "trajectory_index": traj,
            "trajectory_seed": seed,
            "pos": torch.from_numpy(base_pos),
            "edge_index": torch.from_numpy(edge_index),
            "field": torch.from_numpy(field),
            "dt": float(dt),
            "alpha": float(args.alpha),
            "knn": int(args.knn),
            "cfl_reference": float(local_args.cfl),
            "reference_solver": str(local_args.reference_solver),
            "reference_internal_cfl": float(local_args.reference_internal_cfl),
            "reference_info": reference_info,
            "effective_cfl_stats": cfl_stats,
            "split_mode": str(args.split_mode),
            "pde": "u_t + (u^2/2)_x + (alpha*u^2/2)_y = 0",
        }
        full_path = root / "full" / f"{name}.pt"
        save_case(full_path, payload)
        if is_ood:
            ood_payload = dict(payload)
            ood_payload["sample_indices"] = torch.tensor(all_indices, dtype=torch.long)
            ood_payload["split_name"] = "probe_ood"
            save_case(root / "probe_ood" / f"{name}.pt", ood_payload)
        elif args.split_mode == "trajectory":
            if traj < num_train_traj:
                split = "train"
            elif traj < num_train_traj + num_val_traj:
                split = "val"
            else:
                split = "probe"
            split_payload = dict(payload)
            split_payload["sample_indices"] = torch.tensor(all_indices, dtype=torch.long)
            split_payload["split_name"] = split
            save_case(root / split / f"{name}.pt", split_payload)
        else:
            for split, indices in frame_splits.items():
                split_payload = dict(payload)
                split_payload["sample_indices"] = torch.tensor(indices, dtype=torch.long)
                split_payload["split_name"] = split
                save_case(root / split / f"{name}.pt", split_payload)
        records.append(
            {
                "case_name": name,
                "role": "probe_ood" if is_ood else "train_val_probe",
                "seed": seed,
                "dt": float(dt),
                "amplitude": float(local_args.amplitude),
                "cfl": float(local_args.cfl),
                "reference_solver": str(local_args.reference_solver),
                "reference_internal_cfl": float(local_args.reference_internal_cfl),
                "reference_info": reference_info,
                "effective_cfl_stats": cfl_stats,
                "num_pairs": int(field.shape[0] - 1),
                "splits": frame_splits if args.split_mode == "frame" else {"trajectory_role": "probe_ood" if is_ood else split},
            }
        )

    metadata = {
        **vars(args),
        "edge_count": int(edge_index.shape[1]),
        "mean_out_degree": float(edge_index.shape[1] / int(args.num_nodes)),
        "cases": records,
    }
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
