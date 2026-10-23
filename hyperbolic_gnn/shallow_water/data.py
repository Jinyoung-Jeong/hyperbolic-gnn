#!/usr/bin/env python3
"""
Data generator for two-dimensional shallow-water trajectories on irregular graphs.
For one (seed, KNN) cell: build a periodic jittered point cloud + symmetrized KNN,
generate ID (CFL 0.55) and paired OOD trajectories at CFL 0.85, 1.0, and 1.2
with the verified WENO5/SSP-RK3 shallow-water solver, sample [h,hu,hv] onto
nodes, and write protocol-aligned train/validation/probe/evaluation splits.
Use --ic-mode shock_dominated for the multi-hump dam-break regime reported in
the manuscript. The legacy name ``hard`` remains available for compatibility.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from . import reference as R


def jittered_cloud(n_side, seed, jitter=0.35):
    rng = np.random.default_rng(1000 + seed)
    g = (np.arange(n_side) + 0.5) / n_side
    xx, yy = np.meshgrid(g, g, indexing="xy")
    pos = np.stack([xx.ravel(), yy.ravel()], axis=1)
    pos = pos + rng.uniform(-1, 1, pos.shape) * jitter / n_side
    return (pos % 1.0).astype(np.float64)


def periodic_knn(pos, k):
    N = len(pos)
    d = pos[:, None, :] - pos[None, :, :]
    d = d - np.round(d)
    dist = np.sqrt((d ** 2).sum(-1))
    np.fill_diagonal(dist, np.inf)
    nn = np.argsort(dist, axis=1)[:, :k]
    es = set()
    for i in range(N):
        for j in nn[i]:
            es.add((i, int(j))); es.add((int(j), i))
    es = sorted(es)
    return np.array([[a for a, b in es], [b for a, b in es]], dtype=np.int64)


def sample_to_nodes(frames, pos):
    T, C, ny, nx = frames.shape
    x = (pos[:, 0] % 1.0) * nx - 0.5
    y = (pos[:, 1] % 1.0) * ny - 0.5
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    fx = (x - x0)[None, :]; fy = (y - y0)[None, :]
    x0m = x0 % nx; x1m = (x0 + 1) % nx; y0m = y0 % ny; y1m = (y0 + 1) % ny
    out = np.empty((T, len(pos), C), np.float32)
    for c in range(C):
        f = frames[:, c]
        out[:, :, c] = (f[:, y0m, x0m] * ((1 - fx) * (1 - fy)) + f[:, y0m, x1m] * (fx * (1 - fy))
                        + f[:, y1m, x0m] * ((1 - fx) * fy) + f[:, y1m, x1m] * (fx * fy))
    return out


def cfl_split_name(cfl):
    return f"ood_cfl_{int(round(100 * float(cfl))):03d}"


def generate_cell(out_dir, seed, knn, nx=128, num_frames=64, n_nodes_side=32,
                  jitter=0.35, cfl_id=0.55, cfl_ood_values=(0.85, 1.0, 1.2),
                  n_train=28, n_val=4, n_probe=8, n_ood=8,
                  amp_id=0.25, amp_ood=None, ic_mode="smooth"):
    out_dir.mkdir(parents=True, exist_ok=True)
    if amp_ood is None:
        amp_ood = amp_id
    cfl_ood_values = tuple(float(value) for value in cfl_ood_values)
    pos = jittered_cloud(n_nodes_side, seed, jitter=jitter)
    edge_index = periodic_knn(pos, knn)
    plan = [("train", n_train, cfl_id, amp_id), ("val", n_val, cfl_id, amp_id),
            ("probe", n_probe, cfl_id, amp_id)]
    counts = {}
    traj_seed = 10_000 * seed
    for split, n, cfl, amp in plan:
        sdir = out_dir / split; sdir.mkdir(exist_ok=True)
        for t in range(n):
            traj_seed += 1
            if ic_mode == "shock_dominated":
                frames, frame_dt, _ = R.simulate_shock_dominated(
                    nx, nx, traj_seed, num_frames, cfl=cfl
                )
            else:
                frames, frame_dt, _ = R.simulate_reference(nx, nx, traj_seed, num_frames, cfl=cfl, amp=amp)
            node_field = sample_to_nodes(frames, pos)
            np.savez_compressed(sdir / f"traj_{t:03d}.npz", pos=pos.astype(np.float32),
                                edge_index=edge_index, field=node_field,
                                dt=np.float32(frame_dt), cfl=np.float32(cfl),
                                trajectory_seed=np.int64(traj_seed), amplitude=np.float32(amp))
        counts[split] = n
    ood_seeds = [traj_seed + index + 1 for index in range(n_ood)]
    for cfl in cfl_ood_values:
        split = cfl_split_name(cfl)
        sdir = out_dir / split; sdir.mkdir(exist_ok=True)
        for t, ood_seed in enumerate(ood_seeds):
            if ic_mode == "shock_dominated":
                frames, frame_dt, _ = R.simulate_shock_dominated(
                    nx, nx, ood_seed, num_frames, cfl=cfl
                )
            else:
                frames, frame_dt, _ = R.simulate_reference(nx, nx, ood_seed, num_frames, cfl=cfl, amp=amp_ood)
            node_field = sample_to_nodes(frames, pos)
            np.savez_compressed(sdir / f"traj_{t:03d}.npz", pos=pos.astype(np.float32),
                                edge_index=edge_index, field=node_field,
                                dt=np.float32(frame_dt), cfl=np.float32(cfl),
                                trajectory_seed=np.int64(ood_seed), amplitude=np.float32(amp_ood))
        counts[split] = n_ood
    meta = dict(seed=seed, knn=knn, nx=nx, num_frames=num_frames, num_nodes=len(pos),
                edge_count=int(edge_index.shape[1]), mean_out_degree=float(edge_index.shape[1] / len(pos)),
                jitter=jitter, cfl_id=cfl_id, cfl_ood_values=list(cfl_ood_values),
                amp_id=amp_id, amp_ood=amp_ood, ic_mode=ic_mode,
                ood_trajectory_seeds=ood_seeds,
                splits=counts, system="shallow_water", reference="weno5_ssprk3", internal_cfl=0.25)
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[swe_data] seed{seed} knn{knn} ic={ic_mode}: N={len(pos)} E={edge_index.shape[1]} "
          f"splits={counts} -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", default="swe_runs")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--knn", type=int, required=True)
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--num-frames", type=int, default=64)
    ap.add_argument("--n-train", type=int, default=28)
    ap.add_argument("--n-val", type=int, default=4)
    ap.add_argument("--n-probe", type=int, default=8)
    ap.add_argument("--n-ood", type=int, default=8)
    ap.add_argument("--jitter", type=float, default=0.35)
    ap.add_argument(
        "--ic-mode",
        choices=["smooth", "shock_dominated", "hard"],
        default="smooth",
        help="Initial-condition regime. 'hard' is a legacy alias for 'shock_dominated'.",
    )
    ap.add_argument("--cfl-id", type=float, default=0.55)
    ap.add_argument("--cfl-ood", type=float, default=0.85)
    ap.add_argument("--cfl-ood-list", default="0.85,1.0,1.2")
    ap.add_argument("--amp-id", type=float, default=0.25)
    ap.add_argument("--amp-ood", type=float, default=None)
    args = ap.parse_args()
    out = Path(args.out_root) / f"seed{args.seed}" / f"data_swe_knn{args.knn}"
    cfl_values = [float(value) for value in args.cfl_ood_list.split(",") if value.strip()]
    if not cfl_values:
        cfl_values = [args.cfl_ood]
    ic_mode = "shock_dominated" if args.ic_mode == "hard" else args.ic_mode
    generate_cell(out, args.seed, args.knn, nx=args.nx, num_frames=args.num_frames,
                  jitter=args.jitter, n_train=args.n_train, n_val=args.n_val,
                  n_probe=args.n_probe, n_ood=args.n_ood, cfl_id=args.cfl_id,
                  cfl_ood_values=cfl_values, amp_id=args.amp_id,
                  amp_ood=args.amp_ood, ic_mode=ic_mode)
