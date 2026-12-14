"""Implementation-level wall-clock comparison (Appendix A.3).

Times one learned update of a Geometry + |CFL| model (L4, 1024-node KNN6
graph) and one adaptive WENO5/SSP-RK3 advance of the reference solver on its
128 x 128 grid over the same snapshot interval. After ``--warmup`` untimed
calls, the median of ``--repeats`` timed calls is reported.

* scalar Burgers: a larger-step evaluation trajectory (snapshot CFL 0.85);
* shallow water: the learned update on an evaluation graph state, and the
  reference advance of a smooth-regime case (initial-condition seed of the first
  evaluation trajectory) over its snapshot interval at snapshot CFL 0.85.

The two methods run on different hardware and in different languages, so the
ratio is a practical comparison of these implementations, not an
algorithm-independent speed-up. The paper's values were measured on an NVIDIA
RTX PRO 6000 Blackwell Max-Q GPU (learned update) and the server CPU (WENO);
``results/runtime/runtime.json`` holds that measurement.

    python -m hyperbolic_gnn.analysis.runtime --checkpoint-root CHECKPOINTS --data-root DATA \
        --shallow-water-checkpoint-root SWE_CHECKPOINTS --shallow-water-data-root SWE_DATA --output-dir outputs/runtime
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from .. import generate_data as scalar
from ..data import load_trajectory
from ..model import load_checkpoint
from ..shallow_water import reference as shallow_water
from ..shallow_water.model import load_checkpoint as load_shallow_water_checkpoint
from ..shallow_water.trajectories import load_trajectory as load_shallow_water_trajectory
from .runs import data_folder, find_run


def median_seconds(function, warmup: int, repeats: int, device: torch.device | None = None) -> float:
    def synchronize():
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(warmup):
        function()
    synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        synchronize()
        samples.append(time.perf_counter() - start)
    return float(np.median(samples))


def advance_interval(system: str, state: np.ndarray, interval: float, solver_cfl: float = 0.25, alpha: float = 0.5):
    spacing = 1.0 / state.shape[-1]
    remaining = interval
    while remaining > 1e-14:
        if system == "scalar":
            dt = min(remaining, scalar.dt_from_cfl(state, spacing, spacing, alpha, solver_cfl))
            state = scalar.ssprk3_step(state, dt, spacing, spacing, alpha)
        else:
            dt = min(remaining, shallow_water.dt_from_cfl(state, spacing, spacing, solver_cfl))
            state = shallow_water.ssprk3_step(state, dt, spacing, spacing)
        remaining -= dt
    return state


@torch.no_grad()
def scalar_runtime(checkpoint_root, data_root, device, warmup, repeats, seed=42, knn=6) -> dict:
    model, _ = load_checkpoint(find_run(checkpoint_root, seed, knn, "geometry_abs_cfl") / "best.pt", device)
    path = data_folder(data_root, seed, knn, "probe_ood") / "ScalarBurgers_traj040.pt"
    trajectory = load_trajectory(path)
    positions, edges = trajectory["positions"].to(device), trajectory["edge_index"].to(device)
    state = trajectory["states"][0].to(device)
    learned = median_seconds(lambda: state + model(positions, edges, state, trajectory["alpha"], trajectory["dt"]),
                             warmup, repeats, device)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    grid = scalar.initial_condition(128, 128, int(payload["trajectory_seed"]), 1.0, 5)
    reference = median_seconds(lambda: advance_interval("scalar", grid, trajectory["dt"]), warmup, repeats)
    return {"nodes": int(positions.shape[0]), "directed_edges": int(edges.shape[1]), "snapshot_interval": trajectory["dt"],
            "learned_median_seconds": learned, "reference_median_seconds": reference}


@torch.no_grad()
def shallow_water_runtime(checkpoint_root, data_root, device, warmup, repeats, seed=42, knn=6) -> dict:
    model, _ = load_shallow_water_checkpoint(find_run(checkpoint_root, seed, knn, "geometry_abs_cfl", 4, "shallow_water")
                                             / "best.pt", device)
    trajectory = load_shallow_water_trajectory(data_folder(data_root, seed, knn, "ood_cfl_085", "shallow_water") / "traj_000.npz")
    positions, edges = trajectory["positions"].to(device), trajectory["edge_index"].to(device)
    state = trajectory["states"][0].to(device)
    learned = median_seconds(lambda: state + model(positions, edges, state, trajectory["dt"]), warmup, repeats, device)
    grid = shallow_water.smooth_initial_condition(128, 128, 10_000 * seed + 41, amplitude=0.25)
    interval = shallow_water.dt_from_cfl(grid, 1 / 128, 1 / 128, 0.85)
    reference = median_seconds(lambda: advance_interval("shallow_water", grid, interval), warmup, repeats)
    return {"nodes": int(positions.shape[0]), "directed_edges": int(edges.shape[1]), "snapshot_interval": interval,
            "learned_median_seconds": learned, "reference_median_seconds": reference}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--shallow-water-checkpoint-root", required=True)
    parser.add_argument("--shallow-water-data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args(argv)
    device = torch.device(arguments.device)
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or platform.machine()
    report = {
        "scalar": scalar_runtime(arguments.checkpoint_root, arguments.data_root, device, arguments.warmup, arguments.repeats),
        "shallow_water": shallow_water_runtime(arguments.shallow_water_checkpoint_root, arguments.shallow_water_data_root,
                                               device, arguments.warmup, arguments.repeats),
    }
    for entry in report.values():
        entry.update({"learned_device": str(device), "learned_hardware": hardware, "reference_hardware": "CPU (NumPy)",
                      "warmup": arguments.warmup, "repeats": arguments.repeats})
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "runtime.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for system, entry in report.items():
        print(f"{system}: learned {1000 * entry['learned_median_seconds']:.2f} ms, WENO {1000 * entry['reference_median_seconds']:.1f} ms, "
              f"ratio {entry['reference_median_seconds'] / entry['learned_median_seconds']:.1f}")


if __name__ == "__main__":
    main()
