"""Evaluation of frozen checkpoints on unseen graphs (Appendix A.4, Table A.2).

The L4 Geometry no-CFL and Geometry + |CFL| checkpoints, trained on 1024-node
graphs, are evaluated without retraining on the original graph and on new
periodic jittered point clouds with 576, 1024 and 2304 nodes (graph seed =
data seed + 100000), keeping KNN4/6, the six matched settings, the eight
larger-step evaluation trajectories, the snapshot interval and the 30-step
rollout. The reference solution of each trajectory is regenerated on the grid,
checked against the released trajectory, and sampled on every target graph.

    python -m hyperbolic_gnn.analysis.cross_graph evaluate --checkpoint-root CHECKPOINTS --data-root DATA \
        --output-dir outputs/cross_graph
    python -m hyperbolic_gnn.analysis.cross_graph summarize results/cross_graph   # recompute Table A.2

The protocol (graph seeds, node counts, trajectories) is ``configs/cross_graph.json``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

from ..metrics import rollout_metrics
from . import statistics

METRICS = ("final_step_mse", "average_rollout_mse", "shock_region_mse", "overshoot", "undershoot")
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "cross_graph.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(checkpoint_root: Path, data_root: Path, protocol: dict, device: str = "cpu") -> list[dict]:
    import torch

    from .. import generate_data as generator
    from ..model import load_checkpoint
    from .runs import data_folder, find_run

    rows = []
    for seed, knn in itertools.product(protocol["data_seeds"], protocol["knn"]):
        models = {name: load_checkpoint(find_run(checkpoint_root, seed, knn, name) / "best.pt", device)[0]
                  for name in protocol["models"]}
        for index in protocol["trajectory_indices"]:
            case = torch.load(data_folder(data_root, seed, knn, protocol["split"]) / f"ScalarBurgers_traj{index:03d}.pt",
                              map_location="cpu", weights_only=True)
            if int(case["trajectory_seed"]) != seed + 1009 * index:
                raise ValueError(f"unexpected trajectory seed in trajectory {index}")
            frames, dt, _ = generator.simulate_reference(128, 128, seed + 1009 * index, protocol["rollout_steps"] + 1,
                                                         float(case["alpha"]), protocol["snapshot_cfl"])
            original = case["field"][: protocol["rollout_steps"] + 1].numpy()
            positions = case["pos"].numpy()
            replay = float(np.max(np.abs(generator.bilinear_sample(frames, positions) - original)))
            if replay > protocol["reference_replay_atol"] or not math.isclose(dt, float(case["dt"]), rel_tol=1e-12):
                raise ValueError(f"the regenerated reference does not reproduce trajectory {index}")
            graphs = [("original_1024", positions, case["edge_index"].numpy())]
            for nodes in protocol["target_nodes"]:
                target = generator.jittered_point_cloud(nodes, seed + protocol["target_graph_seed_offset"], 0.35)
                graphs.append((f"unseen_{nodes}", target, generator.periodic_knn(target, knn)))
            for condition, graph_positions, edge_index in graphs:
                reference = original if condition == "original_1024" else generator.bilinear_sample(frames, graph_positions)
                for name, model in models.items():
                    prediction = rollout(model, reference, graph_positions, edge_index, float(case["alpha"]), dt, device)
                    metrics = rollout_metrics(prediction, reference, edge_index, graph_positions)
                    rows.append({"data_seed": seed, "knn": knn, "model": name, "condition": condition,
                                 "nodes": len(graph_positions), "trajectory_index": index, "snapshot_interval": dt,
                                 "finite": bool(np.isfinite(prediction).all()),
                                 **{metric: metrics[metric] for metric in METRICS}})
        print(f"seed {seed} KNN{knn}: {len(rows)} rollouts", flush=True)
    return rows


def rollout(model, reference: np.ndarray, positions: np.ndarray, edge_index: np.ndarray, alpha: float, dt: float, device):
    import torch

    with torch.no_grad():
        positions_t = torch.as_tensor(positions, dtype=torch.float32, device=device)
        edges_t = torch.as_tensor(edge_index, dtype=torch.long, device=device)
        state = torch.as_tensor(reference[0], dtype=torch.float32, device=device)
        states = [state.cpu().numpy()]
        for _ in range(reference.shape[0] - 1):
            state = state + model(positions_t, edges_t, state, alpha, dt)
            states.append(state.cpu().numpy())
    return np.stack(states)


def summarize(case_rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Compute Table A.2 without dropping settings with zero baseline metrics.

    A zero baseline leaves the percentage and its paired mean undefined,
    even when both models have zero excursion. The absolute values stay valid.
    """
    def value(row: dict, key: str) -> float:
        return float(row[key]) if row[key] not in ("", None) else math.nan

    groups: dict[tuple, list[dict]] = {}
    for row in case_rows:
        groups.setdefault((int(row["data_seed"]), int(row["knn"]), row["condition"], row["model"]), []).append(row)
    settings = []
    for (seed, knn, condition, model), rows in sorted(groups.items()):
        settings.append({"data_seed": seed, "knn": knn, "condition": condition, "model": model, "nodes": int(rows[0]["nodes"]),
                         "trajectories": len(rows), **{key: statistics.mean([value(r, key) for r in rows]) for key in METRICS}})
    index = {(row["data_seed"], row["knn"], row["condition"], row["model"]): row for row in settings}
    conditions = sorted({row["condition"] for row in settings}, key=lambda name: (name != "original_1024", int(name.split("_")[1])))
    paired = []
    for condition in conditions:
        for seed, knn in sorted({(row["data_seed"], row["knn"]) for row in settings}):
            parent, variant = index[seed, knn, condition, "geometry_no_cfl"], index[seed, knn, condition, "geometry_abs_cfl"]
            paired.append({"data_seed": seed, "knn": knn, "condition": condition, "nodes": parent["nodes"],
                           **{f"{prefix}_{key}": row[key] for key in METRICS for prefix, row in (("no_cfl", parent), ("abs_cfl", variant))},
                           **{f"{key}_reduction_percent": (
                               math.nan if parent[key] == 0 else statistics.relative_reduction(parent[key], variant[key])
                           ) for key in METRICS}})
    summary = []
    for condition in conditions:
        rows = [row for row in paired if row["condition"] == condition]
        summary.append({"condition": condition, "nodes": rows[0]["nodes"], "settings": len(rows),
                        **{f"{prefix}_{key}": statistics.mean([row[f"{prefix}_{key}"] for row in rows])
                           for key in METRICS for prefix in ("no_cfl", "abs_cfl")},
                        **{f"mean_paired_{key}_reduction_percent": statistics.mean([row[f"{key}_reduction_percent"] for row in rows])
                           for key in METRICS},
                        "final_step_mse_wins": sum(row["final_step_mse_reduction_percent"] > 0 for row in rows)})
    return settings, paired, summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("evaluate", help="rerun the cross-graph inference")
    run.add_argument("--checkpoint-root", type=Path, required=True)
    run.add_argument("--data-root", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    run.add_argument("--device", default="cpu")
    run.add_argument("--smoke", action="store_true", help="one setting and one trajectory only")
    table = commands.add_parser("summarize", help="recompute the setting, paired and Table A.2 tables")
    table.add_argument("results_dir", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.command == "evaluate":
        protocol = json.loads(arguments.config.read_text(encoding="utf-8"))
        if arguments.smoke:
            protocol.update(data_seeds=[42], knn=[4], trajectory_indices=[40])
        rows = evaluate(arguments.checkpoint_root, arguments.data_root, protocol, arguments.device)
        arguments.output_dir.mkdir(parents=True, exist_ok=True)
        write_csv(arguments.output_dir / "case_metrics.csv", rows)
        directory = arguments.output_dir
    else:
        directory = arguments.results_dir
        rows = read_csv(directory / "case_metrics.csv")
    settings, paired, summary = summarize(rows)
    write_csv(directory / "setting_metrics.csv", settings)
    write_csv(directory / "paired_settings.csv", paired)
    write_csv(directory / "cross_graph_summary.csv", summary)
    for row in summary:
        print(f"{row['condition']}: no CFL {row['no_cfl_final_step_mse']:.5f}, + |CFL| {row['abs_cfl_final_step_mse']:.5f}, "
              f"mean paired gain {row['mean_paired_final_step_mse_reduction_percent']:.1f} %, wins {row['final_step_mse_wins']}/{row['settings']}")


if __name__ == "__main__":
    main()
