"""Where the shallow-water depth excursions occur (Appendix A.2).

For every larger-step evaluation rollout (L4, snapshot CFL 0.85) of the
Geometry no-CFL parent and Geometry + |CFL|, the final-step positive excess of
h above the reference maximum and the negative excess below the reference
minimum are measured node by node. Nodes are ranked by the mean incoming
maximum wave-family |CFL| of the reference state, and the script reports which
share of the parent's total positive and negative excess lies in the
highest-transport node decile, pooled over all rollouts, together with the
pooled reduction of the overshoot and undershoot maxima.

    python -m hyperbolic_gnn.analysis.overshoot_audit RUN_ROOT --output-dir results/shallow_water
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ..metrics import shock_mask
from .collect import load_states
from .runs import SETTINGS, find_run

GRAVITY = 1.0


def incoming_wave_cfl(state: np.ndarray, positions: np.ndarray, edge_index: np.ndarray, interval: float) -> np.ndarray:
    """Mean over incoming edges of max(|u_n - c|, |u_n|, |u_n + c|) dt / d_ij (Eq. A.3)."""
    source, destination = edge_index
    displacement = positions[destination] - positions[source]
    displacement -= np.round(displacement)
    distance = np.clip(np.linalg.norm(displacement, axis=1), 1e-8, None)
    direction = displacement / distance[:, None]
    average = 0.5 * (state[source] + state[destination])
    depth = np.clip(average[:, 0], 1e-8, None)
    normal_velocity = (average[:, 1] * direction[:, 0] + average[:, 2] * direction[:, 1]) / depth
    wave_speed = np.sqrt(GRAVITY * depth)
    speeds = np.abs(np.stack([normal_velocity - wave_speed, normal_velocity, normal_velocity + wave_speed], axis=1))
    edge_cfl = speeds.max(axis=1) * interval / distance
    total, count = np.zeros(state.shape[0]), np.zeros(state.shape[0])
    np.add.at(total, destination, edge_cfl)
    np.add.at(count, destination, 1.0)
    return total / np.maximum(count, 1.0)


def rollout_row(parent: dict, variant: dict, interval: float) -> dict[str, float]:
    reference = parent["reference"][-1]
    positions, edge_index = parent["positions"], parent["edge_index"]
    top, bottom = float(reference[:, 0].max()), float(reference[:, 0].min())
    transport = incoming_wave_cfl(reference, positions, edge_index, interval)
    high_transport = transport >= np.quantile(transport, 0.9)
    steep = shock_mask(reference[:, 0], edge_index, positions)
    row = {}
    for label, states in (("parent", parent), ("variant", variant)):
        depth = states["prediction"][-1, :, 0]
        above, below = np.maximum(depth - top, 0.0), np.maximum(bottom - depth, 0.0)
        row.update({
            f"{label}_overshoot": float(above.max()), f"{label}_undershoot": float(below.max()),
            f"{label}_positive_excess": float(above.sum()), f"{label}_negative_excess": float(below.sum()),
            f"{label}_positive_excess_high_transport": float(above[high_transport].sum()),
            f"{label}_negative_excess_high_transport": float(below[high_transport].sum()),
            f"{label}_positive_excess_shock_region": float(above[steep].sum()),
            f"{label}_negative_excess_shock_region": float(below[steep].sum()),
        })
    return row


def audit(run_root: str | Path, split: str = "ood_cfl_085", depth: int = 4) -> list[dict]:
    rows = []
    for seed, knn in SETTINGS:
        parent_dir = find_run(run_root, seed, knn, "geometry_no_cfl", depth, "shallow_water") / f"rollout_{split}"
        variant_dir = find_run(run_root, seed, knn, "geometry_abs_cfl", depth, "shallow_water") / f"rollout_{split}"
        for path in sorted(parent_dir.glob("*/states.npz")):
            with np.load(path) as archive:
                interval = float(archive["snapshot_interval"])
            row = rollout_row(load_states(path), load_states(variant_dir / path.parent.name / "states.npz"), interval)
            rows.append({"seed": seed, "knn": knn, "trajectory": path.parent.name, **row})
    return rows


def summarize(rows: list[dict]) -> dict[str, float | int]:
    def total(key: str) -> float:
        return float(sum(row[key] for row in rows))

    def pooled_reduction(key: str) -> float:
        return 100.0 * (1.0 - total(f"variant_{key}") / total(f"parent_{key}"))

    return {
        "rollouts": len(rows),
        "parent_positive_excess_in_highest_transport_decile_percent":
            100.0 * total("parent_positive_excess_high_transport") / total("parent_positive_excess"),
        "parent_negative_excess_in_highest_transport_decile_percent":
            100.0 * total("parent_negative_excess_high_transport") / total("parent_negative_excess"),
        "parent_positive_excess_in_shock_region_percent":
            100.0 * total("parent_positive_excess_shock_region") / total("parent_positive_excess"),
        "parent_negative_excess_in_shock_region_percent":
            100.0 * total("parent_negative_excess_shock_region") / total("parent_negative_excess"),
        "overshoot_reduction_percent": pooled_reduction("overshoot"),
        "undershoot_reduction_percent": pooled_reduction("undershoot"),
        "rollouts_with_lower_overshoot": int(sum(row["variant_overshoot"] < row["parent_overshoot"] for row in rows)),
        "rollouts_with_lower_undershoot": int(sum(row["variant_undershoot"] < row["parent_undershoot"] for row in rows)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="ood_cfl_085")
    arguments = parser.parse_args(argv)
    rows = audit(arguments.run_root, arguments.split)
    summary = summarize(rows)
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "overshoot_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
