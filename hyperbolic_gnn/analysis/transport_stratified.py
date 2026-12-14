"""Transport-stratified shock-region analysis (Table 10).

For every larger-step evaluation rollout of a no-CFL parent and its + |CFL|
variant (L4), the final-step reference shock set S (Eq. 16) is split into two
equal halves by the mean incoming reference |CFL| of each node: the
higher-transport and the lower-transport group. Squared errors are summed over
the eight trajectories of a setting, and for each setting the script reports

* the share of the parent's shock-region squared error in the higher-transport half,
* the relative error reduction from |CFL| conditioning in each half.

No model is rerun: the rollouts saved by ``evaluate`` are read, so this needs
NumPy only.

    python -m hyperbolic_gnn.analysis.transport_stratified RUN_ROOT --output-dir results/scalar_burgers
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..metrics import incoming_mean_abs_cfl, shock_mask, split_by_transport
from . import statistics
from .collect import load_states
from .runs import SETTINGS, find_run

FAMILIES = {"geometry": ("geometry_no_cfl", "geometry_abs_cfl"), "flux": ("flux_no_cfl", "flux_abs_cfl")}
QUANTITIES = ("higher_transport_error_share", "higher_transport_relative_gain", "lower_transport_relative_gain",
              "shock_region_relative_gain")


def setting_row(parent_dir: Path, variant_dir: Path) -> dict[str, float | int]:
    sums = dict.fromkeys(("parent_high", "parent_low", "variant_high", "variant_low"), 0.0)
    nodes = {"high": 0, "low": 0}
    trajectories = sorted(path.parent.name for path in parent_dir.glob("*/states.npz"))
    for name in trajectories:
        parent = load_states(parent_dir / name / "states.npz")
        variant = load_states(variant_dir / name / "states.npz")
        with np.load(parent_dir / name / "states.npz") as archive:
            alpha, interval = float(archive["alpha"]), float(archive["snapshot_interval"])
        reference = parent["reference"][-1, :, 0]
        if not np.array_equal(reference, variant["reference"][-1, :, 0]):
            raise ValueError(f"{name}: parent and variant rollouts have different references")
        positions, edge_index = parent["positions"], parent["edge_index"]
        mask = shock_mask(reference, edge_index, positions)
        transport = incoming_mean_abs_cfl(reference, edge_index, positions, alpha, interval)
        low, high = split_by_transport(mask, transport)
        parent_error = (parent["prediction"][-1, :, 0] - reference) ** 2
        variant_error = (variant["prediction"][-1, :, 0] - reference) ** 2
        sums["parent_high"] += float(parent_error[high].sum())
        sums["parent_low"] += float(parent_error[low].sum())
        sums["variant_high"] += float(variant_error[high].sum())
        sums["variant_low"] += float(variant_error[low].sum())
        nodes["high"] += len(high)
        nodes["low"] += len(low)
    parent_total = sums["parent_high"] + sums["parent_low"]
    variant_total = sums["variant_high"] + sums["variant_low"]
    return {
        "trajectories": len(trajectories),
        "higher_transport_nodes": nodes["high"],
        "lower_transport_nodes": nodes["low"],
        "parent_higher_transport_mse": sums["parent_high"] / nodes["high"],
        "parent_lower_transport_mse": sums["parent_low"] / nodes["low"],
        "variant_higher_transport_mse": sums["variant_high"] / nodes["high"],
        "variant_lower_transport_mse": sums["variant_low"] / nodes["low"],
        "higher_transport_error_share": 100.0 * sums["parent_high"] / parent_total,
        "higher_transport_relative_gain": statistics.relative_reduction(sums["parent_high"], sums["variant_high"]),
        "lower_transport_relative_gain": statistics.relative_reduction(sums["parent_low"], sums["variant_low"]),
        "shock_region_relative_gain": statistics.relative_reduction(parent_total, variant_total),
    }


def analyse(run_root: str | Path, split: str = "probe_ood", depth: int = 4) -> list[dict]:
    rows = []
    for family, (parent, variant) in FAMILIES.items():
        for seed, knn in SETTINGS:
            parent_dir = find_run(run_root, seed, knn, parent, depth) / f"rollout_{split}"
            variant_dir = find_run(run_root, seed, knn, variant, depth) / f"rollout_{split}"
            rows.append({"family": family, "seed": seed, "knn": knn, **setting_row(parent_dir, variant_dir)})
    return rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    summary = {}
    for family in FAMILIES:
        selected = [row for row in rows if row["family"] == family]
        entry: dict[str, object] = {"settings": len(selected)}
        for quantity in QUANTITIES:
            values = [row[quantity] for row in selected]
            entry[quantity] = {"mean": statistics.mean(values), "std": statistics.sample_std(values),
                               "sem": statistics.sem(values)}
        entry["higher_gain_exceeds_lower"] = sum(
            row["higher_transport_relative_gain"] > row["lower_transport_relative_gain"] for row in selected)
        summary[family] = entry
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="probe_ood")
    arguments = parser.parse_args(argv)
    rows = analyse(arguments.run_root, arguments.split)
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "transport_stratified_settings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (output / "transport_stratified_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for family, entry in summary.items():
        share, high, low = (entry[key] for key in QUANTITIES[:3])
        print(f"{family}: higher-transport error share {share['mean']:.1f} +/- {share['std']:.1f} %; "
              f"relative gain higher {high['mean']:.1f} +/- {high['std']:.1f} % / lower {low['mean']:.1f} +/- "
              f"{low['std']:.1f} %; higher > lower in {entry['higher_gain_exceeds_lower']}/{entry['settings']}")


if __name__ == "__main__":
    main()
