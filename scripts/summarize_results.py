#!/usr/bin/env python3
"""Recompute the compact paper evidence from the released result tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "key_results.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def result(
    benchmark: str,
    comparison: str,
    metric: str,
    value: float,
    unit: str,
    n_settings: int,
    source: str,
) -> dict[str, str | float | int]:
    return {
        "benchmark": benchmark,
        "comparison": comparison,
        "metric": metric,
        "value": value,
        "unit": unit,
        "n_settings": n_settings,
        "source": source,
    }


def scalar_results() -> list[dict[str, str | float | int]]:
    source = "scalar_burgers/rollout_summary.csv"
    rows = read_csv(RESULTS / source)
    rows = [
        row
        for row in rows
        if row["depth"] == "4" and row["split"] == "probe_ood"
    ]
    values = {
        (row["model"], int(row["seed"]), int(row["knn"])): float(
            row["final_mse_mean"]
        )
        for row in rows
    }
    settings = [(seed, knn) for seed in (42, 43, 44) for knn in (4, 6)]
    families = {
        "Raw-edge": ("field_only", "field_abs_cfl"),
        "Geometry-organized": ("primitive_edge", "primitive_abs_cfl"),
        "Flux-organized": ("flux_ingredient", "flux_abs_cfl"),
    }
    output: list[dict[str, str | float | int]] = []
    gains: dict[str, list[float]] = {}
    for label, (parent, conditioned) in families.items():
        parent_values = [values[parent, *setting] for setting in settings]
        conditioned_values = [values[conditioned, *setting] for setting in settings]
        paired_gains = [
            100.0 * (before - after) / before
            for before, after in zip(parent_values, conditioned_values)
        ]
        gains[label] = paired_gains
        output.extend(
            [
                result(
                    "scalar_burgers",
                    f"{label} no CFL",
                    "mean final-step MSE",
                    statistics.mean(parent_values),
                    "MSE",
                    len(settings),
                    source,
                ),
                result(
                    "scalar_burgers",
                    f"{label} + |CFL|",
                    "mean final-step MSE",
                    statistics.mean(conditioned_values),
                    "MSE",
                    len(settings),
                    source,
                ),
                result(
                    "scalar_burgers",
                    f"{label}: + |CFL| vs no CFL",
                    "mean paired final-step MSE reduction",
                    statistics.mean(paired_gains),
                    "percent",
                    len(settings),
                    source,
                ),
            ]
        )
    for label in ("Geometry-organized", "Flux-organized"):
        differences = [
            organized - raw
            for organized, raw in zip(gains[label], gains["Raw-edge"])
        ]
        output.append(
            result(
                "scalar_burgers",
                f"{label} gain minus Raw-edge gain",
                "mean paired interaction",
                statistics.mean(differences),
                "percentage points",
                len(settings),
                source,
            )
        )
    return output


def intervention_results() -> list[dict[str, str | float | int]]:
    source = "scalar_burgers/intervention_summary.csv"
    rows = read_csv(RESULTS / source)
    output: list[dict[str, str | float | int]] = []
    for row in rows:
        label = row["family"]
        output.extend(
            [
                result(
                    "scalar_burgers",
                    f"{label}: highest-|CFL| edge decile intervention",
                    "final-step MSE increase",
                    float(row["highest_cfl_decile_increase_percent"]),
                    "percent",
                    6,
                    source,
                ),
                result(
                    "scalar_burgers",
                    f"{label}: size-matched random-edge intervention",
                    "final-step MSE increase",
                    float(row["random_edge_increase_percent"]),
                    "percent",
                    6,
                    source,
                ),
            ]
        )
    return output


def training_seed_results() -> list[dict[str, str | float | int]]:
    source = "training_seed_robustness/setting_summary.csv"
    rows = read_csv(RESULTS / source)
    gains = [float(row["relative_gain_from_means_percent"]) for row in rows]
    wins = sum(value > 0.0 for value in gains)
    n = len(gains)
    tail = sum(math.comb(n, count) for count in range(wins, n + 1)) / (2**n)
    sign_p = min(1.0, 2.0 * tail)
    return [
        result(
            "scalar_burgers",
            "Geometry-organized training-seed repetitions",
            "mean paired final-step MSE reduction",
            statistics.mean(gains),
            "percent",
            n,
            source,
        ),
        result(
            "scalar_burgers",
            "Geometry-organized training-seed repetitions",
            "two-sided exact sign-test p-value",
            sign_p,
            "p-value",
            n,
            source,
        ),
    ]


def shallow_water_results() -> list[dict[str, str | float | int]]:
    source = "shallow_water/model_summary_L4_ood_cfl_085.csv"
    rows = {row["model"]: row for row in read_csv(RESULTS / source)}
    geometry_parent = float(rows["geo_edge"]["final_mse_mean"])
    geometry_cfl = float(rows["geo_abscfl"]["final_mse_mean"])
    meshgraphnet = float(rows["mgn_style"]["final_mse_mean"])
    parent_overshoot = float(rows["geo_edge"]["overshoot_final_mean"])
    cfl_overshoot = float(rows["geo_abscfl"]["overshoot_final_mean"])
    n = int(rows["geo_abscfl"]["n_settings"])
    return [
        result(
            "shallow_water",
            "Geometry-organized no CFL",
            "mean final-step MSE",
            geometry_parent,
            "MSE",
            n,
            source,
        ),
        result(
            "shallow_water",
            "Geometry-organized + |CFL|",
            "mean final-step MSE",
            geometry_cfl,
            "MSE",
            n,
            source,
        ),
        result(
            "shallow_water",
            "Geometry-organized: + |CFL| vs no CFL",
            "mean final-step MSE reduction",
            100.0 * (geometry_parent - geometry_cfl) / geometry_parent,
            "percent",
            n,
            source,
        ),
        result(
            "shallow_water",
            "Geometry-organized + |CFL| vs MeshGraphNet-style",
            "mean final-step MSE reduction",
            100.0 * (meshgraphnet - geometry_cfl) / meshgraphnet,
            "percent",
            n,
            source,
        ),
        result(
            "shallow_water",
            "Geometry-organized: + |CFL| vs no CFL",
            "mean water-depth overshoot reduction",
            100.0 * (parent_overshoot - cfl_overshoot) / parent_overshoot,
            "percent",
            n,
            source,
        ),
    ]


def collect_results() -> list[dict[str, str | float | int]]:
    return (
        scalar_results()
        + intervention_results()
        + training_seed_results()
        + shallow_water_results()
        + cross_graph_results()
    )


def cross_graph_results() -> list[dict[str, str | float | int]]:
    source = "cross_graph/cross_graph_summary.csv"
    output = []
    for row in read_csv(RESULTS / source):
        output.append(result(
            "scalar_burgers",
            f"Geometry-organized frozen checkpoints: {row['condition']}",
            "mean paired final-step MSE reduction",
            float(row["mean_paired_final_mse_reduction_percent"]),
            "percent", int(row["n_settings"]), source,
        ))
    return output


def write_results(rows: list[dict[str, str | float | int]]) -> None:
    fieldnames = [
        "benchmark",
        "comparison",
        "metric",
        "value",
        "unit",
        "n_settings",
        "source",
    ]
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["value"] = f"{float(row['value']):.9g}"
            writer.writerow(row)


def check_results(rows: list[dict[str, str | float | int]]) -> None:
    committed = read_csv(OUTPUT)
    key_fields = ("benchmark", "comparison", "metric")
    expected = {tuple(str(row[key]) for key in key_fields): row for row in rows}
    observed = {tuple(row[key] for key in key_fields): row for row in committed}
    if expected.keys() != observed.keys():
        raise SystemExit("FAIL: results/key_results.csv has missing or extra rows")
    for key, row in expected.items():
        saved = observed[key]
        if int(saved["n_settings"]) != int(row["n_settings"]):
            raise SystemExit(f"FAIL: setting count mismatch for {key}")
        if not math.isclose(
            float(saved["value"]), float(row["value"]), rel_tol=1e-7, abs_tol=1e-9
        ):
            raise SystemExit(f"FAIL: numerical mismatch for {key}")
    print(f"PASS: verified {len(rows)} compact results from released source tables")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate results/key_results.csv instead of checking it.",
    )
    args = parser.parse_args()
    rows = collect_results()
    if args.write:
        write_results(rows)
        print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    else:
        check_results(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
