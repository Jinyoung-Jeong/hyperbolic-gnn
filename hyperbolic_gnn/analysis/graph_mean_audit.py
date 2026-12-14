"""Graph-mean conservation proxies and depth positivity of learned rollouts (Appendices A.1-A.2).

The learned update is not conservative by construction, and control-volume
weights are not defined on the irregular graph, so conservation is measured on
the uniform-node graph mean.

* Scalar Burgers (Appendix A.1): the initial fields have zero continuum mean,
  so drifts are normalized by the initial graph root-mean-square value. For
  each rollout the script reports the predicted and reference graph-mean drift
  and the excess error |mean(u_pred) - mean(u_ref)| at the final step.
* Shallow water (Appendix A.2): graph mass is the uniform-node mean of h,
  normalized by its initial value; positivity is checked on every predicted
  state of the rollout.

Rollouts are read from the run tree written by ``evaluate`` (NumPy only).

    python -m hyperbolic_gnn.analysis.graph_mean_audit RUN_ROOT --system scalar --output-dir results/scalar_burgers
    python -m hyperbolic_gnn.analysis.graph_mean_audit RUN_ROOT --system shallow_water --output-dir results/shallow_water
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import statistics
from .collect import load_states
from .runs import SETTINGS, find_run

DEFAULTS = {
    "scalar": {"split": "probe_ood", "models": ("geometry_abs_cfl",)},
    "shallow_water": {"split": "ood_cfl_085", "models": ("raw_no_cfl", "raw_abs_cfl", "geometry_no_cfl",
                                                          "geometry_abs_cfl", "flux_no_cfl", "flux_abs_cfl")},
}


def scalar_row(states: dict) -> dict[str, float]:
    reference, prediction = states["reference"][..., 0], states["prediction"][..., 0]
    scale = max(float(np.sqrt(np.mean(reference[0] ** 2))), 1e-12)
    initial = float(np.mean(reference[0]))
    return {
        "reference_graph_mean_drift_percent": 100.0 * abs(float(np.mean(reference[-1])) - initial) / scale,
        "predicted_graph_mean_drift_percent": 100.0 * abs(float(np.mean(prediction[-1])) - initial) / scale,
        "excess_graph_mean_error_percent": 100.0 * abs(float(np.mean(prediction[-1]) - np.mean(reference[-1]))) / scale,
    }


def shallow_water_row(states: dict) -> dict[str, float | bool]:
    reference, prediction = states["reference"], states["prediction"]
    initial_mass = float(np.mean(reference[0, :, 0]))
    depth = prediction[1:, :, 0]
    return {
        "reference_graph_mass_drift_percent": 100.0 * abs(float(np.mean(reference[-1, :, 0])) - initial_mass) / initial_mass,
        "predicted_graph_mass_drift_percent": 100.0 * abs(float(np.mean(prediction[-1, :, 0])) - initial_mass) / initial_mass,
        "excess_graph_mass_error_percent": 100.0 * abs(float(np.mean(prediction[-1, :, 0] - reference[-1, :, 0]))) / initial_mass,
        "finite": bool(np.isfinite(prediction).all()),
        "minimum_predicted_depth": float(np.nanmin(depth)),
        "positive_depth": bool(np.all(depth > 0.0)),
    }


def audit(run_root: str | Path, system: str, split: str, models: tuple[str, ...], depth: int = 4) -> list[dict]:
    rows = []
    for model in models:
        for seed, knn in SETTINGS:
            folder = find_run(run_root, seed, knn, model, depth, system) / f"rollout_{split}"
            for path in sorted(folder.glob("*/states.npz")):
                states = load_states(path)
                values = scalar_row(states) if system == "scalar" else shallow_water_row(states)
                rows.append({"model": model, "seed": seed, "knn": knn, "trajectory": path.parent.name, **values})
    return rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    summary = {}
    for model in dict.fromkeys(row["model"] for row in rows):
        selected = [row for row in rows if row["model"] == model]
        entry: dict[str, object] = {"rollouts": len(selected)}
        for key, value in selected[0].items():
            if key in {"model", "seed", "knn", "trajectory"}:
                continue
            if isinstance(value, bool):
                entry[f"all_{key}"] = all(row[key] for row in selected)
            else:
                values = [row[key] for row in selected]
                entry[key] = {"mean": statistics.mean(values), "median": float(np.median(values)), "max": max(values)}
        summary[model] = entry
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_root")
    parser.add_argument("--system", choices=sorted(DEFAULTS), default="scalar")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split")
    parser.add_argument("--models", nargs="+")
    arguments = parser.parse_args(argv)
    defaults = DEFAULTS[arguments.system]
    rows = audit(arguments.run_root, arguments.system, arguments.split or defaults["split"],
                 tuple(arguments.models or defaults["models"]))
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "graph_mean_audit_trajectories.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (output / "graph_mean_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
