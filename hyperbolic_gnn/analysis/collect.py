"""Recompute rollout metrics from saved states and tabulate them per trajectory and per setting.

Rollouts are found in the run tree written by the training and evaluation
commands (and by the original experiments):

    RUN_ROOT/seed<S>/scalar_knn<K>/<model>_L<depth>/rollout_<split>/<trajectory>/states.npz
    RUN_ROOT/seed<S>/swe_knn<K>/<model>_L<depth>/rollout_<split>/<trajectory>/states.npz

Every metric is recomputed from the saved prediction and reference with
:mod:`hyperbolic_gnn.metrics`, so the tables do not depend on the code that ran
the rollout. Historical model and split names are mapped to the paper's names;
runs of models that the paper does not report are skipped and listed.

    python -m hyperbolic_gnn.analysis.collect RUN_ROOT --output-dir results/scalar_burgers

writes ``trajectory_metrics.csv`` (one row per rollout) and
``setting_metrics.csv`` (means over the trajectories of one seed, KNN, model,
depth and split, with the number of flagged rollouts). ``--stepwise`` also
writes ``stepwise_mse.csv`` with MSE_k for every rollout step k.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..metrics import rollout_metrics, stepwise_mse
from ..names import PRIMARY_MODELS, SCALAR_SPLITS, SHALLOW_WATER_SPLITS, public_model_name, public_split_name

RUN_PATTERN = re.compile(
    r"seed(?P<seed>\d+)/(?P<system>scalar|swe)_knn(?P<knn>\d+)/(?P<model>\w+?)_L(?P<depth>\d+)/"
    r"rollout_(?P<split>[^/]+)/(?P<trajectory>[^/]+)/states\.npz$"
)
METRICS = ("final_step_mse", "average_rollout_mse", "shock_region_mse", "overshoot", "undershoot",
           "final_step_total_variation", "reference_final_step_total_variation")
KEYS = ("system", "seed", "knn", "model", "depth", "split")


def load_states(path: str | Path) -> dict[str, np.ndarray | float]:
    """Read a rollout written by this package or by the original experiments."""
    with np.load(Path(path)) as archive:
        names = set(archive.files)
        if "prediction" in names:
            prediction, reference, positions = archive["prediction"], archive["reference"], archive["positions"]
        else:  # original experiments
            prediction, reference, positions = archive["pred"], archive["truth"], archive["pos"]
        return {
            "prediction": prediction.astype(np.float64),
            "reference": reference.astype(np.float64),
            "positions": positions.astype(np.float64),
            "edge_index": archive["edge_index"].astype(np.int64),
            "snapshot_cfl": float(archive["snapshot_cfl"]) if "snapshot_cfl" in names else math.nan,
            "dt": float(archive["snapshot_interval"]) if "snapshot_interval" in names else math.nan,
        }


def describe(relative_path: str) -> dict[str, object] | None:
    """Setting, model, depth, split and trajectory of one rollout, or None if it is not a paper run."""
    match = RUN_PATTERN.search(relative_path)
    if match is None:
        return None
    system = "scalar" if match["system"] == "scalar" else "shallow_water"
    try:
        model = public_model_name(match["model"], system)
        split = public_split_name(match["split"], system)
    except ValueError:
        return None
    return {"system": system, "seed": int(match["seed"]), "knn": int(match["knn"]), "model": model,
            "depth": int(match["depth"]), "split": split, "trajectory": match["trajectory"]}


def collect(run_root: str | Path, stepwise: bool = False, only: list[str] | None = None,
            *, strict: bool = False) -> tuple[list[dict], list[dict], list[str]]:
    """Return trajectory rows, stepwise rows and the run folders that were skipped.

    ``only`` restricts the search to sub-folders of the run tree, such as ``seed42/scalar_knn4``.
    """
    root = Path(run_root)
    rows, steps, skipped = [], [], set()
    paths = [path for prefix in (only or [""]) for path in (root / prefix).rglob("states.npz")]
    for path in sorted(set(paths)):
        relative = path.relative_to(root).as_posix()
        info = describe(relative)
        if info is None:
            skipped.add(str(Path(relative).parents[2]))
            continue
        states = load_states(path)
        if strict:
            if not all(np.isfinite(states[k]).all() for k in ("reference", "prediction", "positions", "snapshot_cfl")):
                raise ValueError(f"Missing or non-finite replay input: {relative}")
            if states["prediction"].shape != states["reference"].shape:
                raise ValueError(f"Mismatched replay arrays: {relative}")
        default_cfl = (SCALAR_SPLITS if info["system"] == "scalar" else SHALLOW_WATER_SPLITS)[info["split"]]
        snapshot_cfl = states["snapshot_cfl"] if math.isfinite(states["snapshot_cfl"]) else default_cfl
        metrics = rollout_metrics(states["prediction"], states["reference"], states["edge_index"], states["positions"])
        rows.append({**info, "snapshot_cfl": snapshot_cfl, "steps": int(states["prediction"].shape[0] - 1), **metrics})
        if stepwise:
            for step, value in enumerate(stepwise_mse(states["prediction"], states["reference"])):
                steps.append({**info, "step": step, "mse": float(value), "dt": states["dt"]})
    return rows, steps, sorted(skipped)


def paired_steps(steps: list[dict]) -> list[dict]:
    """L4, the six paired models, and both endpoints of the time-step sweep."""
    return [row for row in steps if row["depth"] == 4 and row["model"] in PRIMARY_MODELS
            and row["split"] in ("probe_ood", "probe_ood_cfl_120")]


def aggregate(rows: list[dict]) -> list[dict]:
    """Means over the trajectories of each (system, seed, KNN, model, depth, split)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in KEYS)].append(row)
    table = []
    for key, members in sorted(groups.items()):
        entry = dict(zip(KEYS, key))
        entry["snapshot_cfl"] = members[0]["snapshot_cfl"]
        entry["trajectories"] = len(members)
        for metric in METRICS:
            values = np.array([member[metric] for member in members], dtype=np.float64)
            entry[metric] = float(np.nanmean(values)) if np.isfinite(values).any() else math.nan
        entry["flagged_rollouts"] = int(sum(bool(member["flagged"]) for member in members))
        entry["source"] = "recomputed from the saved rollout states"
        table.append(entry)
    return table


def update_table(path: Path, rows: list[dict]) -> list[dict]:
    """Replace the rows of an existing setting table that ``rows`` cover, and keep all others."""
    key = lambda row: tuple(str(row[name]) for name in KEYS)  # noqa: E731
    new = {key(row): row for row in rows}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        old = list(csv.DictReader(handle))
    merged = [new.pop(key(row), row) for row in old]
    return merged + list(new.values())


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.10g}" if isinstance(value, float) else value) for key, value in row.items()})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stepwise", action="store_true", help="also write stepwise_mse.csv")
    parser.add_argument("--only", action="append", help="search only this sub-folder of RUN_ROOT (repeatable)")
    parser.add_argument("--update", help="existing setting_metrics.csv whose matching rows are replaced; others are kept")
    arguments = parser.parse_args(argv)
    rows, steps, skipped = collect(arguments.run_root, arguments.stepwise, arguments.only)
    if not rows:
        raise SystemExit(f"No paper rollouts found under {arguments.run_root}")
    output = Path(arguments.output_dir)
    write_csv(output / "trajectory_metrics.csv", rows)
    settings = aggregate(rows)
    write_csv(output / "setting_metrics.csv", update_table(Path(arguments.update), settings) if arguments.update else settings)
    if steps:
        write_csv(output / "stepwise_mse.csv", steps)
    print(f"{len(rows)} rollouts -> {output}")
    if skipped:
        print(f"Skipped {len(skipped)} run folders of models or splits that the paper does not report:")
        for folder in skipped:
            print("  " + folder)


if __name__ == "__main__":
    main()
