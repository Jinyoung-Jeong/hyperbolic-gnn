"""Evaluation-time |CFL| intervention (Section 5.3).

During an ordinary 30-step rollout of a trained + |CFL| model, the |CFL| input
of a subset of edges is replaced by its mean over all edges of the graph at
that step:

* ``highest``: the 10 % of edges with the largest |CFL| at the current state
  (recomputed every step);
* ``random``: the same number of edges drawn at random every step (control);
* ``none``: no replacement.

No model is retrained. A much larger error increase for ``highest`` than for
``random`` is consistent with selective use of the conditioning value on
high-transport edges. The interventions match the number of edges, not the
size of the change in |CFL|. The random edges are drawn from a generator seeded by the setting and
trajectory, so the control is reproducible. (The original experiment seeded it
with Python's per-process string hash, so its random draw cannot be replayed;
the reported highest-|CFL| effect does not depend on it.)

    python -m hyperbolic_gnn.analysis.intervention --checkpoint-root CHECKPOINTS --data-root DATA \
        --output-dir results/scalar_burgers
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from ..data import load_split
from ..model import load_checkpoint
from . import statistics
from .runs import SETTINGS, data_folder, find_run

MODELS = ("geometry_abs_cfl", "flux_abs_cfl")
CONDITIONS = ("none", "highest", "random")


class MeanReplacement:
    """Transport hook that sets a fraction of the edges to the graph mean of each CFL channel."""

    def __init__(self, condition: str, fraction: float = 0.10, generator: np.random.Generator | None = None):
        self.condition, self.fraction, self.generator = condition, fraction, generator

    def __call__(self, values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.condition == "none":
            return values
        abs_cfl = values["abs_cfl"]
        edges = abs_cfl.shape[0]
        count = max(1, int(self.fraction * edges))
        if self.condition == "highest":
            index = torch.topk(abs_cfl[:, 0], count).indices
        else:
            index = torch.from_numpy(self.generator.choice(edges, count, replace=False)).to(abs_cfl.device)
        replaced = {}
        for key, value in values.items():
            changed = value.clone()
            changed[index] = value.mean()
            replaced[key] = changed
        return replaced


@torch.no_grad()
def final_step_mse(model, trajectory: dict, hook, steps: int = 30) -> float:
    states = trajectory["states"]
    steps = min(steps, states.size(0) - 1)
    state = states[0].clone()
    for _ in range(steps):
        state = state + model(trajectory["positions"], trajectory["edge_index"], state, trajectory["alpha"],
                              trajectory["dt"], transport_hook=hook)
    return float(torch.mean((state - states[steps]) ** 2))


def run(checkpoint_root: str | Path, data_root: str | Path, split: str = "probe_ood", fraction: float = 0.10,
        device: str = "cpu") -> list[dict]:
    rows = []
    for model_name in MODELS:
        for seed, knn in SETTINGS:
            model, _ = load_checkpoint(find_run(checkpoint_root, seed, knn, model_name) / "best.pt", device)
            for trajectory in load_split(data_folder(data_root, seed, knn, split)):
                trajectory = {**trajectory, "positions": trajectory["positions"].to(device),
                              "edge_index": trajectory["edge_index"].to(device), "states": trajectory["states"].to(device)}
                index = int(trajectory["name"][-3:])
                row = {"model": model_name, "seed": seed, "knn": knn, "trajectory": trajectory["name"]}
                for condition in CONDITIONS:
                    generator = np.random.default_rng([seed, knn, index])
                    row[f"{condition}_final_step_mse"] = final_step_mse(
                        model, trajectory, MeanReplacement(condition, fraction, generator))
                rows.append(row)
            print(f"{model_name} seed {seed} KNN{knn}: done", flush=True)
    return rows


def summarize(rows: list[dict]) -> dict[str, dict]:
    summary = {}
    for model_name in MODELS:
        selected = [row for row in rows if row["model"] == model_name]
        means = {condition: statistics.mean([row[f"{condition}_final_step_mse"] for row in selected])
                 for condition in CONDITIONS}
        summary[model_name] = {
            "rollouts": len(selected),
            **{f"{condition}_final_step_mse": value for condition, value in means.items()},
            "highest_increase_percent": -statistics.relative_reduction(means["none"], means["highest"]),
            "random_increase_percent": -statistics.relative_reduction(means["none"], means["random"]),
        }
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="probe_ood")
    parser.add_argument("--fraction", type=float, default=0.10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    arguments = parser.parse_args(argv)
    rows = run(arguments.checkpoint_root, arguments.data_root, arguments.split, arguments.fraction, arguments.device)
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "intervention_trajectories.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (output / "intervention_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for model_name, entry in summary.items():
        print(f"{model_name}: highest-|CFL| decile {entry['highest_increase_percent']:+.1f} %, "
              f"random edges {entry['random_increase_percent']:+.1f} %")


if __name__ == "__main__":
    main()
