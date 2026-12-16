"""Evaluate a shallow-water checkpoint with 30-step autoregressive rollouts.

MSE is taken over all three conserved variables; the shock set, overshoot and
undershoot use the water depth h, as in Table A.1.

    python -m hyperbolic_gnn.shallow_water.evaluate --data-dir generated_data/shallow_water/seed42/data_swe_knn4 \
        --checkpoint outputs/shallow_water_geometry_abs_cfl/best.pt
"""

from __future__ import annotations

import argparse
import json

import torch

from ..workflow import add_evaluation_arguments, evaluate, evaluation_targets
from .model import load_checkpoint
from .trajectories import load_split, predict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_evaluation_arguments(parser, default_split="probe,ood_cfl_085,ood_cfl_100,ood_cfl_120")
    arguments = parser.parse_args(argv)
    checkpoint, output_dir, splits = evaluation_targets(arguments, "traj_*.npz")
    device = torch.device(arguments.device)
    model, _ = load_checkpoint(checkpoint, device)
    for name, folder in splits:
        trajectories = [{**t, "positions": t["positions"].to(device), "edge_index": t["edge_index"].to(device),
                         "states": t["states"].to(device)} for t in load_split(folder)]
        summary = evaluate(model, predict, trajectories, arguments.steps, output_dir / f"rollout_{name}",
                           checkpoint=checkpoint, skip_complete=arguments.skip_complete)
        print(json.dumps({name: {k: v for k, v in summary.items() if k != "trajectories"}}, indent=2))


if __name__ == "__main__":
    main()
