"""Evaluate a scalar Burgers checkpoint with 30-step autoregressive rollouts.

For every trajectory the rollout states and the paper's metrics (final-step and
average rollout MSE, shock-region MSE, overshoot, undershoot, graph total
variation, flagged rollout) are written to OUTPUT_DIR/<split>/<trajectory>/,
and the split means to OUTPUT_DIR/<split>/summary.json.

    python -m hyperbolic_gnn.evaluate --data-dir generated_data/seed42/data_scalar_knn4 \
        --checkpoint outputs/scalar_geometry_abs_cfl/best.pt
"""

from __future__ import annotations

import argparse
import json

import torch

from .data import load_split, predict
from .model import load_checkpoint
from .workflow import add_evaluation_arguments, evaluate, evaluation_targets


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_evaluation_arguments(parser, default_split="probe_ood")
    arguments = parser.parse_args(argv)
    checkpoint, output_dir, splits = evaluation_targets(arguments, "*.pt")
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
