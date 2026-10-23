"""Evaluate a checkpoint with 30-step autoregressive rollouts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import load_torch_file, trajectory_to_device
from .model import model_from_checkpoint_args


def load_model(path: str | Path, device: torch.device):
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    model = model_from_checkpoint_args(checkpoint["args"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def rollout(model, trajectory: dict, steps: int, device: torch.device) -> dict:
    trajectory = trajectory_to_device(trajectory, device)
    field = trajectory["field"]
    used_steps = min(int(steps), field.size(0) - 1)
    state = field[0].clone()
    predictions = [state.detach().cpu()]
    truth = [field[0].detach().cpu()]
    mse = []
    for step in range(used_steps):
        state = state + model(
            trajectory["pos"],
            trajectory["edge_index"],
            state,
            trajectory["alpha"],
            trajectory["dt"],
        )
        target = field[step + 1]
        predictions.append(state.detach().cpu())
        truth.append(target.detach().cpu())
        mse.append(float(torch.mean((state - target) ** 2).item()))
    return {
        "prediction": torch.stack(predictions).numpy(),
        "truth": torch.stack(truth).numpy(),
        "positions": trajectory["pos"].detach().cpu().numpy(),
        "edge_index": trajectory["edge_index"].detach().cpu().numpy(),
        "mse": mse,
        "steps": used_steps,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    device = torch.device(arguments.device)
    paths = sorted(Path(arguments.data_dir).glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No .pt trajectories found in {arguments.data_dir}")
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, checkpoint = load_model(arguments.checkpoint, device)
    rows = []
    for path in paths:
        result = rollout(model, load_torch_file(path), arguments.steps, device)
        trajectory_dir = output_dir / path.stem
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            trajectory_dir / "states.npz",
            prediction=result["prediction"],
            truth=result["truth"],
            positions=result["positions"],
            edge_index=result["edge_index"],
        )
        row = {
            "trajectory": path.name,
            "steps": result["steps"],
            "average_rollout_mse": float(np.mean(result["mse"])),
            "final_step_mse": float(result["mse"][-1]),
            "stepwise_mse": result["mse"],
        }
        (trajectory_dir / "metrics.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8"
        )
        rows.append(row)
    summary = {
        "checkpoint": str(arguments.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "number_of_trajectories": len(rows),
        "rollout_steps": int(arguments.steps),
        "mean_final_step_mse": float(np.mean([row["final_step_mse"] for row in rows])),
        "mean_average_rollout_mse": float(
            np.mean([row["average_rollout_mse"] for row in rows])
        ),
        "trajectories": rows,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "trajectories"}, indent=2))


if __name__ == "__main__":
    main()
