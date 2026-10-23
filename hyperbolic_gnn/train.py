"""Train one of the six primary ablation models with a one-step MSE objective."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import OneStepDataset, collate_one, trajectory_to_device
from .model import ModelConfig, PrimaryAblationGNN, PUBLIC_MODEL_NAMES


def rollout_mse(
    model: PrimaryAblationGNN,
    trajectory: dict,
    start: int,
    horizon: int,
) -> Tensor:
    field = trajectory["field"]
    steps = min(int(horizon), field.size(0) - 1 - int(start))
    state = field[start]
    losses = []
    for offset in range(steps):
        state = state + model(
            trajectory["pos"],
            trajectory["edge_index"],
            state,
            trajectory["alpha"],
            trajectory["dt"],
        )
        losses.append(F.mse_loss(state, field[start + offset + 1]))
    return torch.stack(losses).mean()


@torch.no_grad()
def validate(
    model: PrimaryAblationGNN,
    dataset: OneStepDataset,
    device: torch.device,
    rollout_horizon: int,
) -> dict[str, float]:
    model.eval()
    one_step_losses = []
    rollout_losses = []
    for sample in dataset:
        trajectory = trajectory_to_device(sample["trajectory"], device)
        step = int(sample["step"])
        state = trajectory["field"][step]
        prediction = state + model(
            trajectory["pos"],
            trajectory["edge_index"],
            state,
            trajectory["alpha"],
            trajectory["dt"],
        )
        one_step_losses.append(
            float(F.mse_loss(prediction, trajectory["field"][step + 1]).item())
        )
        rollout_losses.append(
            float(rollout_mse(model, trajectory, step, rollout_horizon).item())
        )
    one_step = sum(one_step_losses) / len(one_step_losses)
    rollout = sum(rollout_losses) / len(rollout_losses)
    return {
        "validation_one_step_mse": one_step,
        f"validation_{rollout_horizon}_step_mse": rollout,
        "selection_metric": one_step + rollout,
    }


def save_checkpoint(
    path: Path,
    model: PrimaryAblationGNN,
    optimizer: torch.optim.Optimizer,
    arguments: argparse.Namespace,
    epoch: int,
    best_metric: float,
    history: list[dict[str, float]],
) -> None:
    checkpoint_arguments = vars(arguments).copy()
    checkpoint_arguments.update(
        {
            "model": arguments.model,
            "hidden_dim": arguments.hidden_dim,
            "processor_steps": arguments.message_passing_steps,
        }
    )
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "args": checkpoint_arguments,
            "epoch": int(epoch),
            "best_metric": float(best_metric),
            "history": history,
        },
        path,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--model",
        choices=sorted(PUBLIC_MODEL_NAMES),
        default="geometry_abs_cfl",
    )
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--message-passing-steps", type=int, default=4)
    parser.add_argument("--aggregation", choices=["sum", "mean"], default="mean")
    parser.add_argument("--mlp-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--validation-rollout-steps", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    device = torch.device(arguments.device)
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_data = OneStepDataset(arguments.train_dir)
    validation_data = OneStepDataset(arguments.validation_dir)
    loader = DataLoader(
        training_data,
        batch_size=1,
        shuffle=True,
        num_workers=arguments.num_workers,
        collate_fn=collate_one,
    )
    model = PrimaryAblationGNN(
        arguments.model,
        ModelConfig(
            hidden_dim=arguments.hidden_dim,
            message_passing_steps=arguments.message_passing_steps,
            aggregation=arguments.aggregation,
            mlp_layers=arguments.mlp_layers,
            dropout=arguments.dropout,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=arguments.learning_rate,
        weight_decay=arguments.weight_decay,
    )
    history: list[dict[str, float]] = []
    best_metric = float("inf")
    for epoch in range(1, arguments.epochs + 1):
        model.train()
        losses = []
        for sample in loader:
            trajectory = trajectory_to_device(sample["trajectory"], device)
            step = int(sample["step"])
            state = trajectory["field"][step]
            prediction = state + model(
                trajectory["pos"],
                trajectory["edge_index"],
                state,
                trajectory["alpha"],
                trajectory["dt"],
            )
            loss = F.mse_loss(prediction, trajectory["field"][step + 1])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), arguments.gradient_clip)
            optimizer.step()
            losses.append(float(loss.item()))
        metrics = validate(
            model,
            validation_data,
            device,
            arguments.validation_rollout_steps,
        )
        row = {
            "epoch": epoch,
            "training_one_step_mse": sum(losses) / len(losses),
            **metrics,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if metrics["selection_metric"] < best_metric:
            best_metric = metrics["selection_metric"]
            save_checkpoint(
                output_dir / "best.pt",
                model,
                optimizer,
                arguments,
                epoch,
                best_metric,
                history,
            )
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
