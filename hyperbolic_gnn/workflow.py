"""Training and rollout evaluation shared by the scalar and shallow-water systems.

Both systems follow the same protocol (Section 4.1): one-step mean-squared
error training with AdamW at a constant learning rate and gradient clipping;
the checkpoint with the lowest validation one-step MSE plus validation 8-step
rollout MSE is kept; evaluation uses 30-step autoregressive rollouts.

A trajectory is a dict with ``positions`` [N, 2], ``edge_index`` [2, E],
``states`` [T, N, C], ``dt`` (snapshot interval), ``alpha`` (scalar flux
anisotropy or ``None``), ``steps`` (training pair indices) and ``name``.
``predict(model, trajectory, state)`` returns the model's state increment.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import rollout_metrics, stepwise_mse

Trajectory = dict
Predict = Callable[[torch.nn.Module, Trajectory, torch.Tensor], torch.Tensor]

SAVED_ARGUMENTS = ("model", "hidden_dim", "message_passing_steps", "mlp_layers", "dropout", "aggregation",
                   "epochs", "learning_rate", "weight_decay", "gradient_clip", "validation_rollout_steps", "seed")


def add_training_arguments(parser: argparse.ArgumentParser, model_names, default_model: str) -> None:
    """Command-line options shared by both training entry points."""
    parser.add_argument("--data-dir", help="setting folder that contains train/ and val/")
    parser.add_argument("--train-dir", help="training split folder (default: DATA_DIR/train)")
    parser.add_argument("--validation-dir", help="validation split folder (default: DATA_DIR/val)")
    parser.add_argument("--output-dir", "--out-dir", required=True)
    parser.add_argument("--model", choices=sorted(model_names), default=default_model)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--message-passing-steps", "--processor-steps", type=int, default=4)
    parser.add_argument("--mlp-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--aggregation", choices=["mean", "sum"], default="mean")
    parser.add_argument("--learning-rate", "--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--validation-rollout-steps", "--val-horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42, help="training seed")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")


def split_folders(arguments: argparse.Namespace) -> tuple[Path, Path]:
    if arguments.train_dir and arguments.validation_dir:
        return Path(arguments.train_dir), Path(arguments.validation_dir)
    if not arguments.data_dir:
        raise SystemExit("Give --data-dir, or both --train-dir and --validation-dir.")
    root = Path(arguments.data_dir)
    return Path(arguments.train_dir or root / "train"), Path(arguments.validation_dir or root / "val")


def to_device(trajectory: Trajectory, device: torch.device) -> Trajectory:
    moved = dict(trajectory)
    moved["positions"] = trajectory["positions"].to(device=device, dtype=torch.float32)
    moved["edge_index"] = trajectory["edge_index"].to(device=device, dtype=torch.long)
    moved["states"] = trajectory["states"].to(device=device, dtype=torch.float32)
    return moved


def one_step_loss(model, predict: Predict, trajectory: Trajectory, step: int) -> torch.Tensor:
    states = trajectory["states"]
    return F.mse_loss(states[step] + predict(model, trajectory, states[step]), states[step + 1])


@torch.no_grad()
def validate(model, predict: Predict, trajectories: list[Trajectory], horizon: int) -> dict[str, float]:
    """Validation one-step MSE and ``horizon``-step rollout MSE from every start step."""
    model.eval()
    one_step, rollout = [], []
    for trajectory in trajectories:
        states = trajectory["states"]
        for start in range(states.size(0) - 1):
            one_step.append(float(one_step_loss(model, predict, trajectory, start)))
            state, errors = states[start], []
            for offset in range(min(horizon, states.size(0) - 1 - start)):
                state = state + predict(model, trajectory, state)
                errors.append(float(F.mse_loss(state, states[start + offset + 1])))
            rollout.append(float(np.mean(errors)))
    metrics = {"validation_one_step_mse": float(np.mean(one_step)),
               f"validation_{horizon}_step_rollout_mse": float(np.mean(rollout))}
    metrics["selection_metric"] = sum(metrics.values())
    return metrics


def train(model, predict: Predict, training: list[Trajectory], validation: list[Trajectory],
          arguments: argparse.Namespace, system: str) -> list[dict]:
    """Train ``model`` and write best.pt, last.pt and history.json to ``arguments.output_dir``."""
    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    device = torch.device(arguments.device)
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training = [to_device(t, device) for t in training]
    validation = [to_device(t, device) for t in validation]
    pairs = [(index, int(step)) for index, t in enumerate(training) for step in t["steps"]]
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.learning_rate, weight_decay=arguments.weight_decay)
    saved = {key: getattr(arguments, key) for key in SAVED_ARGUMENTS}
    saved["system"] = system
    history, best = [], float("inf")
    for epoch in range(1, arguments.epochs + 1):
        model.train()
        losses = []
        for pair in torch.randperm(len(pairs)).tolist():
            index, step = pairs[pair]
            loss = one_step_loss(model, predict, training[index], step)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), arguments.gradient_clip)
            optimizer.step()
            losses.append(float(loss))
        row = {"epoch": epoch, "training_one_step_mse": float(np.mean(losses)),
               **validate(model, predict, validation, arguments.validation_rollout_steps)}
        history.append(row)
        print(json.dumps(row), flush=True)
        checkpoint = {"model_state": model.state_dict(), "args": saved, "epoch": epoch,
                      "selection_metric": row["selection_metric"], "history": history}
        if row["selection_metric"] < best:
            best = row["selection_metric"]
            torch.save(checkpoint, output_dir / "best.pt")
    torch.save(checkpoint, output_dir / "last.pt")
    (output_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return history


@torch.no_grad()
def rollout(model, predict: Predict, trajectory: Trajectory, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Autoregressive rollout from the first state; returns prediction and reference [steps + 1, N, C]."""
    states = trajectory["states"]
    steps = min(int(steps), states.size(0) - 1)
    state = states[0].clone()
    predicted = [state.cpu().numpy()]
    for _ in range(steps):
        state = state + predict(model, trajectory, state)
        predicted.append(state.cpu().numpy())
    return np.stack(predicted), states[: steps + 1].cpu().numpy()


def add_evaluation_arguments(parser: argparse.ArgumentParser, default_split: str) -> None:
    parser.add_argument("--data-dir", required=True, help="setting folder, or one split folder")
    parser.add_argument("--splits", "--split", default=default_split, help="comma-separated split names")
    parser.add_argument("--checkpoint", help="checkpoint file (default: RUN_DIR/best.pt)")
    parser.add_argument("--run-dir", help="training output folder")
    parser.add_argument("--output-dir", help="default: the checkpoint's folder")
    parser.add_argument("--steps", "--rollout-steps", type=int, default=30)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # Older shallow-water commands also passed the network size; it is now read from the checkpoint.
    for flag in ("--model", "--processor-steps", "--hidden-dim", "--aggregation"):
        parser.add_argument(flag, help=argparse.SUPPRESS)


def evaluation_targets(arguments: argparse.Namespace, pattern: str) -> tuple[Path, Path, list[tuple[str, Path]]]:
    if arguments.checkpoint:
        checkpoint = Path(arguments.checkpoint)
    elif arguments.run_dir:
        checkpoint = Path(arguments.run_dir) / "best.pt"
    else:
        raise SystemExit("Give --checkpoint or --run-dir.")
    output_dir = Path(arguments.output_dir) if arguments.output_dir else checkpoint.parent
    data_dir = Path(arguments.data_dir)
    if any(data_dir.glob(pattern)):  # a split folder was given directly
        return checkpoint, output_dir, [(data_dir.name, data_dir)]
    return checkpoint, output_dir, [(name, data_dir / name) for name in arguments.splits.split(",") if name]


def evaluate(model, predict: Predict, trajectories: list[Trajectory], steps: int, output_dir: Path,
             component: int = 0) -> dict:
    """Roll out every trajectory, save its states and metrics, and return the split summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for trajectory in trajectories:
        prediction, reference = rollout(model, predict, trajectory, steps)
        positions = trajectory["positions"].cpu().numpy()
        edge_index = trajectory["edge_index"].cpu().numpy()
        metrics = rollout_metrics(prediction, reference, edge_index, positions, component)
        folder = output_dir / trajectory["name"]
        folder.mkdir(parents=True, exist_ok=True)
        extra = {} if trajectory.get("alpha") is None else {"alpha": np.float64(trajectory["alpha"])}
        np.savez_compressed(folder / "states.npz", prediction=prediction, reference=reference,
                            positions=positions, edge_index=edge_index,
                            snapshot_interval=np.float64(trajectory["dt"]),
                            snapshot_cfl=np.float64(trajectory.get("snapshot_cfl", np.nan)), **extra)
        row = {"trajectory": trajectory["name"], "steps": int(prediction.shape[0] - 1), **metrics,
               "stepwise_mse": stepwise_mse(prediction, reference).tolist()}
        (folder / "metrics.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        rows.append(row)
    keys = [key for key in rows[0] if key not in {"trajectory", "steps", "flagged", "stepwise_mse"}]
    summary = {key: float(np.nanmean([row[key] for row in rows])) for key in keys}
    summary["flagged_rollouts"] = int(sum(row["flagged"] for row in rows))
    summary["number_of_trajectories"] = len(rows)
    summary["trajectories"] = rows
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
