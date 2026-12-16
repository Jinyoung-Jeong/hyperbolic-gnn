"""Checks for safely re-running the from-scratch experiment scripts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


def trajectory_digest(trajectories: list[dict]) -> str:
    """Identify the actual ordered inputs without storing machine-specific paths."""
    digest = hashlib.sha256()
    for trajectory in trajectories:
        metadata = [trajectory.get(key) for key in ("name", "dt", "alpha", "snapshot_cfl", "steps")]
        digest.update(json.dumps(metadata).encode())
        for key in ("positions", "edge_index", "states"):
            tensor = trajectory[key]
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.cpu().contiguous().numpy())
    return digest.hexdigest()


def finished_history(folder: Path, expected: dict) -> list[dict] | None:
    """An early best.pt alone is not evidence that the requested epochs finished."""
    checkpoints = {}
    for name in ("best", "last"):
        path = folder / f"{name}.pt"
        if path.is_file():
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if checkpoint.get("args") != expected:
                raise ValueError(f"{path} has different training arguments or data. Use a new output directory.")
            checkpoints[name] = checkpoint
    path = folder / "history.json"
    if not checkpoints and path.exists():
        raise ValueError(f"Cannot verify training arguments for {path}. Use a new output directory.")
    if len(checkpoints) != 2 or not path.is_file():
        return None
    try:
        history = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return None
    best, last = checkpoints["best"], checkpoints["last"]
    epochs = expected["epochs"]
    if (last.get("epoch") != epochs or last.get("history") != history or not isinstance(history, list)
            or len(history) != epochs or not best.get("model_state") or not last.get("model_state")
            or any(row.get("epoch") != i for i, row in enumerate(history, 1))):
        return None
    selected = min(history, key=lambda row: row["selection_metric"])
    if (best.get("epoch") != selected["epoch"] or best.get("selection_metric") != selected["selection_metric"]
            or best.get("history") != history[:selected["epoch"]]):
        return None
    return history


def file_digest(paths) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def rollout_files(folder: Path, trajectories: list[dict]) -> list[Path]:
    names = [trajectory["name"] for trajectory in trajectories]
    # The table collectors glob states.npz, so stray trajectories would contaminate results.
    if any(path.parent.name not in names for path in folder.glob("*/states.npz")):
        raise ValueError(f"{folder} contains different trajectories. Use a new output directory.")
    return [folder / name / filename for name in names for filename in ("states.npz", "metrics.json")]


def rollout_digest(summary: dict, files: list[Path]) -> str:
    """Include the split summary itself, not just the per-trajectory artifacts."""
    content = {key: value for key, value in summary.items() if key != "outputs_sha256"}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode())
    digest.update(file_digest(files).encode())
    return digest.hexdigest()


def finished_rollout(folder: Path, inputs: dict, files: list[Path]) -> dict | None:
    try:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if (isinstance(summary, dict) and summary.get("inputs") == inputs
                and summary.get("number_of_trajectories") == len(files) // 2
                and summary.get("outputs_sha256") == rollout_digest(summary, files)):
            return summary
    except (FileNotFoundError, ValueError):
        pass
    return None
