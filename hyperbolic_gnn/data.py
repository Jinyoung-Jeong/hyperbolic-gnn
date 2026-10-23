"""Dataset utilities shared by training and rollout evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


def load_torch_file(path: str | Path) -> dict[str, Any]:
    return torch.load(Path(path), map_location="cpu", weights_only=True)


class OneStepDataset(Dataset):
    """All consecutive snapshot pairs stored in a trajectory split."""

    def __init__(self, directory: str | Path) -> None:
        self.paths = sorted(Path(directory).glob("*.pt"))
        if not self.paths:
            raise FileNotFoundError(f"No .pt trajectories found in {directory}")
        self.trajectories = [load_torch_file(path) for path in self.paths]
        self.samples: list[tuple[int, int]] = []
        for trajectory_index, trajectory in enumerate(self.trajectories):
            state_count = int(trajectory["field"].size(0))
            indices = trajectory.get("sample_indices", range(state_count - 1))
            self.samples.extend(
                (trajectory_index, int(step))
                for step in indices
                if 0 <= int(step) < state_count - 1
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        trajectory_index, step = self.samples[index]
        return {"trajectory": self.trajectories[trajectory_index], "step": step}


def collate_one(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return batch[0]


def trajectory_to_device(
    trajectory: dict[str, Any], device: torch.device
) -> dict[str, Any]:
    return {
        "pos": trajectory["pos"].to(device=device, dtype=torch.float32),
        "edge_index": trajectory["edge_index"].to(device=device, dtype=torch.long),
        "field": trajectory["field"].to(device=device, dtype=torch.float32),
        "dt": float(trajectory["dt"]),
        "alpha": float(trajectory["alpha"]),
        "case_name": trajectory.get("case_name", "trajectory"),
    }
