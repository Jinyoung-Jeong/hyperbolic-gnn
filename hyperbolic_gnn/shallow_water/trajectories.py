"""Load shallow-water trajectories written by :mod:`hyperbolic_gnn.shallow_water.data`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_trajectory(path: str | Path) -> dict:
    with np.load(Path(path)) as archive:
        states = torch.tensor(archive["field"], dtype=torch.float32)
        return {
            "name": Path(path).stem,
            "positions": torch.tensor(archive["pos"], dtype=torch.float32),
            "edge_index": torch.tensor(archive["edge_index"], dtype=torch.long),
            "states": states,
            "dt": float(archive["dt"]),
            "snapshot_cfl": float(archive["cfl"]),
            "alpha": None,
            "steps": list(range(states.size(0) - 1)),
        }


def load_split(folder: str | Path) -> list[dict]:
    paths = sorted(Path(folder).glob("traj_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No traj_*.npz trajectories in {folder}")
    return [load_trajectory(path) for path in paths]


def predict(model, trajectory: dict, state: torch.Tensor) -> torch.Tensor:
    """Shallow-water model increment for one state of ``trajectory``."""
    return model(trajectory["positions"], trajectory["edge_index"], state, trajectory["dt"])
