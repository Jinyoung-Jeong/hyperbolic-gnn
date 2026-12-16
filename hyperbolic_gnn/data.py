"""Load scalar Burgers trajectories written by :mod:`hyperbolic_gnn.generate_data`."""

from __future__ import annotations

from pathlib import Path

import torch


def load_trajectory(path: str | Path) -> dict:
    """Return one trajectory in the format used by :mod:`hyperbolic_gnn.workflow`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    states = payload["field"].float()
    steps = payload.get("sample_indices", torch.arange(states.size(0) - 1))
    return {
        "name": payload.get("case_name", Path(path).stem),
        "positions": payload["pos"].float(),
        "edge_index": payload["edge_index"].long(),
        "states": states,
        "dt": float(payload["dt"]),
        "snapshot_cfl": float(payload.get("cfl_reference", float("nan"))),
        "alpha": float(payload["alpha"]),
        "steps": [int(step) for step in steps if 0 <= int(step) < states.size(0) - 1],
    }


def load_split(folder: str | Path) -> list[dict]:
    paths = sorted(Path(folder).glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No .pt trajectories in {folder}")
    return [load_trajectory(path) for path in paths]


def predict(model, trajectory: dict, state: torch.Tensor) -> torch.Tensor:
    """Scalar model increment for one state of ``trajectory``."""
    return model(trajectory["positions"], trajectory["edge_index"], state, trajectory["alpha"], trajectory["dt"])
