"""Edge-local CFL graph neural solvers for the coupled shallow-water system (Appendix A.2).

The state at each node is U = [h, hu, hv] with gravity g = 1. Along every
directed edge the normal velocity is u_n = u n_x + v n_y, and the three
characteristic speeds are (u_n - c, u_n, u_n + c) with c = sqrt(g h), so the
edge-local CFL has one channel per wave family:

    |CFL_ij| = |(u_n - c, u_n, u_n + c)| dt / d_ij

The network is the same encoder-processor-decoder as the scalar models. The
node input is [h, hu, hv, log dt], and the edge input of each model is

* ``mgn_style``         r_ij, d_ij (matched MeshGraphNet-style baseline)
* ``raw_*``             U_i, U_j, r_ij, d_ij
* ``geometry_*``        U_i, U_j, n_ij, d_ij
* ``flux_*``            Ubar_ij, dU_ij, n_ij, d_ij, u_n, c

with the three |CFL| channels appended for the ``*_abs_cfl`` models.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor

from ..model import periodic_edge_geometry
from ..names import SHALLOW_WATER_HISTORICAL_NAMES, SHALLOW_WATER_MODELS
from ..names import public_model_name as _public_model_name
from ..nn import EncodeProcessDecode, ModelConfig

GRAVITY = 1.0
NODE_INPUT_DIM = 4  # h, hu, hv, log(dt)

# Paper names (Table A.1); see names.py for the identifiers of earlier code.
MODEL_LABELS = SHALLOW_WATER_MODELS
HISTORICAL_NAMES = SHALLOW_WATER_HISTORICAL_NAMES

BASE_EDGE_DIM = {"mgn_style": 3, "raw": 9, "geometry": 9, "flux": 11}


def public_model_name(name: str) -> str:
    """Return the paper identifier for a current or historical shallow-water model name."""
    return _public_model_name(name, "shallow_water")


def edge_transport(positions: Tensor, edge_index: Tensor, state: Tensor, snapshot_interval: Tensor | float):
    """Edge-local quantities and the wave-family CFL of every directed edge."""
    source, destination, displacement, direction, distance = periodic_edge_geometry(positions, edge_index)
    dt = torch.as_tensor(snapshot_interval, dtype=state.dtype, device=state.device)
    state_i, state_j = state[source], state[destination]
    state_average = 0.5 * (state_i + state_j)
    depth = state_average[:, 0:1].clamp_min(1e-8)
    velocity_x = state_average[:, 1:2] / depth
    velocity_y = state_average[:, 2:3] / depth
    wave_speed = torch.sqrt(GRAVITY * depth)
    normal_velocity = velocity_x * direction[:, 0:1] + velocity_y * direction[:, 1:2]
    characteristic_speeds = torch.cat([normal_velocity - wave_speed, normal_velocity, normal_velocity + wave_speed], dim=-1)
    signed_cfl = characteristic_speeds * dt / distance
    quantities = {
        "state_i": state_i,
        "state_j": state_j,
        "state_average": state_average,
        "state_jump": state_j - state_i,
        "displacement": displacement,
        "direction": direction,
        "distance": distance,
        "normal_velocity": normal_velocity,
        "wave_speed": wave_speed,
        "signed_cfl": signed_cfl,
        "abs_cfl": signed_cfl.abs(),
    }
    return quantities, source, destination


def edge_features(model_name: str, positions: Tensor, edge_index: Tensor, state: Tensor,
                  snapshot_interval: Tensor | float) -> tuple[Tensor, Tensor, Tensor]:
    """Return the edge input of one shallow-water model, with source and destination."""
    name = public_model_name(model_name)
    q, source, destination = edge_transport(positions, edge_index, state, snapshot_interval)
    if name == "mgn_style":
        return torch.cat([q["displacement"], q["distance"]], dim=-1), source, destination
    family = name.split("_", 1)[0]
    if family == "raw":
        features = [q["state_i"], q["state_j"], q["displacement"], q["distance"]]
    elif family == "geometry":
        features = [q["state_i"], q["state_j"], q["direction"], q["distance"]]
    else:
        features = [q["state_average"], q["state_jump"], q["direction"], q["distance"],
                    q["normal_velocity"], q["wave_speed"]]
    if name.endswith("_abs_cfl"):
        features.append(q["abs_cfl"])
    return torch.cat(features, dim=-1), source, destination


class ShallowWaterGNN(EncodeProcessDecode):
    """Graph neural solver for the shallow-water system."""

    def __init__(self, model_name: str = "geometry_abs_cfl", config: ModelConfig | None = None) -> None:
        self.model_name = public_model_name(model_name)
        if self.model_name == "mgn_style":
            edge_dim = BASE_EDGE_DIM["mgn_style"]
        else:
            family = self.model_name.split("_", 1)[0]
            edge_dim = BASE_EDGE_DIM[family] + (3 if self.model_name.endswith("_abs_cfl") else 0)
        super().__init__(NODE_INPUT_DIM, edge_dim, 3, config or ModelConfig())

    def forward(self, positions: Tensor, edge_index: Tensor, state: Tensor, snapshot_interval: Tensor | float) -> Tensor:
        """Return the predicted increment of [h, hu, hv] at every node."""
        dt = torch.as_tensor(snapshot_interval, dtype=state.dtype, device=state.device).reshape(1, 1)
        log_dt = torch.log(dt.clamp_min(1e-12)).expand(state.size(0), 1)
        node_input = torch.cat([state, log_dt], dim=-1)
        edge_input, source, destination = edge_features(self.model_name, positions, edge_index, state, snapshot_interval)
        return self.process(node_input, edge_input, source, destination)


def model_from_checkpoint(checkpoint: dict, device: torch.device | str = "cpu") -> ShallowWaterGNN:
    """Build a shallow-water model from a loaded checkpoint and load its weights."""
    arguments = checkpoint["args"]
    model = ShallowWaterGNN(arguments["model"], ModelConfig.from_checkpoint_args(arguments))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[ShallowWaterGNN, dict]:
    """Load a shallow-water checkpoint written by this package or by the original experiments."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    return model_from_checkpoint(checkpoint, device), checkpoint
