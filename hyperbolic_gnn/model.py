"""Edge-local CFL graph neural solvers for the scalar Burgers benchmark.

Every model shares one encoder-processor-decoder network (Section 3.2). Models
differ only in the edge input (Table 2):

* family ``raw``:       u_i, u_j, r_ij, d_ij
* family ``geometry``:  u_i, u_j, n_ij, d_ij
* family ``flux``:      ubar_ij, du_ij, n_ij, d_ij, a_ij, s_ij

and in an optional extra transport channel (Section 3.1, Eqs. 9-10):

* ``signed_cfl``           CFL_ij = a_ij dt / d_ij
* ``abs_cfl``              |CFL_ij|
* ``shuffled_signed_cfl``  CFL values reassigned by a fixed edge permutation pi   (control)
* ``shuffled_abs_cfl``     |CFL| values reassigned by the same permutation        (control)
* ``noise_control``        one uninformative value per edge, matching the extra
                           input dimension of + |CFL|                             (control)

The node input is [u_i, alpha, log dt] (Eq. 11) and one learned update is
u(t + dt) = u(t) + network(...) (Eq. 12).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .names import PRIMARY_MODELS, SCALAR_HISTORICAL_NAMES, SCALAR_MODELS
from .names import public_model_name as _public_model_name
from .nn import EncodeProcessDecode, ModelConfig

# Paper names (Tables 2-3); see names.py for the identifiers of earlier code.
MODEL_LABELS = SCALAR_MODELS
HISTORICAL_NAMES = SCALAR_HISTORICAL_NAMES

NODE_INPUT_DIM = 3  # u_i, alpha, log(dt)
BASE_EDGE_DIM = {"raw": 5, "geometry": 5, "flux": 7}

TransportHook = Callable[[dict[str, Tensor]], dict[str, Tensor]]


def public_model_name(name: str) -> str:
    """Return the paper identifier for a current or historical scalar model name."""
    return _public_model_name(name, "scalar")


def split_model_name(name: str) -> tuple[str, str]:
    family, channel = public_model_name(name).split("_", 1)
    return family, channel


def per_row(value: Tensor | float, rows: int, like: Tensor) -> Tensor:
    """Broadcast a scalar or per-row value to shape [rows, 1]."""
    value = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if value.numel() == 1:
        return value.reshape(1, 1).expand(rows, 1)
    value = value.reshape(-1, 1)
    if value.shape[0] != rows:
        raise ValueError(f"Expected a scalar or {rows} values, got {tuple(value.shape)}")
    return value


def periodic_edge_geometry(positions: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Source, destination, minimum-image displacement r_ij, unit direction n_ij and length d_ij (Eq. 6)."""
    source = edge_index[0].long()
    destination = edge_index[1].long()
    displacement = positions[destination] - positions[source]
    displacement = displacement - torch.round(displacement)
    distance = torch.linalg.norm(displacement, dim=-1, keepdim=True).clamp_min(1e-8)
    return source, destination, displacement, displacement / distance, distance


def edge_transport(
    positions: Tensor,
    edge_index: Tensor,
    state: Tensor,
    alpha: Tensor | float,
    snapshot_interval: Tensor | float,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """Edge-local quantities of Eqs. (6)-(9) for every directed edge (i, j).

    The flux is f(u) = (u^2 / 2) b with b = (1, alpha), so the edge-projected
    characteristic speed is a_ij = ubar_ij (b . n_ij).
    """
    source, destination, displacement, direction, distance = periodic_edge_geometry(positions, edge_index)
    alpha_edge = per_row(alpha, source.numel(), state)
    dt_edge = per_row(snapshot_interval, source.numel(), state)
    projection = direction[:, 0:1] + alpha_edge * direction[:, 1:2]          # b . n_ij
    state_i, state_j = state[source], state[destination]
    state_average = 0.5 * (state_i + state_j)
    projected_speed = state_average * projection                            # a_ij (Eq. 8)
    signal_speed = torch.maximum((state_i * projection).abs(), (state_j * projection).abs())  # s_ij
    signed_cfl = projected_speed * dt_edge / distance                        # CFL_ij (Eq. 9)
    quantities = {
        "state_i": state_i,
        "state_j": state_j,
        "state_average": state_average,
        "state_jump": state_j - state_i,
        "displacement": displacement,
        "direction": direction,
        "distance": distance,
        "projected_speed": projected_speed,
        "signal_speed": signal_speed,
        "signed_cfl": signed_cfl,
        "abs_cfl": signed_cfl.abs(),
    }
    return quantities, source, destination


@lru_cache(maxsize=1)
def _reference_permutations() -> dict[int, Tensor]:
    # Equal sort keys are common. Freeze the CUDA replay's index vectors, not
    # the feature values, so CPU sorting cannot change the control assignment.
    with np.load(Path(__file__).with_name("shuffle_indices.npz"), allow_pickle=False) as data:
        return {int(n): torch.from_numpy(data[n]).long() for n in data.files}


def fixed_edge_permutation(num_edges: int, device: torch.device) -> Tensor:
    """Deterministic permutation used by the shuffled controls.

    It preserves the marginal distribution of the channel while detaching each
    value from its edge.
    """
    saved = _reference_permutations().get(num_edges)
    if saved is not None:
        return saved.to(device)
    index = torch.arange(num_edges, device=device, dtype=torch.float32)
    key = torch.sin(index * 12.9898 + 78.233) * 43758.5453
    return torch.argsort(key - torch.floor(key))


def fixed_noise(num_edges: int, like: Tensor) -> Tensor:
    """Deterministic pseudorandom values in [-1, 1] used by the noise control at evaluation."""
    index = torch.arange(num_edges, device=like.device, dtype=torch.float32)
    value = torch.sin(index * 41.231 + 17.171) * 9917.31
    return (2.0 * (value - torch.floor(value)) - 1.0).to(dtype=like.dtype)[:, None]


def edge_features(
    model_name: str,
    positions: Tensor,
    edge_index: Tensor,
    state: Tensor,
    alpha: Tensor | float,
    snapshot_interval: Tensor | float,
    training: bool = False,
    transport_hook: TransportHook | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the edge input of one model, with its source and destination indices.

    ``transport_hook`` may replace the ``signed_cfl`` and ``abs_cfl`` values
    before they enter the network; it is used by the evaluation-time
    intervention of Section 5.3.
    """
    family, channel = split_model_name(model_name)
    q, source, destination = edge_transport(positions, edge_index, state, alpha, snapshot_interval)
    if transport_hook is not None:
        q.update(transport_hook({"signed_cfl": q["signed_cfl"], "abs_cfl": q["abs_cfl"]}))
    if family == "raw":
        features = [q["state_i"], q["state_j"], q["displacement"], q["distance"]]
    elif family == "geometry":
        features = [q["state_i"], q["state_j"], q["direction"], q["distance"]]
    else:
        features = [q["state_average"], q["state_jump"], q["direction"], q["distance"],
                    q["projected_speed"], q["signal_speed"]]
    if channel == "signed_cfl":
        features.append(q["signed_cfl"])
    elif channel == "abs_cfl":
        features.append(q["abs_cfl"])
    elif channel in {"shuffled_signed_cfl", "shuffled_abs_cfl"}:
        values = q["signed_cfl"] if channel == "shuffled_signed_cfl" else q["abs_cfl"]
        features.append(values[fixed_edge_permutation(source.numel(), source.device)])
    elif channel == "noise_control":
        noise = torch.randn_like(q["signed_cfl"]) if training else fixed_noise(source.numel(), state)
        features.append(noise)
    return torch.cat(features, dim=-1), source, destination


class EdgeLocalCFLGNN(EncodeProcessDecode):
    """Graph neural solver for the scalar Burgers benchmark.

    ``model_name`` is one of :data:`MODEL_LABELS` (historical names are
    accepted). The default is the paper's preferred model,
    Geometry-organized + |CFL|.
    """

    def __init__(self, model_name: str = "geometry_abs_cfl", config: ModelConfig | None = None) -> None:
        self.model_name = public_model_name(model_name)
        family, channel = split_model_name(self.model_name)
        edge_dim = BASE_EDGE_DIM[family] + (0 if channel == "no_cfl" else 1)
        super().__init__(NODE_INPUT_DIM, edge_dim, 1, config or ModelConfig())

    def forward(
        self,
        positions: Tensor,
        edge_index: Tensor,
        state: Tensor,
        alpha: Tensor | float,
        snapshot_interval: Tensor | float,
        transport_hook: TransportHook | None = None,
    ) -> Tensor:
        """Return the predicted state increment u(t + dt) - u(t) for every node."""
        rows = state.size(0)
        log_dt = torch.log(per_row(snapshot_interval, rows, state).clamp_min(1e-12))
        node_input = torch.cat([state, per_row(alpha, rows, state), log_dt], dim=-1)
        edge_input, source, destination = edge_features(
            self.model_name, positions, edge_index, state, alpha, snapshot_interval,
            training=self.training, transport_hook=transport_hook,
        )
        return self.process(node_input, edge_input, source, destination)


def model_from_checkpoint(checkpoint: dict, device: torch.device | str = "cpu") -> EdgeLocalCFLGNN:
    """Build a model from a loaded checkpoint and load its weights."""
    arguments = checkpoint["args"]
    model = EdgeLocalCFLGNN(arguments["model"], ModelConfig.from_checkpoint_args(arguments))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> tuple[EdgeLocalCFLGNN, dict]:
    """Load a scalar checkpoint written by this package or by the original experiments."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    return model_from_checkpoint(checkpoint, device), checkpoint
