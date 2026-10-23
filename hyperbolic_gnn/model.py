"""Graph neural solvers used in the paper's primary representation ablation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class ModelConfig:
    hidden_dim: int = 64
    message_passing_steps: int = 4
    mlp_layers: int = 2
    dropout: float = 0.0
    aggregation: str = "mean"


PUBLIC_MODEL_NAMES = {
    "raw_no_cfl": "Raw-edge (no CFL)",
    "raw_abs_cfl": "Raw-edge + |CFL|",
    "geometry_no_cfl": "Geometry-organized (no CFL)",
    "geometry_abs_cfl": "Geometry-organized + |CFL|",
    "flux_no_cfl": "Flux-organized (no CFL)",
    "flux_abs_cfl": "Flux-organized + |CFL|",
}

CHECKPOINT_MODEL_NAMES = {
    "field_only": "raw_no_cfl",
    "field_abs_cfl": "raw_abs_cfl",
    "primitive_edge": "geometry_no_cfl",
    "primitive_abs_cfl": "geometry_abs_cfl",
    "flux_ingredient": "flux_no_cfl",
    "flux_abs_cfl": "flux_abs_cfl",
    **{name: name for name in PUBLIC_MODEL_NAMES},
}


def _scalar_feature(
    value: Tensor | float,
    rows: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    feature = torch.as_tensor(value, dtype=dtype, device=device)
    if feature.numel() == 1:
        return feature.reshape(1, 1).expand(rows, 1)
    if feature.ndim == 1:
        feature = feature[:, None]
    if feature.shape == (rows, 1):
        return feature
    raise ValueError(f"Expected a scalar or [{rows}, 1], got {tuple(feature.shape)}")


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        layers: int,
        dropout: float,
        normalize: bool = True,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(max(1, layers)):
            modules.append(nn.Linear(current_dim, hidden_dim))
            modules.append(nn.SiLU())
            if dropout > 0:
                modules.append(nn.Dropout(dropout))
            current_dim = hidden_dim
        modules.append(nn.Linear(current_dim, output_dim))
        if normalize:
            modules.append(nn.LayerNorm(output_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)


def periodic_edge_geometry(
    positions: Tensor,
    edge_index: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return source, destination, unit direction, and minimum-image distance."""
    source = edge_index[0].long()
    destination = edge_index[1].long()
    displacement = positions[destination] - positions[source]
    displacement = displacement - torch.round(displacement)
    distance = torch.linalg.norm(displacement, dim=-1, keepdim=True).clamp_min(1e-8)
    direction = displacement / distance
    return source, destination, direction, distance


def edge_transport_quantities(
    positions: Tensor,
    edge_index: Tensor,
    state: Tensor,
    alpha: Tensor | float,
    snapshot_interval: Tensor | float,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """Construct the common edge-local quantities used by all six models."""
    source, destination, direction, distance = periodic_edge_geometry(positions, edge_index)
    displacement = positions[destination] - positions[source]
    displacement = displacement - torch.round(displacement)
    alpha_edge = _scalar_feature(alpha, source.numel(), state.dtype, state.device)
    dt_edge = _scalar_feature(snapshot_interval, source.numel(), state.dtype, state.device)
    source_state = state[source]
    destination_state = state[destination]
    edge_average = 0.5 * (source_state + destination_state)
    projected_speed = edge_average * (
        direction[:, 0:1] + alpha_edge * direction[:, 1:2]
    )
    source_speed = source_state * (
        direction[:, 0:1] + alpha_edge * direction[:, 1:2]
    )
    destination_speed = destination_state * (
        direction[:, 0:1] + alpha_edge * direction[:, 1:2]
    )
    wave_speed = torch.maximum(source_speed.abs(), destination_speed.abs())
    cfl_magnitude = (projected_speed * dt_edge / distance).abs()
    quantities = {
        "source_state": source_state,
        "destination_state": destination_state,
        "state_average": edge_average,
        "state_jump": destination_state - source_state,
        "displacement": displacement,
        "direction": direction,
        "distance": distance,
        "projected_speed": projected_speed,
        "wave_speed": wave_speed,
        "cfl_magnitude": cfl_magnitude,
    }
    return quantities, source, destination


def ablation_edge_features(
    model_name: str,
    positions: Tensor,
    edge_index: Tensor,
    state: Tensor,
    alpha: Tensor | float,
    snapshot_interval: Tensor | float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the paper-defined edge input for one primary ablation model."""
    if model_name not in PUBLIC_MODEL_NAMES:
        raise ValueError(f"Unknown model {model_name!r}")
    quantities, source, destination = edge_transport_quantities(
        positions, edge_index, state, alpha, snapshot_interval
    )
    if model_name.startswith("raw_"):
        features = [
            quantities["source_state"],
            quantities["destination_state"],
            quantities["displacement"],
            quantities["distance"],
        ]
    elif model_name.startswith("geometry_"):
        features = [
            quantities["source_state"],
            quantities["destination_state"],
            quantities["direction"],
            quantities["distance"],
        ]
    else:
        features = [
            quantities["state_average"],
            quantities["state_jump"],
            quantities["direction"],
            quantities["distance"],
            quantities["projected_speed"],
            quantities["wave_speed"],
        ]
    if model_name.endswith("_abs_cfl"):
        features.append(quantities["cfl_magnitude"])
    return torch.cat(features, dim=-1), source, destination


def geometry_cfl_edge_features(
    positions: Tensor,
    edge_index: Tensor,
    state: Tensor,
    alpha: Tensor | float,
    snapshot_interval: Tensor | float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Backward-compatible constructor for Geometry-organized + |CFL|."""
    return ablation_edge_features(
        "geometry_abs_cfl",
        positions,
        edge_index,
        state,
        alpha,
        snapshot_interval,
    )


class MessagePassingLayer(nn.Module):
    def __init__(self, hidden_dim: int, layers: int, dropout: float, aggregation: str) -> None:
        super().__init__()
        if aggregation not in {"sum", "mean"}:
            raise ValueError("aggregation must be 'sum' or 'mean'")
        self.aggregation = aggregation
        self.edge_mlp = MLP(3 * hidden_dim, hidden_dim, hidden_dim, layers, dropout)
        self.node_mlp = MLP(2 * hidden_dim, hidden_dim, hidden_dim, layers, dropout)

    def forward(
        self,
        node_latent: Tensor,
        edge_latent: Tensor,
        source: Tensor,
        destination: Tensor,
    ) -> tuple[Tensor, Tensor]:
        edge_update = self.edge_mlp(
            torch.cat(
                [node_latent[source], node_latent[destination], edge_latent], dim=-1
            )
        )
        edge_latent = edge_latent + edge_update
        aggregated = torch.zeros_like(node_latent)
        aggregated.index_add_(0, destination, edge_latent)
        if self.aggregation == "mean":
            degree = torch.zeros(
                node_latent.size(0), 1, device=node_latent.device, dtype=node_latent.dtype
            )
            degree.index_add_(
                0,
                destination,
                torch.ones(
                    destination.numel(),
                    1,
                    device=node_latent.device,
                    dtype=node_latent.dtype,
                ),
            )
            aggregated = aggregated / degree.clamp_min(1.0)
        node_update = self.node_mlp(torch.cat([node_latent, aggregated], dim=-1))
        return node_latent + node_update, edge_latent


class PrimaryAblationGNN(nn.Module):
    """Shared architecture for the six primary edge-representation models."""

    def __init__(
        self,
        model_name: str = "geometry_abs_cfl",
        config: ModelConfig | None = None,
    ) -> None:
        super().__init__()
        if model_name not in PUBLIC_MODEL_NAMES:
            raise ValueError(f"Unknown model {model_name!r}")
        self.model_name = model_name
        self.config = config or ModelConfig()
        if self.config.aggregation not in {"sum", "mean"}:
            raise ValueError("aggregation must be 'sum' or 'mean'")
        hidden_dim = int(self.config.hidden_dim)
        self.node_encoder = MLP(
            3,
            hidden_dim,
            hidden_dim,
            self.config.mlp_layers,
            self.config.dropout,
        )
        edge_dimension = {
            "raw_no_cfl": 5,
            "raw_abs_cfl": 6,
            "geometry_no_cfl": 5,
            "geometry_abs_cfl": 6,
            "flux_no_cfl": 7,
            "flux_abs_cfl": 8,
        }[model_name]
        self.edge_encoder = MLP(
            edge_dimension,
            hidden_dim,
            hidden_dim,
            self.config.mlp_layers,
            self.config.dropout,
        )
        self.processor = nn.ModuleList(
            [
                MessagePassingLayer(
                    hidden_dim,
                    self.config.mlp_layers,
                    self.config.dropout,
                    self.config.aggregation,
                )
                for _ in range(int(self.config.message_passing_steps))
            ]
        )
        self.decoder = MLP(
            hidden_dim + 3,
            1,
            hidden_dim,
            self.config.mlp_layers,
            self.config.dropout,
            normalize=False,
        )

    def forward(
        self,
        positions: Tensor,
        edge_index: Tensor,
        state: Tensor,
        alpha: Tensor | float,
        snapshot_interval: Tensor | float,
    ) -> Tensor:
        alpha_node = _scalar_feature(alpha, state.size(0), state.dtype, state.device)
        dt_node = _scalar_feature(
            snapshot_interval, state.size(0), state.dtype, state.device
        )
        node_features = torch.cat(
            [state, alpha_node, torch.log(dt_node.clamp_min(1e-12))], dim=-1
        )
        edge_features, source, destination = ablation_edge_features(
            self.model_name,
            positions,
            edge_index,
            state,
            alpha,
            snapshot_interval,
        )
        node_latent = self.node_encoder(node_features)
        edge_latent = self.edge_encoder(edge_features)
        for layer in self.processor:
            node_latent, edge_latent = layer(
                node_latent, edge_latent, source, destination
            )
        return self.decoder(torch.cat([node_latent, node_features], dim=-1))


class GeometryCFLGNN(PrimaryAblationGNN):
    """Convenience class for the preferred Geometry-organized + |CFL| model."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__("geometry_abs_cfl", config)


def model_from_checkpoint_args(arguments: dict) -> PrimaryAblationGNN:
    """Build the corresponding public model from an original paper checkpoint."""
    internal_name = arguments.get("model")
    if internal_name not in CHECKPOINT_MODEL_NAMES:
        raise ValueError(
            f"Checkpoint model {internal_name!r} is not in the primary ablation"
        )
    return PrimaryAblationGNN(
        CHECKPOINT_MODEL_NAMES[internal_name],
        ModelConfig(
            hidden_dim=int(arguments.get("hidden_dim", 64)),
            message_passing_steps=int(arguments.get("processor_steps", 4)),
            aggregation=str(arguments.get("aggregation", "mean")),
            mlp_layers=int(arguments.get("mlp_layers", 2)),
            dropout=float(arguments.get("dropout", 0.0)),
        )
    )
