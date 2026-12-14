"""Building blocks shared by the scalar Burgers and shallow-water solvers.

Both systems use the same encoder-processor-decoder network (Section 3.2):
multilayer perceptrons with SiLU activations and layer normalization on the
encoder and processor outputs, and residual message-passing layers in which
incoming edges are mean-aggregated at the destination node.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class ModelConfig:
    """Network size shared by every model in the paper."""

    hidden_dim: int = 64
    message_passing_steps: int = 4
    mlp_layers: int = 2
    dropout: float = 0.0
    aggregation: str = "mean"

    @classmethod
    def from_checkpoint_args(cls, arguments: dict) -> "ModelConfig":
        """Read the network size stored with a checkpoint.

        Older checkpoints store the depth as ``processor_steps``; newer ones as
        ``message_passing_steps``. Both are accepted.
        """
        steps = arguments.get("message_passing_steps", arguments.get("processor_steps", 4))
        return cls(
            hidden_dim=int(arguments.get("hidden_dim", 64)),
            message_passing_steps=int(steps),
            mlp_layers=int(arguments.get("mlp_layers", 2)),
            dropout=float(arguments.get("dropout", 0.0)),
            aggregation=str(arguments.get("aggregation", "mean")),
        )


class MLP(nn.Module):
    """Fully connected network: ``layers`` hidden layers, then a linear output."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int,
        layers: int = 2,
        dropout: float = 0.0,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        width = input_dim
        for _ in range(max(1, int(layers))):
            modules += [nn.Linear(width, hidden_dim), nn.SiLU()]
            if dropout > 0:
                modules.append(nn.Dropout(dropout))
            width = hidden_dim
        modules.append(nn.Linear(width, output_dim))
        if layer_norm:
            modules.append(nn.LayerNorm(output_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, features: Tensor) -> Tensor:
        return self.net(features)


def mean_aggregate(edge_values: Tensor, destination: Tensor, num_nodes: int) -> Tensor:
    """Average edge values over the incoming edges of each node."""
    total = torch.zeros(num_nodes, edge_values.size(1), dtype=edge_values.dtype, device=edge_values.device)
    total.index_add_(0, destination, edge_values)
    degree = torch.zeros(num_nodes, 1, dtype=edge_values.dtype, device=edge_values.device)
    degree.index_add_(0, destination, torch.ones(destination.numel(), 1, dtype=edge_values.dtype, device=edge_values.device))
    return total / degree.clamp_min(1.0)


class MessagePassingLayer(nn.Module):
    """One residual edge update followed by one residual node update."""

    def __init__(self, hidden_dim: int, mlp_layers: int, dropout: float, aggregation: str = "mean") -> None:
        super().__init__()
        if aggregation not in {"sum", "mean"}:
            raise ValueError("aggregation must be 'sum' or 'mean'")
        self.aggregation = aggregation
        self.edge_mlp = MLP(3 * hidden_dim, hidden_dim, hidden_dim, mlp_layers, dropout)
        self.node_mlp = MLP(2 * hidden_dim, hidden_dim, hidden_dim, mlp_layers, dropout)

    def forward(
        self,
        node_latent: Tensor,
        edge_latent: Tensor,
        source: Tensor,
        destination: Tensor,
    ) -> tuple[Tensor, Tensor]:
        edge_latent = edge_latent + self.edge_mlp(
            torch.cat([node_latent[source], node_latent[destination], edge_latent], dim=-1)
        )
        if self.aggregation == "mean":
            aggregated = mean_aggregate(edge_latent, destination, node_latent.size(0))
        else:
            aggregated = torch.zeros_like(node_latent).index_add_(0, destination, edge_latent)
        node_latent = node_latent + self.node_mlp(torch.cat([node_latent, aggregated], dim=-1))
        return node_latent, edge_latent


class EncodeProcessDecode(nn.Module):
    """Node and edge encoders, ``message_passing_steps`` layers, and a decoder.

    The decoder sees the final node latent together with the raw node input and
    returns the state increment, so one learned update is
    ``u(t + dt) = u(t) + network(...)``.
    """

    def __init__(self, node_dim: int, edge_dim: int, output_dim: int, config: ModelConfig) -> None:
        super().__init__()
        if config.aggregation not in {"sum", "mean"}:
            raise ValueError("aggregation must be 'sum' or 'mean'")
        hidden = int(config.hidden_dim)
        self.config = config
        self.node_encoder = MLP(node_dim, hidden, hidden, config.mlp_layers, config.dropout)
        self.edge_encoder = MLP(edge_dim, hidden, hidden, config.mlp_layers, config.dropout)
        self.processor = nn.ModuleList(
            MessagePassingLayer(hidden, config.mlp_layers, config.dropout, config.aggregation)
            for _ in range(int(config.message_passing_steps))
        )
        self.decoder = MLP(hidden + node_dim, output_dim, hidden, config.mlp_layers, config.dropout, layer_norm=False)

    def process(self, node_input: Tensor, edge_input: Tensor, source: Tensor, destination: Tensor) -> Tensor:
        node_latent = self.node_encoder(node_input)
        edge_latent = self.edge_encoder(edge_input)
        for layer in self.processor:
            node_latent, edge_latent = layer(node_latent, edge_latent, source, destination)
        return self.decoder(torch.cat([node_latent, node_input], dim=-1))
