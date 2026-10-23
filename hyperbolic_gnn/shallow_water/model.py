#!/usr/bin/env python3
"""
MPNN for the 2D shallow-water SYSTEM, generalizing models.py (scalar Burgers).

State per node U = [h, hu, hv] (3 components). Along each directed-edge normal n,
the normal velocity is u_n = u*n_x + v*n_y and the three characteristic speeds are
(u_n - c, u_n, u_n + c) with c = sqrt(g h). Hence

    wave_cfl_signed[E,3] = [u_n - c, u_n, u_n + c] * dt / d_ij ,

a 3-channel wave-family transport scale. The public ablation evaluates no-CFL
and magnitude-conditioned variants. Historical signed and control variants are
retained only for checkpoint compatibility and diagnostic reproduction.

Architecture (encoder / MGN processor / decoder) and aggregation (index_add_ mean)
are identical to the published scalar models.py, so this runs on plain PyTorch
(no torch_geometric).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch
from torch import Tensor, nn

G_GRAV = 1.0


@dataclass
class ModelConfig:
    hidden_dim: int = 64
    processor_steps: int = 4
    mlp_layers: int = 2
    dropout: float = 0.0
    aggregation: str = "mean"


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, layers, dropout, norm=True):
        super().__init__()
        mods: list[nn.Module] = []
        dim = in_dim
        for _ in range(max(1, layers)):
            mods.append(nn.Linear(dim, hidden_dim)); mods.append(nn.SiLU())
            if dropout > 0:
                mods.append(nn.Dropout(dropout))
            dim = hidden_dim
        mods.append(nn.Linear(dim, out_dim))
        if norm:
            mods.append(nn.LayerNorm(out_dim))
        self.net = nn.Sequential(*mods)

    def forward(self, x):
        return self.net(x)


def edge_geometry(pos, edge_index):
    src = edge_index[0].long(); dst = edge_index[1].long()
    rel = pos[dst] - pos[src]
    rel = rel - torch.round(rel)
    dist = torch.linalg.norm(rel, dim=-1, keepdim=True).clamp_min(1e-8)
    normal = rel / dist
    return src, dst, rel, normal, dist


def fixed_random_permutation(n, device):
    idx = torch.arange(n, device=device, dtype=torch.float32)
    key = torch.sin(idx * 12.9898 + 78.233) * 43758.5453
    return torch.argsort(key - torch.floor(key))


def fixed_random_vec(n, d, device, dtype):
    out = []
    for j in range(d):
        idx = torch.arange(n, device=device, dtype=torch.float32)
        x = torch.sin(idx * (41.231 + 7.0 * j) + 17.171) * 9917.31
        out.append((2.0 * (x - torch.floor(x)) - 1.0)[:, None])
    return torch.cat(out, dim=-1).to(dtype=dtype)


def swe_edge_diagnostics(pos, edge_index, state, dt):
    """Return dict of per-edge features incl. 3-channel wave-family signed CFL."""
    src, dst, rel, normal, dist = edge_geometry(pos, edge_index)
    dt_t = torch.as_tensor(dt, dtype=state.dtype, device=state.device)
    Ui = state[src]; Uj = state[dst]
    Uavg = 0.5 * (Ui + Uj); Ujump = Uj - Ui
    h = Uavg[:, 0:1].clamp_min(1e-8)
    u = Uavg[:, 1:2] / h; v = Uavg[:, 2:3] / h
    c = torch.sqrt(G_GRAV * h)
    un = u * normal[:, 0:1] + v * normal[:, 1:2]                 # normal velocity
    lam = torch.cat([un - c, un, un + c], dim=-1)                # [E,3] characteristic speeds
    wave_cfl = lam * dt_t / dist                                 # [E,3] signed wave-family CFL
    return {
        "Ui": Ui, "Uj": Uj, "Uavg": Uavg, "Ujump": Ujump,
        "rel": rel, "normal": normal, "dist": dist,
        "un": un, "c": c,
        "wave_cfl": wave_cfl, "wave_cfl_abs": wave_cfl.abs(),
    }, src, dst


SYSTEM_MODELS = {
    "mgn_style",
    "field_only", "field_wcfl", "field_abscfl", "field_shuf",
    "geo_edge", "geo_wcfl", "geo_abscfl", "geo_shuf",
    "flux_diag", "flux_wcfl", "flux_abscfl", "flux_shuf",
    "noise_ctrl",
}

PUBLIC_MODEL_NAMES = {
    "mgn_style": "mgn_style",
    "raw_no_cfl": "field_only",
    "raw_abs_cfl": "field_abscfl",
    "geometry_no_cfl": "geo_edge",
    "geometry_abs_cfl": "geo_abscfl",
    "flux_no_cfl": "flux_diag",
    "flux_abs_cfl": "flux_abscfl",
}

CHECKPOINT_MODEL_NAMES = {
    **PUBLIC_MODEL_NAMES,
    **{name: name for name in SYSTEM_MODELS},
}


def edge_dim(model_type: str) -> int:
    if model_type == "mgn_style":
        return 3                       # relative displacement(2)+distance(1)
    if model_type in {"field_only", "geo_edge"}:
        return 9                       # Ui(3)+Uj(3)+(rel|normal)(2)+dist(1)
    if model_type in {"field_wcfl", "field_abscfl", "field_shuf",
                      "geo_wcfl", "geo_abscfl", "geo_shuf"}:
        return 12                      # + wave_cfl(3)
    if model_type == "flux_diag":
        return 11                      # Uavg(3)+Ujump(3)+normal(2)+dist(1)+un(1)+c(1)
    if model_type in {"flux_wcfl", "flux_abscfl", "flux_shuf", "noise_ctrl"}:
        return 14                      # + 3 channels
    raise ValueError(model_type)


class SWEMPNN(nn.Module):
    def __init__(self, model_type: str, config: Optional[ModelConfig] = None):
        super().__init__()
        assert model_type in SYSTEM_MODELS, model_type
        self.model_type = model_type
        self.config = config or ModelConfig()
        h = int(self.config.hidden_dim)
        self.node_encoder = MLP(4, h, h, self.config.mlp_layers, self.config.dropout, norm=True)  # [h,hu,hv,log_dt]
        self.edge_encoder = MLP(edge_dim(model_type), h, h, self.config.mlp_layers, self.config.dropout, norm=True)
        self.processor = nn.ModuleList([
            _MGNLayer(h, self.config.mlp_layers, self.config.dropout, self.config.aggregation)
            for _ in range(int(self.config.processor_steps))
        ])
        self.decoder = MLP(h + 4, 3, h, self.config.mlp_layers, self.config.dropout, norm=False)

    def _edge_input(self, pos, edge_index, state, dt):
        d, src, dst = swe_edge_diagnostics(pos, edge_index, state, dt)
        fam = self.model_type
        if fam == "mgn_style":
            base = torch.cat([d["rel"], d["dist"]], dim=-1)
        elif fam.startswith("field"):
            base = torch.cat([d["Ui"], d["Uj"], d["rel"], d["dist"]], dim=-1)
        elif fam.startswith("geo"):
            base = torch.cat([d["Ui"], d["Uj"], d["normal"], d["dist"]], dim=-1)
        else:  # flux / noise
            base = torch.cat([d["Uavg"], d["Ujump"], d["normal"], d["dist"], d["un"], d["c"]], dim=-1)
        if fam in {"mgn_style", "field_only", "geo_edge", "flux_diag"}:
            return base, src, dst
        if fam in {"field_wcfl", "geo_wcfl", "flux_wcfl"}:
            extra = d["wave_cfl"]
        elif fam in {"field_abscfl", "geo_abscfl", "flux_abscfl"}:
            extra = d["wave_cfl_abs"]
        elif fam in {"field_shuf", "geo_shuf", "flux_shuf"}:
            extra = d["wave_cfl"][fixed_random_permutation(src.numel(), src.device)]
        elif fam == "noise_ctrl":
            extra = (torch.randn_like(d["wave_cfl"]) if self.training
                     else fixed_random_vec(src.numel(), 3, src.device, state.dtype))
        else:
            raise ValueError(fam)
        return torch.cat([base, extra], dim=-1), src, dst

    def forward(self, pos, edge_index, state, dt):
        dt_t = torch.as_tensor(dt, dtype=state.dtype, device=state.device).reshape(1, 1)
        log_dt = torch.log(dt_t.clamp_min(1e-12)).expand(state.size(0), 1)
        node_skip = torch.cat([state, log_dt], dim=-1)              # [N,4]
        node_latent = self.node_encoder(node_skip)
        edge_in, src, dst = self._edge_input(pos, edge_index, state, dt)
        edge_latent = self.edge_encoder(edge_in)
        for layer in self.processor:
            node_latent, edge_latent = layer(node_latent, edge_latent, src, dst)
        return self.decoder(torch.cat([node_latent, node_skip], dim=-1))  # [N,3] increment


class _MGNLayer(nn.Module):
    def __init__(self, hidden_dim, layers, dropout, aggregation):
        super().__init__()
        assert aggregation in {"sum", "mean"}
        self.aggregation = aggregation
        self.edge_mlp = MLP(3 * hidden_dim, hidden_dim, hidden_dim, layers, dropout, norm=True)
        self.node_mlp = MLP(2 * hidden_dim, hidden_dim, hidden_dim, layers, dropout, norm=True)

    def forward(self, node_latent, edge_latent, src, dst):
        edge_latent = edge_latent + self.edge_mlp(
            torch.cat([node_latent[src], node_latent[dst], edge_latent], dim=-1))
        agg = torch.zeros_like(node_latent)
        agg.index_add_(0, dst, edge_latent)
        if self.aggregation == "mean":
            deg = torch.zeros(node_latent.size(0), 1, device=node_latent.device, dtype=node_latent.dtype)
            deg.index_add_(0, dst, torch.ones(dst.numel(), 1, device=node_latent.device, dtype=node_latent.dtype))
            agg = agg / deg.clamp_min(1.0)
        node_latent = node_latent + self.node_mlp(torch.cat([node_latent, agg], dim=-1))
        return node_latent, edge_latent


def build_model(model_type, config=None):
    if model_type not in CHECKPOINT_MODEL_NAMES:
        raise ValueError(f"Unknown shallow-water model {model_type!r}")
    return SWEMPNN(CHECKPOINT_MODEL_NAMES[model_type], config)
