from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hyperbolic_gnn.data import load_torch_file
from hyperbolic_gnn.evaluate import load_model, rollout
from hyperbolic_gnn.shallow_water.model import ModelConfig, build_model


def main() -> None:
    root = ROOT
    data_path = root / "data" / "samples" / "scalar_burgers_seed42_knn4_ood.pt"
    checkpoint_path = root / "checkpoints" / "samples" / "scalar_geometry_abs_cfl_seed42_knn4.pt"
    parser = argparse.ArgumentParser(description="Load the released sample weights and run finite predictions.")
    parser.add_argument("--device", default="cpu")
    device = torch.device(parser.parse_args().device)
    model, _ = load_model(checkpoint_path, device)
    result = rollout(model, load_torch_file(data_path), 2, device)
    assert result["steps"] == 2
    assert np.isfinite(result["prediction"]).all(), "Nonfinite scalar prediction"
    assert np.isfinite(result["mse"]).all(), "Nonfinite scalar error"
    scalar_summary = {
        "status": "PASS",
        "device": str(device),
        "steps": result["steps"],
        "final_step_mse": result["mse"][-1],
    }

    swe_data = np.load(
        root / "data" / "samples" / "shallow_water_shock_seed43_knn6_ood.npz"
    )
    swe_checkpoint = torch.load(
        root
        / "checkpoints"
        / "samples"
        / "shallow_water_geometry_abs_cfl_seed43_knn6.pt",
        map_location=device,
        weights_only=True,
    )
    swe_model = build_model(
        "geometry_abs_cfl",
        ModelConfig(hidden_dim=64, processor_steps=4, aggregation="mean"),
    ).to(device)
    swe_model.load_state_dict(swe_checkpoint["model_state"])
    swe_model.eval()
    positions = torch.tensor(swe_data["pos"], dtype=torch.float32, device=device)
    edge_index = torch.tensor(swe_data["edge_index"], dtype=torch.long, device=device)
    state = torch.tensor(swe_data["field"][0], dtype=torch.float32, device=device)
    with torch.no_grad():
        prediction = state + swe_model(
            positions, edge_index, state, float(swe_data["dt"])
        )
    target = torch.tensor(swe_data["field"][1], dtype=torch.float32, device=device)
    assert torch.isfinite(prediction).all(), "Nonfinite shallow-water prediction"
    assert torch.isfinite(target).all(), "Nonfinite shallow-water reference"
    swe_summary = {
        "status": "PASS",
        "device": str(device),
        "steps": 1,
        "one_step_mse": float(torch.mean((prediction - target) ** 2).item()),
        "minimum_predicted_water_depth": float(prediction[:, 0].min().item()),
    }
    print(json.dumps({"scalar_burgers": scalar_summary, "shallow_water": swe_summary}, indent=2))


if __name__ == "__main__":
    main()
