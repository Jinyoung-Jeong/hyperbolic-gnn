"""Load the packaged sample checkpoints and run short rollouts on the packaged sample trajectories.

    python scripts/smoke_test.py [--device cpu]

The scalar sample is Geometry-organized + |CFL| (seed 42, KNN4) on a larger-step
evaluation trajectory; the shallow-water sample is Geometry-organized + |CFL|
(seed 43, KNN6) on an evaluation trajectory at snapshot CFL 0.85.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from hyperbolic_gnn.data import load_trajectory, predict  # noqa: E402
from hyperbolic_gnn.metrics import rollout_metrics  # noqa: E402
from hyperbolic_gnn.model import load_checkpoint  # noqa: E402
from hyperbolic_gnn.shallow_water import trajectories as water_trajectories  # noqa: E402
from hyperbolic_gnn.shallow_water.model import load_checkpoint as load_water_checkpoint  # noqa: E402
from hyperbolic_gnn.workflow import rollout  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=30)
    device = torch.device(parser.parse_args().device)
    steps = parser.parse_args().steps

    model, _ = load_checkpoint(ROOT / "checkpoints/samples/scalar_geometry_abs_cfl_seed42_knn4.pt", device)
    trajectory = load_trajectory(ROOT / "data/samples/scalar_burgers_seed42_knn4_ood.pt")
    trajectory = {**trajectory, **{key: trajectory[key].to(device) for key in ("positions", "edge_index", "states")}}
    prediction, reference = rollout(model, predict, trajectory, steps)
    scalar = rollout_metrics(prediction, reference, trajectory["edge_index"].cpu().numpy(), trajectory["positions"].cpu().numpy())
    assert torch.isfinite(torch.from_numpy(prediction)).all(), "non-finite scalar prediction"

    water_model, _ = load_water_checkpoint(ROOT / "checkpoints/samples/shallow_water_geometry_abs_cfl_seed43_knn6.pt", device)
    water = water_trajectories.load_trajectory(ROOT / "data/samples/shallow_water_shock_seed43_knn6_ood.npz")
    water = {**water, **{key: water[key].to(device) for key in ("positions", "edge_index", "states")}}
    water_prediction, water_reference = rollout(water_model, water_trajectories.predict, water, steps)
    water_metrics = rollout_metrics(water_prediction, water_reference, water["edge_index"].cpu().numpy(),
                                    water["positions"].cpu().numpy())
    assert (water_prediction[..., 0] > 0).all(), "non-positive predicted water depth"

    print(json.dumps({
        "status": "PASS",
        "scalar_burgers": {"model": model.model_name, "steps": int(prediction.shape[0] - 1),
                           "final_step_mse": scalar["final_step_mse"], "shock_region_mse": scalar["shock_region_mse"]},
        "shallow_water": {"model": water_model.model_name, "steps": int(water_prediction.shape[0] - 1),
                          "final_step_mse": water_metrics["final_step_mse"],
                          "minimum_predicted_depth": float(water_prediction[..., 0].min())},
    }, indent=2))


if __name__ == "__main__":
    main()
