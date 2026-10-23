#!/usr/bin/env python3
"""
Autoregressive rollout evaluation for one trained SWE run.
Loads best.pt, rolls out `--rollout-steps` (default 30) on the ID-probe and
high-CFL OOD trajectories, computes per-rollout diagnostics, aggregates per split,
and writes metrics.json into the run directory.

  python -m hyperbolic_gnn.shallow_water.evaluate \
      --data-dir generated_data/shallow_water/seed42/data_swe_knn6 \
      --run-dir outputs/shallow_water_geometry_abs_cfl \
      --model geometry_abs_cfl --processor-steps 4 --device cuda
"""
from __future__ import annotations
import argparse, json, glob
from pathlib import Path
import numpy as np
import torch
from .model import PUBLIC_MODEL_NAMES, ModelConfig, build_model
from .diagnostics import compute_diagnostics


def load_cases(data_dir, split):
    out = []
    for f in sorted(glob.glob(str(Path(data_dir) / split / "traj_*.npz"))):
        z = np.load(f)
        out.append(dict(pos=z["pos"], edge_index=z["edge_index"], field=z["field"], dt=float(z["dt"])))
    return out


@torch.no_grad()
def rollout(model, case, steps, device):
    pos = torch.tensor(case["pos"], dtype=torch.float32, device=device)
    ei = torch.tensor(case["edge_index"], dtype=torch.long, device=device)
    field = case["field"]; T = field.shape[0]
    H = min(steps, T - 1)
    u = torch.tensor(field[0], dtype=torch.float32, device=device)
    preds = [u.cpu().numpy()]
    for _ in range(H):
        u = u + model(pos, ei, u, case["dt"])
        preds.append(u.detach().cpu().numpy())
    return np.stack(preds, axis=0), field[:H + 1]   # pred[H+1,N,3], truth[H+1,N,3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", choices=sorted(PUBLIC_MODEL_NAMES), required=True)
    ap.add_argument("--processor-steps", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--aggregation", default="mean")
    ap.add_argument("--rollout-steps", type=int, default=30)
    ap.add_argument("--splits", default="probe,ood_cfl_085,ood_cfl_100,ood_cfl_120")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    cfg = ModelConfig(hidden_dim=args.hidden_dim, processor_steps=args.processor_steps, aggregation=args.aggregation)
    model = build_model(args.model, cfg).to(device)
    ckpt = torch.load(Path(args.run_dir) / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"]); model.eval()

    result = {}
    for split in args.splits.split(","):
        cases = load_cases(args.data_dir, split)
        per = []
        for c in cases:
            pred, truth = rollout(model, c, args.rollout_steps, device)
            per.append(compute_diagnostics(pred, truth, c["edge_index"], c["pos"]))
        if not per:
            continue
        keys = [k for k in per[0] if k != "failed"]
        agg = {k: float(np.mean([d[k] for d in per])) for k in keys}
        agg["failure_rate"] = float(np.mean([1.0 if d["failed"] else 0.0 for d in per]))
        agg["n_cases"] = len(per)
        result[split] = agg
    (Path(args.run_dir) / "metrics.json").write_text(json.dumps(result, indent=2))
    summary = " ".join(
        f"{split}:mse={metrics.get('final_mse', float('nan')):.4e}"
        for split, metrics in result.items()
    )
    print(f"[rollout] {args.run_dir} {summary}")


if __name__ == "__main__":
    main()
