#!/usr/bin/env python3
"""
Train one SWE-system MPNN variant on one (seed, KNN) cell.
Mirrors the scalar-paper protocol: single-step (U_t -> U_{t+1}) supervision,
AdamW at a constant learning rate, gradient clipping, and best-checkpoint
selection by validation one-step MSE plus validation rollout MSE.

Run (device chosen by CUDA_VISIBLE_DEVICES outside):
  python -m hyperbolic_gnn.shallow_water.train \
      --data-dir generated_data/shallow_water/seed42/data_swe_knn6 \
      --out-dir outputs/shallow_water_geometry_abs_cfl \
      --model geometry_abs_cfl --processor-steps 4 --epochs 120 \
      --seed 42 --device cuda
"""
from __future__ import annotations
import argparse, json, glob, math
from pathlib import Path
import numpy as np
import torch
from .model import PUBLIC_MODEL_NAMES, ModelConfig, build_model


def load_split(data_dir, split, device):
    cases = []
    for f in sorted(glob.glob(str(Path(data_dir) / split / "traj_*.npz"))):
        z = np.load(f)
        cases.append(dict(
            pos=torch.tensor(z["pos"], dtype=torch.float32, device=device),
            edge_index=torch.tensor(z["edge_index"], dtype=torch.long, device=device),
            field=torch.tensor(z["field"], dtype=torch.float32, device=device),  # [T,N,3]
            dt=float(z["dt"]),
        ))
    if not cases:
        raise FileNotFoundError(f"no trajectories in {data_dir}/{split}")
    return cases


def step_pairs(cases):
    """List of (case_idx, t) single-step training pairs."""
    pairs = []
    for ci, c in enumerate(cases):
        T = c["field"].shape[0]
        for t in range(T - 1):
            pairs.append((ci, t))
    return pairs


@torch.no_grad()
def validate(model, cases, horizon=8):
    model.eval()
    one_step_errors = []
    rollout_errors = []
    for c in cases:
        field = c["field"]
        for start in range(field.shape[0] - 1):
            state = field[start]
            prediction = state + model(c["pos"], c["edge_index"], state, c["dt"])
            one_step_errors.append(float(((prediction - field[start + 1]) ** 2).mean()))
            state = field[start]
            step_errors = []
            steps = min(int(horizon), field.shape[0] - 1 - start)
            for offset in range(steps):
                state = state + model(c["pos"], c["edge_index"], state, c["dt"])
                step_errors.append(float(((state - field[start + offset + 1]) ** 2).mean()))
            rollout_errors.append(float(np.mean(step_errors)))
    one_step = float(np.mean(one_step_errors))
    rollout = float(np.mean(rollout_errors))
    return one_step, rollout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", choices=sorted(PUBLIC_MODEL_NAMES), required=True)
    ap.add_argument("--processor-steps", type=int, default=4)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--aggregation", default="mean")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--gradient-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--val-horizon", type=int, default=8)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    train_cases = load_split(args.data_dir, "train", device)
    val_cases = load_split(args.data_dir, "val", device)
    pairs = step_pairs(train_cases)

    cfg = ModelConfig(hidden_dim=args.hidden_dim, processor_steps=args.processor_steps,
                      aggregation=args.aggregation)
    model = build_model(args.model, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr_min)
        if args.lr_schedule == "cosine" else None
    )

    history = []; best = math.inf
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(pairs))
        losses = []
        for idx in order:
            ci, t = pairs[idx]
            c = train_cases[ci]
            u_t = c["field"][t]; u_next = c["field"][t + 1]
            target = u_next - u_t
            pred = model(c["pos"], c["edge_index"], u_t, c["dt"])
            loss = ((pred - target) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            opt.step()
            losses.append(float(loss))
        if sched is not None:
            sched.step()
        one_step_mse, rollout_mse = validate(model, val_cases, args.val_horizon)
        selection_metric = one_step_mse + rollout_mse
        history.append(dict(epoch=epoch, train_mse=float(np.mean(losses)),
                            val_one_step_mse=one_step_mse, val_rollout_mse=rollout_mse,
                            selection_metric=selection_metric,
                            lr=float(opt.param_groups[0]["lr"])))
        if selection_metric < best:
            best = selection_metric
            torch.save(dict(model_state=model.state_dict(), args=vars(args), epoch=epoch, best=best), out / "best.pt")
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f"[{args.model} L{args.processor_steps} s{args.seed}] epoch {epoch}/{args.epochs} "
                  f"train={np.mean(losses):.4e} val_one={one_step_mse:.4e} "
                  f"val_rollout={rollout_mse:.4e} selection={selection_metric:.4e} best={best:.4e}", flush=True)
    torch.save(dict(model_state=model.state_dict(), args=vars(args), epoch=args.epochs, best=best), out / "last.pt")
    (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[done] {args.out_dir} best_selection_metric={best:.4e}")


if __name__ == "__main__":
    main()
