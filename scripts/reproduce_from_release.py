"""Re-evaluate the released checkpoints and check the paper's numbers against the result.

    python scripts/extract_release_assets.py --archive-dir downloads     # once
    python scripts/reproduce_from_release.py [--device cuda] [--skip-cross-graph]

Start with an empty output directory. Only the manuscript targets are copied.
All metrics come from this run. Comparisons requiring archived measurements
or unavailable checkpoints are explicitly listed as not replayed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hyperbolic_gnn import evaluate as scalar_evaluate  # noqa: E402
from hyperbolic_gnn.analysis import (collect, cross_graph, data_audit, graph_mean_audit, intervention, overshoot_audit,  # noqa: E402
                                     paper_numbers, solver_checks, transport_stratified)
from hyperbolic_gnn.analysis.runs import REPEATS, SETTINGS  # noqa: E402
from hyperbolic_gnn.names import (ABS_SHUFFLE_CONTROLS, MAIN_MODELS, SCALAR_DEPTHS, SCALAR_SPLITS,  # noqa: E402
                                  SHALLOW_WATER_MODELS, SHALLOW_WATER_SPLITS, public_model_name)
from hyperbolic_gnn.shallow_water import evaluate as water_evaluate  # noqa: E402

RUN = re.compile(r"seed(\d+)/(scalar|swe)_knn(\d+)/(\w+?)_L(\d+)/best\.pt$")


def check_checkpoint(path, system, seed, model, depth):
    """The directory name must identify the model that will actually be evaluated."""
    import torch
    args = torch.load(path, map_location="cpu", weights_only=True)["args"]
    system_name = "scalar_burgers" if system == "scalar" else "shallow_water"
    stored_depth = args.get("message_passing_steps", args.get("processor_steps"))
    if (public_model_name(args["model"], system) != model or stored_depth != depth
            or args.get("seed") != seed or args.get("system", system_name) != system_name):
        raise ValueError(f"Checkpoint metadata does not match its folder: {path}")


def checkpoints(root: Path, system: str):
    """Require the complete archive matrix; optional Table 7(a) weights must be all or none."""
    found = {}
    for path in sorted(root.rglob("best.pt")):
        match = RUN.fullmatch(path.relative_to(root).as_posix())
        if not match or match[2] != ("scalar" if system == "scalar" else "swe"):
            raise ValueError(f"Unexpected checkpoint: {path}")
        seed, _, knn, model, depth = match.groups()
        key = int(seed), int(knn), public_model_name(model, system), int(depth)
        if key in found:
            raise ValueError(f"Duplicate checkpoint: {key}")
        found[key] = path
    models = SCALAR_DEPTHS if system == "scalar" else {4: SHALLOW_WATER_MODELS}
    expected = {(s, k, m, d) for s, k in SETTINGS for d, variants in models.items() for m in variants}
    optional = {key for key in expected if key[2] in ABS_SHUFFLE_CONTROLS}
    if not optional.intersection(found):
        expected -= optional
    if found.keys() != expected:
        missing, extra = sorted(expected - found.keys()), sorted(found.keys() - expected)
        raise ValueError(f"{system}: {len(missing)} missing, {len(extra)} unexpected checkpoints; "
                         f"examples: {(missing + extra)[:3]}")
    for (seed, _, model, depth), path in found.items():
        check_checkpoint(path, system, seed, model, depth)
    return [(path, *key) for key, path in found.items()]


def repeat_checkpoints(root):
    import torch
    paths = {(s, k, t, m): root / f"seed{s}/scalar_knn{k}/train_seed{t}/{m}_L4/best.pt"
             for s, k, t, m in REPEATS}
    if set(root.rglob("best.pt")) != set(paths.values()):
        raise ValueError("Expected exactly 36 training-repeat checkpoints")
    for (s, k, t, m), path in paths.items():
        check_checkpoint(path, "scalar", t, m, 4)
        args = torch.load(path, map_location="cpu", weights_only=True)["args"]
        if (args.get("graph_seed"), args.get("knn")) != (s, k):
            raise ValueError(f"Training-repeat graph mismatch: {path}")
    return paths


def require_rollouts(rows, expected):
    """Each requested setting and split needs exactly eight distinct 30-step trajectories."""
    groups = defaultdict(set)
    for row in rows:
        key = tuple(row[field] for field in ("seed", "knn", "model", "depth", "split"))
        if row["steps"] != 30 or row["trajectory"] in groups[key]:
            raise ValueError(f"Short or duplicate rollout: {key}, {row['trajectory']}")
        splits = SCALAR_SPLITS if row["system"] == "scalar" else SHALLOW_WATER_SPLITS
        if not math.isclose(row["snapshot_cfl"], splits[row["split"]], abs_tol=1e-6):
            raise ValueError(f"Wrong snapshot CFL: {key}")
        if not all(math.isfinite(row[name]) for name in collect.METRICS):
            raise ValueError(f"Rollout has non-finite metrics: {key}, {row['trajectory']}")
        groups[key].add(row["trajectory"])
    if groups.keys() != expected or any(len(group) != 8 for group in groups.values()):
        raise ValueError("Expected 8 rollouts per requested checkpoint and split")


def collect_fresh(root, destination, expected, *, stepwise=False):
    rows, steps, skipped = collect.collect(root, stepwise=stepwise, strict=True)
    if skipped:
        raise ValueError(f"Unexpected runs: {skipped[:3]}")
    require_rollouts(rows, expected)
    collect.write_csv(destination / "trajectory_metrics.csv", rows)
    collect.write_csv(destination / "setting_metrics.csv", collect.aggregate(rows))
    if stepwise:
        collect.write_csv(destination / "stepwise_mse_l4_probe_ood.csv", collect.paired_steps(steps))
    print(f"{len(rows)} new rollouts -> {destination}", flush=True)


def evaluate_repeats(paths, data, device, runs, results):
    records = []
    for (seed, knn, training_seed, model), path in paths.items():
        root = runs / f"train_seed{training_seed}"
        target = root / f"seed{seed}/scalar_knn{knn}/{model}_L4"
        quiet(scalar_evaluate.main, ["--data-dir", str(data / f"seed{seed}/data_scalar_knn{knn}"),
                                     "--splits", "probe_ood", "--checkpoint", str(path),
                                     "--output-dir", str(target), "--device", device])
        rows, _, skipped = collect.collect(root, only=[str(target.relative_to(root))], strict=True)
        if skipped:
            raise ValueError("Unexpected training-repeat outputs")
        require_rollouts(rows, {(seed, knn, model, 4, "probe_ood")})
        metrics = collect.aggregate(rows)[0]
        records.append(dict(seed=seed, knn=knn, training_seed=training_seed, model=model, depth=4,
                            probe_ood_trajectories=len(rows), probe_ood_final_step_mse=metrics["final_step_mse"],
                            probe_ood_average_rollout_mse=metrics["average_rollout_mse"]))
    collect.write_csv(results / "training_seed_robustness/run_level.csv", records)
    print(f"{len(records)} training repeats evaluated", flush=True)


def quiet(function, arguments):
    with contextlib.redirect_stdout(io.StringIO()):
        function(arguments)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoints", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reproduction")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--skip-cross-graph", action="store_true")
    arguments = parser.parse_args()
    data, output, device = arguments.data, arguments.output, arguments.device
    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use a new or empty --output folder. Existing results are never removed or reused.")
    for source in (ROOT / "results", data, arguments.checkpoints):
        if output.is_relative_to(source.resolve()):
            parser.error("--output must be separate from the data, checkpoints and reference tables.")
    scalar = checkpoints(arguments.checkpoints / "scalar_burgers", "scalar")
    water = checkpoints(arguments.checkpoints / "shallow_water", "shallow_water")
    repeats = repeat_checkpoints(arguments.checkpoints / "training_seed_robustness")
    results, runs = output / "results", output / "runs"
    results.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(ROOT / "results/manuscript_values.csv", results / "manuscript_values.csv")
    data_audit.main(["--scalar-data", str(data / "scalar_burgers"),
                     "--shallow-water-data", str(data / "shallow_water"),
                     "--output", str(results / "data_audit.json")])
    expected = set()
    for index, (path, seed, knn, model, depth) in enumerate(scalar, 1):
        splits = ["probe_ood"] + (["probe"] if depth in (2, 4) else [])
        if depth == 4 and model in MAIN_MODELS:
            splits += ["probe_ood_cfl_100", "probe_ood_cfl_120"]
        expected.update((seed, knn, model, depth, split) for split in splits)
        target = runs / "scalar_burgers" / f"seed{seed}" / f"scalar_knn{knn}" / f"{model}_L{depth}"
        quiet(scalar_evaluate.main, ["--data-dir", str(data / "scalar_burgers" / f"seed{seed}" / f"data_scalar_knn{knn}"),
                                     "--splits", ",".join(splits), "--checkpoint", str(path), "--output-dir", str(target),
                                     "--device", device])
        print(f"[{index}/{len(scalar)}] scalar {model} L{depth} seed {seed} KNN{knn}", flush=True)
    scalar_results = results / "scalar_burgers"
    collect_fresh(runs / "scalar_burgers", scalar_results, expected, stepwise=True)
    evaluate_repeats(repeats, data / "scalar_burgers", device, runs / "repeats", results)
    transport_stratified.main([str(runs / "scalar_burgers"), "--output-dir", str(scalar_results)])
    graph_mean_audit.main([str(runs / "scalar_burgers"), "--system", "scalar", "--output-dir", str(scalar_results)])
    intervention.main(["--checkpoint-root", str(arguments.checkpoints / "scalar_burgers"),
                       "--data-root", str(data / "scalar_burgers"), "--output-dir", str(scalar_results), "--device", device])

    expected = set()
    for index, (path, seed, knn, model, depth) in enumerate(water, 1):
        expected.update((seed, knn, model, depth, split) for split in ("probe", "ood_cfl_085"))
        target = runs / "shallow_water" / f"seed{seed}" / f"swe_knn{knn}" / f"{model}_L{depth}"
        quiet(water_evaluate.main, ["--data-dir", str(data / "shallow_water" / f"seed{seed}" / f"data_swe_knn{knn}"),
                                    "--splits", "probe,ood_cfl_085", "--checkpoint", str(path), "--output-dir", str(target),
                                    "--device", device])
        print(f"[{index}/{len(water)}] shallow water {model} seed {seed} KNN{knn}", flush=True)
    water_results = results / "shallow_water"
    collect_fresh(runs / "shallow_water", water_results, expected)
    graph_mean_audit.main([str(runs / "shallow_water"), "--system", "shallow_water", "--output-dir", str(water_results)])
    overshoot_audit.main([str(runs / "shallow_water"), "--output-dir", str(water_results)])

    solver_checks.main(["--output-dir", str(results / "solver_checks")])
    if not arguments.skip_cross_graph:
        cross_graph.main(["evaluate", "--checkpoint-root", str(arguments.checkpoints / "scalar_burgers"),
                          "--data-root", str(data / "scalar_burgers"), "--output-dir", str(results / "cross_graph"),
                          "--device", device])
    paper_numbers.check_replay(results, include_shuffled=any(row[3] in ABS_SHUFFLE_CONTROLS for row in scalar),
                               include_cross_graph=not arguments.skip_cross_graph)


if __name__ == "__main__":
    main()
