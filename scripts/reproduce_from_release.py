"""Re-evaluate the released checkpoints and check the paper's numbers against the result.

    python scripts/extract_release_assets.py --archive-dir downloads     # once
    python scripts/reproduce_from_release.py [--device cuda] [--skip-cross-graph]

Starting from a copy of the released tables in ``results/``, the script reruns
the 30-step rollouts of every released checkpoint, replaces the setting rows
that these rollouts cover, recomputes Table 10, the intervention, Table A.1,
the appendix audits, the solver checks and (unless skipped) the unseen-graph
evaluation, and finally runs ``paper_numbers --check`` on the new tables. All
output goes to ``outputs/reproduction``. On one GPU this takes well under an
hour; on a CPU it takes a few hours.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hyperbolic_gnn import evaluate as scalar_evaluate  # noqa: E402
from hyperbolic_gnn.analysis import (collect, cross_graph, graph_mean_audit, intervention, overshoot_audit,  # noqa: E402
                                     paper_numbers, solver_checks, transport_stratified)
from hyperbolic_gnn.names import MAIN_MODELS, public_model_name  # noqa: E402
from hyperbolic_gnn.shallow_water import evaluate as water_evaluate  # noqa: E402

RUN = re.compile(r"seed(\d+)/(scalar|swe)_knn(\d+)/(\w+?)_L(\d+)/best\.pt$")


def checkpoints(root: Path):
    for path in sorted(root.rglob("best.pt")):
        match = RUN.search(path.relative_to(root).as_posix())
        if match:
            seed, system, knn, model, depth = match.groups()
            system = "scalar" if system == "scalar" else "shallow_water"
            yield path, int(seed), int(knn), public_model_name(model, system), int(depth)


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
    results, runs = output / "results", output / "runs"
    if results.exists():
        shutil.rmtree(results)
    shutil.copytree(ROOT / "results", results)

    scalar = list(checkpoints(arguments.checkpoints / "scalar_burgers"))
    for index, (path, seed, knn, model, depth) in enumerate(scalar, 1):
        splits = ["probe_ood"] + (["probe"] if depth in (2, 4) else [])
        if depth == 4 and model in MAIN_MODELS:
            splits += ["probe_ood_cfl_100", "probe_ood_cfl_120"]
        target = runs / "scalar_burgers" / f"seed{seed}" / f"scalar_knn{knn}" / f"{model}_L{depth}"
        quiet(scalar_evaluate.main, ["--data-dir", str(data / "scalar_burgers" / f"seed{seed}" / f"data_scalar_knn{knn}"),
                                     "--splits", ",".join(splits), "--checkpoint", str(path), "--output-dir", str(target),
                                     "--device", device])
        print(f"[{index}/{len(scalar)}] scalar {model} L{depth} seed {seed} KNN{knn}", flush=True)
    scalar_results = results / "scalar_burgers"
    collect.main([str(runs / "scalar_burgers"), "--output-dir", str(scalar_results),
                  "--update", str(ROOT / "results" / "scalar_burgers" / "setting_metrics.csv")])
    transport_stratified.main([str(runs / "scalar_burgers"), "--output-dir", str(scalar_results)])
    graph_mean_audit.main([str(runs / "scalar_burgers"), "--system", "scalar", "--output-dir", str(scalar_results)])
    intervention.main(["--checkpoint-root", str(arguments.checkpoints / "scalar_burgers"),
                       "--data-root", str(data / "scalar_burgers"), "--output-dir", str(scalar_results), "--device", device])

    water = list(checkpoints(arguments.checkpoints / "shallow_water"))
    for index, (path, seed, knn, model, depth) in enumerate(water, 1):
        target = runs / "shallow_water" / f"seed{seed}" / f"swe_knn{knn}" / f"{model}_L{depth}"
        quiet(water_evaluate.main, ["--data-dir", str(data / "shallow_water" / f"seed{seed}" / f"data_swe_knn{knn}"),
                                    "--splits", "probe,ood_cfl_085", "--checkpoint", str(path), "--output-dir", str(target),
                                    "--device", device])
        print(f"[{index}/{len(water)}] shallow water {model} seed {seed} KNN{knn}", flush=True)
    water_results = results / "shallow_water"
    collect.main([str(runs / "shallow_water"), "--output-dir", str(water_results)])
    graph_mean_audit.main([str(runs / "shallow_water"), "--system", "shallow_water", "--output-dir", str(water_results)])
    overshoot_audit.main([str(runs / "shallow_water"), "--output-dir", str(water_results)])

    solver_checks.main(["--output-dir", str(results / "solver_checks")])
    if not arguments.skip_cross_graph:
        cross_graph.main(["evaluate", "--checkpoint-root", str(arguments.checkpoints / "scalar_burgers"),
                          "--data-root", str(data / "scalar_burgers"), "--output-dir", str(results / "cross_graph"),
                          "--device", device])
    paper_numbers.main(["--results", str(results), "--check"])


if __name__ == "__main__":
    main()
