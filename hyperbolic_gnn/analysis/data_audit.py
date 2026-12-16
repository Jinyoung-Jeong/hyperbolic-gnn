"""Audit a data tree for the split design of the paper and for train/evaluation leakage.

For every (seed, KNN) setting the audit checks that

* each split has the paper's number of trajectories (28 / 4 / 8 / 8 per evaluation split);
* every trajectory has its own initial-condition seed, and no seed, and no
  initial state, appears in more than one of training, validation, probe and
  evaluation (the evaluation splits at snapshot CFL 0.85, 1.0 and 1.2
  deliberately share their eight initial states);
* all trajectories of a setting use one graph, which is symmetric, has no self
  loops or repeated edges and matches the symmetrized periodic KNN graph;
* the snapshot CFL is 0.55 for training, validation and probe, and the
  evaluation value for the evaluation splits;
* every state is finite (and, for shallow water, every depth is positive).

Across settings it checks that no trajectory seed is shared between graph
seeds, and that KNN4 and KNN6 share positions and trajectory fields per seed.
The full scalar sweep is required unless --allow-missing-scalar-sweep is set.

    python -m hyperbolic_gnn.analysis.data_audit --scalar-data DATA --shallow-water-data SWE_DATA \
        --output results/data_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .runs import SETTINGS, data_folder

SCALAR_SPLITS = {"train": (28, 0.55), "val": (4, 0.55), "probe": (8, 0.55), "probe_ood": (8, 0.85),
                 "probe_ood_cfl_100": (8, 1.0), "probe_ood_cfl_120": (8, 1.2)}
SCALAR_SWEEP = {"probe_ood_cfl_100", "probe_ood_cfl_120"}  # absent from release v0.1.0
SHALLOW_WATER_SPLITS = {"train": (28, 0.55), "val": (4, 0.55), "probe": (8, 0.55), "ood_cfl_085": (8, 0.85),
                        "ood_cfl_100": (8, 1.0), "ood_cfl_120": (8, 1.2)}


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def graph_checks(positions: np.ndarray, edge_index: np.ndarray, knn: int, *, shallow_water=False) -> dict[str, bool]:
    if shallow_water:
        from ..shallow_water.data import periodic_knn
    else:
        from ..generate_data import periodic_knn
    edges = set(map(tuple, edge_index.T.tolist()))
    degree = np.zeros(len(positions), dtype=int)
    for i, _ in edges:
        if 0 <= i < len(positions):
            degree[i] += 1
    valid = len(positions) > knn and np.isfinite(positions).all()
    expected = set(map(tuple, periodic_knn(positions, knn).T.tolist())) if valid else set()
    return {"graph_symmetric": all((j, i) in edges for i, j in edges),
            "graph_edges_unique": len(edges) == edge_index.shape[1],
            "graph_matches_periodic_knn": bool(valid and edges == expected),
            "graph_without_self_loops": all(i != j for i, j in edges),
            "graph_min_out_degree_at_least_k": bool(degree.size and degree.min() >= knn)}


def audit_setting(trajectories: list[dict], knn: int, splits: dict, shared_evaluation_states: bool) -> dict:
    problems, checks = [], {}
    counts = {split: sum(t["split"] == split for t in trajectories) for split in splits}
    checks["split_sizes_match_paper"] = all(counts[s] == splits[s][0] for s in counts)
    if not trajectories:
        return {"trajectories": counts, "checks": checks, "problems": ["split_sizes_match_paper"], "seeds": []}
    checks["snapshot_cfl_matches_split"] = all(abs(t["cfl"] - splits[t["split"]][1]) < 1e-6 for t in trajectories)
    checks["all_states_finite"] = all(t["finite"] for t in trajectories)
    if "positive_depth" in trajectories[0]:
        checks["all_depths_positive"] = all(t["positive_depth"] for t in trajectories)
    evaluation = ("ood", "probe_ood")
    group = {split: ("evaluation" if split.startswith(evaluation) and shared_evaluation_states else split) for split in splits}
    by_seed, by_state = {}, {}
    for t in trajectories:
        by_seed.setdefault(t["seed"], set()).add(group[t["split"]])
        by_state.setdefault(t["initial_state"], set()).add(group[t["split"]])
    checks["no_seed_shared_between_splits"] = all(len(groups) == 1 for groups in by_seed.values())
    checks["no_initial_state_shared_between_splits"] = all(len(groups) == 1 for groups in by_state.values())
    checks["seeds_unique_within_split"] = len({(t["split"], t["seed"]) for t in trajectories}) == len(trajectories)
    checks["initial_states_unique_within_split"] = (
        len({(t["split"], t["initial_state"]) for t in trajectories}) == len(trajectories))
    if shared_evaluation_states:
        pairs = {split: set() for split in counts if split.startswith(evaluation)}
        for t in trajectories:
            if t["split"] in pairs:
                pairs[t["split"]].add((t["seed"], t["initial_state"]))
        checks["evaluation_seed_state_pairs_match_across_cfl"] = len({frozenset(p) for p in pairs.values()}) == 1
    graphs = {(t["positions"], t["edges"]) for t in trajectories}
    checks["one_graph_per_setting"] = len(graphs) == 1
    checks.update(trajectories[0]["graph_checks"])
    for name, passed in checks.items():
        if not passed:
            problems.append(name)
    return {"trajectories": counts, "checks": checks, "problems": problems,
            "seeds": sorted({t["seed"] for t in trajectories})}


def _record(split: str, seed: int, cfl: float, field: np.ndarray, positions: np.ndarray, edges: np.ndarray) -> dict:
    record = {"split": split, "seed": seed, "cfl": cfl, "finite": bool(np.isfinite(field).all()),
              "initial_state": digest(field[0]), "field": digest(field),
              "positions": digest(positions), "edges": digest(edges)}
    if field.ndim == 3 and field.shape[-1] == 3:  # shallow water: [h, hu, hv]
        record["positive_depth"] = bool((field[..., 0] > 0).all())
    return record


def scalar_trajectories(data_root: Path, seed: int, knn: int) -> list[dict]:
    import torch

    rows, graph = [], None
    for split in SCALAR_SPLITS:
        for path in sorted(data_folder(data_root, seed, knn, split).glob("*.pt")):
            case = torch.load(path, map_location="cpu", weights_only=True)
            positions, edges = case["pos"].numpy(), case["edge_index"].numpy()
            graph = graph or graph_checks(positions, edges, knn)
            rows.append(_record(split, int(case["trajectory_seed"]), float(case["cfl_reference"]),
                                case["field"].numpy(), positions, edges))
    for row in rows:
        row["graph_checks"] = graph
    return rows


def shallow_water_trajectories(data_root: Path, seed: int, knn: int) -> list[dict]:
    rows, graph = [], None
    for split in SHALLOW_WATER_SPLITS:
        for path in sorted(data_folder(data_root, seed, knn, split, "shallow_water").glob("traj_*.npz")):
            with np.load(path) as case:
                positions, edges = case["pos"], case["edge_index"]
                graph = graph or graph_checks(positions, edges, knn, shallow_water=True)
                rows.append(_record(split, int(case["trajectory_seed"]), float(case["cfl"]), case["field"], positions, edges))
    for row in rows:
        row["graph_checks"] = graph
    return rows


def audit(scalar_root: Path | None, shallow_water_root: Path | None, *,
          allow_missing_scalar_sweep: bool = False) -> dict:
    if scalar_root is None and shallow_water_root is None:
        raise ValueError("At least one dataset root is required.")
    report = {}
    for system, root, loader, splits, shared in (
            ("scalar", scalar_root, scalar_trajectories, SCALAR_SPLITS, True),
            ("shallow_water", shallow_water_root, shallow_water_trajectories, SHALLOW_WATER_SPLITS, True)):
        if root is None:
            continue
        rows = {(seed, knn): loader(Path(root), seed, knn) for seed, knn in SETTINGS}
        if system == "scalar" and allow_missing_scalar_sweep:
            # Only a completely absent sweep is a legacy tree, never a partial one.
            if not any(t["split"] in SCALAR_SWEEP for setting in rows.values() for t in setting):
                splits = {s: spec for s, spec in splits.items() if s not in SCALAR_SWEEP}
        settings, seeds_by_graph_seed = {}, {}
        reference, mismatched_seeds = {}, []
        for (seed, knn), trajectories in rows.items():
            result = audit_setting(trajectories, knn, splits, shared)
            settings[f"seed{seed}_knn{knn}"] = result
            seeds_by_graph_seed.setdefault(seed, set()).update(result.pop("seeds"))
            identities = {(t["split"], t["seed"], t["initial_state"], t["field"], t["positions"])
                          for t in trajectories}
            if reference.setdefault(seed, identities) != identities:
                mismatched_seeds.append(seed)
        overlap = [(a, b) for a in seeds_by_graph_seed for b in seeds_by_graph_seed
                   if a < b and seeds_by_graph_seed[a] & seeds_by_graph_seed[b]]
        report[system] = {"settings": settings, "no_trajectory_seed_shared_between_graph_seeds": not overlap,
                          "positions_and_trajectories_match_across_knn": not mismatched_seeds,
                          "knn_mismatch_graph_seeds": mismatched_seeds,
                          "passed": not overlap and not mismatched_seeds and all(not s["problems"] for s in settings.values())}
        if system == "scalar":
            primary = [t["seed"] for cases in rows.values() for t in cases if t["split"] not in SCALAR_SWEEP]
            report[system]["distinct_trajectories"] = len(set(primary))
            report[system]["graph_trajectory_pairs"] = len(primary)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scalar-data", type=Path)
    parser.add_argument("--shallow-water-data", type=Path)
    parser.add_argument("--allow-missing-scalar-sweep", action="store_true",
                        help="allow both scalar sweep splits to be absent from all settings (v0.1.0)")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.scalar_data is None and arguments.shallow_water_data is None:
        parser.error("provide --scalar-data or --shallow-water-data (or both)")
    report = audit(arguments.scalar_data, arguments.shallow_water_data,
                   allow_missing_scalar_sweep=arguments.allow_missing_scalar_sweep)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for system, entry in report.items():
        failed = {name: s["problems"] for name, s in entry["settings"].items() if s["problems"]}
        if entry["knn_mismatch_graph_seeds"]:
            failed["knn_mismatch_graph_seeds"] = entry["knn_mismatch_graph_seeds"]
        print(f"{system}: {'PASS' if entry['passed'] else 'FAIL'}" + (f" {failed}" if failed else ""))
    if not all(entry["passed"] for entry in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
