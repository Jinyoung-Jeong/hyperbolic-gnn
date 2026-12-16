"""Check the manuscript targets against the included measurements.

    python -m hyperbolic_gnn.analysis.paper_numbers                 # write results/paper_numbers.csv
    python -m hyperbolic_gnn.analysis.paper_numbers --check         # also compare with the manuscript

Each number has a key such as ``table6.geometry_abs_cfl.relative_gain``. The
manuscript's printed values are listed in ``results/manuscript_values.csv``;
``--check`` rounds each recomputed value to the printed precision and fails if
any differs. A note never exempts a mismatch. Inputs are the setting-level tables under ``results/`` (see
``results/README.md``); the commands that produce them from checkpoints and
rollouts are listed in the repository README.

Conventions (Section 4): the unit is the matched (seed, KNN) setting; each
setting value is the mean over its eight evaluation trajectories; "mean +/- std"
is over the six settings (sample standard deviation); "Rel gain" is the mean of
the per-setting relative reductions; "Wins" counts settings in which the
compared model has the lower error.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from ..names import FAMILY_LABELS, PRIMARY_MODELS, SHALLOW_WATER_MODELS
from . import statistics
from .runs import REPEATS, SEEDS, SETTINGS

FAMILIES = tuple(FAMILY_LABELS)
SWEEP = {"probe_ood": "0.85", "probe_ood_cfl_100": "1.0", "probe_ood_cfl_120": "1.2"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class SettingTable:
    """Setting-level metrics indexed by model, depth and split."""

    def __init__(self, rows: list[dict[str, str]]):
        self.rows = {(row["model"], int(row["depth"]), row["split"], int(row["seed"]), int(row["knn"])): row
                     for row in rows}
        if len(self.rows) != len(rows) or any(int(r["trajectories"]) != 8 for r in rows):
            raise ValueError("Expected unique settings with eight trajectories each")

    def values(self, model: str, depth: int, split: str, metric: str) -> list[float]:
        """The metric for the six settings, always in the order of :data:`SETTINGS`."""
        try:
            return [float(self.rows[model, depth, split, seed, knn][metric]) for seed, knn in SETTINGS]
        except KeyError as error:
            raise KeyError(f"missing setting row {error.args[0]}") from None

    def flagged(self, model: str, depth: int, split: str, knn: int | None = None) -> tuple[int, int]:
        rows = [self.rows[model, depth, split, seed, k] for seed, k in SETTINGS if knn is None or k == knn]
        return sum(int(row["flagged_rollouts"]) for row in rows), sum(int(row["trajectories"]) for row in rows)


class Numbers:
    def __init__(self):
        self.rows: list[dict[str, object]] = []

    def add(self, key: str, value: float | str, description: str) -> None:
        self.rows.append({"key": key, "value": value, "description": description})

    def paired(self, prefix: str, reference: list[float], variant: list[float], description: str,
               difference: bool = True) -> None:
        result = statistics.paired_comparison(reference, variant)
        if difference:
            self.add(f"{prefix}.delta_final_step_mse", result["mean_difference"], f"{description}: mean difference")
        self.add(f"{prefix}.wins", f"{result['wins']}/{result['settings']}", f"{description}: settings won")
        self.add(f"{prefix}.relative_gain", result["mean_relative_gain"], f"{description}: mean relative gain (%)")


def per_seed(numbers, prefix, reference, variant):
    gains = [statistics.relative_reduction(a, b) for a, b in zip(reference, variant)]
    for seed in SEEDS:
        values = [g for (s, _), g in zip(SETTINGS, gains) if s == seed]
        numbers.add(f"{prefix}.seed{seed}.relative_gain", statistics.mean(values),
                    f"Appendix A.1: mean paired gain over both connectivities, seed {seed} (%)")


def scalar_numbers(numbers: Numbers, table: SettingTable, *, include_shuffled: bool = True) -> None:
    final, average = "final_step_mse", "average_rollout_mse"
    probe = [statistics.mean(table.values(model, 4, "probe", final)) for model in PRIMARY_MODELS]
    numbers.add("section5.probe.final_step_mse.min", min(probe), "In-distribution probe: lowest final-step MSE of the six core models")
    numbers.add("section5.probe.final_step_mse.max", max(probe), "In-distribution probe: highest final-step MSE of the six core models")

    for model in PRIMARY_MODELS:  # Tables 5 and 6
        for metric in (final, average):
            values = table.values(model, 4, "probe_ood", metric)
            numbers.add(f"table6.{model}.{metric}.mean", statistics.mean(values), f"Table 5/6: {model} {metric}, mean")
            numbers.add(f"table6.{model}.{metric}.std", statistics.sample_std(values), f"Table 5/6: {model} {metric}, std")
    for family in FAMILIES:
        numbers.paired(f"table6.{family}_abs_cfl", table.values(f"{family}_no_cfl", 4, "probe_ood", final),
                       table.values(f"{family}_abs_cfl", 4, "probe_ood", final), f"Table 6: {family} + |CFL| vs no CFL")
    level4 = {model for model, depth, split, _, _ in table.rows if depth == 4 and split == "probe_ood"}
    lowest = min(level4, key=lambda model: statistics.mean(table.values(model, 4, "probe_ood", final)))
    if include_shuffled:
        numbers.add("section5_2.lowest_final_step_mse_model", lowest, "Section 5.2: L4 model with the lowest mean final-step MSE")

    for family in FAMILIES:  # Table 7: matched minus shuffled
        for channel, panel in (("abs_cfl", "a"), ("signed_cfl", "b")):
            if panel == "a" and not include_shuffled:
                continue
            shuffled = "shuffled_abs_cfl" if channel == "abs_cfl" else "shuffled_signed_cfl"
            numbers.paired(f"table7{panel}.{family}", table.values(f"{family}_{shuffled}", 4, "probe_ood", final),
                           table.values(f"{family}_{channel}", 4, "probe_ood", final),
                           f"Table 7({panel}): {family} matched vs shuffled {channel}")
    for family in ("geometry", "flux"):  # Table 8: magnitude minus signed
        numbers.paired(f"table8.{family}", table.values(f"{family}_signed_cfl", 4, "probe_ood", final),
                       table.values(f"{family}_abs_cfl", 4, "probe_ood", final), f"Table 8: {family} |CFL| vs signed CFL")

    for model in PRIMARY_MODELS:  # Table 9
        values = table.values(model, 4, "probe_ood", "shock_region_mse")
        numbers.add(f"table9.{model}.shock_region_mse.mean", statistics.mean(values), f"Table 9: {model} shock-region MSE, mean")
        numbers.add(f"table9.{model}.shock_region_mse.std", statistics.sample_std(values), f"Table 9: {model} shock-region MSE, std")
    lowest = min(PRIMARY_MODELS, key=lambda model: statistics.mean(table.values(model, 4, "probe_ood", "shock_region_mse")))
    numbers.add("section5_3.lowest_shock_region_mse_model", lowest, "Section 5.3: core model with the lowest shock-region MSE")
    for family in FAMILIES:
        result = statistics.paired_comparison(table.values(f"{family}_no_cfl", 4, "probe_ood", "shock_region_mse"),
                                              table.values(f"{family}_abs_cfl", 4, "probe_ood", "shock_region_mse"))
        numbers.add(f"table9.{family}_abs_cfl.wins", f"{result['wins']}/{result['settings']}", f"Table 9: {family} + |CFL| wins vs parent")

    for model in ("geometry_no_cfl", "geometry_abs_cfl", "flux_no_cfl", "flux_abs_cfl"):  # Section 5.3 TV ratio
        predicted = table.values(model, 4, "probe_ood", "final_step_total_variation")
        reference = table.values(model, 4, "probe_ood", "reference_final_step_total_variation")
        numbers.add(f"section5_3.tv_ratio.{model}", statistics.mean([p / r for p, r in zip(predicted, reference)]),
                    f"Section 5.3: predicted / reference final-step graph total variation, {model}")

    for split, cfl in SWEEP.items():  # Table 11 and Figure 6
        for model in PRIMARY_MODELS:
            values = table.values(model, 4, split, final)
            numbers.add(f"table11.{cfl}.{model}.final_step_mse.mean", statistics.mean(values), f"Table 11: {model} at snapshot CFL {cfl}, mean")
            numbers.add(f"table11.{cfl}.{model}.final_step_mse.std", statistics.sample_std(values), f"Table 11: {model} at snapshot CFL {cfl}, std")
        for family in FAMILIES:
            result = statistics.paired_comparison(table.values(f"{family}_no_cfl", 4, split, final),
                                                  table.values(f"{family}_abs_cfl", 4, split, final))
            numbers.add(f"table11.{cfl}.{family}.relative_gain", result["mean_relative_gain"], f"Table 11 / Figure 6: {family} gain at {cfl}")
            numbers.add(f"figure6.{cfl}.{family}.relative_gain_sem", result["relative_gain_sem"], f"Figure 6: SEM of the {family} gain at {cfl}")
        organized = ("geometry_no_cfl", "geometry_abs_cfl", "flux_no_cfl", "flux_abs_cfl")
        lowest = min(organized, key=lambda model: statistics.mean(table.values(model, 4, split, final)))
        numbers.add(f"table11.{cfl}.lowest_transport_organized_model", lowest,
                    f"Section 5.4: transport-organized model with the lowest final-step MSE at {cfl}")

    positive = True
    for depth in (1, 2, 4, 6):  # Figure 7
        for family in FAMILIES:
            result = statistics.paired_comparison(table.values(f"{family}_no_cfl", depth, "probe_ood", final),
                                                  table.values(f"{family}_abs_cfl", depth, "probe_ood", final))
            numbers.add(f"figure7.L{depth}.{family}.relative_gain", result["mean_relative_gain"], f"Figure 7: {family} gain at L{depth}")
            numbers.add(f"figure7.L{depth}.{family}.relative_gain_sem", result["relative_gain_sem"], f"Figure 7: SEM at L{depth}")
            numbers.add(f"figure7.L{depth}.{family}.wins", f"{result['wins']}/{result['settings']}", f"Figure 7: {family} wins at L{depth}")
            if family != "raw":
                positive &= result["mean_relative_gain"] > 0
    numbers.add("section5_4.transport_families_gain_positive_at_every_depth", str(positive),
                "Section 5.4: Geometry and Flux mean gains are positive at L1, L2, L4 and L6")

    gains = {family: [statistics.relative_reduction(a, b) for a, b in zip(
        table.values(f"{family}_no_cfl", 4, "probe_ood", final), table.values(f"{family}_abs_cfl", 4, "probe_ood", final))]
        for family in FAMILIES}
    for family in ("geometry", "flux"):  # Appendix A.1
        probe = statistics.paired_comparison(table.values(f"{family}_no_cfl", 4, "probe", final),
                                             table.values(f"{family}_abs_cfl", 4, "probe", final))
        numbers.add(f"section5.probe.{family}.relative_gain", probe["mean_relative_gain"],
                    f"Section 5: {family} at the training snapshot interval (%)")
        differences = [g - r for g, r in zip(gains[family], gains["raw"])]
        numbers.add(f"appendixA1.{family}_minus_raw_gain.mean", statistics.mean(differences),
                    f"Appendix A.1: {family} gain minus raw gain (percentage points)")
        numbers.add(f"appendixA1.{family}_minus_raw_gain.larger", f"{sum(d > 0 for d in differences)}/{len(differences)}",
                    f"Appendix A.1: settings with a larger {family} gain")
        for metric in ("overshoot", "undershoot"):
            model = f"{family}_no_cfl"
            parent = table.values(model, 4, "probe_ood", metric)
            conditioned = table.values(f"{family}_abs_cfl", 4, "probe_ood", metric)
            if family == "geometry":
                for label, values in ((model, parent), ("geometry_abs_cfl", conditioned)):
                    numbers.add(f"section5_3.{label}.{metric}", statistics.mean(values),
                                f"Section 5.3: mean final-step {metric}, {label}")
            lower = sum(b < a for a, b in zip(parent, conditioned))
            numbers.add(f"section5_3.{family}.{metric}.wins", f"{lower}/{len(parent)}",
                        f"Section 5.3: settings with lower {family} {metric}")
    for k in (4, 6):
        group = [g for (_, knn), g in zip(SETTINGS, gains["raw"]) if knn == k]
        numbers.add(f"section5_2.raw.knn{k}.relative_gain", statistics.mean(group),
                    f"Section 5.2: mean Raw gain on KNN{k} (%); negative denotes increased MSE")
        numbers.add(f"section5_2.raw.knn{k}.wins", f"{sum(g > 0 for g in group)}/{len(group)}",
                    f"Section 5.2: settings with lower Raw final-step MSE on KNN{k}")
    noise = table.values("geometry_noise_control", 4, "probe_ood", final)
    conditioned = table.values("geometry_abs_cfl", 4, "probe_ood", final)
    parent = table.values("geometry_no_cfl", 4, "probe_ood", final)
    numbers.paired("appendixA1.noise_vs_parent", parent, noise,
                   "Appendix A.1: random-noise control vs no CFL", difference=False)
    numbers.paired("appendixA1.noise_control", noise, conditioned,
                   "Appendix A.1: Geometry + |CFL| vs dimension-matched random-noise control", difference=False)
    per_seed(numbers, "appendixA1.noise_control", noise, conditioned)


def training_seed_numbers(numbers: Numbers, rows: list[dict[str, str]]) -> None:
    runs = {(int(row["seed"]), int(row["knn"]), int(row["training_seed"]), row["model"]): float(row["probe_ood_final_step_mse"])
            for row in rows}
    if len(rows) != len(runs) or runs.keys() != set(REPEATS) or any(
        int(row["depth"]) != 4 or int(row["probe_ood_trajectories"]) != 8 for row in rows
    ) or not all(math.isfinite(v) and v >= 0 for v in runs.values()):
        raise ValueError("Expected a complete, unique matrix of 36 training repeats")
    training_seeds = sorted({key[2] for key in runs})
    pairs = [(runs[s, k, t, "geometry_no_cfl"], runs[s, k, t, "geometry_abs_cfl"]) for s, k in SETTINGS for t in training_seeds]
    numbers.add("appendixA1.training_seeds.paired_wins", f"{sum(b < a for a, b in pairs)}/{len(pairs)}",
                "Appendix A.1: paired training runs in which Geometry + |CFL| is lower")
    parent = [statistics.mean([runs[s, k, t, "geometry_no_cfl"] for t in training_seeds]) for s, k in SETTINGS]
    variant = [statistics.mean([runs[s, k, t, "geometry_abs_cfl"] for t in training_seeds]) for s, k in SETTINGS]
    numbers.paired("appendixA1.training_seeds", parent, variant,
                   "Appendix A.1: training-seed repeats averaged within each setting", difference=False)
    per_seed(numbers, "appendixA1.training_seeds", parent, variant)


def shallow_water_numbers(numbers: Numbers, table: SettingTable) -> None:
    split, metrics = "ood_cfl_085", ("final_step_mse", "shock_region_mse", "overshoot", "undershoot")
    for model in SHALLOW_WATER_MODELS:
        for metric in metrics:
            numbers.add(f"tableA1.{model}.{metric}", statistics.mean(table.values(model, 4, split, metric)),
                        f"Table A.1: {model} {metric}, mean over 48 rollouts")
        flagged, total = table.flagged(model, 4, split)
        numbers.add(f"tableA1.{model}.flagged", f"{flagged}/{total}", f"Table A.1 note: flagged rollouts of {model}")
        flagged6, total6 = table.flagged(model, 4, split, knn=6)
        numbers.add(f"tableA1.{model}.flagged_knn6", f"{flagged6}/{total6}", f"Table A.1 note: flagged KNN6 rollouts of {model}")

    def mean_of(model: str, metric: str) -> float:
        return statistics.mean(table.values(model, 4, split, metric))

    numbers.add("appendixA2.geometry_abs_cfl.final_reduction_vs_parent",
                statistics.relative_reduction(mean_of("geometry_no_cfl", "final_step_mse"), mean_of("geometry_abs_cfl", "final_step_mse")),
                "Appendix A.2: reduction of the mean final-step MSE vs the no-CFL parent (%)")
    numbers.add("appendixA2.geometry_abs_cfl.final_reduction_vs_mgn_style",
                statistics.relative_reduction(mean_of("mgn_style", "final_step_mse"), mean_of("geometry_abs_cfl", "final_step_mse")),
                "Appendix A.2: reduction vs the matched MeshGraphNet-style baseline (%)")
    for metric in ("overshoot", "undershoot"):
        reference, variant = table.values("geometry_no_cfl", 4, split, metric), table.values("geometry_abs_cfl", 4, split, metric)
        numbers.add(f"appendixA2.geometry_abs_cfl.{metric}_reduction",
                    statistics.relative_reduction(statistics.mean(reference), statistics.mean(variant)),
                    f"Appendix A.2: reduction of the mean water-depth {metric} (%)")
        numbers.add(f"appendixA2.geometry_abs_cfl.{metric}_wins", f"{sum(b < a for a, b in zip(reference, variant))}/6",
                    f"Appendix A.2: settings with a lower {metric}")
    for family in ("raw", "flux"):
        reference = table.values(f"{family}_no_cfl", 4, split, "final_step_mse")
        variant = table.values(f"{family}_abs_cfl", 4, split, "final_step_mse")
        numbers.add(f"appendixA2.{family}_abs_cfl.final_wins", f"{sum(b < a for a, b in zip(reference, variant))}/6",
                    f"Appendix A.2: settings in which {family} + |CFL| lowers final-step MSE")


def json_numbers(numbers: Numbers, results: Path) -> None:
    def load(name: str) -> dict | None:
        path = results / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    stratified = load("scalar_burgers/transport_stratified_summary.json")
    if stratified:
        for family, entry in stratified.items():
            for quantity in ("higher_transport_error_share", "higher_transport_relative_gain", "lower_transport_relative_gain"):
                for statistic in ("mean", "std"):
                    numbers.add(f"table10.{family}.{quantity}.{statistic}", entry[quantity][statistic], f"Table 10: {family} {quantity} {statistic}")
            numbers.add(f"table10.{family}.higher_gain_exceeds_lower", f"{entry['higher_gain_exceeds_lower']}/{entry['settings']}",
                        f"Table 10: settings in which the higher-transport half gains more ({family})")
    intervention = load("scalar_burgers/intervention_summary.json")
    if intervention:
        for model, entry in intervention.items():
            numbers.add(f"section5_3.intervention.{model}.highest", entry["highest_increase_percent"],
                        f"Section 5.3: final-step MSE increase, highest-|CFL| decile replaced ({model})")
            numbers.add(f"section5_3.intervention.{model}.random", entry["random_increase_percent"],
                        f"Section 5.3: final-step MSE increase, equal number of random edges ({model})")
    scalar_audit = load("scalar_burgers/graph_mean_audit.json")
    if scalar_audit:
        entry = scalar_audit["geometry_abs_cfl"]
        for name in ("excess_graph_mean_error_percent", "predicted_graph_mean_drift_percent", "reference_graph_mean_drift_percent"):
            numbers.add(f"appendixA1.graph_mean.{name}", entry[name]["mean"], f"Appendix A.1: {name}, mean over 48 rollouts")
    water_audit = load("shallow_water/graph_mean_audit.json")
    if water_audit:
        entry = water_audit["geometry_abs_cfl"]
        numbers.add("appendixA2.graph_mass_drift_percent", entry["predicted_graph_mass_drift_percent"]["mean"],
                    "Appendix A.2: mean graph-mass drift of Geometry + |CFL|")
        numbers.add("appendixA2.edge_models_finite_and_positive",
                    str(all(value["all_finite"] and value["all_positive_depth"] for value in water_audit.values())),
                    "Appendix A.2: all rollouts of the six edge models finite with positive depth")
    overshoot = load("shallow_water/overshoot_audit.json")
    if overshoot:
        numbers.add("appendixA2.positive_excess_highest_transport_decile",
                    overshoot["parent_positive_excess_in_highest_transport_decile_percent"],
                    "Appendix A.2: share of the parent's positive excess in the highest-transport decile (%)")
        numbers.add("appendixA2.negative_excess_highest_transport_decile",
                    overshoot["parent_negative_excess_in_highest_transport_decile_percent"],
                    "Appendix A.2: share of the parent's negative excess in the highest-transport decile (%)")
    checks = load("solver_checks/solver_checks.json")
    if checks:
        for system, entry in checks["convergence"].items():
            numbers.add(f"solver.{system}.observed_order.min", entry["observed_order_min"], f"Nested-grid check, {system}: lowest observed order")
            numbers.add(f"solver.{system}.observed_order.max", entry["observed_order_max"], f"Nested-grid check, {system}: highest observed order")
    runtime = load("runtime/runtime.json")
    if runtime:
        for system in ("scalar", "shallow_water"):
            entry = runtime[system]
            numbers.add(f"appendixA3.{system}.gnn_ms", 1000 * entry["learned_median_seconds"], f"Appendix A.3: {system} learned update, median (ms)")
            numbers.add(f"appendixA3.{system}.weno_ms", 1000 * entry["reference_median_seconds"], f"Appendix A.3: {system} WENO advance, median (ms)")
            numbers.add(f"appendixA3.{system}.ratio", entry["reference_median_seconds"] / entry["learned_median_seconds"],
                        f"Appendix A.3: {system} timing ratio")


def cross_graph_numbers(numbers: Numbers, rows: list[dict[str, str]]) -> None:
    for row in rows:
        condition = row["condition"]
        numbers.add(f"tableA2.{condition}.geometry_no_cfl", float(row["no_cfl_final_step_mse"]), f"Table A.2: {condition}, Geometry no CFL")
        numbers.add(f"tableA2.{condition}.geometry_abs_cfl", float(row["abs_cfl_final_step_mse"]), f"Table A.2: {condition}, Geometry + |CFL|")
        numbers.add(f"tableA2.{condition}.relative_gain", float(row["mean_paired_final_step_mse_reduction_percent"]),
                    f"Table A.2: {condition}, mean paired gain (%)")
        numbers.add(f"tableA2.{condition}.wins", f"{row['final_step_mse_wins']}/{row['settings']}", f"Table A.2: {condition}, wins")


def matched_time_numbers(numbers: Numbers, rows: list[dict]) -> None:
    """Average MSE over trajectories first, then pair gains within each graph."""
    endpoints = {"probe_ood": 24, "probe_ood_cfl_120": 17}
    curves, times = {}, {}
    for row in rows:
        s, k, model = int(row["seed"]), int(row["knn"]), row["model"]
        split, case = row["split"], row["trajectory"]
        step, mse, dt = int(row["step"]), float(row["mse"]), float(row["dt"])
        if (row["system"] != "scalar" or (s, k) not in SETTINGS or int(row["depth"]) != 4
                or model not in PRIMARY_MODELS or split not in endpoints or not 0 <= step <= 30
                or not math.isfinite(mse) or mse < 0 or not math.isfinite(dt) or dt <= 0):
            raise ValueError("Invalid stepwise input")
        time = endpoints[split] * dt
        if not math.isclose(times.setdefault((s, k, case), time), time, rel_tol=1e-8):
            raise ValueError("Unpaired physical time")
        curve = curves.setdefault((s, k, model, split), {}).setdefault(case, {})
        if step in curve:
            raise ValueError("Duplicate step in paired rollout")
        curve[step] = mse

    means = {}
    for s, k in SETTINGS:
        names = None
        for model in PRIMARY_MODELS:
            for split, step in endpoints.items():
                cases = curves.get((s, k, model, split), {})
                if len(cases) != 8 or any(len(c) != 31 for c in cases.values()):
                    raise ValueError("Incomplete stepwise comparison")
                if names is not None and cases.keys() != names:
                    raise ValueError("Unpaired trajectories")
                names = cases.keys()
                means[s, k, model, step] = statistics.mean([c[step] for c in cases.values()])

    for family in FAMILIES:
        prefix = f"appendixA1.equal_time.{family}"
        gains = {}
        for step in endpoints.values():
            gains[step] = [statistics.relative_reduction(means[s, k, family + "_no_cfl", step],
                                                         means[s, k, family + "_abs_cfl", step])
                           for s, k in SETTINGS]
            numbers.add(f"{prefix}.step{step}", statistics.mean(gains[step]),
                        f"Appendix A.1: {family} relative gain at matched time, step {step} (%)")
        if family != "raw":
            larger = sum(b > a for a, b in zip(gains[24], gains[17]))
            numbers.add(f"{prefix}.larger", f"{larger}/{len(SETTINGS)}",
                        f"Appendix A.1: larger paired {family} gain at snapshot CFL 1.2")


def collect_numbers(results: Path, *, include_shuffled: bool = True) -> list[dict[str, object]]:
    numbers = Numbers()
    scalar_burgers = results / "scalar_burgers"
    scalar_numbers(numbers, SettingTable(read_csv(scalar_burgers / "setting_metrics.csv")),
                   include_shuffled=include_shuffled)
    steps = scalar_burgers / "stepwise_mse_l4_probe_ood.csv"
    if steps.exists():
        matched_time_numbers(numbers, read_csv(steps))
    audit = results / "data_audit.json"
    if audit.exists():
        report = json.loads(audit.read_text(encoding="utf-8"))
        if not all(report[system]["passed"] for system in ("scalar", "shallow_water")):
            raise ValueError("Data audit failed")
        for key in ("distinct_trajectories", "graph_trajectory_pairs"):
            numbers.add(f"section4_1.{key}", report["scalar"][key], "Section 4.1: " + key.replace("_", " "))
    training = results / "training_seed_robustness" / "run_level.csv"
    if training.exists():
        training_seed_numbers(numbers, read_csv(training))
    water = results / "shallow_water" / "setting_metrics.csv"
    if water.exists():
        shallow_water_numbers(numbers, SettingTable(read_csv(water)))
    json_numbers(numbers, results)
    cross_graph = results / "cross_graph" / "cross_graph_summary.csv"
    if cross_graph.exists():
        cross_graph_numbers(numbers, read_csv(cross_graph))
    return numbers.rows


def agrees(value: object, reported: str) -> bool:
    """True if ``value`` rounds to the printed ``reported`` value."""
    if isinstance(value, str) or "/" in reported or reported in {"True", "False"}:
        return str(value) == reported
    decimals = len(reported.split(".")[1]) if "." in reported else 0
    return math.isfinite(float(value)) and abs(float(value) - float(reported)) <= 0.5 * 10 ** -decimals + 1e-12


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results", help="results folder of the repository")
    parser.add_argument("--check", action="store_true", help="compare with results/manuscript_values.csv")
    arguments = parser.parse_args(argv)
    results = Path(arguments.results)
    write_comparison(results, collect_numbers(results), check=arguments.check)


def check_replay(results: Path, *, include_shuffled: bool, include_cross_graph: bool) -> None:
    """Only compare fresh measurements. Never fill a missing row from the reference tables."""
    excluded = {"appendixA3.": "hardware-specific timing"}
    if not include_shuffled:
        excluded["table7a."] = "shuffled-magnitude weights not supplied"
        excluded["section5_2.lowest_final_step_mse_model"] = "requires all L4 variants"
    if not include_cross_graph:
        excluded["tableA2."] = "cross-graph evaluation skipped by request"
    rows = collect_numbers(results, include_shuffled=include_shuffled)
    write_comparison(results, rows, check=True, excluded=excluded)


def write_comparison(results: Path, rows: list[dict], *, check: bool, excluded: dict | None = None) -> None:
    targets = read_csv(results / "manuscript_values.csv") if check else []
    reported = {row["key"]: row for row in targets}
    if check and (not reported or len(reported) != len(targets)):
        raise ValueError("Manuscript targets must be nonempty and unique.")
    skipped = {k: reason for prefix, reason in (excluded or {}).items() for k in reported if k.startswith(prefix)}
    failures = []
    computed = {row["key"] for row in rows}
    if len(computed) != len(rows) or computed.intersection(skipped):
        raise ValueError("Unexpected or duplicated replay results")
    missing = sorted(reported.keys() - computed - skipped.keys())
    for row in rows:
        entry = reported.get(row["key"])
        row["reported"] = entry["reported"] if entry else ""
        row["location"] = entry["location"] if entry else ""
        row["status"] = "" if entry is None else ("match" if agrees(row["value"], entry["reported"]) else "MISMATCH")
        if row["status"] == "MISMATCH":
            failures.append(row)
        if isinstance(row["value"], float):
            row["value"] = f"{row['value']:.10g}"
    for key, reason in skipped.items():
        rows.append({"key": key, "reported": reported[key]["reported"], "status": "not replayed",
                     "location": reported[key]["location"], "description": reason})
    with (results / "paper_numbers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["key", "value", "reported", "status", "location", "description"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(computed)} computed quantities -> {results / 'paper_numbers.csv'}")
    if check:
        matched = sum(row["status"] == "match" for row in rows)
        print(f"{matched} of {len(reported) - len(skipped)} checked targets match at printed precision")
        if skipped:
            print(f"{len(skipped)} of {len(reported)} targets not replayed (see paper_numbers.csv)")
        for row in failures:
            print(f"MISMATCH {row['key']}: recomputed {row['value']}, printed {row['reported']} ({row['location']})")
        for key in missing:
            print(f"NOT RECOMPUTED {key} ({reported[key]['location']}): its input table is missing")
        if failures or missing:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
