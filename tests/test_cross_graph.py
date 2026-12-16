"""Regression checks for the single-trajectory cross-graph evaluation."""

import math
from pathlib import Path

from hyperbolic_gnn.analysis import cross_graph


def test_smoke_slice_preserves_zero_excursions_and_reports_undefined_percentages():
    path = Path(__file__).resolve().parents[1] / "results/cross_graph/case_metrics.csv"
    cases = [row for row in cross_graph.read_csv(path)
             if (row["data_seed"], row["knn"], row["trajectory_index"]) == ("42", "4", "40")]
    assert len(cases) == 8
    settings, paired, summary = cross_graph.summarize(cases)
    assert (len(settings), len(paired), len(summary)) == (8, 4, 4)
    undefined = {("unseen_576", "overshoot"), ("unseen_1024", "undershoot")}
    for row in paired:
        for metric in cross_graph.METRICS:
            gain = row[f"{metric}_reduction_percent"]
            if (row["condition"], metric) in undefined:
                assert row[f"no_cfl_{metric}"] == row[f"abs_cfl_{metric}"] == 0
                assert math.isnan(gain)
            else:
                assert math.isfinite(gain)
    for row in summary:
        assert row["settings"] == 1
        for metric in cross_graph.METRICS:
            gain = row[f"mean_paired_{metric}_reduction_percent"]
            assert math.isnan(gain) == ((row["condition"], metric) in undefined)


def test_zero_baseline_is_not_a_zero_gain_or_a_dropped_setting():
    cases = []
    for knn, baseline in [(4, 0.0), (6, 0.5)]:
        for model, mse, overshoot in [("geometry_no_cfl", 0.5, baseline),
                                      ("geometry_abs_cfl", 0.25, 0.25)]:
            cases.append(dict(data_seed=42, knn=knn, model=model, nodes=576, condition="unseen_576",
                              final_step_mse=mse, average_rollout_mse=mse, shock_region_mse=mse,
                              overshoot=overshoot, undershoot=0.125))
    _, paired, [summary] = cross_graph.summarize(cases)
    assert math.isnan(paired[0]["overshoot_reduction_percent"])
    assert paired[1]["overshoot_reduction_percent"] == 50
    assert summary["no_cfl_overshoot"] == summary["abs_cfl_overshoot"] == 0.25
    assert math.isnan(summary["mean_paired_overshoot_reduction_percent"])
    assert summary["mean_paired_final_step_mse_reduction_percent"] == 50
    assert summary["final_step_mse_wins"] == summary["settings"] == 2
