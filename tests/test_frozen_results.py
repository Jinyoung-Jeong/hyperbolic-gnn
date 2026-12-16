"""Numerical contracts for the scalar controls and paired-time comparison."""
from pathlib import Path

import pytest

from hyperbolic_gnn.analysis import paper_numbers as p
from scripts import reproduce_from_release as replay


RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_two_graphs_share_the_same_trajectories():
    rows = {r["key"]: r["value"] for r in p.collect_numbers(RESULTS)}
    assert rows["section4_1.distinct_trajectories"] == 144
    assert rows["section4_1.graph_trajectory_pairs"] == 288
    assert rows["section5_2.raw.knn4.relative_gain"] == pytest.approx(-2.4, abs=0.05)
    assert rows["section5_2.raw.knn6.relative_gain"] == pytest.approx(8.0, abs=0.05)
    assert rows["appendixA1.training_seeds.seed42.relative_gain"] == pytest.approx(14.3, abs=0.05)
    assert not any("wilcoxon" in key for key in rows)
    assert rows["section5_2.raw.knn4.wins"] == "0/3"
    assert rows["section5_2.raw.knn6.wins"] == "3/3"
    assert rows["appendixA1.noise_vs_parent.wins"] == "5/6"
    for family in ("geometry", "flux"):
        for metric in ("overshoot", "undershoot"):
            assert rows[f"section5_3.{family}.{metric}.wins"] == "6/6"


def test_report_does_not_assume_paper_directions():
    data = p.read_csv(RESULTS / "scalar_burgers/setting_metrics.csv")
    for row in data:
        if row["model"] == "geometry_abs_cfl" and row["depth"] == "4" and row["split"] == "probe_ood":
            row["overshoot"] = "9.0"
    numbers = p.Numbers()
    p.scalar_numbers(numbers, p.SettingTable(data))
    output = {r["key"]: r["value"] for r in numbers.rows}
    assert output["section5_3.geometry.overshoot.wins"] == "0/6"


def test_incomplete_seed_archive_is_not_a_valid_replay(tmp_path):
    with pytest.raises(ValueError, match="repeat"):
        replay.repeat_checkpoints(tmp_path)


def test_duplicated_repeat_cannot_hide_a_missing_run():
    rows = p.read_csv(RESULTS / "training_seed_robustness/run_level.csv")
    with pytest.raises(ValueError, match="repeat"):
        p.training_seed_numbers(p.Numbers(), rows + [rows[0]])


def test_stepwise_table_is_paired_and_complete():
    rows = p.read_csv(RESULTS / "scalar_burgers/stepwise_mse_l4_probe_ood.csv")
    with pytest.raises(ValueError, match="step|pair"):
        p.matched_time_numbers(p.Numbers(), rows[:-1])


@pytest.mark.parametrize("field,value", [("dt", "0.4"), ("trajectory", "unknown"), ("step", "31"), ("mse", "nan")])
def test_stepwise_corruption_rejected(field, value):
    rows = p.read_csv(RESULTS / "scalar_burgers/stepwise_mse_l4_probe_ood.csv")
    assert field in rows[0]
    rows[-1][field] = value
    with pytest.raises(ValueError):
        p.matched_time_numbers(p.Numbers(), rows)
