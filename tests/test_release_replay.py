"""End-to-end input boundaries for a release replay (no CUDA or model training needed)."""
import csv
import sys
import hashlib
import shutil

import pytest
import numpy as np

from scripts import reproduce_from_release as replay
from hyperbolic_gnn.analysis import paper_numbers


def test_replay_never_clears_prior_results(tmp_path, monkeypatch):
    saved = tmp_path / "results" / "existing.csv"
    saved.parent.mkdir()
    saved.write_bytes(b"previous study")
    monkeypatch.setattr(sys, "argv", ["reproduce", "--output", str(tmp_path),
                                     "--checkpoints", str(tmp_path / "empty")])
    with pytest.raises((ValueError, FileExistsError, SystemExit)):
        replay.main()
    assert saved.read_bytes() == b"previous study"


def test_incomplete_release_stops_before_first_evaluation(tmp_path):
    partial = tmp_path / "seed42/scalar_knn4/geometry_abs_cfl_L4/best.pt"
    partial.parent.mkdir(parents=True)
    partial.touch()
    with pytest.raises(ValueError, match="missing"):
        list(replay.checkpoints(tmp_path, "scalar"))


def test_a_relabelled_weight_file_cannot_stand_in_for_another_model():
    sample = replay.ROOT / "checkpoints/samples/scalar_geometry_abs_cfl_seed42_knn4.pt"
    with pytest.raises(ValueError, match="metadata"):
        replay.check_checkpoint(sample, "scalar", 42, "geometry_no_cfl", 4)


def test_missing_rollout_is_not_masked_by_an_average():
    row = dict(system="scalar", seed=42, knn=4, model="raw_no_cfl", depth=4,
               split="probe_ood", steps=30, snapshot_cfl=0.85, **dict.fromkeys(replay.collect.METRICS, 0.1))
    with pytest.raises(ValueError, match="8"):
        replay.require_rollouts([dict(row, trajectory=str(i)) for i in range(7)],
                                {(42, 4, "raw_no_cfl", 4, "probe_ood")})


def test_replay_rejects_a_single_nonfinite_node_before_spatial_average(tmp_path):
    case = tmp_path / "seed42/scalar_knn4/raw_abs_cfl_L4/rollout_probe_ood/traj_040"
    case.mkdir(parents=True)
    field = np.ones((31, 2, 1))
    prediction = field.copy()
    prediction[12, 1] = np.nan
    np.savez(case / "states.npz", prediction=prediction, reference=field, snapshot_cfl=0.85,
             positions=np.array([[0, 0], [0.2, 0]]), edge_index=np.array([[0, 1], [1, 0]]))
    with pytest.raises(ValueError, match="non-finite"):
        replay.collect_fresh(tmp_path, tmp_path / "outputs", {(42, 4, "raw_abs_cfl", 4, "probe_ood")})


def test_finite_flagged_cases_remain_but_nonfinite_metric_stops_replay():
    expected = {(42, 4, "raw_abs_cfl", 4, "ood_cfl_085")}
    rows = [dict(system="shallow_water", seed=42, knn=4, model="raw_abs_cfl", depth=4,
                 split="ood_cfl_085", trajectory=str(i), steps=30, snapshot_cfl=0.85,
                 flagged=True, **dict.fromkeys(replay.collect.METRICS, 0.12)) for i in range(8)]
    replay.require_rollouts(rows, expected)
    rows[-1]["final_step_mse"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        replay.require_rollouts(rows, expected)
    rows[-1]["final_step_mse"] = 0.12
    rows[-1]["snapshot_cfl"] = 0.55
    with pytest.raises(ValueError, match="CFL"):
        replay.require_rollouts(rows, expected)


def test_replay_reports_skips_and_fails_for_missing_or_unexpected_inputs(tmp_path):
    (tmp_path / "manuscript_values.csv").write_text(
        "key,reported,location,note\nscore,1.5,Table 5,\ncontrol,2.5,Table 7,\n")
    def run(**opts):
        paper_numbers.write_comparison(tmp_path, [{"key": "score", "value": 1.5}], check=True, **opts)

    with pytest.raises(SystemExit):
        run()
    run(excluded={"control": "not in archive"})
    with (tmp_path / "paper_numbers.csv").open() as stream:
        result = {r["key"]: r for r in csv.DictReader(stream)}
    assert result["score"]["status"] == "match"
    assert result["control"]["status"] == "not replayed" and not result["control"]["value"]
    with pytest.raises(ValueError):
        run(excluded={"score": "not in archive"})


def test_note_never_exempts_a_mismatched_value(tmp_path):
    # Use the published inputs; only the printed reference is intentionally wrong.
    for name in ("scalar_burgers", "shallow_water"):
        (tmp_path / name).mkdir()
        shutil.copyfile(replay.ROOT / "results" / name / "setting_metrics.csv",
                        tmp_path / name / "setting_metrics.csv")
    with (tmp_path / "manuscript_values.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["key", "reported", "location", "note"])
        writer.writerow(["table6.geometry_abs_cfl.relative_gain", "99.9", "Table 6", "not a waiver"])
    with pytest.raises(SystemExit):
        paper_numbers.main(["--results", str(tmp_path), "--check"])


def test_release_checksums_work_after_windows_checkout(tmp_path):
    from scripts.verify_checksums import sha256
    path = tmp_path / "run.sh"
    path.write_bytes(b"command\r\n")
    assert sha256(path) == hashlib.sha256(b"command\n").hexdigest()
    data = tmp_path / "weights.pt"
    data.write_bytes(b"\x00\r\n")
    assert sha256(data) == hashlib.sha256(data.read_bytes()).hexdigest()
