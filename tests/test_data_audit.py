"""Regression tests for the release-data audit, without needing release archives."""

import numpy as np
import pytest

from hyperbolic_gnn.analysis import data_audit as audit


def test_degree_counts_distinct_neighbors():
    positions = np.array([[0., 0.], [0.5, 0.5]])
    repeated = np.tile([[0, 1], [1, 0]], 4)
    checks = audit.graph_checks(positions, repeated, 4)
    assert not checks["graph_min_out_degree_at_least_k"]
    assert not checks["graph_edges_unique"]


def test_knn6_cannot_stand_in_for_knn4():
    from hyperbolic_gnn.generate_data import periodic_knn
    positions = np.random.default_rng(42).random((32, 2))
    edges = periodic_knn(positions, 6)
    assert all(audit.graph_checks(positions, edges[:, ::-1], 6).values())
    assert not all(audit.graph_checks(positions, edges, 4).values())


def rows_for(splits, graph_seed=42):
    rows = []
    for split, (count, cfl) in splits.items():
        start = {"train": 0, "val": 28, "probe": 32}.get(split, 40)
        for i in range(start, start + count):
            seed = graph_seed + 1009 * i
            rows.append(dict(split=split, seed=seed, cfl=cfl, initial_state=f"ic-{seed}", field=f"{seed}-{cfl}",
                             positions=f"pos-{graph_seed}", edges="edges", finite=True, graph_checks={}))
    return rows


def test_no_dataset_is_not_a_successful_audit(tmp_path):
    output = tmp_path / "report.json"
    with pytest.raises(SystemExit) as error:
        audit.main(["--output", str(output)])
    assert error.value.code == 2
    assert not output.exists()
    with pytest.raises(ValueError):
        audit.audit(None, None)


def test_empty_dataset_reports_missing_splits(tmp_path):
    report = audit.audit(None, tmp_path)["shallow_water"]
    assert not report["passed"]
    for setting in report["settings"].values():
        assert "split_sizes_match_paper" in setting["problems"]
        assert setting["trajectories"]["train"] == 0


@pytest.mark.parametrize("split", ["train", "val", "probe", "probe_ood", "probe_ood_cfl_100"])
@pytest.mark.parametrize("key", ["seed", "initial_state"])
def test_duplicate_in_one_split_fails_even_when_counts_match(split, key):
    rows = rows_for(audit.SCALAR_SPLITS)
    first, second, *_ = [row for row in rows if row["split"] == split]
    first[key] = second[key]
    assert audit.audit_setting(rows, 4, audit.SCALAR_SPLITS, True)["problems"]


@pytest.mark.parametrize("splits", [audit.SCALAR_SPLITS, audit.SHALLOW_WATER_SPLITS])
def test_evaluation_requires_same_seed_state_pairs_not_just_same_sets(splits):
    rows = rows_for(splits)
    rows[-8:] = reversed(rows[-8:])  # order within a split does not matter
    assert not audit.audit_setting(rows, 4, splits, True)["problems"]
    a, b = rows[-2:]
    a["initial_state"], b["initial_state"] = b["initial_state"], a["initial_state"]
    assert audit.audit_setting(rows, 4, splits, True)["problems"]


@pytest.mark.parametrize("key", ["seed", "initial_state"])
def test_probe_cannot_reuse_training_data(key):
    rows = rows_for(audit.SCALAR_SPLITS)
    rows[32][key] = rows[0][key]
    assert audit.audit_setting(rows, 4, audit.SCALAR_SPLITS, True)["problems"]


def test_scalar_sweep_required_unless_explicitly_auditing_a_legacy_tree(monkeypatch, tmp_path):
    def load(root, seed, knn):
        return [r for r in rows_for(audit.SCALAR_SPLITS, seed) if r["cfl"] < 1.0]

    monkeypatch.setattr(audit, "scalar_trajectories", load)
    assert not audit.audit(tmp_path, None)["scalar"]["passed"]
    audit.main(["--scalar-data", str(tmp_path), "--allow-missing-scalar-sweep"])


def test_legacy_option_does_not_allow_partial_sweeps(monkeypatch, tmp_path):
    def load(root, seed, knn):
        return [r for r in rows_for(audit.SCALAR_SPLITS, seed) if r["cfl"] < 1.2]

    monkeypatch.setattr(audit, "scalar_trajectories", load)
    with pytest.raises(SystemExit) as error:
        audit.main(["--scalar-data", str(tmp_path), "--allow-missing-scalar-sweep"])
    assert error.value.code == 1


@pytest.mark.parametrize("key", ["seed", "initial_state", "field", "positions"])
def test_connectivities_must_match_except_for_edges(monkeypatch, tmp_path, key):
    def load(root, seed, knn):
        rows = rows_for(audit.SCALAR_SPLITS, seed)
        for row in rows:
            row["edges"] = f"knn{knn}"
        if knn == 6 and seed == 43:
            for row in rows:
                row[key] = row[key] + (100000 if key == "seed" else "-different")
        return rows

    monkeypatch.setattr(audit, "scalar_trajectories", load)
    report = audit.audit(tmp_path, None)["scalar"]
    assert all(not s["problems"] for s in report["settings"].values())
    assert not report["passed"]
