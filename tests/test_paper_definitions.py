"""Fast checks that the code implements the definitions of the paper (run with ``pytest``)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from hyperbolic_gnn import generate_data, metrics  # noqa: E402
from hyperbolic_gnn.analysis import statistics  # noqa: E402
from hyperbolic_gnn.analysis.paper_numbers import agrees  # noqa: E402
from hyperbolic_gnn.model import EdgeLocalCFLGNN, edge_features, edge_transport, load_checkpoint  # noqa: E402
from hyperbolic_gnn.names import (PRIMARY_MODELS, SCALAR_DEPTHS, SCALAR_HISTORICAL_NAMES, SCALAR_MODELS,  # noqa: E402
                                  SHALLOW_WATER_HISTORICAL_NAMES, SHALLOW_WATER_MODELS, public_model_name)
from hyperbolic_gnn.shallow_water import data as shallow_water_data  # noqa: E402
from hyperbolic_gnn.shallow_water.model import ShallowWaterGNN  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def small_graph(nodes: int = 16, knn: int = 4, seed: int = 0):
    positions = generate_data.jittered_point_cloud(nodes, seed, 0.35)
    edges = generate_data.periodic_knn(positions, knn)
    return torch.from_numpy(positions), torch.from_numpy(edges)


@pytest.mark.parametrize("model", sorted(SCALAR_MODELS))
def test_scalar_edge_input_dimensions_follow_table_2(model):
    positions, edges = small_graph()
    state = torch.randn(positions.shape[0], 1)
    features, _, _ = edge_features(model, positions, edges, state, 0.5, 0.01)
    family, channel = model.split("_", 1)
    expected = {"raw": 5, "geometry": 5, "flux": 7}[family] + (channel != "no_cfl")
    assert features.shape == (edges.shape[1], expected)


@pytest.mark.parametrize("model", sorted(SHALLOW_WATER_MODELS))
def test_shallow_water_models_build_and_predict(model):
    positions, edges = small_graph()
    state = torch.ones(positions.shape[0], 3)
    increment = ShallowWaterGNN(model).eval()(positions, edges, state, 0.01)
    assert increment.shape == state.shape and torch.isfinite(increment).all()


def test_edge_local_cfl_matches_eqs_6_to_9():
    positions = torch.tensor([[0.95, 0.5], [0.05, 0.6]])          # the edge crosses the periodic boundary
    edges = torch.tensor([[0], [1]])
    state = torch.tensor([[1.0], [3.0]])
    alpha, dt = 0.5, 0.02
    q, _, _ = edge_transport(positions, edges, state, alpha, dt)
    r = np.array([0.1, 0.1])                                       # minimum-image displacement (Eq. 6)
    d = np.linalg.norm(r)
    n = r / d
    a = 2.0 * (n[0] + alpha * n[1])                                # Eq. 8 with ubar = 2
    assert math.isclose(float(q["distance"]), d, rel_tol=1e-6)
    assert math.isclose(float(q["signed_cfl"]), a * dt / d, rel_tol=1e-5)  # Eq. 9
    assert math.isclose(float(q["abs_cfl"]), abs(a) * dt / d, rel_tol=1e-5)


def test_reference_shuffle_is_device_independent():
    from hyperbolic_gnn.model import fixed_edge_permutation
    archive = ROOT / "hyperbolic_gnn" / "shuffle_indices.npz"
    with np.load(archive, allow_pickle=False) as indices:
        assert set(map(int, indices.files)) == {4634, 4640, 4656, 6636, 6646, 6656}
        for key in indices.files:
            expected = torch.from_numpy(indices[key]).long()
            assert torch.equal(expected.sort().values, torch.arange(int(key)))
            for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
                actual = fixed_edge_permutation(int(key), torch.device(device))
                assert torch.equal(actual.cpu(), expected)


def test_shuffled_channel_permutes_the_same_values():
    positions, edges = small_graph()
    state = torch.randn(positions.shape[0], 1)
    matched, _, _ = edge_features("geometry_abs_cfl", positions, edges, state, 0.5, 0.01)
    shuffled, _, _ = edge_features("geometry_shuffled_abs_cfl", positions, edges, state, 0.5, 0.01)
    assert torch.equal(matched[:, :-1], shuffled[:, :-1])
    assert not torch.equal(matched[:, -1], shuffled[:, -1])
    assert torch.equal(matched[:, -1].sort().values, shuffled[:, -1].sort().values)


def test_names_cover_the_experiment_matrix():
    assert set(PRIMARY_MODELS) <= set(SCALAR_MODELS)
    assert len(SCALAR_DEPTHS[4]) == 16 and len(SCALAR_DEPTHS[2]) == 13 and len(SCALAR_DEPTHS[1]) == 9
    for old, new in SCALAR_HISTORICAL_NAMES.items():
        assert public_model_name(old) == new
    for old, new in SHALLOW_WATER_HISTORICAL_NAMES.items():
        assert public_model_name(old, "shallow_water") == new


def test_split_plan_keeps_trajectories_and_seeds_disjoint():
    plan = generate_data.trajectory_plan(28, 4, 8, 8)
    assert [plan.count(split) for split in ("train", "val", "probe", "probe_ood")] == [28, 4, 8, 8]
    all_seeds = [graph_seed + 1009 * index for graph_seed in (42, 43, 44) for index in range(len(plan))]
    assert len(set(all_seeds)) == len(all_seeds)


def test_periodic_knn_is_symmetric_without_self_loops():
    positions = generate_data.jittered_point_cloud(64, 3, 0.35)
    edges = set(map(tuple, generate_data.periodic_knn(positions, 4).T.tolist()))
    assert all((j, i) in edges for i, j in edges) and all(i != j for i, j in edges)
    assert np.array_equal(shallow_water_data.periodic_knn(positions.astype(np.float64), 4),
                          generate_data.periodic_knn(positions, 4))


def test_shock_mask_and_excursions_follow_eqs_15_to_17():
    positions = generate_data.jittered_point_cloud(100, 1, 0.35)
    edges = generate_data.periodic_knn(positions, 4)
    reference = np.tanh((positions[:, 0] - 0.5) / 0.02)
    mask = metrics.shock_mask(reference, edges, positions)
    assert math.isclose(mask.mean(), 0.1, abs_tol=0.02)
    prediction = reference.copy()
    prediction[0] += 0.3 + (reference.max() - reference[0])
    overshoot, undershoot = metrics.excursions(prediction[None], reference[None])
    assert math.isclose(overshoot, 0.3, rel_tol=1e-6) and undershoot == 0.0


def test_exact_wilcoxon_and_rounding():
    assert statistics.wilcoxon_signed_rank([-1, -2, -3, -4, -5, -6]) == pytest.approx(2 / 64)
    assert statistics.wilcoxon_signed_rank([1, -2, 3, -4, 5, -6]) == pytest.approx(0.84375)
    assert agrees(0.03125, "0.031") and agrees("5/6", "5/6") and not agrees(0.0285, "0.0281")


def test_released_sample_checkpoint_runs():
    model, checkpoint = load_checkpoint(ROOT / "checkpoints" / "samples" / "scalar_geometry_abs_cfl_seed42_knn4.pt")
    assert isinstance(model, EdgeLocalCFLGNN) and model.model_name == "geometry_abs_cfl"
    sample = torch.load(ROOT / "data" / "samples" / "scalar_burgers_seed42_knn4_ood.pt", weights_only=True)
    increment = model(sample["pos"], sample["edge_index"], sample["field"][0], sample["alpha"], sample["dt"])
    assert torch.isfinite(increment).all()
