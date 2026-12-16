"""Regression checks against the smooth nested-grid verification in Appendix A."""

import pytest

pytest.importorskip("torch")

from hyperbolic_gnn.analysis import solver_checks  # noqa: E402


@pytest.fixture(scope="module")
def report():
    # One complete seed exercises both production solvers without a three-seed sweep.
    return solver_checks.run(seeds=(42,))


def test_scalar_summary_uses_only_the_fine_triple_rms(report):
    case = report["cases"]["scalar"][0]
    # Independent reference errors at the common origin (1/512, 1/512), T=0.004.
    assert [pair["l2"] for pair in case["errors"]] == pytest.approx(
        [0.01082480573, 0.00103385457, 0.000061480629], rel=1e-6
    )
    summary = report["convergence"]["scalar"]
    assert summary["observed_order_min"] == pytest.approx(4.07175753)
    assert summary["observed_order_max"] == pytest.approx(4.07175753)


def test_shallow_water_summary_spans_both_rms_intervals(report):
    case = report["cases"]["shallow_water"][0]
    assert [order["l2"] for order in case["observed_orders"]] == pytest.approx([4.51153792, 5.54014259])
    summary = report["convergence"]["shallow_water"]
    assert summary["observed_order_min"] == pytest.approx(5.02584026)
    assert summary["observed_order_max"] == pytest.approx(5.02584026)


def test_shallow_water_diagnostics_include_the_initial_depth(report):
    summary = report["convergence"]["shallow_water"]
    assert summary["minimum_depth"] == pytest.approx(0.86456446)
    assert summary["largest_relative_change_of_grid_sum"] < 1e-13


def test_non_dyadic_grids_are_not_silently_subsampled():
    with pytest.raises(ValueError, match="double"):
        solver_checks.convergence_case("scalar", 42, (8, 16, 48), 0.004, 1.0)
