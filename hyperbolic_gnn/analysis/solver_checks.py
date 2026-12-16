"""Checks of the two reference solvers: nested-grid convergence, conservation and positivity.

For each initial-field seed (42-44), subsample the 256 x 256 initial state
at a common origin: x_i = 1/512 + i/N, likewise for y. Advance each grid
independently in float64 at solver CFL 0.25. Compare coincident points only:
E(N) = RMS(U_N - U_2N[..., ::2, ::2]), p(N) = log2(E(N) / E(2N)).
The JSON key l2 denotes RMS across all grid points and state components.

* Scalar Burgers (Appendix A.1): Eq. (3), alpha=0.5, T=0.004. Report p(64).
* Shallow water (Appendix A.2): smooth depth at rest, amplitude 0.25,
  T=0.02. Report log2(E(32) / E(128)) / 2, the mean of p(32) and p(64).

These are finite-interval self-convergence rates, including time integration
error. Track the initial state and every completed SSP-RK3 step for absolute
drift of mean u (near-zero initial mean), relative mass drift and minimum depth.

    python -m hyperbolic_gnn.analysis.solver_checks --output-dir results/solver_checks
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .. import generate_data as scalar
from ..shallow_water import reference as shallow_water

GRIDS = (32, 64, 128, 256)
SOLVER_CFL = 0.25
CONFIGURATIONS = {
    "scalar": {"grids": GRIDS, "final_time": 0.004, "amplitude": 1.0},
    "shallow_water": {"grids": GRIDS, "final_time": 0.02, "amplitude": 0.25},
}


def advance(system: str, state: np.ndarray, final_time: float, resolution: int, solver_cfl: float = SOLVER_CFL,
            alpha: float = 0.5) -> tuple[np.ndarray, dict]:
    spacing = 1.0 / resolution
    time, steps = 0.0, 0
    field = state if system == "scalar" else state[0]
    initial_mass = float(field.mean())
    peak_drift = 0.0
    minimum = float(field.min())
    while True:
        if state.dtype != np.float64 or not np.isfinite(state).all():
            raise FloatingPointError(f"{system} N={resolution}: expected a finite float64 state at t={time}")
        field = state if system == "scalar" else state[0]
        peak_drift = max(peak_drift, abs(float(field.mean()) - initial_mass))
        minimum = min(minimum, float(field.min()))
        if system == "shallow_water" and minimum <= 0:
            raise FloatingPointError(f"Non-positive depth at N={resolution}, t={time}")
        if final_time - time <= 1e-14:
            break
        if system == "scalar":
            dt = min(final_time - time, scalar.dt_from_cfl(state, spacing, spacing, alpha, solver_cfl))
        else:
            dt = min(final_time - time, shallow_water.dt_from_cfl(state, spacing, spacing, solver_cfl))
        if not dt > 0:
            raise FloatingPointError(f"Invalid time step at N={resolution}, t={time}")
        if system == "scalar":
            state = scalar.ssprk3_step(state, dt, spacing, spacing, alpha)
        else:
            state = shallow_water.ssprk3_step(state, dt, spacing, spacing)
        time += dt
        steps += 1
    diagnostics = {
        "resolution": resolution, "time_steps": steps, "finite": True,
        "sha256": hashlib.sha256(state.tobytes()).hexdigest(),
    }
    if system == "scalar":
        diagnostics["absolute_change_of_mean"] = peak_drift
    else:
        diagnostics.update(minimum_depth=minimum, relative_change_of_grid_sum=peak_drift / abs(initial_mass))
    return state, diagnostics


def initial_state(system: str, resolution: int, seed: int, amplitude: float) -> np.ndarray:
    if system == "scalar":
        return scalar.initial_condition(resolution, resolution, seed, amplitude, max_mode=5)
    return shallow_water.smooth_initial_condition(resolution, resolution, seed, amplitude=amplitude)


def convergence_case(system: str, seed: int, grids: tuple[int, ...], final_time: float, amplitude: float) -> dict:
    if len(grids) < 3 or grids[0] <= 0 or any(fine != 2 * coarse for coarse, fine in zip(grids, grids[1:])):
        raise ValueError("Provide at least three positive grid sizes that double at each refinement.")
    finest = initial_state(system, grids[-1], seed, amplitude)
    solutions, grid_rows = {}, []
    previous = None
    for resolution in grids:
        stride = grids[-1] // resolution
        start = finest[..., ::stride, ::stride].copy()
        if previous is not None and not np.array_equal(start[..., ::2, ::2], previous):
            raise ValueError("Nested initial states disagree at coincident points.")
        previous = start
        solutions[resolution], diagnostics = advance(system, start, final_time, resolution)
        grid_rows.append(diagnostics)
    pairs = []
    for coarse, fine in zip(grids[:-1], grids[1:]):
        error = solutions[coarse] - solutions[fine][..., ::2, ::2]
        pairs.append({"coarse": coarse, "fine": fine, "l1": float(np.mean(np.abs(error))),
                      "l2": float(np.sqrt(np.mean(error * error))), "linf": float(np.max(np.abs(error)))})
        if system == "shallow_water":
            pairs[-1]["component_rms"] = np.sqrt(np.mean(error**2, axis=(1, 2))).tolist()
    orders = []
    for first, second in zip(pairs[:-1], pairs[1:]):
        orders.append({"grids": f"{first['coarse']}/{first['fine']}/{second['fine']}",
                       **{norm: float(np.log2(first[norm] / second[norm])) for norm in ("l1", "l2", "linf")}})
    overall = float(np.log2(pairs[0]["l2"] / pairs[-1]["l2"]) / len(orders))
    return {"seed": seed, "grids": grid_rows, "errors": pairs, "observed_orders": orders,
            "overall_rms_slope": overall}


def run(seeds=(42, 43, 44)) -> dict:
    report = {"convergence": {}, "cases": {}}
    for system, configuration in CONFIGURATIONS.items():
        cases = [convergence_case(system, seed, **configuration) for seed in seeds]
        rows = [row for case in cases for row in case["grids"]]
        if system == "scalar":
            orders = [case["observed_orders"][-1]["l2"] for case in cases]
            definition = "RMS, p(64) = log2(E(64) / E(128))"
            checks = {"largest_absolute_change_of_mean": max(row["absolute_change_of_mean"] for row in rows)}
        else:
            orders = [case["overall_rms_slope"] for case in cases]
            definition = "RMS, (p(32) + p(64)) / 2 = log2(E(32) / E(128)) / 2"
            checks = {
                "largest_relative_change_of_grid_sum": max(row["relative_change_of_grid_sum"] for row in rows),
                "minimum_depth": min(row["minimum_depth"] for row in rows),
            }
        report["cases"][system] = cases
        report["convergence"][system] = {
            **configuration,
            "solver_cfl": SOLVER_CFL,
            "sampling_origin": 0.5 / configuration["grids"][-1],
            "seeds": list(seeds),
            "observed_order_definition": definition,
            "observed_order_min": min(orders),
            "observed_order_max": max(orders),
            **checks,
        }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True)
    arguments = parser.parse_args(argv)
    report = run()
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "solver_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for system, summary in report["convergence"].items():
        print(f"{system}: {summary['observed_order_definition']}: "
              f"{summary['observed_order_min']:.4f}-{summary['observed_order_max']:.4f}")
        if system == "scalar":
            print(f"  Peak absolute mean drift: {summary['largest_absolute_change_of_mean']:.3e}")
        else:
            print(f"  Peak relative mass drift: {summary['largest_relative_change_of_grid_sum']:.3e}; "
                  f"minimum depth: {summary['minimum_depth']:.6f}")


if __name__ == "__main__":
    main()
