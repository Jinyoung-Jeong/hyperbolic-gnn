"""Checks of the two reference solvers: nested-grid convergence, conservation and positivity.

Nested-grid self-convergence: a smooth initial condition is advanced to a short
final time, before any shock forms, on three cell-centred grids refined by a
factor of three (N, 3N, 9N). With a factor of three every coarse cell centre
is also a fine cell centre, so the finer solution is compared at the coarse
points without interpolation, and the observed order between consecutive grid
pairs is log(e_N / e_3N) / log 3.

* Scalar Burgers (Appendix A.1): the initial condition of Eq. (3) with the
  training amplitude, grids 64, 192, 576, final time 0.005.
* Shallow water (Appendix A.2): the smooth regime (band-limited depth at rest,
  amplitude 0.25), grids 32, 96, 288, final time 0.02.

Both use solver CFL 0.25 and graph seeds 42-44. The script also reports the
relative change of the grid sum of u (scalar) or h (shallow water), which the
conservative flux-difference form keeps at round-off, and the minimum depth.

    python -m hyperbolic_gnn.analysis.solver_checks --output-dir results/solver_checks
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .. import generate_data as scalar
from ..shallow_water import reference as shallow_water

CONFIGURATIONS = {
    "scalar": {"grids": (64, 192, 576), "final_time": 0.005, "amplitude": 1.0},
    "shallow_water": {"grids": (32, 96, 288), "final_time": 0.02, "amplitude": 0.25},
}


def advance(system: str, state: np.ndarray, final_time: float, resolution: int, solver_cfl: float = 0.25,
            alpha: float = 0.5) -> tuple[np.ndarray, int]:
    spacing = 1.0 / resolution
    time, steps = 0.0, 0
    while final_time - time > 1e-14:
        if system == "scalar":
            dt = min(final_time - time, scalar.dt_from_cfl(state, spacing, spacing, alpha, solver_cfl))
            state = scalar.ssprk3_step(state, dt, spacing, spacing, alpha)
        else:
            dt = min(final_time - time, shallow_water.dt_from_cfl(state, spacing, spacing, solver_cfl))
            state = shallow_water.ssprk3_step(state, dt, spacing, spacing)
        time += dt
        steps += 1
    return state, steps


def initial_state(system: str, resolution: int, seed: int, amplitude: float) -> np.ndarray:
    if system == "scalar":
        return scalar.initial_condition(resolution, resolution, seed, amplitude, max_mode=5)
    return shallow_water.smooth_initial_condition(resolution, resolution, seed, amplitude=amplitude)


def convergence_case(system: str, seed: int, grids: tuple[int, ...], final_time: float, amplitude: float) -> dict:
    solutions, grid_rows = {}, []
    for resolution in grids:
        start = initial_state(system, resolution, seed, amplitude)
        final, steps = advance(system, start, final_time, resolution)
        solutions[resolution] = final
        conserved = (lambda field: float(np.sum(field))) if system == "scalar" else (lambda field: float(np.sum(field[0])))
        scale = float(np.sum(np.abs(start))) if system == "scalar" else conserved(start)
        grid_rows.append({"resolution": resolution, "time_steps": steps, "finite": bool(np.isfinite(final).all()),
                          "relative_change_of_grid_sum": abs(conserved(final) - conserved(start)) / scale,
                          **({"minimum_depth": float(final[0].min())} if system == "shallow_water" else {})})
    pairs = []
    for coarse, fine in zip(grids[:-1], grids[1:]):
        ratio = fine // coarse
        error = solutions[coarse] - solutions[fine][..., ratio // 2::ratio, ratio // 2::ratio]
        pairs.append({"coarse": coarse, "fine": fine, "l1": float(np.mean(np.abs(error))),
                      "l2": float(np.sqrt(np.mean(error * error))), "linf": float(np.max(np.abs(error)))})
    orders = []
    for first, second in zip(pairs[:-1], pairs[1:]):
        ratio = second["coarse"] / first["coarse"]
        orders.append({"grids": f"{first['coarse']}/{first['fine']}/{second['fine']}",
                       **{norm: math.log(first[norm] / second[norm]) / math.log(ratio) for norm in ("l1", "l2", "linf")}})
    return {"seed": seed, "grids": grid_rows, "errors": pairs, "observed_orders": orders}


def run(seeds=(42, 43, 44)) -> dict:
    report = {"convergence": {}, "cases": {}}
    for system, configuration in CONFIGURATIONS.items():
        cases = [convergence_case(system, seed, **configuration) for seed in seeds]
        orders = [order[norm] for case in cases for order in case["observed_orders"] for norm in ("l1", "l2")]
        maximum_orders = [order["linf"] for case in cases for order in case["observed_orders"]]
        report["cases"][system] = cases
        report["convergence"][system] = {
            **{key: value for key, value in configuration.items()},
            "seeds": list(seeds),
            "observed_order_min": min(orders),
            "observed_order_max": max(orders),
            "observed_order_linf_min": min(maximum_orders),
            "observed_order_linf_max": max(maximum_orders),
            "largest_relative_change_of_grid_sum": max(row["relative_change_of_grid_sum"] for case in cases for row in case["grids"]),
            **({"minimum_depth": min(row["minimum_depth"] for case in cases for row in case["grids"])}
               if system == "shallow_water" else {}),
        }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True)
    arguments = parser.parse_args(argv)
    report = run()
    output = Path(arguments.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "solver_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for system, summary in report["convergence"].items():
        print(f"{system}: observed order (L1, L2) {summary['observed_order_min']:.2f}-{summary['observed_order_max']:.2f}, "
              f"(Linf) {summary['observed_order_linf_min']:.2f}-{summary['observed_order_linf_max']:.2f}; "
              f"largest relative change of the grid sum {summary['largest_relative_change_of_grid_sum']:.1e}")


if __name__ == "__main__":
    main()
