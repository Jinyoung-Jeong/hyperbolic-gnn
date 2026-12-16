"""Reference solver for the two-dimensional shallow-water equations (Appendix A.2).

State U = [h, hu, hv] on the periodic unit square with gravity g = 1, advanced
with componentwise WENO5, global Lax-Friedrichs flux splitting and SSP-RK3 at
solver CFL 0.25. Two initial-condition regimes are provided:

* ``shock_dominated`` (reported in the paper): three periodic circular depth
  humps over a background depth of 0.5 that collapse into interacting bores;
* ``smooth``: a band-limited depth field at rest, used for the solver
  convergence check and the wall-clock comparison of Appendix A.3.

Run ``python -m hyperbolic_gnn.shallow_water.reference --selftest`` for a
dam-break check of mass conservation, positivity and front capture.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from ..weno import flux_derivative

GRAVITY = 1.0


def primitive(U: np.ndarray):
    h = np.clip(U[0], 1e-8, None)
    return h, U[1] / h, U[2] / h, np.sqrt(GRAVITY * h)


def flux_x(U: np.ndarray) -> np.ndarray:
    h, u, v, _ = primitive(U)
    return np.stack([U[1], U[1] * u + 0.5 * GRAVITY * h * h, U[1] * v], axis=0)


def flux_y(U: np.ndarray) -> np.ndarray:
    h, u, v, _ = primitive(U)
    return np.stack([U[2], U[2] * u, U[2] * v + 0.5 * GRAVITY * h * h], axis=0)


def max_wave_speed(U: np.ndarray) -> float:
    h, u, v, c = primitive(U)
    return float(max(np.max(np.abs(u) + c), np.max(np.abs(v) + c), 1e-12))


def rhs(U: np.ndarray, dx: float, dy: float) -> np.ndarray:
    speed = max_wave_speed(U)
    fx, fy = flux_x(U), flux_y(U)
    out = np.empty_like(U)
    for k in range(U.shape[0]):
        out[k] = -(flux_derivative(U[k], fx[k], speed, dx, 1) + flux_derivative(U[k], fy[k], speed, dy, 0))
    return out


def ssprk3_step(U: np.ndarray, dt: float, dx: float, dy: float) -> np.ndarray:
    U1 = U + dt * rhs(U, dx, dy)
    U2 = 0.75 * U + 0.25 * (U1 + dt * rhs(U1, dx, dy))
    return (1 / 3) * U + (2 / 3) * (U2 + dt * rhs(U2, dx, dy))


def dt_from_cfl(U: np.ndarray, dx: float, dy: float, cfl: float) -> float:
    return float(cfl) / (max_wave_speed(U) * (1.0 / dx + 1.0 / dy))


def smooth_initial_condition(nx: int, ny: int, seed: int, h0: float = 1.0, amplitude: float = 0.2, max_mode: int = 4) -> np.ndarray:
    """Smooth band-limited depth field at rest."""
    rng = np.random.default_rng(seed)
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    h = np.full((ny, nx), h0, dtype=np.float64)
    for kx in range(0, max_mode + 1):
        for ky in range(0, max_mode + 1):
            if kx == 0 and ky == 0:
                continue
            phase = rng.uniform(0, 2 * np.pi)
            weight = amplitude / np.sqrt(kx * kx + ky * ky) / max_mode
            h += weight * rng.uniform(-1, 1) * np.cos(2 * np.pi * (kx * xx + ky * yy) + phase)
    h = np.clip(h, 0.4, None)
    return np.stack([h, np.zeros_like(h), np.zeros_like(h)], axis=0)


def shock_dominated_initial_condition(nx: int, ny: int, seed: int, background: float = 0.5, humps: int = 3,
                                      height: tuple[float, float] = (1.0, 2.0), radius: tuple[float, float] = (0.10, 0.20),
                                      width: float = 0.015) -> np.ndarray:
    """Three periodic circular depth humps with tanh edges over a low background depth."""
    rng = np.random.default_rng(7000 + seed)
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    h = np.full((ny, nx), background, dtype=np.float64)
    for _ in range(humps):
        cx, cy = rng.uniform(0, 1, 2)
        r = rng.uniform(*radius)
        a = rng.uniform(*height)
        dx = xx - cx
        dy = yy - cy
        dx -= np.round(dx)
        dy -= np.round(dy)
        distance = np.sqrt(dx * dx + dy * dy)
        h = np.maximum(h, background + a * 0.5 * (1.0 - np.tanh((distance - r) / width)))
    return np.stack([h, np.zeros_like(h), np.zeros_like(h)], axis=0)


def dam_break(nx: int, ny: int, h_high: float = 1.5, h_low: float = 0.6, radius: float = 0.2, width: float = 0.02) -> np.ndarray:
    """Circular dam break used by the self-test."""
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    r = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
    h = h_low + (h_high - h_low) * 0.5 * (1.0 - np.tanh((r - radius) / width))
    return np.stack([h, np.zeros_like(h), np.zeros_like(h)], axis=0)


def integrate(U: np.ndarray, dx: float, dy: float, num_frames: int, snapshot_cfl: float = 0.55,
              solver_cfl: float = 0.25, max_substeps: int = 10_000):
    """Save ``num_frames`` snapshots separated by the snapshot interval of ``snapshot_cfl``."""
    frame_dt = dt_from_cfl(U, dx, dy, snapshot_cfl)
    frames, substeps = [U.copy()], []
    for _ in range(1, num_frames):
        remaining, count = frame_dt, 0
        while remaining > 1e-14:
            sub = min(remaining, dt_from_cfl(U, dx, dy, solver_cfl))
            U = ssprk3_step(U, sub, dx, dy)
            remaining -= sub
            count += 1
            if count > max_substeps:
                raise RuntimeError("Exceeded the solver substep limit in one snapshot interval.")
        substeps.append(count)
        frames.append(U.copy())
    info = {"snapshot_interval": float(frame_dt), "mean_substeps": float(np.mean(substeps)) if substeps else 0.0}
    return np.stack(frames, axis=0).astype(np.float32), frame_dt, info


def simulate(initial_condition: str, nx: int, ny: int, seed: int, num_frames: int, snapshot_cfl: float = 0.55,
             solver_cfl: float = 0.25, amplitude: float = 0.2):
    """Simulate one trajectory in the ``shock_dominated`` or ``smooth`` regime."""
    if initial_condition == "shock_dominated":
        U = shock_dominated_initial_condition(nx, ny, seed)
    elif initial_condition == "smooth":
        U = smooth_initial_condition(nx, ny, seed, amplitude=amplitude)
    else:
        raise ValueError(f"Unknown initial condition {initial_condition!r}")
    return integrate(U, 1.0 / nx, 1.0 / ny, num_frames, snapshot_cfl, solver_cfl)


def realized_cfl(frames: np.ndarray, frame_dt: float) -> np.ndarray:
    nx, ny = frames.shape[-1], frames.shape[-2]
    return np.array([max_wave_speed(U) * frame_dt * (nx + ny) for U in frames])


def selftest(n: int = 128, frames: int = 60) -> None:
    """Dam-break check: finite, positive depth, conserved mass, captured front, small overshoot."""
    U0 = dam_break(n, n)
    h_high, h_low = float(U0[0].max()), float(U0[0].min())
    start = time.time()
    states, _, _ = integrate(U0, 1.0 / n, 1.0 / n, frames, 0.55)
    h = states[:, 0]
    mass = h.reshape(len(h), -1).sum(1)
    drift = float((mass.max() - mass.min()) / mass[0])
    front = np.array([np.abs(np.gradient(field)).max() for field in h])
    overshoot = float(h.max() - h_high)
    print(f"finite={bool(np.isfinite(states).all())} min_depth={h.min():.3f} mass_drift={drift:.2e} "
          f"min_front_gradient={front.min():.3f} overshoot={overshoot:+.4f} time={time.time() - start:.1f}s")
    assert np.isfinite(states).all() and h.min() > 0 and drift < 1e-6
    assert front.min() > 0.05 and overshoot < 0.05 * (h_high - h_low)
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="run the dam-break self-test")
    if parser.parse_args().selftest:
        selftest()
    else:
        parser.print_help()
