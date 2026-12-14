"""Rollout metrics of Sections 4.2-4.3 (Eqs. 13-17) and Appendix A of the paper.

All functions take NumPy arrays. States have shape ``[steps + 1, nodes]`` for a
scalar field or ``[steps + 1, nodes, components]`` for a system; index 0 is the
shared initial state. ``edge_index`` has shape ``[2, edges]`` with the source
node in row 0 and the destination node in row 1.
"""

from __future__ import annotations

import numpy as np

SHOCK_QUANTILE = 0.9          # shock set S: top 10% of the reference steepness (Eq. 16)
FLAG_VALUE_LIMIT = 10.0       # a rollout is flagged if any |value| exceeds this,
FLAG_MSE_LIMIT = 0.05         # or if any step's MSE exceeds this (Table A.1 note)


def _as_components(states: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    return states[..., None] if states.ndim == 2 else states


def stepwise_mse(prediction: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """MSE_k over nodes (and components) for every rollout step k (Eq. 13)."""
    error = _as_components(prediction) - _as_components(reference)
    return np.nanmean(error * error, axis=(1, 2))


def edge_lengths(positions: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """Periodic minimum-image length of every directed edge."""
    source, destination = np.asarray(edge_index, dtype=np.int64)
    displacement = np.asarray(positions, dtype=np.float64)[destination] - np.asarray(positions, dtype=np.float64)[source]
    displacement -= np.round(displacement)
    return np.clip(np.linalg.norm(displacement, axis=-1), 1e-8, None)


def node_steepness(field: np.ndarray, edge_index: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Local steepness g_i: mean edge jump |u_j - u_i| / d_ij around each node (Eq. 15).

    ``field`` is ``[nodes]`` or ``[steps, nodes]``. Every edge contributes to
    both of its end nodes, which on the symmetrized graph equals the mean over
    the incoming edges of node i.
    """
    field = np.asarray(field, dtype=np.float64)
    single = field.ndim == 1
    field = field[None] if single else field
    source, destination = np.asarray(edge_index, dtype=np.int64)
    jumps = np.abs(field[:, destination] - field[:, source]) / edge_lengths(positions, edge_index)[None, :]
    total = np.zeros_like(field)
    degree = np.zeros(field.shape[1])
    np.add.at(degree, source, 1.0)
    np.add.at(degree, destination, 1.0)
    for step in range(field.shape[0]):
        np.add.at(total[step], source, jumps[step])
        np.add.at(total[step], destination, jumps[step])
    steepness = total / np.maximum(degree[None, :], 1.0)
    return steepness[0] if single else steepness


def shock_mask(reference_field: np.ndarray, edge_index: np.ndarray, positions: np.ndarray,
               quantile: float = SHOCK_QUANTILE) -> np.ndarray:
    """Nodes whose reference steepness is in the top ``1 - quantile`` fraction."""
    steepness = node_steepness(reference_field, edge_index, positions)
    return steepness >= np.quantile(steepness, quantile)


def shock_region_mse(prediction: np.ndarray, reference: np.ndarray, edge_index: np.ndarray,
                     positions: np.ndarray, component: int = 0) -> float:
    """Final-step MSE over the shock set of the reference (all components)."""
    prediction = _as_components(prediction)
    reference = _as_components(reference)
    mask = shock_mask(reference[-1, :, component], edge_index, positions)
    if not mask.any():
        return float("nan")
    error = prediction[-1, mask] - reference[-1, mask]
    return float(np.mean(error * error))


def excursions(prediction: np.ndarray, reference: np.ndarray, component: int = 0) -> tuple[float, float]:
    """Final-step overshoot above the reference maximum and undershoot below its minimum."""
    predicted = _as_components(prediction)[-1, :, component]
    target = _as_components(reference)[-1, :, component]
    overshoot = max(0.0, float(np.max(predicted) - np.max(target)))
    undershoot = max(0.0, float(np.min(target) - np.min(predicted)))
    return overshoot, undershoot


def graph_total_variation(field: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    """Mean absolute state jump |u_j - u_i| across edges, for every step."""
    field = np.asarray(field, dtype=np.float64)
    field = field[None] if field.ndim == 1 else field
    source, destination = np.asarray(edge_index, dtype=np.int64)
    return np.nanmean(np.abs(field[:, destination] - field[:, source]), axis=1)


def is_flagged(prediction: np.ndarray, mse_curve: np.ndarray,
               value_limit: float = FLAG_VALUE_LIMIT, mse_limit: float = FLAG_MSE_LIMIT) -> bool:
    """True if any rollout step is non-finite, exceeds ``value_limit`` or ``mse_limit``.

    Step 0 is the given initial state and is not checked.
    """
    prediction = _as_components(prediction)[1:]
    mse_curve = np.asarray(mse_curve, dtype=np.float64)[1:]
    finite = np.isfinite(prediction).all(axis=(1, 2)) & np.isfinite(mse_curve)
    too_large = np.nanmax(np.abs(prediction), axis=(1, 2)) > value_limit
    return bool(np.any(~finite | too_large | (mse_curve > mse_limit)))


def rollout_metrics(prediction: np.ndarray, reference: np.ndarray, edge_index: np.ndarray,
                    positions: np.ndarray, component: int = 0) -> dict[str, float | bool]:
    """All per-rollout metrics reported in the paper, for one trajectory.

    ``component`` selects the field used for the shock set and the excursions:
    the scalar state, or the water depth h for the shallow-water system.
    """
    mse = stepwise_mse(prediction, reference)
    overshoot, undershoot = excursions(prediction, reference, component)
    tv_prediction = graph_total_variation(_as_components(prediction)[-1, :, component], edge_index)[0]
    tv_reference = graph_total_variation(_as_components(reference)[-1, :, component], edge_index)[0]
    return {
        "final_step_mse": float(mse[-1]),
        "average_rollout_mse": float(np.mean(mse[1:])) if mse.size > 1 else float(mse[0]),
        "shock_region_mse": shock_region_mse(prediction, reference, edge_index, positions, component),
        "overshoot": overshoot,
        "undershoot": undershoot,
        "final_step_total_variation": float(tv_prediction),
        "reference_final_step_total_variation": float(tv_reference),
        "flagged": is_flagged(prediction, mse),
    }


def incoming_mean_abs_cfl(field: np.ndarray, edge_index: np.ndarray, positions: np.ndarray,
                          alpha: float, snapshot_interval: float) -> np.ndarray:
    """Mean |CFL_ji| over the incoming edges of each node, for the scalar benchmark (Eq. 9)."""
    field = np.asarray(field, dtype=np.float64)
    source, destination = np.asarray(edge_index, dtype=np.int64)
    displacement = np.asarray(positions, dtype=np.float64)[destination] - np.asarray(positions, dtype=np.float64)[source]
    displacement -= np.round(displacement)
    distance = np.clip(np.linalg.norm(displacement, axis=1), 1e-8, None)
    direction = displacement / distance[:, None]
    projected_speed = 0.5 * (field[source] + field[destination]) * (direction[:, 0] + alpha * direction[:, 1])
    abs_cfl = np.abs(projected_speed * snapshot_interval / distance)
    total = np.zeros(field.shape[0])
    degree = np.zeros(field.shape[0])
    np.add.at(total, destination, abs_cfl)
    np.add.at(degree, destination, 1.0)
    return total / np.maximum(degree, 1.0)


def split_by_transport(mask: np.ndarray, transport: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the masked nodes into lower- and higher-transport halves (Table 10)."""
    nodes = np.flatnonzero(mask)
    ordered = nodes[np.argsort(transport[nodes], kind="mergesort")]
    middle = len(ordered) // 2
    return ordered[:middle], ordered[middle:]
