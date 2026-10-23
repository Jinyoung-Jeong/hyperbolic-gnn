#!/usr/bin/env python3
"""Rollout diagnostics for the shallow-water system (NumPy). Accuracy MSE is
evaluated over all three conserved variables, with additional depth-field shock
diagnostics following the scalar benchmark definitions."""
from __future__ import annotations
import numpy as np


def _edge_lengths(pos, edge_index):
    if pos is None:
        return np.ones(edge_index.shape[1])
    src = edge_index[0].astype(np.int64); dst = edge_index[1].astype(np.int64)
    rel = pos[dst] - pos[src]; rel = rel - np.round(rel)
    return np.clip(np.linalg.norm(rel, axis=-1), 1e-8, None)


def node_gradient_proxy(field, edge_index, pos=None):
    src = edge_index[0].astype(np.int64); dst = edge_index[1].astype(np.int64)
    jump = np.abs(field[:, dst] - field[:, src]) / _edge_lengths(pos, edge_index)[None, :]
    grad = np.zeros_like(field); degree = np.zeros(field.shape[1])
    np.add.at(degree, src, 1.0); np.add.at(degree, dst, 1.0)
    for t in range(field.shape[0]):
        np.add.at(grad[t], src, jump[t]); np.add.at(grad[t], dst, jump[t])
    return grad / np.maximum(degree[None, :], 1.0)


def graph_variation(field, edge_index):
    src = edge_index[0].astype(np.int64); dst = edge_index[1].astype(np.int64)
    jump = field[:, dst] - field[:, src]
    return np.nanmean(np.abs(jump), axis=1), np.nanmean(jump * jump, axis=1)


def graph_high_frequency_energy(field, edge_index):
    src = edge_index[0].astype(np.int64); dst = edge_index[1].astype(np.int64)
    degree = np.zeros(field.shape[1]); np.add.at(degree, src, 1.0); np.add.at(degree, dst, 1.0)
    out = np.zeros(field.shape[0])
    for t in range(field.shape[0]):
        neigh = np.zeros(field.shape[1])
        np.add.at(neigh, src, field[t, dst]); np.add.at(neigh, dst, field[t, src])
        neigh = neigh / np.maximum(degree, 1.0)
        res = field[t] - neigh
        out[t] = float(np.nanmean(res * res))
    return out


def shock_width_proxies(field, edge_index, pos=None):
    grad = node_gradient_proxy(field, edge_index, pos)
    gmax = np.clip(np.nanmax(grad, axis=1), 1e-12, None)
    width = np.nanmean(grad >= 0.5 * gmax[:, None], axis=1)
    inv_sharp = np.nanmean(grad, axis=1) / gmax
    return width, inv_sharp


def compute_diagnostics(pred, truth, edge_index, pos=None, mse_thresh=5e-2, val_thresh=10.0,
                        shock_quantile=0.9):
    """pred/truth: [T, N, 3]. Returns scalar diagnostics for one rollout."""
    mse = np.nanmean((pred - truth) ** 2, axis=(1, 2))
    mom = np.nanmean((pred[..., 1:] - truth[..., 1:]) ** 2, axis=(1, 2))   # momentum (hu,hv)
    hp = pred[..., 0]; ht = truth[..., 0]
    pt_tv, pt_di = graph_variation(hp, edge_index); tt_tv, tt_di = graph_variation(ht, edge_index)
    pt_hf = graph_high_frequency_energy(hp, edge_index); tt_hf = graph_high_frequency_energy(ht, edge_index)
    pt_w, pt_is = shock_width_proxies(hp, edge_index, pos); tt_w, tt_is = shock_width_proxies(ht, edge_index, pos)
    over = np.maximum(hp - ht.max(axis=1, keepdims=True), 0.0).max(axis=1)
    under = np.maximum(ht.min(axis=1, keepdims=True) - hp, 0.0).max(axis=1)
    maxabs = np.nanmax(np.abs(pred), axis=(1, 2))
    bad = (~np.isfinite(pred).all(axis=(1, 2))) | (~np.isfinite(mse)) | (maxabs > val_thresh) | (mse > mse_thresh)
    bad_after = np.where(bad[1:])[0]
    horizon = int(pred.shape[0] - 1) if bad_after.size == 0 else int(max(0, bad_after[0]))
    tgrad = node_gradient_proxy(ht, edge_index, pos)[-1]
    mask = tgrad >= np.quantile(tgrad, shock_quantile)
    shock_mse = float(np.mean(((pred[-1, mask] - truth[-1, mask]) ** 2))) if mask.sum() else float("nan")
    return dict(
        final_mse=float(mse[-1]), mean_mse=float(np.mean(mse[1:])) if len(mse) > 1 else float(mse[0]),
        momentum_final_mse=float(mom[-1]), momentum_mean_mse=float(np.mean(mom[1:])) if len(mom) > 1 else float(mom[0]),
        stable_horizon=horizon, failed=bool(bad[1:].any()),
        shock_region_mse_final=shock_mse,
        graph_tv_abs_error_final=float(abs(pt_tv[-1] - tt_tv[-1])),
        graph_dirichlet_abs_error_final=float(abs(pt_di[-1] - tt_di[-1])),
        graph_high_frequency_abs_error_final=float(abs(pt_hf[-1] - tt_hf[-1])),
        inverse_sharpness_width_abs_error_final=float(abs(pt_is[-1] - tt_is[-1])),
        overshoot_final=float(over[-1]), undershoot_final=float(under[-1]),
    )
