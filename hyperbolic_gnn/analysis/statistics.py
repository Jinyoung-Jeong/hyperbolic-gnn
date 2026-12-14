"""Paired comparisons over matched (seed, KNN) settings, as reported in the paper.

The statistical unit is the matched setting: three graph seeds times two KNN
connectivities. For each setting the metric is first averaged over its eight
evaluation trajectories; two models are then compared setting by setting.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence


def mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def sample_std(values: Sequence[float]) -> float:
    """Standard deviation with n - 1 in the denominator."""
    if len(values) < 2:
        return math.nan
    center = mean(values)
    return math.sqrt(math.fsum((value - center) ** 2 for value in values) / (len(values) - 1))


def sem(values: Sequence[float]) -> float:
    """Standard error of the mean."""
    return sample_std(values) / math.sqrt(len(values))


def relative_reduction(reference: float, value: float) -> float:
    """Percentage by which ``value`` is below ``reference`` (positive favors ``value``)."""
    return 100.0 * (reference - value) / reference


def paired_comparison(reference: Sequence[float], variant: Sequence[float]) -> dict[str, float | int]:
    """Compare ``variant`` with ``reference`` over matched settings (lower is better).

    ``mean_difference`` is variant minus reference, ``wins`` counts settings in
    which the variant is lower, and ``mean_relative_gain`` is the mean of the
    per-setting relative reductions in percent (the paper's "Rel gain").
    """
    if len(reference) != len(variant) or not reference:
        raise ValueError("paired values must be non-empty and of equal length")
    gains = [relative_reduction(a, b) for a, b in zip(reference, variant)]
    return {
        "settings": len(reference),
        "reference_mean": mean(reference),
        "reference_std": sample_std(reference),
        "variant_mean": mean(variant),
        "variant_std": sample_std(variant),
        "mean_difference": mean([b - a for a, b in zip(reference, variant)]),
        "wins": sum(b < a for a, b in zip(reference, variant)),
        "mean_relative_gain": mean(gains),
        "relative_gain_sem": sem(gains),
        "relative_gain_of_means": relative_reduction(mean(reference), mean(variant)),
    }


def _ranks(values: Sequence[float]) -> list[float]:
    """Ranks starting at 1, with tied values sharing their average rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        for position in range(start, stop + 1):
            ranks[order[position]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    return ranks


def wilcoxon_signed_rank(differences: Sequence[float]) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value for paired differences.

    Zero differences are dropped. The null distribution of the positive-rank
    sum is enumerated over all sign assignments, so the test is exact for the
    small numbers of matched settings used here (all six settings in one
    direction gives p = 2 / 2^6 = 0.031).
    """
    nonzero = [value for value in differences if value != 0.0]
    if not nonzero:
        return 1.0
    if len(nonzero) > 20:
        raise ValueError("exact enumeration is limited to 20 non-zero differences")
    ranks = _ranks([abs(value) for value in nonzero])
    observed = sum(rank for rank, value in zip(ranks, nonzero) if value > 0)
    sums = [sum(rank for rank, positive in zip(ranks, signs) if positive)
            for signs in itertools.product((False, True), repeat=len(ranks))]
    lower = sum(total <= observed + 1e-12 for total in sums) / len(sums)
    upper = sum(total >= observed - 1e-12 for total in sums) / len(sums)
    return min(1.0, 2.0 * min(lower, upper))
