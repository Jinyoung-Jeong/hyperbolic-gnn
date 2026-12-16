"""Fifth-order WENO finite differences with Lax-Friedrichs flux splitting.

Shared by the scalar Burgers reference solver (Section 2.2) and the
shallow-water reference solver (Appendix A.2). Arrays are periodic in every
direction, and ``axis`` selects the direction of differentiation.
"""

from __future__ import annotations

import numpy as np


def _weights(beta0: np.ndarray, beta1: np.ndarray, beta2: np.ndarray, eps: float):
    a0 = 0.1 / (eps + beta0) ** 2
    a1 = 0.6 / (eps + beta1) ** 2
    a2 = 0.3 / (eps + beta2) ** 2
    return a0, a1, a2


def weno5_left(v: np.ndarray, axis: int, eps: float = 1e-6) -> np.ndarray:
    """Reconstruct the value at i+1/2 from the left-biased stencil."""
    fm2 = np.roll(v, 2, axis=axis)
    fm1 = np.roll(v, 1, axis=axis)
    f0 = v
    fp1 = np.roll(v, -1, axis=axis)
    fp2 = np.roll(v, -2, axis=axis)
    q0 = (2.0 * fm2 - 7.0 * fm1 + 11.0 * f0) / 6.0
    q1 = (-fm1 + 5.0 * f0 + 2.0 * fp1) / 6.0
    q2 = (2.0 * f0 + 5.0 * fp1 - fp2) / 6.0
    b0 = (13.0 / 12.0) * (fm2 - 2.0 * fm1 + f0) ** 2 + 0.25 * (fm2 - 4.0 * fm1 + 3.0 * f0) ** 2
    b1 = (13.0 / 12.0) * (fm1 - 2.0 * f0 + fp1) ** 2 + 0.25 * (fm1 - fp1) ** 2
    b2 = (13.0 / 12.0) * (f0 - 2.0 * fp1 + fp2) ** 2 + 0.25 * (3.0 * f0 - 4.0 * fp1 + fp2) ** 2
    a0, a1, a2 = _weights(b0, b1, b2, eps)
    return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2)


def weno5_right(v: np.ndarray, axis: int, eps: float = 1e-6) -> np.ndarray:
    """Reconstruct the value at i+1/2 from the right-biased stencil."""
    fm1 = np.roll(v, 1, axis=axis)
    f0 = v
    fp1 = np.roll(v, -1, axis=axis)
    fp2 = np.roll(v, -2, axis=axis)
    fp3 = np.roll(v, -3, axis=axis)
    q0 = (11.0 * fp1 - 7.0 * fp2 + 2.0 * fp3) / 6.0
    q1 = (2.0 * f0 + 5.0 * fp1 - fp2) / 6.0
    q2 = (-fm1 + 5.0 * f0 + 2.0 * fp1) / 6.0
    b0 = (13.0 / 12.0) * (fp1 - 2.0 * fp2 + fp3) ** 2 + 0.25 * (3.0 * fp1 - 4.0 * fp2 + fp3) ** 2
    b1 = (13.0 / 12.0) * (f0 - 2.0 * fp1 + fp2) ** 2 + 0.25 * (f0 - fp2) ** 2
    b2 = (13.0 / 12.0) * (fm1 - 2.0 * f0 + fp1) ** 2 + 0.25 * (fm1 - 4.0 * f0 + 3.0 * fp1) ** 2
    a0, a1, a2 = _weights(b0, b1, b2, eps)
    return (a0 * q0 + a1 * q1 + a2 * q2) / (a0 + a1 + a2)


def flux_derivative(
    u: np.ndarray,
    flux: np.ndarray,
    max_speed: float,
    spacing: float,
    axis: int,
) -> np.ndarray:
    """Return dF/dx with global Lax-Friedrichs splitting and WENO5 reconstruction."""
    a = max(float(max_speed), 1e-12)
    f_plus = 0.5 * (flux + a * u)
    f_minus = 0.5 * (flux - a * u)
    interface_flux = weno5_left(f_plus, axis=axis) + weno5_right(f_minus, axis=axis)
    return (interface_flux - np.roll(interface_flux, 1, axis=axis)) / float(spacing)
