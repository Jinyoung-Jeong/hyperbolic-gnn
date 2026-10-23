#!/usr/bin/env python3
"""
2D shallow-water equations (system of conservation laws) on the periodic unit
square: WENO5 + global Lax-Friedrichs splitting + SSP-RK3. System analogue of the
scalar-Burgers generator; provides multi-wave reference data so edge-local CFL can
be tested with wave-family-resolved (u_n-c, u_n, u_n+c) channels.
State U = [h, hu, hv]. Pure NumPy. WENO core copied verbatim from generate_data.py.
"""
from __future__ import annotations
import argparse
import numpy as np

G_GRAV = 1.0

# ---------------- WENO5 core (verbatim from generate_data.py) ----------------
def _weno5_left(v, axis, eps=1e-6):
    fm2 = np.roll(v, 2, axis=axis); fm1 = np.roll(v, 1, axis=axis); f0 = v
    fp1 = np.roll(v, -1, axis=axis); fp2 = np.roll(v, -2, axis=axis)
    q0 = (2*fm2 - 7*fm1 + 11*f0) / 6.0
    q1 = (-fm1 + 5*f0 + 2*fp1) / 6.0
    q2 = (2*f0 + 5*fp1 - fp2) / 6.0
    b0 = (13/12)*(fm2 - 2*fm1 + f0)**2 + 0.25*(fm2 - 4*fm1 + 3*f0)**2
    b1 = (13/12)*(fm1 - 2*f0 + fp1)**2 + 0.25*(fm1 - fp1)**2
    b2 = (13/12)*(f0 - 2*fp1 + fp2)**2 + 0.25*(3*f0 - 4*fp1 + fp2)**2
    a0 = 0.1/(eps+b0)**2; a1 = 0.6/(eps+b1)**2; a2 = 0.3/(eps+b2)**2
    return (a0*q0 + a1*q1 + a2*q2)/(a0+a1+a2)

def _weno5_right(v, axis, eps=1e-6):
    fm1 = np.roll(v, 1, axis=axis); f0 = v; fp1 = np.roll(v, -1, axis=axis)
    fp2 = np.roll(v, -2, axis=axis); fp3 = np.roll(v, -3, axis=axis)
    q0 = (11*fp1 - 7*fp2 + 2*fp3) / 6.0
    q1 = (2*f0 + 5*fp1 - fp2) / 6.0
    q2 = (-fm1 + 5*f0 + 2*fp1) / 6.0
    b0 = (13/12)*(fp1 - 2*fp2 + fp3)**2 + 0.25*(3*fp1 - 4*fp2 + fp3)**2
    b1 = (13/12)*(f0 - 2*fp1 + fp2)**2 + 0.25*(f0 - fp2)**2
    b2 = (13/12)*(fm1 - 2*f0 + fp1)**2 + 0.25*(fm1 - 4*f0 + 3*fp1)**2
    a0 = 0.1/(eps+b0)**2; a1 = 0.6/(eps+b1)**2; a2 = 0.3/(eps+b2)**2
    return (a0*q0 + a1*q1 + a2*q2)/(a0+a1+a2)

def weno5_flux_derivative(u, flux, max_speed, spacing, axis):
    a = max(float(max_speed), 1e-12)
    f_plus = 0.5*(flux + a*u)
    f_minus = 0.5*(flux - a*u)
    interface = _weno5_left(f_plus, axis=axis) + _weno5_right(f_minus, axis=axis)
    return (interface - np.roll(interface, 1, axis=axis)) / float(spacing)

# ---------------- shallow-water system flux + wave speeds --------------------
def primitive(U):
    h = np.clip(U[0], 1e-8, None)
    return h, U[1]/h, U[2]/h, np.sqrt(G_GRAV*h)

def flux_x(U):
    h, u, v, c = primitive(U)
    return np.stack([U[1], U[1]*u + 0.5*G_GRAV*h*h, U[1]*v], axis=0)

def flux_y(U):
    h, u, v, c = primitive(U)
    return np.stack([U[2], U[2]*u, U[2]*v + 0.5*G_GRAV*h*h], axis=0)

def max_wave_speed(U):
    h, u, v, c = primitive(U)
    return float(max(np.max(np.abs(u)+c), np.max(np.abs(v)+c), 1e-12))

def swe_rhs(U, dx, dy):
    alpha = max_wave_speed(U); Fx = flux_x(U); Fy = flux_y(U); rhs = np.empty_like(U)
    for k in range(U.shape[0]):
        rhs[k] = -(weno5_flux_derivative(U[k], Fx[k], alpha, dx, 1)
                   + weno5_flux_derivative(U[k], Fy[k], alpha, dy, 0))
    return rhs

def ssprk3_step(U, dt, dx, dy):
    U1 = U + dt*swe_rhs(U, dx, dy)
    U2 = 0.75*U + 0.25*(U1 + dt*swe_rhs(U1, dx, dy))
    return (1/3)*U + (2/3)*(U2 + dt*swe_rhs(U2, dx, dy))

def dt_from_cfl(U, dx, dy, cfl):
    return float(cfl) / (max_wave_speed(U)*(1.0/dx + 1.0/dy))

# ---------------- initial conditions ----------------------------------------
def make_random_ic(nx, ny, seed, h0=1.0, amp=0.2, max_mode=4):
    """Smooth band-limited depth field at rest."""
    rng = np.random.default_rng(seed)
    x = (np.arange(nx)+0.5)/nx; y = (np.arange(ny)+0.5)/ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    h = np.full((ny, nx), h0, dtype=np.float64)
    for kx in range(0, max_mode+1):
        for ky in range(0, max_mode+1):
            if kx == 0 and ky == 0:
                continue
            ph = rng.uniform(0, 2*np.pi); wgt = amp/np.sqrt(kx*kx+ky*ky)/max_mode
            h += wgt*rng.uniform(-1, 1)*np.cos(2*np.pi*(kx*xx+ky*yy)+ph)
    h = np.clip(h, 0.4, None)
    return np.stack([h, np.zeros_like(h), np.zeros_like(h)], axis=0)

def make_dam_break(nx, ny, h_hi=1.5, h_lo=0.6, radius=0.2, width=0.02):
    """Circular dam-break -> outward bore + inward rarefaction (shock-capturing test)."""
    x = (np.arange(nx)+0.5)/nx; y = (np.arange(ny)+0.5)/ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    r = np.sqrt((xx-0.5)**2 + (yy-0.5)**2)
    h = h_lo + (h_hi-h_lo)*0.5*(1.0 - np.tanh((r-radius)/width))
    return np.stack([h, np.zeros_like(h), np.zeros_like(h)], axis=0)

def make_shock_dominated_ic(nx, ny, seed, h_lo=0.5, n_humps=3,
                            amin=1.0, amax=2.0, rmin=0.10, rmax=0.20,
                            width=0.015):
    """Randomized multi-hump dam-break over a LOW background -> strong interacting
    bores (Froude ~ 1, transcritical)."""
    rng = np.random.default_rng(7000 + seed)
    x = (np.arange(nx)+0.5)/nx; y = (np.arange(ny)+0.5)/ny
    xx, yy = np.meshgrid(x, y, indexing="xy")
    h = np.full((ny, nx), h_lo, dtype=np.float64)
    for _ in range(n_humps):
        cx, cy = rng.uniform(0, 1, 2); r = rng.uniform(rmin, rmax); a = rng.uniform(amin, amax)
        dx = xx - cx; dy = yy - cy; dx -= np.round(dx); dy -= np.round(dy)
        dist = np.sqrt(dx*dx + dy*dy)
        h = np.maximum(h, h_lo + a*0.5*(1.0 - np.tanh((dist - r)/width)))
    return np.stack([h, np.zeros_like(h), np.zeros_like(h)], axis=0)

# ---------------- time integration ------------------------------------------
def integrate(U, dx, dy, num_frames, cfl=0.55, internal_cfl=0.25, max_substeps=10000):
    frame_dt = dt_from_cfl(U, dx, dy, cfl)
    frames = [U.copy()]; substeps = []
    for _ in range(1, num_frames):
        remaining = frame_dt; count = 0
        while remaining > 1e-14:
            sub = min(remaining, dt_from_cfl(U, dx, dy, internal_cfl))
            U = ssprk3_step(U, sub, dx, dy)
            remaining -= sub; count += 1
            if count > max_substeps:
                raise RuntimeError("substep cap exceeded")
        substeps.append(count); frames.append(U.copy())
    info = {"frame_dt": float(frame_dt), "mean_substeps": float(np.mean(substeps)) if substeps else 0.0}
    return np.stack(frames, axis=0).astype(np.float32), frame_dt, info

def simulate_reference(nx, ny, seed, num_frames, cfl=0.55, internal_cfl=0.25,
                       h0=1.0, amp=0.2, max_mode=4):
    U = make_random_ic(nx, ny, seed, h0, amp, max_mode)
    return integrate(U, 1.0/nx, 1.0/ny, num_frames, cfl, internal_cfl)

def simulate_shock_dominated(nx, ny, seed, num_frames, cfl=0.55,
                             internal_cfl=0.25):
    U = make_shock_dominated_ic(nx, ny, seed)
    return integrate(U, 1.0/nx, 1.0/ny, num_frames, cfl, internal_cfl)

def realized_cfl(frames, frame_dt):
    nx = frames.shape[-1]; ny = frames.shape[-2]; dx, dy = 1.0/nx, 1.0/ny
    return np.array([max_wave_speed(U)*frame_dt*(1.0/dx + 1.0/dy) for U in frames])

# ---------------- self-test (dam-break shock capture) -----------------------
def _selftest():
    print("== shallow-water WENO5/SSP-RK3 :: dam-break self-test ==")
    import time
    nx = ny = 128
    U0 = make_dam_break(nx, ny, 1.5, 0.6); h_hi = float(U0[0].max()); h_lo = float(U0[0].min())
    t0 = time.time(); frames, frame_dt, info = integrate(U0, 1.0/nx, 1.0/ny, 60, 0.55); wall = time.time()-t0
    h = frames[:, 0]; mass = h.reshape(len(h), -1).sum(1)
    rel = float((mass.max()-mass.min())/mass[0]); grad_t = np.array([np.abs(np.gradient(hf)).max() for hf in h])
    over = float(h.max()-h_hi)
    print(f"  finite/wet={bool(np.isfinite(frames).all())}/{bool(h.min()>0)} min_h={h.min():.3f} "
          f"mass_rel_drift={rel:.2e} front_min={grad_t.min():.3f} overshoot={over:+.4f} wall={wall:.2f}s")
    assert np.isfinite(frames).all() and h.min() > 0 and rel < 1e-6 and grad_t.min() > 0.05 and over < 0.05*(h_hi-h_lo)
    print("  RESULT: PASS")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-frames", type=int, default=64)
    ap.add_argument("--cfl", type=float, default=0.55)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
 
