"""
Hierarchical CDL pipeline utilities.

Each "level" of the hierarchy:
  1. Receives an input series (raw HR at level 0; smoothed activation density above).
  2. Subtracts a slow trend (moving average) → keeps both the detrended signal and the
     trend as separate outputs.
  3. Runs alphaCSC on the detrended signal to learn n_atoms atoms.
  4. Produces a smoothed activation density (Gaussian-convolved sum over atoms) as the
     input for the next level.

Nothing is discarded: atoms, activations, reconstruction, residual, trend, and density
are all returned for plotting and downstream use.
"""

from __future__ import annotations
import time
import warnings
from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d


# ---------------------------------------------------------------------------
# Core signal operations
# ---------------------------------------------------------------------------

def local_detrend(
    x: np.ndarray,
    window_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a centred moving average of width *window_bins*.

    Uses 'nearest' edge padding so the trend is defined at every sample.

    Returns
    -------
    detrended : ndarray  (x − trend)
    trend     : ndarray  slow baseline
    """
    trend = uniform_filter1d(x.astype(float), size=max(1, int(window_bins)),
                             mode="nearest")
    return x - trend, trend


def activation_density(
    z: np.ndarray,
    sigma_bins: float,
) -> np.ndarray:
    """Smooth activation density from a multi-atom z_hat array.

    Parameters
    ----------
    z : (n_atoms, T_z)   raw activation amplitudes (non-negative sparse array)
    sigma_bins : float   Gaussian σ in bins (use 0 to skip smoothing)

    Returns
    -------
    density : (T_z,)  non-negative smooth density series
    """
    density = z.sum(axis=0).astype(float)
    if sigma_bins > 0:
        density = gaussian_filter1d(density, sigma=float(sigma_bins))
    return density


def reconstruct(z: np.ndarray, v: np.ndarray, u: np.ndarray, T: int) -> np.ndarray:
    """Full reconstruction: Σ_k conv(z[k], v[k]) * u[k], clipped to length T."""
    recon = np.zeros(T)
    for k in range(len(v)):
        recon += np.convolve(z[k], v[k], mode="full")[:T] * u[k]
    return recon


# ---------------------------------------------------------------------------
# Single-level CDL runner
# ---------------------------------------------------------------------------

@dataclass
class LevelResult:
    name: str
    # inputs
    signal_raw: np.ndarray          # original input (before detrend)
    trend: np.ndarray               # slow baseline extracted
    signal_detrended: np.ndarray    # signal_raw − trend (what CDL sees)
    # CDL outputs
    v: np.ndarray                   # atoms  (n_atoms, n_times_atom)
    u: np.ndarray                   # spatial weights (n_atoms,)
    z: np.ndarray                   # activations (n_atoms, T_z)
    recon: np.ndarray               # reconstruction from atoms+activations
    residual: np.ndarray            # signal_detrended − recon
    pobj: List[float] = field(default_factory=list)
    elapsed: float = 0.0
    # output to next level
    density_out: np.ndarray = field(default_factory=lambda: np.array([]))
    # config echoed back
    n_times_atom: int = 0
    n_atoms: int = 0
    reg: float = 0.0
    detrend_window: int = 0
    density_sigma: float = 0.0


def run_level(
    signal: np.ndarray,
    name: str,
    n_times_atom: int,
    n_atoms: int,
    reg: float,
    detrend_window: int,
    density_sigma: float,
    n_iter: int = 150,
    n_jobs: int = 4,
    random_state: int = 42,
    verbose: int = 1,
) -> LevelResult:
    """Run one level of the hierarchical CDL pipeline.

    Parameters
    ----------
    signal          1-D input array (already at 5-min resolution)
    name            label string for logging / plots
    n_times_atom    atom length in samples
    n_atoms         number of atoms to learn
    reg             alphaCSC sparsity regularisation (fraction of λ_max)
    detrend_window  moving-average window width (bins) for trend removal
    density_sigma   Gaussian σ (bins) for smoothing the output activation density
    """
    from alphacsc import BatchCDL

    # 1. Detrend
    signal_det, trend = local_detrend(signal, detrend_window)

    # 2. alphaCSC
    X = signal_det[np.newaxis, np.newaxis, :]
    cdl = BatchCDL(
        n_atoms=n_atoms,
        n_times_atom=n_times_atom,
        reg=reg,
        lmbd_max="scaled",
        n_iter=n_iter,
        eps=1e-5,
        solver_z="lgcd",
        solver_d="auto",
        rank1=True,
        n_jobs=n_jobs,
        random_state=random_state,
        verbose=verbose,
    )
    t0 = time.perf_counter()
    cdl.fit(X)
    elapsed = time.perf_counter() - t0

    uv = cdl._D_hat          # (n_atoms, 1 + n_times_atom)
    u  = uv[:, 0]
    v  = uv[:, 1:]           # (n_atoms, n_times_atom)
    z  = cdl._z_hat[0]       # (n_atoms, T_z)
    T  = len(signal_det)

    recon    = reconstruct(z, v, u, T)
    residual = signal_det - recon

    # 3. Output density for next level
    dens = activation_density(z, density_sigma)

    nnz_per_atom = [(z[k] > 0).mean() for k in range(n_atoms)]
    print(f"  [{name}] {elapsed:.1f}s | "
          f"nnz/atom={[f'{n:.3f}' for n in nnz_per_atom]} | "
          f"pobj {cdl._pobj[0]:.1f}→{cdl._pobj[-1]:.1f} ({len(cdl._pobj)} entries)")

    return LevelResult(
        name=name,
        signal_raw=signal,
        trend=trend,
        signal_detrended=signal_det,
        v=v, u=u, z=z,
        recon=recon,
        residual=residual,
        pobj=list(cdl._pobj),
        elapsed=elapsed,
        density_out=dens,
        n_times_atom=n_times_atom,
        n_atoms=n_atoms,
        reg=reg,
        detrend_window=detrend_window,
        density_sigma=density_sigma,
    )
