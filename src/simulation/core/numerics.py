# src/simulation/core/numerics.py
from __future__ import annotations

import numpy as np

_H = 6.62607015e-34  # Planck constant [J*s]
_C = 2.99792458e8  # speed of light [m/s]


def trapz_weights(wl: np.ndarray) -> np.ndarray:
    """Compute trapezoidal integration weights for an ascending grid.

    Parameters
    ----------
    wl : np.ndarray
        Wavelength grid (monotonic ascending), shape (M,).

    Returns
    -------
    np.ndarray
        Weights `w` such that `np.sum(f * w)` equals the trapezoidal
        integral of `f` over `wl`.

    Notes
    -----
    This is equivalent to `np.trapz` but allows fast row-wise integrals
    via precomputed weights.
    """
    if wl.ndim != 1 or wl.size < 2:
        raise ValueError("wl must be 1D and have at least 2 points.")
    if not np.all(np.diff(wl) > 0):
        raise ValueError("wl must be strictly ascending.")
    w = np.empty_like(wl, dtype=float)
    dx = np.diff(wl)
    w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    w[0] = 0.5 * dx[0]
    w[-1] = 0.5 * dx[-1]
    return w


def photon_energy(wl_nm: np.ndarray) -> np.ndarray:
    """Photon energy for a wavelength grid.

    Parameters
    ----------
    wl_nm : np.ndarray
        Wavelength in nanometers.

    Returns
    -------
    np.ndarray
        Photon energy [J] for each wavelength.

    Notes
    -----
    Uses :math:`E = h c / \\lambda` with :math:`\\lambda` in meters.
    """
    wl_m = np.asarray(wl_nm, dtype=float) * 1e-9
    if np.any(wl_m <= 0.0):
        raise ValueError("Wavelengths must be positive.")
    return _H * _C / wl_m


def scale_spectra(
    shape: np.ndarray,
    poa_global: np.ndarray,
) -> np.ndarray:
    """Scale normalized spectral shapes by POA irradiance values.

    Parameters
    ----------
    shape : np.ndarray
        Normalized spectral shapes, shape (N, M) where N is number of
        timestamps and M is number of wavelength points.
    poa_global : np.ndarray
        Plane-of-array irradiance values [W/m²], shape (N,).

    Returns
    -------
    np.ndarray
        Scaled spectra [W/m²/nm], shape (N, M).

    Notes
    -----
    Each spectrum in `shape` should sum to 1.0 for proper scaling.
    """
    if shape.ndim != 2:
        raise ValueError("shape must be 2D array")
    if poa_global.ndim != 1:
        raise ValueError("poa_global must be 1D array")
    if len(poa_global) != shape.shape[0]:
        raise ValueError("Number of POA values must match number of spectra")
        
    return shape * poa_global[:, np.newaxis]
