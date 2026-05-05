# src/simulation/metrics/temperature_models.py
from __future__ import annotations

import numpy as np


def compute_cell_temperature(
    T_amb: np.ndarray,
    G_poa: np.ndarray,
    k_temp: float = 0.01
) -> np.ndarray:
    """
    Compute PEC cell operating temperature.
    
    Uses linear irradiance model accounting for heating from solar absorption
    and heat dissipation through water cooling.
    
    T_cell = T_amb + k_temp * G_poa
    
    Parameters
    ----------
    T_amb : np.ndarray
        Ambient temperature [K], shape (N,).
    G_poa : np.ndarray
        Plane-of-array irradiance [W/m²], shape (N,).
    k_temp : float, default=0.01
        Thermal resistance coefficient [K/(W/m²)].
        Represents effective heating per unit irradiance.
        
        Typical values for PEC reactors:
        - k_temp = 0.000: Ambient approximation (T_cell = T_amb)
        - k_temp = 0.005: Well-cooled flow reactor
        - k_temp = 0.010: Moderate cooling (default)
        - k_temp = 0.030: Poor cooling or greenhouse effect
        
        Note: PEC systems have lower k_temp than PV panels (~0.03-0.04)
        due to water-semiconductor contact providing superior heat transfer.
        
    Returns
    -------
    np.ndarray
        Cell temperature [K], shape (N,).
        
    Examples
    --------
    >>> T_amb = np.array([298.15, 303.15])
    >>> G_poa = np.array([1000.0, 800.0])
    >>> T_cell = compute_cell_temperature(T_amb, G_poa, k_temp=0.01)
    >>> T_cell
    array([308.15, 311.15])  # +10°C and +8°C rise
    
    Notes
    -----
    This model captures first-order temperature rise from solar heating.
    Unlike PV-specific models (Ross, Faiman), it does not require NOCT
    or wind speed, which are irrelevant for water-cooled PEC systems.
    """
    T_amb = np.asarray(T_amb, dtype=float)
    G_poa = np.asarray(G_poa, dtype=float)
    
    return T_amb + k_temp * G_poa
