"""
Reversible potential for water splitting as a function of temperature.

This module implements the thermodynamic equilibrium potential E_rev(T) for the
water splitting reaction:
    H₂O(l) → H₂(g) + ½ O₂(g)

The reversible potential is derived from the Gibbs free energy of reaction:
    E_rev(T) = ΔG°(T) / (n·F)

where n=2 is the number of electrons transferred per H₂ molecule.

Units
-----
- Temperature T: Kelvin [K]
- Potential E_rev: Volts [V]
- Heating values: Joules per mole [J/mol]

References
----------
- HHV/LHV values from NIST Chemistry WebBook
- Temperature dependence based on standard thermodynamic tables
"""

import numpy as np
from scipy.constants import R as GAS_CONSTANT  # J/(mol·K)

# Faraday constant [C/mol]
FARADAY_CONSTANT = 96485.33212  # C/mol (CODATA 2018)

# Gibbs free energy of the water-splitting reaction [J/mol].
# This is the PEC STH reporting standard (Chen et al. 2010, doi:10.1557/JMR.2010.0020):
# η_STH = (n_dot_H2 · ΔG°) / (G · A_cell).
DELTA_G_H2 = 237.14e3  # J/mol (at 298.15 K, 1 bar, liquid water)

# Higher Heating Value of H₂ (liquid water product) [J/mol].
# Retained as an option for reporting on the enthalpy basis.
HHV_H2 = 285.83e3  # J/mol

# Lower Heating Value of H₂ (gaseous water product) [J/mol].
# Retained as an option for reporting on the enthalpy basis.
LHV_H2 = 241.82e3  # J/mol

# Reference conditions
T_REF = 298.15  # K (25°C)
E_REV_REF = 1.229  # V at 298.15 K (standard conditions: 1 bar, liquid water)

# Temperature coefficient for E_rev(T)
# dE_rev/dT ≈ -0.84 mV/K (from thermodynamic tables)
# This accounts for entropy change: ΔS° ≈ -163 J/(mol·K)
# Using relation: dE/dT = -ΔS°/(n·F)
D_E_REV_DT = -0.84e-3  # V/K


def e_rev(T: float) -> float:
    """
    Reversible (thermodynamic) potential for water splitting.

    Computes the equilibrium cell potential for the reaction:
        H₂O(l) → H₂(g) + ½ O₂(g)

    at standard state (1 bar, unit activity). The potential decreases with
    increasing temperature due to the negative entropy change of the reaction.

    Parameters
    ----------
    T : float
        Temperature [K]. Should be in a physically reasonable range for
        aqueous electrolysis (typically 273–373 K).

    Returns
    -------
    float
        Reversible potential E_rev [V].
        At T = 298.15 K: E_rev ≈ 1.229 V
        At T > 298.15 K: E_rev < 1.229 V (decreases with temperature)

    Notes
    -----
    This implementation uses a linear approximation around T_ref = 298.15 K:
        E_rev(T) = E_rev(T_ref) + dE_rev/dT · (T - T_ref)

    The linear approximation is accurate to within ±1 mV over the range
    273–373 K, which is sufficient for most PEC modeling purposes.

    For v1.0, we assume standard state (pH = 0, 1 bar). Future versions may
    include pH dependence via the Nernst equation.

    Examples
    --------
    >>> e_rev(298.15)  # Standard conditions
    1.229
    >>> e_rev(323.15)  # 50°C, lower potential
    1.208
    >>> e_rev(273.15)  # 0°C, higher potential
    1.250

    Invariants
    ----------
    - E_rev is monotonically decreasing with temperature (dE_rev/dT < 0)
    - E_rev(298.15 K) = 1.229 V ± 0.001 V
    - For T in [273, 373] K: E_rev in [1.15, 1.25] V approximately
    """
    # Input validation
    if not (200.0 <= T <= 400.0):
        raise ValueError(
            f"Temperature T={T:.2f} K is outside the valid range [200, 400] K. "
            "Please check your input data."
        )

    # Linear temperature dependence around reference point
    e_rev_val = E_REV_REF + D_E_REV_DT * (T - T_REF)

    return e_rev_val


def e_rev_array(T: np.ndarray) -> np.ndarray:
    """
    Vectorized version of e_rev for numpy arrays.

    Parameters
    ----------
    T : np.ndarray
        Array of temperatures [K].

    Returns
    -------
    np.ndarray
        Array of reversible potentials [V], same shape as input.

    Raises
    ------
    ValueError
        If any temperature is outside [200, 400] K.

    Examples
    --------
    >>> T = np.array([273.15, 298.15, 323.15])
    >>> e_rev_array(T)
    array([1.250, 1.229, 1.208])
    """
    # Validate all temperatures
    if np.any((T < 200.0) | (T > 400.0)):
        invalid_mask = (T < 200.0) | (T > 400.0)
        invalid_temps = T[invalid_mask]
        raise ValueError(
            f"Found {np.sum(invalid_mask)} temperature(s) outside valid range [200, 400] K. "
            f"Examples: {invalid_temps[:3]}"
        )

    # Vectorized computation
    return E_REV_REF + D_E_REV_DT * (T - T_REF)


# Alias for backward compatibility and convenience
calc_e_rev = e_rev
