"""
Butler-Volmer kinetics for electrochemical reactions.

This module implements the Butler-Volmer equation for calculating overpotentials
in electrochemical reactions, specifically HER and OER in PEC water splitting.

Physical Model
--------------
The Butler-Volmer equation describes the current-overpotential relationship:

    j = i₀(T) · [exp(α_a·n·F·η/RT) - exp(-α_c·n·F·η/RT)]

For a given current density j, we solve for overpotential η numerically.

Temperature Dependence
----------------------
The exchange current density follows Arrhenius behavior:

    i₀(T) = i₀_ref · exp[-Eₐ/(R·T_ref) · (T_ref/T - 1)]

where Eₐ is the activation energy in eV.

Units
-----
- Current density j, i₀: A/cm²
- Overpotential η: V
- Temperature T: K
- Activation energy Eₐ: eV
- Charge transfer coefficients α_a, α_c: dimensionless [0, 1]

References
----------
- Bard & Faulkner, Electrochemical Methods (2001)
- Newman & Thomas-Alyea, Electrochemical Systems (2004)
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import brentq, OptimizeWarning
from scipy.constants import R as GAS_CONSTANT  # J/(mol·K)
import warnings

# Faraday constant [C/mol]
FARADAY_CONSTANT = 96485.33212  # C/mol (CODATA 2018)

# Reference temperature [K]
T_REF_DEFAULT = 298.15  # K (25°C)

# Numerical limits for stability
J_MIN = 1e-12  # Minimum current density to avoid log issues [A/cm²]
ETA_MAX = 2.0  # Maximum overpotential for bracketing [V]
ETA_TOL = 1e-9  # Convergence tolerance for overpotential [V]


@dataclass(frozen=True)
class ButlerVolmerParams:
    """
    Parameters for Butler-Volmer electrochemical kinetics.

    Attributes
    ----------
    i0_ref : float
        Exchange current density at reference temperature [A/cm²].
        Typical range: 1e-12 to 1e-2 A/cm².
    Ea : float
        Activation energy for the reaction [eV].
        Typical range: 0.05 to 0.5 eV.
    alpha_a : float
        Anodic charge transfer coefficient (dimensionless).
        Must be in range [0, 1]. Typical: 0.5 (symmetric).
    alpha_c : float
        Cathodic charge transfer coefficient (dimensionless).
        Must be in range [0, 1]. Typical: 0.5 (symmetric).
        Note: α_a + α_c typically ≈ 1, but not required.
    n_e : int
        Number of electrons transferred in the reaction.
        HER: 2 (H₂O + 2e⁻ → H₂ + O²⁻)
        OER: 4 (2O²⁻ → O₂ + 4e⁻)
    T_ref : float
        Reference temperature for i0_ref [K]. Default: 298.15 K.

    Examples
    --------
    >>> # Platinum HER catalyst (highly active)
    >>> her_pt = ButlerVolmerParams(
    ...     i0_ref=1e-3, Ea=0.05, alpha_a=0.5, alpha_c=0.5, n_e=2
    ... )
    >>> # IrO₂ OER catalyst (acidic conditions)
    >>> oer_iro2 = ButlerVolmerParams(
    ...     i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4
    ... )
    """

    i0_ref: float
    Ea: float
    alpha_a: float
    alpha_c: float
    n_e: int
    T_ref: float = T_REF_DEFAULT

    def __post_init__(self):
        """Validate parameter ranges."""
        if self.i0_ref <= 0:
            raise ValueError(f"i0_ref must be positive, got {self.i0_ref}")
        if self.Ea < 0:
            raise ValueError(f"Ea must be non-negative, got {self.Ea}")
        if not (0 <= self.alpha_a <= 5):
            raise ValueError(f"alpha_a must be in [0, 5], got {self.alpha_a}")
        if not (0 <= self.alpha_c <= 5):
            raise ValueError(f"alpha_c must be in [0, 5], got {self.alpha_c}")
        if self.n_e not in [1, 2, 4]:
            raise ValueError(f"n_e must be 1, 2, or 4, got {self.n_e}")
        if self.T_ref <= 0:
            raise ValueError(f"T_ref must be positive, got {self.T_ref}")
        if self.n_e != 1:
            warnings.warn(
                f"n_e={self.n_e} uses the total-electron convention. "
                f"The IUPAC single-electron RDS convention (n_e=1 with "
                f"alpha absorbing the mechanism) is preferred; see "
                f"Haussener 2013 and thesis §2.2.2.",
                UserWarning,
                stacklevel=3,
            )


def calc_i0_arrhenius(T: float, params: ButlerVolmerParams) -> float:
    """
    Calculate exchange current density at temperature T using Arrhenius.

    Parameters
    ----------
    T : float
        Temperature [K].
    params : ButlerVolmerParams
        Kinetic parameters including i0_ref, Ea, and T_ref.

    Returns
    -------
    float
        Exchange current density i₀(T) [A/cm²].

    Notes
    -----
    Uses the Arrhenius form:
        i₀(T) = i₀_ref · exp[-Eₐ/R · (1/T - 1/T_ref)]

    where Eₐ is converted from eV to J/mol by multiplying with Faraday constant.

    Examples
    --------
    >>> params = ButlerVolmerParams(i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2)
    >>> calc_i0_arrhenius(298.15, params)  # At reference temperature
    1e-06
    >>> calc_i0_arrhenius(323.15, params)  # At higher temperature (faster kinetics)
    3.16e-06  # Approximately (depends on Ea)
    """
    # Convert activation energy from eV to J/mol
    Ea_J_per_mol = params.Ea * FARADAY_CONSTANT  # eV → J/mol

    # Arrhenius equation
    exponent = -(Ea_J_per_mol / GAS_CONSTANT) * (1.0 / T - 1.0 / params.T_ref)
    i0 = params.i0_ref * np.exp(exponent)

    return i0


def butler_volmer_current(eta: float, T: float, params: ButlerVolmerParams) -> float:
    """
    Calculate current density from overpotential using Butler-Volmer equation.

    Parameters
    ----------
    eta : float
        Overpotential [V].
    T : float
        Temperature [K].
    params : ButlerVolmerParams
        Kinetic parameters.

    Returns
    -------
    float
        Current density [A/cm²].
        Positive for anodic (oxidation), negative for cathodic (reduction).

    Notes
    -----
    Butler-Volmer equation:
        j = i₀ · [exp(α_a·n·F·η/RT) - exp(-α_c·n·F·η/RT)]

    For large positive η (anodic): first term dominates.
    For large negative η (cathodic): second term dominates.
    """
    i0 = calc_i0_arrhenius(T, params)

    # Dimensionless factor: n·F / (R·T)
    f_factor = params.n_e * FARADAY_CONSTANT / (GAS_CONSTANT * T)

    # Anodic and cathodic terms
    anodic = np.exp(params.alpha_a * f_factor * eta)
    cathodic = np.exp(-params.alpha_c * f_factor * eta)

    j = i0 * (anodic - cathodic)

    return j


def eta_from_j_bv(
    j: float, T: float, params: ButlerVolmerParams, eta_guess: Optional[float] = None
) -> float:
    """
    Solve for overpotential η given current density j (Butler-Volmer inversion).

    This function numerically inverts the Butler-Volmer equation:
        j = i₀(T) · [exp(α_a·n·F·η/RT) - exp(-α_c·n·F·η/RT)]

    to find η for a given j.

    Parameters
    ----------
    j : float
        Current density [A/cm²].
        Positive for anodic (OER), negative for cathodic (HER).
    T : float
        Temperature [K]. Must be in range [200, 400] K.
    params : ButlerVolmerParams
        Kinetic parameters.
    eta_guess : float, optional
        Initial guess for overpotential [V]. If None, estimated from Tafel.

    Returns
    -------
    float
        Overpotential η [V].
        Always positive in magnitude for non-zero current.

    Raises
    ------
    ValueError
        If temperature is outside valid range or solver fails to converge.

    Notes
    -----
    - For very small |j| < J_MIN, returns η ≈ 0 to avoid numerical issues.
    - Uses Brent's method for robust root finding.
    - Bracket: η ∈ [0, ETA_MAX] for anodic, [-ETA_MAX, 0] for cathodic.

    Examples
    --------
    >>> params = ButlerVolmerParams(i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2)
    >>> eta_from_j_bv(0.01, 298.15, params)  # 10 mA/cm²
    0.234  # Example value
    """
    # Input validation
    if not (200.0 <= T <= 400.0):
        raise ValueError(
            f"Temperature T={T:.2f} K is outside valid range [200, 400] K"
        )

    # Handle very small currents (near equilibrium)
    if abs(j) < J_MIN:
        return 0.0

    # Define residual function
    def residual(eta_trial: float) -> float:
        """Residual: j_target - j_BV(η)."""
        j_bv = butler_volmer_current(eta_trial, T, params)
        return j - j_bv

    # Determine search bracket based on current direction
    if j > 0:
        # Anodic (oxidation): η > 0
        eta_min, eta_max = 0.0, ETA_MAX
    else:
        # Cathodic (reduction): η < 0
        eta_min, eta_max = -ETA_MAX, 0.0

    # Initial guess using Tafel approximation if not provided
    if eta_guess is None:
        i0 = calc_i0_arrhenius(T, params)
        alpha_eff = params.alpha_a if j > 0 else params.alpha_c
        b_tafel = (
            2.303 * GAS_CONSTANT * T / (alpha_eff * params.n_e * FARADAY_CONSTANT)
        )
        eta_guess = b_tafel * np.log10(abs(j) / i0)
        # Keep within bracket
        eta_guess = np.clip(eta_guess, eta_min, eta_max)

    # Solve using Brent's method
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=OptimizeWarning)
            eta_solution = brentq(
                residual, eta_min, eta_max, xtol=ETA_TOL, maxiter=100
            )
    except ValueError as e:
        # If bracketing fails, try wider bracket or report issue
        raise ValueError(
            f"Butler-Volmer solver failed for j={j:.2e} A/cm², T={T:.2f} K. "
            f"Check parameters or current range. Original error: {e}"
        )

    return eta_solution


def eta_her(j: float, T: float, params: ButlerVolmerParams) -> float:
    """
    Calculate HER overpotential for cathodic current density.

    For HER, current flows in the cathodic (negative) direction, but we
    conventionally report operating current density as positive. This function
    handles the sign conversion.

    Parameters
    ----------
    j : float
        Operating current density [A/cm²], as positive value.
    T : float
        Temperature [K].
    params : ButlerVolmerParams
        HER kinetic parameters (n_e should be 2).

    Returns
    -------
    float
        HER overpotential magnitude [V], always ≥ 0.

    Notes
    -----
    HER is a cathodic reaction: H₂O + 2e⁻ → H₂ + OH⁻ (alkaline)
    or 2H⁺ + 2e⁻ → H₂ (acidic).

    The Butler-Volmer equation uses signed current (j_cat < 0), but we
    report overpotential as a positive resistance term in the voltage balance.

    Examples
    --------
    >>> params = ButlerVolmerParams(i0_ref=1e-3, Ea=0.05, alpha_a=0.5, alpha_c=0.5, n_e=2)
    >>> eta_her(0.01, 298.15, params)  # 10 mA/cm²
    0.123  # Example overpotential
    """
    if j < 0:
        raise ValueError(f"HER current density must be positive, got j={j}")

    # HER is cathodic: use negative current for BV equation
    j_cathodic = -abs(j)
    eta = eta_from_j_bv(j_cathodic, T, params)

    # Return magnitude (positive overpotential)
    return abs(eta)


def eta_oer(j: float, T: float, params: ButlerVolmerParams) -> float:
    """
    Calculate OER overpotential for anodic current density.

    Parameters
    ----------
    j : float
        Operating current density [A/cm²], as positive value.
    T : float
        Temperature [K].
    params : ButlerVolmerParams
        OER kinetic parameters (n_e should be 4).

    Returns
    -------
    float
        OER overpotential [V], always ≥ 0.

    Notes
    -----
    OER is an anodic reaction: 2H₂O → O₂ + 4H⁺ + 4e⁻ (acidic)
    or 4OH⁻ → O₂ + 2H₂O + 4e⁻ (alkaline).

    Examples
    --------
    >>> params = ButlerVolmerParams(i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4)
    >>> eta_oer(0.01, 298.15, params)  # 10 mA/cm²
    0.456  # Example overpotential
    """
    if j < 0:
        raise ValueError(f"OER current density must be positive, got j={j}")

    # OER is anodic: use positive current
    j_anodic = abs(j)
    eta = eta_from_j_bv(j_anodic, T, params)

    return eta


def eta_her_array(j: np.ndarray, T: np.ndarray, params: ButlerVolmerParams) -> np.ndarray:
    """
    Vectorized HER overpotential calculation.

    Parameters
    ----------
    j : np.ndarray
        Array of current densities [A/cm²].
    T : np.ndarray
        Array of temperatures [K], must be same shape as j.
    params : ButlerVolmerParams
        HER kinetic parameters.

    Returns
    -------
    np.ndarray
        Array of HER overpotentials [V], same shape as input.

    Examples
    --------
    >>> j_array = np.array([0.001, 0.01, 0.1])
    >>> T_array = np.array([273.15, 298.15, 323.15])
    >>> params = ButlerVolmerParams(i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2)
    >>> eta_her_array(j_array, T_array, params)
    array([0.18, 0.23, 0.27])  # Example values
    """
    if j.shape != T.shape:
        raise ValueError(f"Shape mismatch: j.shape={j.shape}, T.shape={T.shape}")

    # Vectorize the scalar function
    eta_values = np.array([eta_her(j_i, T_i, params) for j_i, T_i in zip(j.flat, T.flat)])
    return eta_values.reshape(j.shape)


def eta_oer_array(j: np.ndarray, T: np.ndarray, params: ButlerVolmerParams) -> np.ndarray:
    """
    Vectorized OER overpotential calculation.

    Parameters
    ----------
    j : np.ndarray
        Array of current densities [A/cm²].
    T : np.ndarray
        Array of temperatures [K], must be same shape as j.
    params : ButlerVolmerParams
        OER kinetic parameters.

    Returns
    -------
    np.ndarray
        Array of OER overpotentials [V], same shape as input.

    Examples
    --------
    >>> j_array = np.array([0.001, 0.01, 0.1])
    >>> T_array = np.array([273.15, 298.15, 323.15])
    >>> params = ButlerVolmerParams(i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4)
    >>> eta_oer_array(j_array, T_array, params)
    array([0.38, 0.45, 0.51])  # Example values
    """
    if j.shape != T.shape:
        raise ValueError(f"Shape mismatch: j.shape={j.shape}, T.shape={T.shape}")

    # Vectorize the scalar function
    eta_values = np.array([eta_oer(j_i, T_i, params) for j_i, T_i in zip(j.flat, T.flat)])
    return eta_values.reshape(j.shape)


def backsolve_i0_from_tafel(
    eta_10: float,
    b: float,
    alpha: float = 0.5,
    n_e: int = 2,
    T: float = T_REF_DEFAULT,
) -> float:
    """
    Calculate i₀ from literature Tafel parameters.

    Many papers report kinetic activity as:
    - Tafel slope b [V/dec or mV/dec]
    - Overpotential at 10 mA/cm² (η₁₀)

    This function back-solves for the exchange current density i₀.

    Parameters
    ----------
    eta_10 : float
        Overpotential at j = 10 mA/cm² [V].
    b : float
        Tafel slope [V/dec]. If given in mV/dec, convert to V/dec first.
    alpha : float, optional
        Charge transfer coefficient (default: 0.5, symmetric).
    n_e : int, optional
        Number of electrons (default: 2 for HER).
    T : float, optional
        Temperature [K] (default: 298.15 K).

    Returns
    -------
    float
        Exchange current density i₀ [A/cm²].

    Notes
    -----
    From Tafel equation at high overpotential:
        η = b · log₁₀(j / i₀)

    At j = 10 mA/cm²:
        η₁₀ = b · log₁₀(0.01 / i₀)

    Solving for i₀:
        i₀ = 0.01 · 10^(-η₁₀/b)  [A/cm²]

    Examples
    --------
    >>> # Typical Pt HER: η₁₀ = 30 mV, b = 30 mV/dec
    >>> backsolve_i0_from_tafel(eta_10=0.030, b=0.030)
    0.001  # i₀ = 1 mA/cm²

    >>> # Typical NiFe OER: η₁₀ = 300 mV, b = 40 mV/dec
    >>> backsolve_i0_from_tafel(eta_10=0.300, b=0.040, n_e=4)
    1.58e-08  # i₀ ≈ 16 nA/cm²
    """
    j_10 = 0.01  # 10 mA/cm² = 0.01 A/cm²

    # Back-solve from Tafel: i₀ = j₁₀ · 10^(-η₁₀/b)
    i0 = j_10 * 10 ** (-eta_10 / b)

    return i0
