"""
Areal resistance and ohmic voltage drop calculations.

This module implements the temperature-dependent ohmic resistance model
for PEC cells, accounting for ionic resistance in the electrolyte and
contact resistances.

Physical Model
--------------
The ohmic voltage drop follows Ohm's law with an areal resistance:

    ΔV_ohm = j · R_areal(T)

Temperature Dependence
----------------------
Ionic conductivity typically increases with temperature, so resistance
decreases. The model uses a linear conductivity correction:

    R_areal(T) = R_areal_ref / (1 + α·(T - T_ref))

where:
    - α > 0: resistance decreases with temperature (typical: α ≈ 0.01-0.02 K⁻¹)
    - α = 0: temperature-independent resistance
    - T_ref: reference temperature (typically 298.15 K)

This is equivalent to assuming that electrolyte conductivity κ scales
linearly with temperature: κ(T) = κ_ref · (1 + α·(T - T_ref)).

Physical Interpretation
-----------------------
The areal resistance R_areal [Ω·cm²] represents:
- Electrolyte resistance: R ≈ d/(κ·A) where d is gap, κ is conductivity
- Membrane resistance (if applicable)
- Contact resistances (electrode/current collector interfaces)

Typical values:
- Good liquid electrolyte: 0.1 - 1 Ω·cm²
- Membrane (Nafion, AEM): 0.1 - 0.5 Ω·cm²
- Poor contact/thick gap: > 2 Ω·cm²

Units
-----
- Current density j: A/cm²
- Areal resistance R_areal: Ω·cm²
- Voltage drop ΔV_ohm: V (always positive for j > 0)
- Temperature T: K
- Temperature coefficient α: K⁻¹

References
----------
- Newman & Thomas-Alyea, Electrochemical Systems (2004)
- Bard & Faulkner, Electrochemical Methods (2001)
"""

from dataclasses import dataclass

# Default reference temperature
T_REF_DEFAULT = 298.15  # K (25°C)


@dataclass(frozen=True)
class OhmicParams:
    """
    Parameters for ohmic resistance model.

    Attributes
    ----------
    R_areal_ref : float
        Areal resistance at reference temperature [Ω·cm²].
        Typical range: 0.1 to 5 Ω·cm².
    T_ref : float
        Reference temperature [K]. Default: 298.15 K (25°C).
    alpha : float
        Temperature coefficient of electrolyte conductivity [K⁻¹].
        Typical range: 0 (no T-dependence) to 0.02 (strong T-dependence).
        Default: 0.01 K⁻¹.

    Examples
    --------
    >>> # Typical liquid electrolyte (1 M KOH)
    >>> params_koh = OhmicParams(R_areal_ref=0.5, alpha=0.015)

    >>> # Membrane-based cell
    >>> params_mem = OhmicParams(R_areal_ref=0.3, alpha=0.008)

    >>> # Temperature-independent (for testing)
    >>> params_const = OhmicParams(R_areal_ref=1.0, alpha=0.0)
    """

    R_areal_ref: float
    T_ref: float = T_REF_DEFAULT
    alpha: float = 0.01

    def __post_init__(self):
        """Validate parameter ranges."""
        if self.R_areal_ref < 0:
            raise ValueError(
                f"R_areal_ref must be non-negative, got {self.R_areal_ref}"
            )
        if self.T_ref <= 0:
            raise ValueError(f"T_ref must be positive, got {self.T_ref}")
        if self.alpha < 0:
            raise ValueError(f"alpha must be non-negative, got {self.alpha}")
        if self.alpha > 0.05:
            raise ValueError(
                f"alpha = {self.alpha} K⁻¹ is unusually high. "
                "Typical range: 0-0.02 K⁻¹. Please verify."
            )


def calc_r_areal(T: float, params: OhmicParams) -> float:
    """
    Calculate areal resistance at temperature T.

    Parameters
    ----------
    T : float
        Temperature [K].
    params : OhmicParams
        Resistance parameters including R_areal_ref, T_ref, and alpha.

    Returns
    -------
    float
        Areal resistance R_areal(T) [Ω·cm²].

    Notes
    -----
    Uses linear conductivity correction:
        R_areal(T) = R_areal_ref / (1 + α·(T - T_ref))

    For α > 0, resistance decreases with increasing temperature
    (ionic conductivity increases linearly).

    Examples
    --------
    >>> params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
    >>> calc_r_areal(298.15, params)  # At reference temperature
    1.0
    >>> calc_r_areal(323.15, params)  # At T_ref + 25 K
    0.8  # = 1.0 / 1.25
    """
    if not (200.0 <= T <= 400.0):
        raise ValueError(
            f"Temperature T={T:.2f} K is outside valid range [200, 400] K"
        )

    # Linear conductivity correction
    denominator = 1.0 + params.alpha * (T - params.T_ref)
    if denominator <= 0.0:
        raise ValueError(
            f"Unphysical denominator: 1 + α·(T - T_ref) = {denominator:.4f} ≤ 0 "
            f"(α={params.alpha}, T={T}, T_ref={params.T_ref}). "
            "Reduce α or check temperature."
        )

    r_areal = params.R_areal_ref / denominator

    return r_areal


def delta_v_ohm(j: float, T: float, params: OhmicParams) -> float:
    """
    Calculate ohmic voltage drop.

    Parameters
    ----------
    j : float
        Current density [A/cm²]. Should be non-negative for normal operation.
    T : float
        Temperature [K].
    params : OhmicParams
        Resistance parameters.

    Returns
    -------
    float
        Ohmic voltage drop ΔV_ohm [V].
        Always non-negative for j ≥ 0.

    Notes
    -----
    Simple Ohm's law with temperature-dependent resistance:
        ΔV_ohm = j · R_areal(T)

    This represents an irreversible voltage loss that must be overcome
    by the semiconductor photovoltage in addition to the thermodynamic
    potential and kinetic overpotentials.

    Examples
    --------
    >>> params = OhmicParams(R_areal_ref=0.5, alpha=0.01)
    >>> delta_v_ohm(0.01, 298.15, params)  # 10 mA/cm² at 25°C
    0.005  # 5 mV
    >>> delta_v_ohm(0.1, 298.15, params)  # 100 mA/cm²
    0.05  # 50 mV
    """
    if j < 0:
        raise ValueError(
            f"Current density must be non-negative for ohmic loss, got j={j}"
        )

    # Calculate resistance at operating temperature
    r_areal = calc_r_areal(T, params)

    # Ohm's law
    dv_ohm = j * r_areal

    return dv_ohm
