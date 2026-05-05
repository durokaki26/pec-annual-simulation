# src/simulation/metrics/hydrogen_production.py
"""
Hydrogen production and solar-to-hydrogen (STH) efficiency calculations.

This module computes hydrogen production rates and STH efficiency from the
operating current density of a photoelectrochemical (PEC) water splitting cell.

Physical Model
--------------
Water splitting reaction:
    H₂O(l) → H₂(g) + ½ O₂(g)

Electrons transferred: n_e = 2 per H₂ molecule

Production rate:
    n_dot_H2 = I / (n_e · F) = (j_op · A_cell) / (2 · F)

where:
    - I: Total current [A] = j_op [A/cm²] × A_cell [m²] × 1e4 [cm²/m²]
    - F: Faraday constant = 96485.33 C/mol
    - n_e: Electrons per H₂ = 2

Solar-to-Hydrogen Efficiency:
    STH = P_H2 / P_solar_in

where P_H2 = n_dot_H2 × (energy per mol of H2). The energy per mol depends
on the reporting basis:
    - "deltaG" (default): Gibbs free energy ΔG° = 237.14 kJ/mol — PEC STH
      reporting standard (Chen et al. 2010).
    - "HHV": Higher Heating Value 285.83 kJ/mol (liquid water product).
    - "LHV": Lower Heating Value 241.82 kJ/mol (gaseous water product).

Units
-----
- Current density j_op: A/cm²
- Cell area A_cell: m²
- Molar production rate n_dot_H2: mol/s
- Mass production rate m_dot_H2: kg/h
- Power P_H2, P_solar_in: W
- STH: dimensionless (0-1)

References
----------
- Chen, Jaramillo et al., J. Mater. Res. 25, 3 (2010), doi:10.1557/JMR.2010.0020:
  PEC STH reporting standard (ΔG° basis).
- NIST Chemistry WebBook: HHV/LHV values for H₂.
- Bolton et al., Nature 316, 495 (1985): Original STH definition.
"""

from dataclasses import dataclass
from typing import Literal
import warnings

from simulation.thermo.reversible_potential import (
    DELTA_G_H2,
    HHV_H2,
    LHV_H2,
    FARADAY_CONSTANT,
)

# Molar mass of H₂ [kg/mol]
M_H2 = 2.016e-3  # kg/mol

# Conversion factor: cm² to m²
CM2_TO_M2 = 1e4  # cm²/m²

# Minimum values for numerical stability
J_OP_MIN = 1e-12  # A/cm² - treat smaller values as zero
P_SOLAR_MIN = 1e-6  # W - minimum solar power for STH calculation


@dataclass(frozen=True)
class MetricsResult:
    """
    Results from hydrogen production and STH efficiency calculation.
    
    Attributes
    ----------
    n_dot_H2 : float
        Molar hydrogen production rate [mol/s]
    m_dot_H2 : float
        Mass hydrogen production rate [kg/h]
    P_H2 : float
        Hydrogen chemical power output [W]
    P_solar_in : float
        Incident solar power [W]
    sth : float
        Solar-to-hydrogen efficiency [-] (0 to 1)
    sth_basis : str
        Energy-per-mol basis used: "deltaG", "HHV", or "LHV".
    """
    n_dot_H2: float
    m_dot_H2: float
    P_H2: float
    P_solar_in: float
    sth: float
    sth_basis: Literal["deltaG", "HHV", "LHV"]


def calculate_h2_metrics(
    j_op: float,
    A_cell: float,
    P_solar_in: float,
    sth_basis: Literal["deltaG", "HHV", "LHV"] = "deltaG"
) -> MetricsResult:
    """
    Calculate hydrogen production rate and solar-to-hydrogen efficiency.
    
    Computes the molar and mass production rates of H₂ from the operating 
    current density, and the solar-to-hydrogen (STH) efficiency based on 
    either Higher Heating Value (HHV) or Lower Heating Value (LHV).
    
    Parameters
    ----------
    j_op : float
        Operating current density [A/cm²].
        Must be >= 0. Values < 1e-12 treated as zero.
    A_cell : float
        Active cell area [m²].
        Must be > 0.
    P_solar_in : float
        Incident solar power [W].
        Must be >= 0.
    sth_basis : {"deltaG", "HHV", "LHV"}, optional
        Energy-per-mol basis for STH calculation. Default: "deltaG".
        - "deltaG": Gibbs free energy ΔG° = 237.14 kJ/mol — PEC STH
          reporting standard (Chen et al. 2010).
        - "HHV": Higher Heating Value 285.83 kJ/mol (enthalpy basis,
          liquid water product) — yields ~20% higher values than "deltaG".
        - "LHV": Lower Heating Value 241.82 kJ/mol (enthalpy basis,
          gaseous water product).

    Returns
    -------
    MetricsResult
        Dataclass containing:
        - n_dot_H2: Molar production rate [mol/s]
        - m_dot_H2: Mass production rate [kg/h]
        - P_H2: Chemical power [W]
        - P_solar_in: Input solar power [W]
        - sth: Solar-to-hydrogen efficiency [-]
        - sth_basis: Basis used ("deltaG", "HHV", or "LHV")

    Raises
    ------
    ValueError
        If j_op < 0, A_cell <= 0, P_solar_in < 0, or sth_basis not in
        {"deltaG", "HHV", "LHV"}.

    Warnings
    --------
    RuntimeWarning
        If computed STH > 1.0 (physically impossible, indicates error)

    Notes
    -----
    Unit conversions:
        - j_op [A/cm²] → I [A]: multiply by A_cell [m²] × 1e4 [cm²/m²]
        - n_dot_H2 [mol/s] → m_dot_H2 [kg/h]: multiply by M_H2 × 3600

    The STH efficiency is defined as:
        STH = P_H2 / P_solar_in = (n_dot_H2 × energy_per_mol) / P_solar_in

    where energy_per_mol is DELTA_G_H2, HHV_H2, or LHV_H2.

    Edge cases:
        - j_op = 0 → all outputs zero except P_solar_in
        - P_solar_in = 0 → STH = 0 (avoid division by zero)
        - j_op < 1e-12 → treated as zero for numerical stability

    Examples
    --------
    >>> # Typical operating point (default deltaG basis)
    >>> result = calculate_h2_metrics(
    ...     j_op=0.020,      # 20 mA/cm²
    ...     A_cell=1.0,      # 1 m²
    ...     P_solar_in=1000  # 1 sun
    ... )
    >>> print(f"STH = {result.sth:.1%}")
    STH = 24.6%

    >>> # Compare deltaG vs HHV
    >>> result_dG  = calculate_h2_metrics(0.020, 1.0, 1000, sth_basis="deltaG")
    >>> result_HHV = calculate_h2_metrics(0.020, 1.0, 1000, sth_basis="HHV")
    >>> print(f"HHV/deltaG ratio: {result_HHV.sth / result_dG.sth:.3f}")
    HHV/deltaG ratio: 1.205
    """
    # Input validation
    if j_op < 0:
        raise ValueError(f"Operating current density must be >= 0, got j_op={j_op} A/cm²")
    
    if A_cell <= 0:
        raise ValueError(f"Cell area must be > 0, got A_cell={A_cell} m²")
    
    if P_solar_in < 0:
        raise ValueError(f"Solar power must be >= 0, got P_solar_in={P_solar_in} W")
    
    if sth_basis not in ("deltaG", "HHV", "LHV"):
        raise ValueError(
            f"sth_basis must be 'deltaG', 'HHV', or 'LHV', got '{sth_basis}'"
        )

    # Warn when using a non-standard basis: PEC STH reporting standard is deltaG
    # (Chen et al. 2010). HHV/LHV are enthalpy-based and yield systematically
    # different (typically higher) values that are not directly comparable to
    # literature benchmarks. warnings.warn emits once per call site by default.
    if sth_basis != "deltaG":
        warnings.warn(
            f"sth_basis='{sth_basis}' is not the PEC STH reporting standard "
            f"(deltaG, Chen et al. 2010). Reported efficiencies will differ "
            f"from literature benchmarks by ~20% (HHV) or ~2% (LHV).",
            UserWarning,
            stacklevel=2,
        )
    
    # Handle near-zero current (numerical stability)
    if j_op < J_OP_MIN:
        return MetricsResult(
            n_dot_H2=0.0,
            m_dot_H2=0.0,
            P_H2=0.0,
            P_solar_in=P_solar_in,
            sth=0.0,
            sth_basis=sth_basis
        )
    
    # Calculate total current [A]
    # j_op [A/cm²] × A_cell [m²] × 1e4 [cm²/m²] = I [A]
    I_total = j_op * CM2_TO_M2 * A_cell
    
    # Molar production rate [mol/s]
    # Faraday's law: n_dot = I / (n_e · F)
    # For H₂: n_e = 2 electrons per molecule
    n_dot_H2 = I_total / (2.0 * FARADAY_CONSTANT)
    
    # Mass production rate [kg/h]
    # Convert mol/s → kg/h: multiply by M_H2 [kg/mol] × 3600 [s/h]
    m_dot_H2 = n_dot_H2 * M_H2 * 3600.0
    
    # Chemical power output [W]
    # Select energy-per-mol based on basis
    if sth_basis == "deltaG":
        energy_per_mol = DELTA_G_H2
    elif sth_basis == "HHV":
        energy_per_mol = HHV_H2
    else:  # "LHV"
        energy_per_mol = LHV_H2
    P_H2 = n_dot_H2 * energy_per_mol
    
    # Solar-to-hydrogen efficiency [-]
    if P_solar_in < P_SOLAR_MIN:
        # Avoid division by zero; no solar input → zero efficiency
        sth = 0.0
    else:
        sth = P_H2 / P_solar_in
    
    # Physical sanity check
    if sth > 1.0:
        warnings.warn(
            f"STH efficiency = {sth:.3f} > 1.0 is physically impossible. "
            f"This indicates an error in inputs or calculation. "
            f"(j_op={j_op:.6f} A/cm², A_cell={A_cell:.3f} m², "
            f"P_solar_in={P_solar_in:.1f} W, basis={sth_basis})",
            RuntimeWarning
        )
    
    return MetricsResult(
        n_dot_H2=n_dot_H2,
        m_dot_H2=m_dot_H2,
        P_H2=P_H2,
        P_solar_in=P_solar_in,
        sth=sth,
        sth_basis=sth_basis
    )
