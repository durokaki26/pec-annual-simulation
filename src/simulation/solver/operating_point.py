# src/simulation/solver/operating_point.py
"""
Operating point solver for PEC water splitting.

This module implements the root-finding algorithm to determine the operating
current density j_op where the voltage balance equation is satisfied:

    V_semi(j) = E_rev(T) + eta_HER(j,T) + eta_OER(j,T) + j*R_ohm(T)

Units
-----
- Current density j: A/cm²
- Voltages: V
- Temperature T: K

Algorithm
---------
Uses Brent's method (scipy.optimize.brentq) for robust root finding within
a bracketed interval [0, 1.2 * j_sc]. If no root exists, returns j_op = 0
with appropriate diagnostic flags.
"""

from dataclasses import dataclass
from typing import Set, Optional, Literal
import numpy as np
from scipy.optimize import brentq

from simulation.core.interfaces import AbstractCell
from simulation.kinetics.butler_volmer import ButlerVolmerParams, eta_her, eta_oer
from simulation.ohmic.resistance import OhmicParams, delta_v_ohm
from simulation.thermo.reversible_potential import e_rev
from simulation.metrics.hydrogen_production import calculate_h2_metrics, MetricsResult


# Numerical thresholds
J_SC_MIN = 1e-9  # Minimum j_sc to attempt solving [A/cm²]
BRACKET_MARGIN = 1 - 1e-15  # Upper bracket as fraction of j_sc (stay below limit)


@dataclass(frozen=True)
class OperatingPointResult:
    """
    Result from operating point solver.
    
    Attributes
    ----------
    j_op : float
        Operating current density [A cm^-2]
    V_semi : float
        Photoabsorber voltage at j_op [V]
    E_rev : float
        Reversible potential for water splitting [V]
    eta_HER : float
        HER overpotential at j_op [V]
    eta_OER : float
        OER overpotential at j_op [V]
    delta_V_ohm : float
        Ohmic voltage drop at j_op [V]
    residual : float
        Voltage balance residual |F(j_op)| [V]
    flags : Set[str]
        Diagnostic flags (e.g., 'no_solution', 'low_irradiance')
    iterations : int
        Number of solver iterations used
    Q_cumulative : Optional[float]
        Cumulative charge density [A·h/cm²] (for degradation tracking)
    eta_degradation_offset : float
        Additional overpotential from degradation [V]
    F0 : Optional[float]
        Residual at j=0 (F(0)) [V]. Positive means semiconductor voltage exceeds losses.
    Fmax : Optional[float]
        Residual at j=j_bracket_max (F(j_max)) [V].
    j_bracket_max : Optional[float]
        Upper bracket current density used by solver [A/cm²].
    """
    j_op: float
    V_semi: float
    E_rev: float
    eta_HER: float
    eta_OER: float
    delta_V_ohm: float
    residual: float
    flags: Set[str]
    iterations: int
    Q_cumulative: Optional[float] = None
    eta_degradation_offset: float = 0.0
    F0: Optional[float] = None
    Fmax: Optional[float] = None
    j_bracket_max: Optional[float] = None

    def calculate_metrics(
        self,
        P_solar_in: float,
        A_cell: float = 1.0,
        sth_basis: Literal["deltaG", "HHV", "LHV"] = "deltaG"
    ) -> MetricsResult:
        """
        Calculate hydrogen production metrics for this operating point.

        Computes hydrogen production rate and solar-to-hydrogen efficiency
        based on the operating current density and incident solar power.

        Parameters
        ----------
        P_solar_in : float
            Incident solar power [W].
            Must be >= 0.
        A_cell : float, optional
            Active cell area [m²]. Default: 1.0
            Must be > 0.
        sth_basis : {"deltaG", "HHV", "LHV"}, optional
            Energy-per-mol basis for STH. Default: "deltaG"
            (Gibbs free energy; PEC STH reporting standard).

        Returns
        -------
        MetricsResult
            Dataclass with:
            - n_dot_H2: Molar production rate [mol/s]
            - m_dot_H2: Mass production rate [kg/h]
            - P_H2: Chemical power output [W]
            - P_solar_in: Input solar power [W]
            - sth: Solar-to-hydrogen efficiency [-]
            - sth_basis: Basis used ("deltaG", "HHV", or "LHV")

        Raises
        ------
        ValueError
            If P_solar_in < 0, A_cell <= 0, or sth_basis not in {"deltaG", "HHV", "LHV"}
            
        Notes
        -----
        This is a convenience method that wraps `calculate_h2_metrics()`.
        It ensures that metrics are always calculated consistently with
        the operating point.
        
        Examples
        --------
        >>> result = solve_operating_point(cell, T, her, oer, ohmic)
        >>> metrics = result.calculate_metrics(P_solar_in=1000, A_cell=1.0)
        >>> print(f"STH = {metrics.sth:.1%}")
        >>> print(f"H2 rate = {metrics.m_dot_H2:.4f} kg/h")
        """
        return calculate_h2_metrics(
            j_op=self.j_op,
            A_cell=A_cell,
            P_solar_in=P_solar_in,
            sth_basis=sth_basis
        )


def solve_operating_point(
    cell: AbstractCell,
    T: float,
    kinetics_her_params: ButlerVolmerParams,
    kinetics_oer_params: ButlerVolmerParams,
    ohmic_params: OhmicParams,
    tol_V: float = 1e-5,
    max_iter: int = 1000,
    eta_degradation_offset: float = 0.0,
    Q_cumulative: Optional[float] = None,
) -> OperatingPointResult:
    """
    Find operating current density where voltage balance equation holds.
    
    Solves the equation:
        F(j) = V_semi(j) - [E_rev(T) + eta_HER(j,T) + eta_OER(j,T) + eta_degradation + j*R_ohm(T)] = 0
    
    The cell must have operating conditions already set via cell.update_conditions(T, G, AM)
    before calling this function.
    
    Parameters
    ----------
    cell : AbstractCell
        Photoabsorber cell with conditions already set
    T : float
        Temperature [K]. Must be in range [200, 400] K.
    kinetics_her_params : ButlerVolmerParams
        HER kinetic parameters
    kinetics_oer_params : ButlerVolmerParams
        OER kinetic parameters
    ohmic_params : OhmicParams
        Ohmic resistance parameters
    tol_V : float, optional
        Voltage residual tolerance [V]. Default: 1e-6
    max_iter : int, optional
        Maximum solver iterations. Default: 100
    eta_degradation_offset : float, optional
        Additional overpotential from catalyst degradation [V]. Default: 0.0
        Added once to the total electrochemical losses (not split between HER/OER).
        Represents cumulative loss of catalyst activity. Set by DegradationTracker.
    Q_cumulative : float, optional
        Cumulative charge density [A·h/cm²] for result tracking. Default: None
        
    Returns
    -------
    OperatingPointResult
        Operating point solution with voltage breakdown and diagnostic flags
        
    Notes
    -----
    Flags:
        - 'low_irradiance': j_sc < 1e-9 A/cm², solver skipped
                - 'no_solution': No root exists in bracket (diagnostic umbrella flag)
                - 'no_solution_over_voltage': F(0) > 0 and F(j_max) > 0 (semiconductor voltage too high across bracket)
                - 'no_solution_under_voltage': F(0) < 0 and F(j_max) < 0 (semiconductor voltage too low across bracket)
        - 'solver_tolerance_exceeded': Convergence not achieved within max_iter
        - 'residual_evaluation_failed': Critical error evaluating voltage balance
          (indicates invalid parameters or software bug)
        
    The solver uses Brent's method which combines bisection, secant, and inverse
    quadratic interpolation for robust convergence without derivatives.
    
    Examples
    --------
    >>> from simulation.semiconductor import SingleJunctionCell
    >>> cell = SingleJunctionCell(params, Eg=1.8)
    >>> cell.update_conditions(T=298.15, G=1000.0, AM=1.5)
    >>> result = solve_operating_point(cell, 298.15, her_params, oer_params, ohmic_params)
    >>> print(f"j_op = {result.j_op:.4f} A/cm²")
    >>> print(f"STH potential: {result.V_semi:.3f} V vs {result.E_rev + result.eta_HER + result.eta_OER + result.delta_V_ohm:.3f} V")
    """
    # Input validation
    if not (200.0 <= T <= 400.0):
        raise ValueError(f"Temperature T={T:.2f} K is outside valid range [200, 400] K")
    
    flags: Set[str] = set()
    
    # Get short-circuit current from cell
    j_sc = cell.jsc()
    
    # Low-irradiance shortcut
    if j_sc < J_SC_MIN:
        flags.add("low_irradiance")
        E_rev_val = e_rev(T)
        # Residual at j=0 (diagnostic only)
        F0_val = cell.voc() - E_rev_val
        return OperatingPointResult(
            j_op=0.0,
            V_semi=cell.voc(),  # Voc even though j=0 (open circuit)
            E_rev=E_rev_val,
            eta_HER=0.0,
            eta_OER=0.0,
            delta_V_ohm=0.0,
            residual=0.0,
            flags=flags,
            iterations=0,
            Q_cumulative=Q_cumulative,
            eta_degradation_offset=eta_degradation_offset,
            F0=F0_val,
            Fmax=None,
            j_bracket_max=None,
        )
    
    # Compute reversible potential (temperature-dependent)
    E_rev_val = e_rev(T)
    
    # Define residual function: F(j) = V_semi(j) - [E_rev + losses + degradation]
    def residual(j: float) -> float:
        """Voltage balance residual."""
        V_cell = cell.voltage(j)
        eta_h = eta_her(j, T, kinetics_her_params)
        eta_o = eta_oer(j, T, kinetics_oer_params)
        dV_ohm = delta_v_ohm(j, T, ohmic_params)
        # Degradation offset added once to total electrochemical losses
        return V_cell - (E_rev_val + eta_h + eta_o + eta_degradation_offset + dV_ohm)
    
    # Bracket: [0, j_sc - epsilon]
    # Must stay strictly below j_sc to avoid v_semi() raising ValueError
    j_min = 0.0
    j_max = BRACKET_MARGIN * j_sc  # e.g., 0.999 * j_sc
    
    # Check for solution existence
    try:
        F_min = residual(j_min)
        F_max = residual(j_max)
    except Exception as e:
        # Critical: residual evaluation failed (likely a bug or invalid input)
        # This should NOT happen in normal operation
        flags.add("residual_evaluation_failed")
        import warnings
        warnings.warn(
            f"Residual evaluation failed at bracket endpoints: {e}. "
            f"This indicates invalid parameters or a software bug.",
            RuntimeWarning
        )
        return OperatingPointResult(
            j_op=0.0,
            V_semi=cell.voc(),
            E_rev=E_rev_val,
            eta_HER=0.0,
            eta_OER=0.0,
            delta_V_ohm=0.0,
            residual=np.nan,  # NaN signals evaluation failure
            flags=flags,
            iterations=0,
            Q_cumulative=Q_cumulative,
            eta_degradation_offset=eta_degradation_offset,
            F0=None,
            Fmax=None,
            j_bracket_max=j_max,
        )
    
    # No root if same sign at both ends
    if F_min * F_max > 0:
        flags.add("no_solution")
        
        # Check for OVER-VOLTAGE case:
        # V_semi > V_load everywhere in bracket -> Cell is current-limited.
        # It wants to push MORE current than j_max.
        # Physics: Return j_max (essentially j_sc).
        if (F_min > 0.0) and (F_max > 0.0):
            flags.add("no_solution_over_voltage")
            # Recalculate voltages at j_max precise
            j_op = j_max
            V_semi_val = cell.voltage(j_op)
            eta_h = eta_her(j_op, T, kinetics_her_params)
            eta_o = eta_oer(j_op, T, kinetics_oer_params)
            dV_ohm = delta_v_ohm(j_op, T, ohmic_params)
            
            return OperatingPointResult(
                j_op=j_op,
                V_semi=V_semi_val,
                E_rev=E_rev_val,
                eta_HER=eta_h,
                eta_OER=eta_o,
                delta_V_ohm=dV_ohm,
                residual=abs(F_max),
                flags=flags,
                iterations=0,
                Q_cumulative=Q_cumulative,
                eta_degradation_offset=eta_degradation_offset,
                F0=F_min,
                Fmax=F_max,
                j_bracket_max=j_max,
            )
            
        # Check for UNDER-VOLTAGE case:
        # V_semi < V_load everywhere in bracket -> Cell is voltage-limited.
        # Even at open circuit, voltage is insufficient.
        # Physics: Return 0 current.
        elif (F_min < 0.0) and (F_max < 0.0):
            flags.add("no_solution_under_voltage")
            return OperatingPointResult(
                j_op=0.0,
                V_semi=cell.voc(),
                E_rev=E_rev_val,
                eta_HER=0.0,
                eta_OER=0.0,
                delta_V_ohm=0.0,
                residual=abs(F_min),
                flags=flags,
                iterations=0,
                Q_cumulative=Q_cumulative,
                eta_degradation_offset=eta_degradation_offset,
                F0=F_min,
                Fmax=F_max,
                j_bracket_max=j_max,
            )
            
        # Fallback (should not be reachable given sign check)
        return OperatingPointResult(
            j_op=0.0,
            V_semi=cell.voc(),
            E_rev=E_rev_val,
            eta_HER=0.0,
            eta_OER=0.0,
            delta_V_ohm=0.0,
            residual=abs(F_min),
            flags=flags,
            iterations=0,
            Q_cumulative=Q_cumulative,
            eta_degradation_offset=eta_degradation_offset,
            F0=F_min,
            Fmax=F_max,
            j_bracket_max=j_max,
        )
    
    # Solve using Brent's method
    try:
        j_op, solve_info = brentq(
            residual,
            j_min,
            j_max,
            xtol=1e-12,        # Very tight x-tolerance
            rtol=1e-12,        # Very tight relative tolerance
            maxiter=max_iter,
            full_output=True,
            disp=False
        )
        iterations = solve_info.iterations
        
    except ValueError as e:
        # Should not happen after sign check, but be defensive
        flags.add("no_solution")
        return OperatingPointResult(
            j_op=0.0,
            V_semi=cell.voc(),
            E_rev=E_rev_val,
            eta_HER=0.0,
            eta_OER=0.0,
            delta_V_ohm=0.0,
            residual=abs(F_min),
            flags=flags,
            iterations=0,
            Q_cumulative=Q_cumulative,
            eta_degradation_offset=eta_degradation_offset,
            F0=F_min,
            Fmax=F_max,
            j_bracket_max=j_max,
        )
    
    # Evaluate all voltage terms at solution
    # Note: eta_degradation_offset is stored separately, not added to kinetic overpotentials
    # "Smoothing Trick": Use V_load side of equation for V_semi to avoid numerical noise
    # in steep region of IV curve. V_op = E_rev + losses is physically stable.
    eta_HER_op = eta_her(j_op, T, kinetics_her_params)
    eta_OER_op = eta_oer(j_op, T, kinetics_oer_params)
    delta_V_ohm_op = delta_v_ohm(j_op, T, ohmic_params)
    
    # Calculate cell voltage from load balance (smoother)
    V_semi_op = E_rev_val + eta_HER_op + eta_OER_op + delta_V_ohm_op + eta_degradation_offset
    
    residual_val = abs(residual(j_op))
    
    # Check convergence
    if residual_val > tol_V:
        flags.add("solver_tolerance_exceeded")
    
    return OperatingPointResult(
        j_op=j_op,
        V_semi=V_semi_op,
        E_rev=E_rev_val,
        eta_HER=eta_HER_op,
        eta_OER=eta_OER_op,
        delta_V_ohm=delta_V_ohm_op,
        residual=residual_val,
        flags=flags,
        iterations=iterations,
        Q_cumulative=Q_cumulative,
        eta_degradation_offset=eta_degradation_offset,
        F0=F_min,
        Fmax=F_max,
        j_bracket_max=j_max,
    )
