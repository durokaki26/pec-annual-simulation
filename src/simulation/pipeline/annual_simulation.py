# src/simulation/pipeline/annual_simulation.py
"""
Annual PEC water-splitting simulation orchestration.

This module orchestrates a full year simulation (8760/8784 hours) by calling
all core modules in sequence for each timestep:

    Weather → Solar → Semiconductor → Kinetics → Ohmic → Thermo → Solver → Metrics

The pipeline is I/O-free and returns comprehensive results including:
- Hourly timeseries with ALL intermediate values (j_ph, V_semi, overpotentials, etc.)
- Annual totals (hydrogen yield, average STH)
- Diagnostic information (flags, solver statistics)

Design Principles
-----------------
1. Pure function: no file I/O, no network calls
2. Returns DataFrames with all intermediate values for analysis
3. Handles edge cases (night, low irradiance) gracefully via flags
4. Provides detailed diagnostics for validation

Typical Usage
-------------
```python
# Fetch weather data
from simulation.weather import PVGISWeatherSource
weather_source = PVGISWeatherSource()
weather_ts = weather_source.fetch(site, year=2023, geometry=geometry)
weather_df = weather_ts.to_dataframe()

# Load configuration
config = SimulationConfig.from_yaml("config/baseline.yaml")

# Run annual simulation
results = run_annual_simulation(
    weather_data=weather_df,
    cell=config.cell,
    kinetics_her=config.kinetics.her,
    kinetics_oer=config.kinetics.oer,
    ohmic_params=config.ohmic,
    A_cell=config.settings.cell_area,
    sth_basis=config.settings.sth_basis,
    k_temp=config.temperature_model.k_temp
)

# Analyze results
print(f"Annual H2: {results.annual_h2_kg:.1f} kg")
results.hourly.to_csv("hourly_results.csv")
```
"""

from dataclasses import dataclass
from typing import Literal, Optional
import warnings

import pandas as pd
import numpy as np

from simulation.core.interfaces import AbstractCell
from simulation.kinetics.butler_volmer import ButlerVolmerParams
from simulation.ohmic.resistance import OhmicParams
from simulation.solver.operating_point import solve_operating_point
from simulation.metrics.hydrogen_production import calculate_h2_metrics
from simulation.metrics.temperature_models import compute_cell_temperature
from simulation.thermo.reversible_potential import e_rev
from simulation.degradation import DegradationTracker


@dataclass(frozen=True)
class AnnualResults:
    """
    Complete results from an annual PEC simulation.
    
    Attributes
    ----------
    hourly : pd.DataFrame
        Hourly timeseries with index = DatetimeIndex (UTC, freq='H').
        Columns include:
        
        **Inputs:**
        - T_amb [K]: Ambient temperature
        - G_poa [W/m²]: Plane-of-array irradiance
        - dni, dhi, ghi [W/m²]: Irradiance components
        - airmass [-]: Optical air mass
        
        **Cell Conditions:**
        - T_cell [K]: Cell operating temperature
        
        **Semiconductor:**
        - j_ph [A/cm²]: Photocurrent density (= j_sc)
        - V_oc [V]: Open-circuit voltage (if available)
        
        **Solver:**
        - j_op [A/cm²]: Operating current density
        - V_semi [V]: Semiconductor voltage
        
        **Kinetics:**
        - eta_her [V]: HER overpotential
        - eta_oer [V]: OER overpotential
        
        **Ohmic:**
        - delta_v_ohm [V]: Ohmic voltage drop
        
        **Thermo:**
        - e_rev [V]: Reversible cell potential
        
        **Metrics:**
        - n_dot_H2 [mol/s]: Molar H2 production rate
        - m_dot_H2 [kg/h]: Mass H2 production rate
        - P_H2 [W]: Chemical power output
        - P_solar_in [W]: Incident solar power
        - sth [-]: Solar-to-hydrogen efficiency
        
        **Flags:**
        - low_irradiance: True if G_poa < threshold
        - no_solution: True if solver found no solution
        - solver_tolerance_exceeded: True if |residual| > tol
        - clamped_tafel: True if Tafel clamping applied
        - residual_evaluation_failed: True if F(j) evaluation failed
        
    annual_h2_mol : float
        Total annual hydrogen production [mol]
    annual_h2_kg : float
        Total annual hydrogen production [kg]
    avg_sth : float
        Annual average STH efficiency [-]
    capacity_factor : float
        Ratio of actual to theoretical max production [-]
    total_solar_energy : float
        Total incident solar energy [kWh]
    total_h2_energy : float
        Total hydrogen chemical energy [kWh]
    n_hours : int
        Number of timesteps (8760 or 8784)
    n_low_irradiance : int
        Number of hours flagged as low irradiance
    n_no_solution : int
        Number of hours where solver found no solution
    n_tolerance_exceeded : int
        Number of hours where solver tolerance was exceeded
    sth_basis : str
        Energy-per-mol basis used ("deltaG", "HHV", or "LHV")
    """
    hourly: pd.DataFrame
    annual_h2_mol: float
    annual_h2_kg: float
    avg_sth: float
    capacity_factor: float
    total_solar_energy: float
    total_h2_energy: float
    n_hours: int
    n_low_irradiance: int
    n_no_solution: int
    n_tolerance_exceeded: int
    sth_basis: Literal["deltaG", "HHV", "LHV"]


def run_annual_simulation(
    weather_data: pd.DataFrame,
    cell: AbstractCell,
    kinetics_her: ButlerVolmerParams,
    kinetics_oer: ButlerVolmerParams,
    ohmic_params: OhmicParams,
    A_cell: float = 1.0,
    sth_basis: Literal["deltaG", "HHV", "LHV"] = "deltaG",
    k_temp: float = 0.01,
    degradation: Optional[DegradationTracker] = None
) -> AnnualResults:
    """
    Run a complete annual PEC water-splitting simulation.
    
    Orchestrates all modules (weather → solar → semiconductor → kinetics → 
    ohmic → thermo → solver → metrics) for each hour of the year and returns
    comprehensive results including all intermediate values.
    
    Parameters
    ----------
    weather_data : pd.DataFrame
        Hourly weather data with DatetimeIndex (UTC, freq='H').
        Expected to come from WeatherTimeseries.to_dataframe().
        
        Required columns:
        - T_amb [K]: Ambient temperature
        - poa_global [W/m²]: Plane-of-array irradiance
        - airmass [-]: Optical air mass
        
        Optional columns:
        - dni, dhi, ghi [W/m²]: Irradiance components
        - solar_elevation, solar_azimuth [°]: Solar position
        - night, input_missing [bool]: Data quality flags
        
    cell : AbstractCell
        PEC cell model (SingleJunctionCell, TandemCell, etc.).
        Must implement AbstractCell interface:
        - update_conditions(T, G, AM): Update cell state
        - jsc(): Get photocurrent at current conditions
        - voltage(j): Get cell voltage at current density
        
    kinetics_her : ButlerVolmerParams
        Hydrogen evolution reaction (HER) kinetics parameters.
        Includes exchange current density, charge transfer coefficient, etc.
        
    kinetics_oer : ButlerVolmerParams
        Oxygen evolution reaction (OER) kinetics parameters.
        Includes exchange current density, charge transfer coefficient, etc.
        
    ohmic_params : OhmicParams
        Ohmic resistance parameters (R_series, etc.).
        
    A_cell : float, optional
        Active cell area [m²]. Default: 1.0 m².
        
    sth_basis : {"deltaG", "HHV", "LHV"}, optional
        Energy-per-mol basis for STH calculation. Default: "deltaG"
        (Gibbs free energy; PEC STH reporting standard).
        
    k_temp : float, optional
        Thermal resistance coefficient [K/(W/m²)]. Default: 0.01.
        Controls cell heating: T_cell = T_amb + k_temp * G_poa.
        Set to 0 for ambient approximation (T_cell = T_amb).
    
    degradation : DegradationTracker, optional
        Degradation tracker for multi-year simulations.
        If provided, catalyst degradation is tracked and applied each hour.
        The tracker maintains Q_cumulative state, enabling:
        - Multi-year simulations (Q persists across years)
        - Scenario comparison (different k_deg produce different results)
        - Checkpointing (state_dict can be saved/loaded)
        Default: None (no degradation, backward compatible).
        
    Returns
    -------
    AnnualResults
        Complete simulation results including:
        - hourly: DataFrame with all intermediate values
        - annual_h2_kg: Total hydrogen production
        - avg_sth: Annual average efficiency
        - Diagnostic statistics
        
    Raises
    ------
    ValueError
        If weather_data is missing required columns or has wrong index type.
        If A_cell <= 0 or sth_basis not in {"deltaG", "HHV", "LHV"}.
        
    Notes
    -----
    **Pipeline sequence:**
    
    For each hour:
    1. Extract weather: T_amb, G_poa, dni, dhi, airmass
    2. Compute cell temperature: T_cell = T_amb + k_temp * G_poa
    3. Update cell conditions: cell.update_conditions(T_cell, G_poa, airmass)
       (Cell handles spectral correction internally based on its bandgap)
    4. Get photocurrent: j_ph = cell.jsc()
    5. Solve operating point: j_op, V_semi, overpotentials
    6. Compute metrics: H2 production, STH efficiency
    7. Collect flags: low_irradiance, no_solution, etc.
    
    **Edge cases:**
    - Night (G_poa ≈ 0): j_ph = 0, j_op = 0, low_irradiance flag set
    - No solution: j_op = 0, no_solution flag set
    - Missing data: Skipped with warning, NaN in results
    
    **Performance:**
    For 8760 hours, typical runtime ~1-5 seconds depending on solver calls.
    
    Examples
    --------
    >>> # Fetch weather data (produces standardized DataFrame)
    >>> from simulation.weather import PVGISWeatherSource
    >>> weather_source = PVGISWeatherSource()
    >>> weather_ts = weather_source.fetch(site, year=2023, geometry=geometry)
    >>> weather_df = weather_ts.to_dataframe()
    >>> 
    >>> # Configure cell
    >>> cell = TandemCell(
    ...     j_sc_ref_top=0.018,
    ...     j_sc_ref_bot=0.020,
    ...     V_oc_ref=1.8,
    ...     G_ref=1000.0,
    ...     T_ref=298.15
    ... )
    >>> 
    >>> # Run simulation
    >>> results = run_annual_simulation(
    ...     weather_data=weather_df,
    ...     cell=cell,
    ...     kinetics_her=ButlerVolmerParams(j0=1e-6, alpha=0.5, n_e=2),
    ...     kinetics_oer=ButlerVolmerParams(j0=1e-9, alpha=0.5, n_e=4),
    ...     ohmic_params=OhmicParams(R_series=0.5),
    ...     A_cell=1.0,
    ...     sth_basis="HHV"
    ... )
    >>> 
    >>> print(f"Annual H2: {results.annual_h2_kg:.1f} kg")
    >>> print(f"Average STH: {results.avg_sth:.1%}")
    >>> results.hourly.to_csv("hourly_results.csv")
    """
    # ========================================================================
    # 1. INPUT VALIDATION
    # ========================================================================
    
    if not isinstance(weather_data.index, pd.DatetimeIndex):
        raise ValueError("weather_data must have a DatetimeIndex")
    
    if A_cell <= 0:
        raise ValueError(f"Cell area must be > 0, got A_cell={A_cell} m²")
    
    if sth_basis not in ("deltaG", "HHV", "LHV"):
        raise ValueError(
            f"sth_basis must be 'deltaG', 'HHV', or 'LHV', got '{sth_basis}'"
        )
    
    # Check required columns
    # WeatherTimeseries.to_dataframe() provides these columns
    required_cols = ["T_amb", "poa_global", "airmass"]
    missing = [col for col in required_cols if col not in weather_data.columns]
    if missing:
        raise ValueError(
            f"weather_data missing required columns: {missing}. "
            f"Expected DataFrame from WeatherTimeseries.to_dataframe()"
        )
    
    # Work with a copy
    weather = weather_data.copy()
    
    # ========================================================================
    # 2. INITIALIZE RESULT STORAGE
    # ========================================================================
    
    n_hours = len(weather)
    
    # Pre-allocate arrays for results
    results_dict = {
        # Inputs
        "T_amb": np.zeros(n_hours),
        "G_poa": np.zeros(n_hours),
        "dni": np.zeros(n_hours),
        "dhi": np.zeros(n_hours),
        "airmass": np.zeros(n_hours),
        
        # Cell conditions
        "T_cell": np.zeros(n_hours),
        
        # Semiconductor
        "j_ph": np.zeros(n_hours),
        
        # Solver
        "j_op": np.zeros(n_hours),
        "V_semi": np.zeros(n_hours),
        
        # Kinetics
        "eta_her": np.zeros(n_hours),
        "eta_oer": np.zeros(n_hours),
        
        # Ohmic
        "delta_v_ohm": np.zeros(n_hours),
        
        # Thermo
        "e_rev": np.zeros(n_hours),
        
        # Metrics
        "n_dot_H2": np.zeros(n_hours),
        "m_dot_H2": np.zeros(n_hours),
        "P_H2": np.zeros(n_hours),
        "P_solar_in": np.zeros(n_hours),
        "sth": np.zeros(n_hours),
        
        # Flags
        "low_irradiance": np.zeros(n_hours, dtype=bool),
        "no_solution": np.zeros(n_hours, dtype=bool),
        "solver_tolerance_exceeded": np.zeros(n_hours, dtype=bool),
        "clamped_tafel": np.zeros(n_hours, dtype=bool),
        "residual_evaluation_failed": np.zeros(n_hours, dtype=bool),
    }
    
    # Degradation tracking (if enabled)
    if degradation is not None:
        results_dict["eta_degradation"] = np.zeros(n_hours)
        results_dict["Q_cumulative"] = np.zeros(n_hours)
    
    # ========================================================================
    # 3. HOURLY SIMULATION LOOP
    # ========================================================================
    
    for i, (timestamp, row) in enumerate(weather.iterrows()):
        # --------------------------------------------------------------------
        # 3.1 Extract inputs
        # --------------------------------------------------------------------
        # T_amb is already in Kelvin (from WeatherTimeseries)
        T_amb = row["T_amb"]
        G_poa = row["poa_global"]
        
        # Optional components (default to 0 if missing)
        dni = row.get("dni", 0.0)
        dhi = row.get("dhi", 0.0)
        
        # Airmass is required (validated above)
        airmass = row["airmass"]
        
        # Store inputs
        results_dict["T_amb"][i] = T_amb
        results_dict["G_poa"][i] = G_poa
        results_dict["dni"][i] = dni
        results_dict["dhi"][i] = dhi
        results_dict["airmass"][i] = airmass
        
        # --------------------------------------------------------------------
        # 3.2 Cell temperature model
        # --------------------------------------------------------------------
        T_cell = compute_cell_temperature(
            T_amb=np.array([T_amb]),
            G_poa=np.array([G_poa]),
            k_temp=k_temp
        )[0]
        
        results_dict["T_cell"][i] = T_cell
        
        # --------------------------------------------------------------------
        # 3.3 Update cell conditions and get photocurrent
        # --------------------------------------------------------------------
        # Cell handles spectral correction internally based on its bandgap(s)
        cell.update_conditions(T=T_cell, G=G_poa, AM=airmass)
        j_ph = cell.jsc()  # Short-circuit current = photocurrent
        results_dict["j_ph"][i] = j_ph
        
        # --------------------------------------------------------------------
        # 3.4 Degradation effect (calculate offset for this hour)
        # --------------------------------------------------------------------
        if degradation is not None:
            eta_degradation = degradation.calculate_offset()
        else:
            eta_degradation = 0.0
        
        # Store degradation in results (if enabled)
        if degradation is not None:
            results_dict["eta_degradation"][i] = eta_degradation
            results_dict["Q_cumulative"][i] = degradation.Q_cumulative
        
        # --------------------------------------------------------------------
        # 3.5 Solve operating point (WITH degradation if enabled)
        # --------------------------------------------------------------------
        solver_result = solve_operating_point(
            cell=cell,
            T=T_cell,
            kinetics_her_params=kinetics_her,
            kinetics_oer_params=kinetics_oer,
            ohmic_params=ohmic_params,
            eta_degradation_offset=eta_degradation  # ← Degradation offset
        )
        
        results_dict["j_op"][i] = solver_result.j_op
        results_dict["V_semi"][i] = solver_result.V_semi
        results_dict["eta_her"][i] = solver_result.eta_HER
        results_dict["eta_oer"][i] = solver_result.eta_OER
        results_dict["delta_v_ohm"][i] = solver_result.delta_V_ohm
        
        # -------- -------------------------------------------------------
        # 3.5b Update degradation state for next hour
        # ────────────────────────────────────────────────────────────────
        if degradation is not None:
            degradation.update(
                j_op=solver_result.j_op,
                dt=1.0,  # 1 hour
                T=T_cell
            )
        results_dict["e_rev"][i] = solver_result.E_rev
        
        # Extract flags from Set[str]
        results_dict["low_irradiance"][i] = "low_irradiance" in solver_result.flags
        results_dict["no_solution"][i] = "no_solution" in solver_result.flags
        results_dict["solver_tolerance_exceeded"][i] = "solver_tolerance_exceeded" in solver_result.flags
        results_dict["clamped_tafel"][i] = "clamped_tafel" in solver_result.flags
        results_dict["residual_evaluation_failed"][i] = "residual_evaluation_failed" in solver_result.flags
        
        # --------------------------------------------------------------------
        # 3.6 Hydrogen production metrics
        # --------------------------------------------------------------------
        P_solar_in = G_poa * A_cell
        
        metrics_result = solver_result.calculate_metrics(
            P_solar_in=P_solar_in,
            A_cell=A_cell,
            sth_basis=sth_basis
        )
        
        results_dict["n_dot_H2"][i] = metrics_result.n_dot_H2
        results_dict["m_dot_H2"][i] = metrics_result.m_dot_H2
        results_dict["P_H2"][i] = metrics_result.P_H2
        results_dict["P_solar_in"][i] = P_solar_in
        results_dict["sth"][i] = metrics_result.sth
    
    # ========================================================================
    # 4. CREATE HOURLY DATAFRAME
    # ========================================================================
    
    hourly_df = pd.DataFrame(results_dict, index=weather.index)
    
    # ========================================================================
    # 5. COMPUTE ANNUAL TOTALS
    # ========================================================================
    
    # Total H2 production [mol]
    # Integrate: n_dot_H2 [mol/s] × 3600 [s/h] for each hour
    annual_h2_mol = (hourly_df["n_dot_H2"] * 3600.0).sum()
    
    # Convert to kg
    from simulation.metrics.hydrogen_production import M_H2
    annual_h2_kg = annual_h2_mol * M_H2
    
    # Average STH (weighted by solar energy)
    total_solar_energy = hourly_df["P_solar_in"].sum() / 1000.0  # kWh
    total_h2_energy = hourly_df["P_H2"].sum() / 1000.0  # kWh
    
    if total_solar_energy > 0:
        avg_sth = total_h2_energy / total_solar_energy
    else:
        avg_sth = 0.0
    
    # Capacity factor (actual vs theoretical max)
    # Theoretical max: assume 100% STH at 1000 W/m² for all daylight hours
    # Simple estimate: fraction of hours with production
    hours_with_production = (hourly_df["j_op"] > 1e-6).sum()
    capacity_factor = hours_with_production / n_hours if n_hours > 0 else 0.0
    
    # Count diagnostics
    n_low_irradiance = hourly_df["low_irradiance"].sum()
    n_no_solution = hourly_df["no_solution"].sum()
    n_tolerance_exceeded = hourly_df["solver_tolerance_exceeded"].sum()
    
    # ========================================================================
    # 6. RETURN RESULTS
    # ========================================================================
    
    return AnnualResults(
        hourly=hourly_df,
        annual_h2_mol=annual_h2_mol,
        annual_h2_kg=annual_h2_kg,
        avg_sth=avg_sth,
        capacity_factor=capacity_factor,
        total_solar_energy=total_solar_energy,
        total_h2_energy=total_h2_energy,
        n_hours=n_hours,
        n_low_irradiance=int(n_low_irradiance),
        n_no_solution=int(n_no_solution),
        n_tolerance_exceeded=int(n_tolerance_exceeded),
        sth_basis=sth_basis
    )
