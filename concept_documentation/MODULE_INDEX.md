# Module Index — Quick Lookup

A concise reference for finding the right module for any task.

## Core Infrastructure

| Module           | File                 | Purpose                                                              |
| ---------------- | -------------------- | -------------------------------------------------------------------- |
| **Protocols**    | `core/interfaces.py` | Protocol definitions: `AbstractCell`, `SiteLike`, `GeometryLike`     |
| **Constants**    | `core/constants.py`  | Physical constants (k_B, q, h, c), unit conversions                  |
| **Numerics**     | `core/numerics.py`   | Numerical utilities (trapezoidal integration weights, photon energy) |
| **Base Classes** | `core/base.py`       | Abstract base classes (not actively used, prefer Protocols)          |

## Configuration System

| Module             | File                          | Purpose                                                                   |
| ------------------ | ----------------------------- | ------------------------------------------------------------------------- |
| **Config Loading** | `config/simulation_config.py` | Pydantic models: `SimulationConfig`, `SiteConfig`, `CellDefinition`, etc. |

## Weather & Environmental Data

| Module          | File                   | Purpose                                                             |
| --------------- | ---------------------- | ------------------------------------------------------------------- |
| **Weather API** | `weather/pvgis_api.py` | PVGIS data fetching, `WeatherTimeseries` dataclass, POA calculation |

## Solar Radiation & Spectra

| Module                  | File                           | Purpose                                                                    |
| ----------------------- | ------------------------------ | -------------------------------------------------------------------------- |
| **Spectrum Model**      | `solar/spectrl2_model.py`      | SPECTRL2 clear-sky spectrum, `AtmosParams` dataclass                       |
| **Spectral Correction** | `solar/spectral_correction.py` | Air mass correction functions (M_spec), bandgap-dependent spectral factors |

## Semiconductor / Photoabsorber

| Module                   | File                                    | Purpose                                                                        |
| ------------------------ | --------------------------------------- | ------------------------------------------------------------------------------ |
| **Single Junction**      | `semiconductor/single_junction.py`      | Low-level single-junction functions (j_ph, V_oc, v_semi)                       |
| **Single Junction Cell** | `semiconductor/single_junction_cell.py` | `SingleJunctionCell` class implementing `AbstractCell`                         |
| **Tandem Cell**          | `semiconductor/tandem_cell.py`          | `TandemCell` class (series-connected two-junction) implementing `AbstractCell` |

## Electrochemistry

| Module             | File                             | Purpose                                                            |
| ------------------ | -------------------------------- | ------------------------------------------------------------------ |
| **Kinetics**       | `kinetics/butler_volmer.py`      | Butler-Volmer equations, `eta_her()`, `eta_oer()`, Arrhenius i₀(T) |
| **Ohmic Losses**   | `ohmic/resistance.py`            | Areal resistance R(T), ΔV_ohm calculation, `OhmicParams`           |
| **Thermodynamics** | `thermo/reversible_potential.py` | Reversible potential E_rev(T) for water splitting                  |

## Degradation

| Module                | File             | Purpose                                                                             |
| --------------------- | ---------------- | ----------------------------------------------------------------------------------- |
| **Degradation Model** | `degradation.py` | Catalyst degradation model, `DegradationTracker` (`calculate_offset()`, `update()`) |

**Note:** `DegradationExtrapolator` (lifetime estimation) moved to `analysis/utils/` — it's a post-processing tool, not core simulation.

## Solver & Operating Point

| Module     | File                        | Purpose                                                                                                                     |
| ---------- | --------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| **Solver** | `solver/operating_point.py` | `solve_operating_point()` — finds j_op via Brent's method, returns `OperatingPointResult` with `calculate_metrics()` method |

## Metrics & Aggregation

| Module                 | File                             | Purpose                                                                                  |
| ---------------------- | -------------------------------- | ---------------------------------------------------------------------------------------- |
| **Hydrogen Metrics**   | `metrics/hydrogen_production.py` | Faraday calculation, STH, power metrics, `MetricsResult` dataclass                       |
| **Temperature Models** | `metrics/temperature_models.py`  | `compute_cell_temperature()` — Linear irradiance model: T_cell = T_amb + k_temp \* G_poa |

## Pipeline & Orchestration

| Module                | File                            | Purpose                                                               |
| --------------------- | ------------------------------- | --------------------------------------------------------------------- |
| **Annual Simulation** | `pipeline/annual_simulation.py` | `run_annual_simulation()` — main entry point, returns `AnnualResults` |

## I/O (Currently Minimal)

| Module           | File  | Purpose                                               |
| ---------------- | ----- | ----------------------------------------------------- |
| **IO Utilities** | `io/` | Reserved for future CSV/HDF5 export (currently empty) |

---

## Quick Task Guide

**Task** → **Module to Use**

| What I want to do              | Where to look                                                                             |
| ------------------------------ | ----------------------------------------------------------------------------------------- |
| Load configuration from YAML   | `config/simulation_config.py` → `SimulationConfig.from_yaml()`                            |
| Get weather data for a site    | `weather/pvgis_api.py` → `PVGISWeatherSource`                                             |
| Compute solar spectrum         | `solar/spectrl2_model.py` → `SPECTRL2SpectrumModel`                                       |
| Apply spectral correction      | `solar/spectral_correction.py` → `create_Mspec_function()`                                |
| Create a custom cell model     | Implement `core/interfaces.py` → `AbstractCell` protocol                                  |
| Use existing single junction   | `semiconductor/single_junction_cell.py` → `SingleJunctionCell`                            |
| Use tandem cell                | `semiconductor/tandem_cell.py` → `TandemCell`                                             |
| Compute HER/OER overpotentials | `kinetics/butler_volmer.py` → `eta_her()`, `eta_oer()`                                    |
| Solve operating point          | `solver/operating_point.py` → `solve_operating_point()`, returns `OperatingPointResult`   |
| Calculate H₂ metrics for hour  | `OperatingPointResult.calculate_metrics()` — convenience method                           |
| Calculate H₂ yield and STH     | `metrics/hydrogen_production.py` → functions or via `AnnualResults`                       |
| Calculate ohmic losses         | `ohmic/resistance.py` → `delta_v_ohm()`                                                   |
| Estimate lifetime (t_80)       | `analysis/utils/degradation_extrapolation.py` → `DegradationExtrapolator` (utility)       |
| Get reversible potential       | `thermo/reversible_potential.py` → `e_rev()`                                              |
| Calculate degradation offset   | `degradation.py` → `DegradationTracker.calculate_offset()`, `DegradationTracker.update()` |
| Solve for operating point      | `solver/operating_point.py` → `solve_operating_point()`                                   |
| Estimate lifetime (t_80)       | `analysis/utils/degradation_extrapolation.py` → `DegradationExtrapolator` (utility)       |
| Run full annual simulation     | `pipeline/annual_simulation.py` → `run_annual_simulation()`                               |
| Physical constants             | `core/constants.py`                                                                       |
| Numerical integration          | `core/numerics.py` → `trapz_weights()`                                                    |

---

## File Path Quick Reference

All imports use the `simulation` package (src-layout):

```python
from simulation.config.simulation_config import SimulationConfig, DegradationConfig
from simulation.weather.pvgis_api import PVGISWeatherSource, WeatherTimeseries
from simulation.solar.spectrl2_model import SPECTRL2SpectrumModel
from simulation.solar.spectral_correction import create_Mspec_function
from simulation.semiconductor.single_junction_cell import SingleJunctionCell
from simulation.semiconductor.tandem_cell import TandemCell
from simulation.kinetics.butler_volmer import eta_her, eta_oer, ButlerVolmerParams
from simulation.ohmic.resistance import delta_v_ohm, OhmicParams
from simulation.thermo.reversible_potential import e_rev
from simulation.degradation import DegradationTracker
from simulation.solver.operating_point import solve_operating_point, OperatingPointResult
from simulation.metrics.hydrogen_production import MetricsResult
from simulation.pipeline.annual_simulation import run_annual_simulation, AnnualResults
from simulation.core.interfaces import AbstractCell, SiteLike, GeometryLike
from simulation.core.constants import k_B, q, h, c
from analysis.utils import DegradationExtrapolator, compare_degradation_scenarios
```
