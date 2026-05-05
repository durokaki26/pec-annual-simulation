# PEC Annual Simulation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20040121.svg)](https://doi.org/10.5281/zenodo.20040121)

A physically grounded, hourly-resolved annual simulation framework for tandem
photoelectrochemical (PEC) water splitting. It computes the operating point and
hydrogen production for every hour of a meteorological year, accounting for
semiconductor properties, charge-transfer kinetics, ohmic losses, environmental
effects, and degradation.

This repository accompanies the master's thesis *"Annual Modelling of PEC
Systems: Sensitivity and Comparative Studies for Hydrogen Production"* (Dominik
Moser, TU München, 2026). The thesis is the canonical reference for the
physics, parameterisation, and validation of the model. The code here is the
implementation; the thesis is the documentation of *why* it is built this way.

## How it works

The model resolves one steady-state operating point per hour of a year. For
each hour the pipeline:

1. **Weather** — fetches plane-of-array irradiance and ambient temperature
   from PVGIS for the site and module geometry.
2. **Solar spectrum** — applies a SPECTRL2-based airmass correction to the
   reference photocurrent so that high-airmass hours are handled consistently.
3. **Cell temperature** — derives the cell temperature from ambient temperature
   and irradiance with a single thermal coefficient `k_temp`.
4. **Semiconductor** — evaluates the IV characteristic of each subcell from
   `j_sc_ref`, `V_oc_ref`, the diode ideality factor `n`, and the temperature
   coefficients. Subcells are composed into a tandem stack.
5. **Kinetics** — Butler–Volmer overpotentials for HER (cathode) and OER
   (anode) with Arrhenius temperature dependence on the exchange current.
6. **Ohmic loss** — IR drop from a configurable areal series resistance.
7. **Reversible potential** — temperature-corrected `E_rev(T)`.
8. **Solver** — finds the operating current `j_op` where the cell voltage
   matches `E_rev + η_HER + η_OER + j·R_areal` (Brent root-finder).
9. **Metrics** — converts `j_op` to hydrogen production (Faraday's law) and
   solar-to-hydrogen efficiency on a configurable energy basis.
10. **Degradation** — an optional charge-based tracker shrinks the photocurrent
    multi-year so that lifetime effects can be studied.

The annual loop produces a DataFrame with all hourly intermediate values
(currents, voltages, overpotentials, flags) and aggregated annual totals.

## Outputs

- **Annual hydrogen yield** [kg / m² / year]
- **Solar-to-hydrogen efficiency** STH [%], by default on a `ΔG°` basis (PEC
  convention); HHV and LHV bases are also supported
- Hourly voltage decomposition: `V_op`, `η_HER`, `η_OER`, `IR`, `E_rev`
- Diagnostic flags (night, low irradiance, solver fallback, …)

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/durokaki26/pec-annual-simulation.git
cd pec-annual-simulation
uv sync
```

Requirements: Python ≥ 3.9.

## Quickstart

A minimal smoke test that loads the example YAML, builds the tandem cell, and
evaluates it at standard test conditions:

```bash
uv run python examples/quickstart.py
```

Expected output:

```
Site            : Garching (48.25°, 11.65°)
Cell type       : tandem (parallel_light)
  top     : Eg=1.82 eV, Jsc_ref=13.7 mA/cm², Voc_ref=1.40 V
  bottom  : Eg=1.42 eV, Jsc_ref=13.7 mA/cm², Voc_ref=1.00 V

At STC (G=1000 W/m², T=298.15 K):
  Jsc           : 13.66 mA/cm²
  Voc           : 2.400 V
```

For a full annual simulation, fetch weather data and call
`run_annual_simulation`:

```python
from simulation.config import SimulationConfig
from simulation.pipeline import run_annual_simulation
from simulation.weather import PVGISWeatherSource

config = SimulationConfig.from_yaml("config/base_scenario.yaml")

weather = PVGISWeatherSource().fetch(site=..., year=2023, geometry=...)

results = run_annual_simulation(
    weather_data=weather.to_dataframe(),
    cell=config.create_cell(),
    kinetics_her=config.create_her_kinetics(),
    kinetics_oer=config.create_oer_kinetics(),
    ohmic_params=config.create_ohmic_params(),
)

print(f"Annual H2: {results.annual_h2_kg:.2f} kg/m²")
print(f"Average STH: {results.avg_sth:.2%}")
```

For the design rationale and instructions on extending the framework with a
custom cell model, kinetics, or weather source, see
[ARCHITECTURE.md](ARCHITECTURE.md).

## Project structure

```
src/simulation/
├── config/         # Pydantic config schema and YAML loading
├── core/           # Protocols, base classes, constants
├── weather/        # PVGIS weather fetcher
├── solar/          # SPECTRL2 spectral model and AM correction
├── semiconductor/  # Single-junction and tandem cell models
├── kinetics/       # Butler-Volmer HER/OER kinetics
├── ohmic/          # Areal series resistance
├── thermo/         # Reversible potential E_rev(T)
├── degradation.py  # Charge-based degradation tracker
├── solver/         # Operating-point solver
├── metrics/        # H2 yield and STH calculations
└── pipeline/       # Annual simulation orchestration

tests/                      # Mirrors src/ structure
config/base_scenario.yaml   # GaInP/GaAs tandem reference configuration
examples/quickstart.py      # Smoke test
ARCHITECTURE.md             # Module-by-module walkthrough
```

## Units

| Quantity              | Unit       | Notes                       |
| --------------------- | ---------- | --------------------------- |
| Current density `j`   | A cm⁻²     | Core physics modules        |
| Irradiance (POA, GHI) | W m⁻²      | Weather and solar           |
| Spectra `E_λ`         | W m⁻² nm⁻¹ | Spectral irradiance         |
| Temperature `T`       | K          | Internal (inputs may be °C) |
| Area `A`              | m²         | Metrics only                |
| Time                  | UTC hourly | `pandas.DatetimeIndex`      |

## Tests

```bash
uv run pytest
```

## Limitations

- The reference parameterisation (`config/base_scenario.yaml`) is the
  III–V GaInP/GaAs tandem used in the thesis. Other absorber stacks need their
  own measured `j_sc_ref`, `V_oc_ref`, ideality factor and temperature
  coefficients.
- Weather data are PVGIS clear-sky/all-sky hourly products. Sub-hourly
  transients, partial shading, and module soiling are not modelled.
- The degradation tracker uses a single charge-based rate constant. It is
  calibrated to the lifetime metric used in the thesis and is not a
  mechanistic model of any specific failure mode.
- The model assumes a 0-D PEC reactor with one cell area; spatial gradients
  inside the reactor are out of scope.

## License

MIT License — see [LICENSE](LICENSE).

## Citation

If you use this code in academic work, please cite both the software and the
accompanying thesis.

Software:

> Moser, D. (2026). *PEC Annual Simulation* (v1.0.0) [Computer software].
> Zenodo. https://doi.org/10.5281/zenodo.20040121

Thesis:

> Moser, D. (2026). *Annual Modelling of PEC Systems: Sensitivity and
> Comparative Studies for Hydrogen Production.* Master's thesis, Technical
> University of Munich.
