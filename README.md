# PEC Annual Simulation

A physically grounded, hourly-resolved annual simulation framework for tandem
photoelectrochemical (PEC) water splitting. It computes the operating point and
hydrogen production for every hour of a meteorological year, accounting for
semiconductor properties, charge-transfer kinetics, ohmic losses, environmental
effects, and degradation.

This repository accompanies the master's thesis *"Annual Modelling of PEC
Systems: Sensitivity and Comparative Studies for Hydrogen Production"* (Dominik
Moser, TU München, 2026).

## Pipeline

```
Weather → Solar Spectrum → Semiconductor → Kinetics → Ohmic → Solver → Metrics
```

Outputs include:

- **Annual hydrogen yield** [kg / m² / year]
- **Solar-to-hydrogen efficiency** STH [%]
- Hourly voltage decomposition (V_op, η_HER, η_OER, IR, …) and diagnostic flags

## Features

- Modular architecture with clean module boundaries
- Empirical cell models for single-junction and series-tandem configurations
- Site-specific weather from PVGIS with plane-of-array irradiance
- SPECTRL2 spectral model for clear-sky spectra and AM correction
- Butler–Volmer kinetics for HER and OER with Arrhenius temperature dependence
- Pydantic-validated YAML configuration
- Comprehensive unit and property-based test suite

## Installation

The project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/durokaki26/pec-annual-simulation.git
cd pec-annual-simulation
uv sync
```

Requirements: Python ≥ 3.9.

## Quickstart

A minimal smoke test that loads the example YAML config, builds the tandem
cell, and evaluates it at standard test conditions:

```bash
uv run python examples/quickstart.py
```

For a full annual simulation, fetch weather data and call
`run_annual_simulation`:

```python
from simulation.config import SimulationConfig
from simulation.pipeline import run_annual_simulation
from simulation.weather import PVGISWeatherSource

config = SimulationConfig.from_yaml("config/baseline_tandem.yaml")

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

See `concept_documentation/API_REFERENCE.md` for the full API.

## Project Structure

```
src/simulation/
├── config/          # Pydantic config schema and YAML loading
├── core/            # Protocols, base classes, constants
├── weather/         # PVGIS weather fetcher
├── solar/           # SPECTRL2 spectral model and corrections
├── semiconductor/   # Single-junction and tandem cell models
├── kinetics/        # Butler–Volmer HER/OER kinetics
├── ohmic/           # Areal series resistance
├── thermo/          # Reversible potential E_rev(T)
├── degradation.py   # Charge-based degradation tracker
├── solver/          # Operating-point solver
├── metrics/         # H2 yield and STH calculations
└── pipeline/        # Annual simulation orchestration

tests/                       # Mirrors src/ structure
config/baseline_tandem.yaml  # Example tandem configuration
examples/quickstart.py       # Smoke test
concept_documentation/       # Developer-facing API reference and design notes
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

## License

MIT License — see [LICENSE](LICENSE).

## Citation

If you use this code in academic work, please cite the accompanying thesis:

> Moser, D. (2026). *Annual Modelling of PEC Systems: Sensitivity and
> Comparative Studies for Hydrogen Production.* Master's thesis, Technical
> University of Munich.

A Zenodo DOI snapshot of the thesis-submission state will be added here once
published.
