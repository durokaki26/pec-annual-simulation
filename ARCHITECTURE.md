# Architecture

This document is a developer-facing tour of the simulation framework. For the
physical motivation behind each modelling choice, see the accompanying thesis;
this document describes only how the code is organised.

## Design goals

1. **Modularity.** Every physical subsystem (semiconductor, kinetics, ohmic,
   degradation) is its own module with a small, explicit interface. Subsystems
   communicate through value objects (Pydantic models, dataclasses, protocol
   types) rather than shared mutable state.
2. **No I/O in core modules.** Only `weather/`, `config/` and `pipeline/` touch
   the filesystem or network. Everything else is a pure function of its inputs.
3. **Validated configuration.** All scenario parameters live in YAML and are
   validated by Pydantic on load. There are no hard-coded magic numbers in the
   solver loop.
4. **Hourly granularity.** The unit of work is a single steady-state operating
   point. The annual loop is a thin wrapper over that primitive.

## Data flow

```
              YAML config ──────────────┐
                                        ▼
PVGIS / file ──► WeatherTimeseries ──► annual loop ──► AnnualResults
                  (8760 rows)        │                  ├── hourly DataFrame
                                     │                  └── annual scalars
                                     │
                                     ▼
                 ┌───────── per-hour pipeline ─────────┐
                 │                                    │
   POA, T_amb ──►│ thermal model ──► T_cell           │
                 │ spectral correction ──► f_AM       │
                 │ semiconductor ──► IV(T_cell, G)    │
                 │ kinetics ──► η_HER(j), η_OER(j)    │──► j_op, V_op, η_STH
                 │ ohmic ──► IR(j, T_cell)            │
                 │ thermo ──► E_rev(T_cell)           │
                 │ solver: V_cell(j) = E_rev + Σ η    │
                 │                                    │
                 └────────────────────────────────────┘
```

## Modules

### `core/`
Constants (Faraday, gas constant, reference conditions), `Protocol` types
(`SiteLike`, `GeometryLike`, `AbstractCell`), and small numeric helpers. Has
no dependencies on other modules in the package.

### `config/`
Pydantic schema for the YAML config and factory methods that build runtime
objects (`config.create_cell()`, `config.create_her_kinetics()`,
`config.create_ohmic_params()`). The schema in `simulation_config.py` is the
single source of truth for what a scenario looks like.

### `weather/`
`PVGISWeatherSource` wraps the PVGIS hourly API (via `pvlib`) and returns a
`WeatherTimeseries` with hourly POA, GHI, DNI, DHI, ambient temperature, and
solar-position columns plus night/missing flags. The pipeline only consumes
the resulting DataFrame, so any function that returns the same column shape
can be substituted.

### `solar/`
SPECTRL2 clear-sky spectral model and the spectral correction factor that
reweights the AM 1.5G reference photocurrent for the actual airmass and
sub-bandgap absorption of each hour. For tandem cells in stacked configuration
the module also produces the `f_stack` factor that splits incoming light
between the top and bottom subcells.

### `semiconductor/`
Empirical IV models. `SingleJunctionCell` takes `j_sc_ref`, `V_oc_ref`, the
diode ideality factor, and temperature coefficients, and exposes
`update_conditions(T, G, AM)`, `voltage(j)`, `jsc()`, `voc()`. `TandemCell`
composes two single-junction cells in either *parallel-light* mode (each
subcell sees the full spectrum, current is the minimum) or *stacked* mode
(top filters spectrum for bottom). Any object satisfying the `AbstractCell`
protocol can be plugged into the pipeline in place of these.

### `kinetics/`
`ButlerVolmerParams` holds the exchange current density, activation energy,
asymmetric charge transfer coefficients (`alpha_a`, `alpha_c`), electron count
`n_e`, and reference temperature. The kinetics function gives
`η(j, T)` from the Butler–Volmer equation with Arrhenius temperature
dependence on `j_0`.

### `ohmic/`
`OhmicParams` carries the areal series resistance and a linear temperature
coefficient. The IR drop is `j · R_areal(T)`.

### `thermo/`
Reversible water-splitting potential `E_rev(T)`, anchored at
`E°(298.15 K) = 1.229 V` with a temperature correction.

### `solver/`
Per-hour operating-point solver. Wraps `scipy.optimize.brentq` on the residual
`V_cell(j) - E_rev(T) - η_HER(j, T) - η_OER(j, T) - j · R_areal(T)` over a
bracket from 0 to the cell's short-circuit current. Diagnoses non-convergence
with explicit flags rather than silent NaNs.

### `metrics/`
Faraday's law conversion from `j_op` to molar and mass H₂ flow. STH on
`deltaG`, `HHV`, or `LHV` basis. The thesis uses `deltaG` (Chen 2010
convention).

### `degradation.py`
`DegradationTracker` accumulates charge `Q = ∫ j dt` across hours and reduces
the photocurrent by a configurable rate constant `k_deg`. Designed to be
passed across multiple consecutive years for lifetime studies; its state can
be serialised for checkpoint/resume.

### `pipeline/`
`run_annual_simulation(weather_data, cell, kinetics_her, kinetics_oer,
ohmic_params, ...)` is the main entry point. It iterates the per-hour
pipeline over all 8760 (or 8784) rows of the weather DataFrame, applies the
optional `DegradationTracker`, and returns an `AnnualResults` dataclass with
the hourly DataFrame and aggregated annual scalars.

## Configuration schema

The YAML hierarchy mirrors the modules:

| Top-level key          | Consumer                  |
| ---------------------- | ------------------------- |
| `site`                 | weather, solar position   |
| `geometry`             | weather, spectral model   |
| `reference_conditions` | semiconductor             |
| `cells`                | semiconductor             |
| `cell_config`          | semiconductor             |
| `kinetics`             | kinetics                  |
| `ohmic`                | ohmic                     |
| `temperature_model`    | per-hour thermal model    |
| `degradation`          | degradation tracker       |
| `simulation`           | metrics, output           |

`SimulationConfig.from_yaml(path)` validates the file and returns a typed
object. Field constraints (positive values, allowed enums, etc.) are declared
in the schema, so invalid configurations fail at load time, not in the solver.

## Extending

### Add a new absorber stack
Define new entries in the `cells:` block of a YAML file with the right
`Eg`, `j_sc_ref`, `V_oc_ref`, `n`, and temperature coefficients. Reference
them from `cell_config.top_cell` / `bottom_cell`.

### Use a custom cell model
Implement the `AbstractCell` protocol from `core/interfaces.py` (methods:
`update_conditions(T, G, AM)`, `voltage(j)`, `jsc()`, `voc()`). Pass the
instance directly to `run_annual_simulation(cell=...)` instead of going
through `config.create_cell()`.

### Use a different weather source
Build any object whose `to_dataframe()` returns a frame with columns
`POA`, `T_amb`, plus solar-position columns and a `pandas.DatetimeIndex` with
hourly UTC timestamps. Pass the DataFrame as `weather_data=...`.

### Different kinetics
Replace `ButlerVolmerParams` with a callable returning `η(j, T)`. The solver
treats kinetics as opaque.

## Testing

`tests/` mirrors `src/simulation/`. Property-based and golden-set tests for
the cell, kinetics, solver, and metrics live next to each module. The
pipeline-level tests in `tests/pipeline/` exercise the full annual loop on
synthetic weather to catch regressions in the orchestration layer rather than
in individual physics modules.

```bash
uv run pytest                    # everything
uv run pytest tests/solver/      # one module
uv run pytest -k degradation     # by keyword
```
