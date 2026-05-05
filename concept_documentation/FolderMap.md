# FolderMap — Project Structure (v1.0)

## Source Code (`src/simulation/`)

- **`core/`**
  - Constants, units utils, types, errors (no IO)
  - _Optional:_ `numerics.py` (for general mathematical utilities)
- **`config/`**
  - Pydantic settings schemas and loader (YAML/JSON → models)
- **`weather/`**
  - Weather providers (e.g., CAMS/ERA5/PVGIS) and transposition → **POA (all-sky)**
  - _Example:_ `pvgis_api.py`
- **`solar/`**
  - Spectral models (e.g., ASTM, SPECTRL2) → **unit-area spectral shapes**
  - _Example:_ `spectrl2_model.py`
- **`semiconductor/`**
  - `single_junction.py` / `single_junction_cell.py` — empirical single-junction cell
  - `tandem_cell.py` — empirical two-subcell tandem implementing `AbstractCell`
  - Uses empirical j_ph scaling (no IPCE integration): `j_ph = j_ph_ref * (G/G_ref) * temp_factor * M_spec(AM)`
  - `__init__.py` — re-export `AbstractCell`, `TandemCell`, `SingleJunctionCell`
- **`kinetics/`**
  - HER/OER Tafel and Arrhenius($i_0$)
- **`ohmic/`**
  - Areal resistance $R(T) \rightarrow \Delta V_{ohm}$
- **`thermo/`**
  - $E_{rev}(T)$, HHV/LHV constants
- **`degradation.py`**
  - Linear catalyst degradation model with optional Arrhenius temperature acceleration
  - Stateful `DegradationTracker` with `calculate_offset()`, `update()`, `estimate_half_life()`
  - Tracks cumulative charge Q_cumulative over simulation
- **`solver/`**
  - Brent/Bisection, bracketing, diagnostics/flags
- **`metrics/`**
  - Faraday $\rightarrow$ H₂ rates, STH, aggregations
- **`pipeline/`**
  - `evaluate_hour`, `run_period` (orchestrator)
- **`io/`**
  - CSV/YAML readers (no business logic)
- **`__init__.py`**

---

## Top-Level Directories

- **`tests/`**
  - Mirrors package structure (unit + golden-set)
  - _Examples:_ `tests/weather/test_pvgis_api.py`, `tests/solar/test_spectrl2_model.py`
- **`examples/`**
  - Demos/notebooks (no project logic)
- **`data/`**
  - External files (IPCE CSVs, example configs)

---

## Notes

1.  **Spectrum Scaling**: The **`solar/`** module produces **unit-area spectral shapes** only. The scaling to all-sky is done _outside_ this module: $E_{\lambda} = \text{shape} \cdot \mathrm{POA}_{\text{all-sky}}$.
2.  **Imports**: Imports use the **src-layout** (`from simulation...`).
3.  **Initialization**: Keep **`__init__.py`** files thin, using them primarily for public re-exports.

- The solver imports `AbsorberLike` and receives either a `SingleJunctionAbsorber` or a `TandemAbsorber` from the pipeline/config. No other module changes are required.
