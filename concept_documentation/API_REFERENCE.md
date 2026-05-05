# API Reference

Comprehensive API documentation for the PEC water splitting simulation framework.

---

## Table of Contents

1. [Overview & Pipeline Flow](#overview--pipeline-flow)
2. [Core Protocols & Interfaces](#core-protocols--interfaces)
3. [Units Reference](#units-reference)
4. [Configuration System](#configuration-system)
5. [Weather Module](#weather-module)
6. [Solar Module](#solar-module)
7. [Semiconductor Module](#semiconductor-module)
8. [Kinetics Module](#kinetics-module)
9. [Ohmic Module](#ohmic-module)
10. [Thermodynamics Module](#thermodynamics-module)
11. [Degradation Module](#degradation-module)
12. [Solver Module](#solver-module)
13. [Metrics Module](#metrics-module)
14. [Pipeline Module](#pipeline-module)
15. [Core Utilities](#core-utilities)
16. [Common Usage Patterns](#common-usage-patterns)
17. [Extension Points](#extension-points)

---

## Overview & Pipeline Flow

The simulation computes one steady-state operating point per hour to determine annual hydrogen yield (AHY) and solar-to-hydrogen efficiency (STH).

### Pipeline Execution Flow

```
1. Weather Data
   ├─ PVGIS API fetch
   ├─ POA irradiance calculation
   └─ Temperature & flags
        ↓
2. Solar Spectrum
   ├─ SPECTRL2 clear-sky model
   ├─ Unit-area spectral shapes
   └─ Air mass calculation
        ↓
3. Semiconductor
   ├─ Photocurrent j_ph(G, T, AM)
   ├─ Voltage V_semi(j, T)
   └─ Operating conditions update
        ↓
4. Electrochemistry
   ├─ Reversible potential E_rev(T)
   ├─ HER overpotential η_HER(j, T)
   ├─ OER overpotential η_OER(j, T)
   └─ Ohmic losses ΔV_ohm(j, T)
Stateful catalyst degradation tracking for multi-year PEC simulations.
5. Degradation (optional)
   ├─ Cumulative charge Q_cumulative (A·h/cm²)
   ├─ Temperature-accelerated by Arrhenius
   └─ Add η_offset to overpotentials
        ↓
Degradation uses the `DegradationTracker` class for stateful multi-year tracking. It accumulates charge over time and calculates overpotential offsets.
   ├─ Solve: E_rev + η_HER + η_OER + η_offset + ΔV_ohm = V_semi
   ├─ Find j_op via Brent's method
   └─ Return OperatingPointResult
        ↓
7. Metrics
   ├─ H₂ production (Faraday's law)
   ├─ Power calculations
   └─ STH efficiency
        ↓
8. Aggregation
   ├─ Hourly DataFrame
   ├─ Annual totals
   └─ Diagnostic statistics
```

### `DegradationTracker`

**Main API for degradation tracking.**

- **I/O-free core**: All physics modules are pure functions (no file/network access)
  class DegradationTracker:
- **Flag-based error handling**: No NaNs returned; use diagnostic flags instead
  Stateful degradation tracker for multi-year PEC simulations.

---

### `AbstractCell` Protocol

        Degradation rate [V·cm²/A·h]
        Typical: 1e-4 (optimistic), 5e-4 (realistic), 1e-3 (pessimistic)
    E_a : float, optional
        Activation energy [eV], default 0.0
    T_ref : float, optional
        Reference temperature [K], default 298.15
    Q_cumulative_initial : float, optional
        Initial charge [A·h/cm²], default 0.0

    Attributes
    ----------
    Q_cumulative : float
        Current cumulative charge [A·h/cm²]

    Methods
    -------
    calculate_offset() -> float
        Calculate overpotential offset for current state
    update(j_op, dt, T) -> None
        Update cumulative charge after timestep
    estimate_half_life(...) -> float
        Estimate operational half-life at standard conditions
    from_config(config) -> DegradationTracker | None
        Create tracker from configuration
        ----------
        T : float
            Temperature [K]

#### Key Methods

**`calculate_offset()`**
Incident irradiance [W m^-2]
AM : float
def calculate_offset(self) -> float:
"""Calculate overpotential offset [V] for current state."""

````

**`update()`**

```python
def update(self, j_op: float, dt: float = 1.0, T: float = 298.15) -> None:
    """Update cumulative charge after one timestep."""
````

**`estimate_half_life()`**

```python
def estimate_half_life(
    self,
    j_nominal: float = 0.015,
    sth_initial: float = 0.12,
    sth_loss_threshold: float = 0.5,
) -> float:
    """
    Estimate time [hours] until STH drops by threshold (default 50%).

    Examples
    --------
    >>> tracker = DegradationTracker(k_deg=5e-4)
    >>> t_half = tracker.estimate_half_life()
    >>> print(f"Half-life: {t_half/8760:.1f} years")
    Half-life: 7.3 years
    """
```

**`from_config()`**

```python
@classmethod
def from_config(cls, config: DegradationConfig) -> DegradationTracker | None:
    """Create tracker from configuration. Returns None if disabled."""
        float
            Open-circuit voltage [V]
        """
        ...
```

**Implementations:**

- `SingleJunctionCell` (see [Semiconductor Module](#semiconductor-module))
- `TandemCell` (see [Semiconductor Module](#semiconductor-module))

---

### `SiteLike` Protocol

Structural typing for site location information.

**Location:** `simulation.core.interfaces.SiteLike`

```python
class SiteLike(Protocol):
    """Site location information."""
    lat: float         # Latitude [degrees]
    lon: float         # Longitude [degrees]
    elevation: float   # Elevation above sea level [meters]
```

**Usage:** Pass any object with these attributes (dict, dataclass, config object).

---

### `GeometryLike` Protocol

Structural typing for plane-of-array geometry.

**Location:** `simulation.core.interfaces.GeometryLike`

```python
class GeometryLike(Protocol):
    """Plane geometry for solar calculations."""
### Usage Examples

**Single-year simulation:**
    azimuth_deg: float   # Surface azimuth (0=N, 90=E, 180=S, 270=W) [degrees]
```

from simulation.degradation import DegradationTracker
from simulation.pipeline import run_annual_simulation

# Create tracker

tracker = DegradationTracker(k_deg=5e-4, E_a=0.05)

# Run simulation

results = run_annual_simulation(
weather_data=weather_data,
cell=cell,
kinetics_her=kinetics_her,
kinetics_oer=kinetics_oer,
ohmic_params=ohmic_params,
degradation=tracker, # ← Pass tracker
)

print(f"STH: {results.avg_sth:.2%}")
print(f"Q_cumulative: {tracker.Q_cumulative:.1f} A·h/cm²")

````

**Multi-year simulation:**

```python
tracker = DegradationTracker(k_deg=5e-4)

for year in range(10):
    results = run_annual_simulation(..., degradation=tracker)
    print(f"Year {year+1}: STH={results.avg_sth:.2%}, Q={tracker.Q_cumulative:.0f}")
    # Q_cumulative persists across years!
````

---

**Checkpoint/Resume:**

```python
tracker = DegradationTracker(k_deg=5e-4)

# Run 5 years
for year in range(5):
    results = run_annual_simulation(..., degradation=tracker)

# Save checkpoint
checkpoint = tracker.state_dict

# Later, resume
tracker_resumed = DegradationTracker(k_deg=5e-4)
tracker_resumed.load_state(checkpoint)

# Continue from year 6
for year in range(5, 10):
    results = run_annual_simulation(..., degradation=tracker_resumed)
```

**Estimate half-life:**

````python
scenarios = {
    'optimistic': DegradationTracker(k_deg=1e-4),
    'realistic': DegradationTracker(k_deg=5e-4),
    'pessimistic': DegradationTracker(k_deg=1e-3),
}

for name, tracker in scenarios.items():
    t_half = tracker.estimate_half_life()
    print(f"{name}: {t_half/8760:.1f} years half-life")
# Output:
# optimistic: 36.5 years half-life
# realistic: 7.3 years half-life
# pessimistic: 3.6 years half-life
---

## Configuration System

### `SimulationConfig`

Top-level configuration loaded from YAML files.

**Location:** `simulation.config.simulation_config.SimulationConfig`

**Loading:**

```python
from simulation.config.simulation_config import SimulationConfig

config = SimulationConfig.from_yaml("config/baseline_tandem.yaml")
````

**Structure:**

```python
@dataclass
class SimulationConfig:
    site: SiteConfig                    # Location information
    geometry: GeometryConfig            # Panel tilt and azimuth
    reference: ReferenceConditions      # Reference conditions (T_ref, G_ref, AM_ref)
    cell: CellUsageConfig               # Cell selection and parameters
    kinetics: KineticsConfig            # HER/OER Butler-Volmer params
    ohmic: OhmicConfig                  # Areal resistance params
    settings: SimulationSettings        # Runtime settings (area, STH basis, etc.)
```

### Key Config Classes

#### `SiteConfig`

```python
@dataclass
class SiteConfig:
    name: str
    latitude: float        # [degrees]
    longitude: float       # [degrees]
    elevation: float       # [meters]
    timezone: str = "UTC"  # Always UTC internally
```

#### `GeometryConfig`

```python
@dataclass
class GeometryConfig:
    tilt_deg: float        # [degrees from horizontal]
    azimuth_deg: float     # [degrees, 0=N, 90=E, 180=S, 270=W]
```

#### `CellDefinition`

```python
@dataclass
class CellDefinition:
    name: str
    bandgap_eV: float
    jsc_ref: float         # [A cm^-2] at G_ref, T_ref, AM_ref
    voc_ref: float         # [V]
    ff_ref: float          # Fill factor [0-1]
    n: float               # Ideality factor
    Ea_eV: float           # Activation energy for j0(T) [eV]
    alpha_j: float         # Temperature coefficient for Jsc [A cm^-2 K^-1]
    a_ff: float            # FF temperature coefficient [K^-1]
    b_ff: float            # FF irradiance coefficient [(W m^-2)^-1]
    beta_am: float = 0.0   # Spectral correction coefficient (default: disabled)
```

#### `CellUsageConfig`

```python
@dataclass
class CellUsageConfig:
    cell_type: Literal["single_junction", "tandem"]
    single_junction: Optional[SingleJunctionCellConfig]
    tandem: Optional[TandemCellConfig]
```

#### `KineticsConfig`

```python
@dataclass
class KineticsConfig:
    her: ButlerVolmerParamConfig  # HER parameters
    oer: ButlerVolmerParamConfig  # OER parameters
```

#### `ButlerVolmerParamConfig`

```python
@dataclass
class ButlerVolmerParamConfig:
    i0_ref: float          # Exchange current density [A cm^-2] at T_ref
    T_ref: float = 298.15  # Reference temperature [K]
    Ea_eV: float           # Activation energy [eV]
    alpha: float           # Transfer coefficient [0-1]
```

#### `OhmicConfig`

```python
@dataclass
class OhmicConfig:
    R_ref: float           # Areal resistance [Ω cm²] at T_ref
    T_ref: float = 298.15  # Reference temperature [K]
    gamma: float = 0.0     # Temperature coefficient [K^-1] (default: R independent of T)
```

#### `TemperatureModelConfig`

```python
@dataclass
class TemperatureModelConfig:
    k_temp: float = 0.01   # Thermal resistance coefficient [K/(W/m²)]
```

#### `SimulationSettings`

```python
@dataclass
class SimulationSettings:
    cell_area: float       # [m²]
    sth_basis: Literal["HHV", "LHV"] = "HHV"
```

---

## Weather Module

### `WeatherTimeseries`

Core weather data structure returned by weather sources.

**Location:** `simulation.weather.pvgis_api.WeatherTimeseries`

```python
@dataclass(frozen=True)
class WeatherTimeseries:
    """
    Hourly weather timeseries for PEC simulation.

    Attributes
    ----------
    time_index : pd.DatetimeIndex
        UTC hourly timestamps (freq='H'), 8760 or 8784 entries
    poa_global : np.ndarray
        Plane-of-array global irradiance [W m^-2]
    T_amb : np.ndarray
        Ambient temperature [K]
    ghi : Optional[np.ndarray]
        Global horizontal irradiance [W m^-2]
    dni : Optional[np.ndarray]
        Direct normal irradiance [W m^-2]
    dhi : Optional[np.ndarray]
        Diffuse horizontal irradiance [W m^-2]
    flags : Dict[str, np.ndarray]
        Boolean flag arrays (e.g., "night", "input_missing")
    meta : Dict[str, Any]
        Metadata (source, site info, geometry, etc.)
    """
```

**Methods:**

```python
def to_dataframe(self) -> pd.DataFrame:
    """Convert to pandas DataFrame with all columns."""
```

---

### `PVGISWeatherSource`

PVGIS API client for fetching weather data.

**Location:** `simulation.weather.pvgis_api.PVGISWeatherSource`

```python
class PVGISWeatherSource:
    """
    Weather data provider using PVGIS API.

    Methods
    -------
    fetch(site, year, geometry, **kwargs)
        Fetch hourly weather data for specified site, year, and geometry.
    """

    def fetch(
        self,
        site: SiteLike,
        year: int,
        geometry: GeometryLike,
        albedo: float = 0.2,
        **pvgis_kwargs
    ) -> WeatherTimeseries:
        """
        Fetch annual weather data from PVGIS.

        Parameters
        ----------
        site : SiteLike
            Site location (lat, lon, elevation)
        year : int
            Target year for data
        geometry : GeometryLike
            Panel geometry (tilt_deg, azimuth_deg)
        albedo : float, optional
            Ground albedo [0-1], default 0.2
        **pvgis_kwargs
            Additional arguments passed to pvlib PVGIS API

        Returns
        -------
        WeatherTimeseries
            Complete weather data with POA irradiance
        """
```

**Example:**

```python
from simulation.weather.pvgis_api import PVGISWeatherSource

site = {"lat": 52.5, "lon": 13.4, "elevation": 50}
geometry = {"tilt_deg": 30, "azimuth_deg": 180}

weather_source = PVGISWeatherSource()
weather_ts = weather_source.fetch(site, year=2023, geometry=geometry)
```

---

## Solar Module

### `SPECTRL2SpectrumModel`

Clear-sky spectral irradiance model using pvlib's SPECTRL2 implementation.

**Location:** `simulation.solar.spectrl2_model.SPECTRL2SpectrumModel`

```python
class SPECTRL2SpectrumModel:
    """
    SPECTRL2 clear-sky spectrum calculator.

    Produces unit-area spectral shapes (each row integrates to 1.0).
    Night conditions (solar elevation ≤ 0) return zero arrays.

    Methods
    -------
    compute_shape(time_index, site, geometry, atmos, wl_bounds, wl_step_nm)
        Compute spectral shapes for all timestamps.
    """

    def compute_shape(
        self,
        time_index: pd.DatetimeIndex,
        site: SiteLike,
        geometry: GeometryLike,
        atmos: AtmosParams,
        wl_bounds: tuple[float, float] = (300.0, 1100.0),
        wl_step_nm: float = 1.0
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute unit-area spectral shapes.

        Parameters
        ----------
        time_index : pd.DatetimeIndex
            UTC timestamps (hourly)
        site : SiteLike
            Location
        geometry : GeometryLike
            Panel geometry
        atmos : AtmosParams
            Atmospheric parameters (ozone, pwv, aod500, albedo)
        wl_bounds : tuple[float, float], optional
            Wavelength range [nm], default (300, 1100)
        wl_step_nm : float, optional
            Wavelength step [nm], default 1.0

        Returns
        -------
        wavelength_nm : np.ndarray
            Wavelength grid [nm], shape (M,)
        shapes : np.ndarray
            Unit-area spectral shapes [nm^-1], shape (N, M)
            Each row integrates to 1.0 (day) or 0.0 (night)
        """
```

**Atmospheric Parameters:**

```python
@dataclass
class AtmosParams:
    """Atmospheric conditions for SPECTRL2."""
    ozone_atm_cm: float = 0.3     # Total column ozone [atm-cm]
    pwv_cm: float = 1.5            # Precipitable water vapor [cm]
    aod500: float = 0.1            # Aerosol optical depth at 500 nm
    albedo: float = 0.2            # Ground albedo [0-1]
```

---

### Spectral Correction Functions

Air mass dependent spectral correction factors.

**Location:** `simulation.solar.spectral_correction`

#### `create_Mspec_function()`

**Universal approach** (recommended for most use cases):

```python
def create_Mspec_function(
    Eg: float,
    site: Optional[SiteLike] = None,
    geometry: Optional[GeometryLike] = None
) -> Callable[[float], float]:
    """
    Create spectral correction function M_spec(AM).

    If site and geometry are provided, uses site-specific sampling.
    Otherwise, uses universal horizontal reference.

    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]
    site : SiteLike, optional
        Site location (for site-specific approach)
    geometry : GeometryLike, optional
        Panel geometry (for site-specific approach)

    Returns
    -------
    Callable[[float], float]
        Function M_spec(AM) returning spectral correction factor

    Notes
    -----
    M_spec(AM) = P_usable(AM, Eg) / P_usable(AM=1.5, Eg)

    Typical values:
    - AM=1.0: M_spec ≈ 1.01 (+1%)
    - AM=1.5: M_spec = 1.00 (reference)
    - AM=3.0: M_spec ≈ 0.96 (-4%)
    """
```

**Example:**

```python
from simulation.solar.spectral_correction import create_Mspec_function

# Universal approach (simple)
Mspec = create_Mspec_function(Eg=1.8)

# Site-specific approach (higher accuracy)
Mspec = create_Mspec_function(Eg=1.8, site=site, geometry=geometry)

# Use in simulation
for hour in range(8760):
    AM = calculate_airmass(...)
    correction = Mspec(AM)
    j_ph_corrected = j_ph_base * correction
```

---

## Semiconductor Module

### `SingleJunctionCell`

Single photoabsorber junction implementing the `AbstractCell` protocol.

**Location:** `simulation.semiconductor.single_junction_cell.SingleJunctionCell`

```python
class SingleJunctionCell(AbstractCell):
    """
    Single-junction PEC photoabsorber.

    Empirical model based on reference values (Jsc_ref, Voc_ref, FF_ref)
    with temperature and irradiance scaling.

    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]
    jsc_ref : float
        Short-circuit current density [A cm^-2] at reference conditions
    voc_ref : float
        Open-circuit voltage [V] at reference conditions
    ff_ref : float
        Fill factor [0-1] at reference conditions
    n : float
        Ideality factor
    Ea_eV : float
        Activation energy for j0(T) [eV]
    alpha_j : float
        Jsc temperature coefficient [A cm^-2 K^-1]
    a_ff : float
        FF temperature coefficient [K^-1]
    b_ff : float
        FF irradiance coefficient [(W m^-2)^-1]
    T_ref : float, optional
        Reference temperature [K], default 298.15
    G_ref : float, optional
        Reference irradiance [W m^-2], default 1000.0
    AM_ref : float, optional
        Reference air mass, default 1.5
    beta_am : float, optional
        Spectral correction coefficient, default 0.0 (disabled)

    Methods (AbstractCell Protocol)
    --------------------------------
    update_conditions(T, G, AM)
        Update operating conditions
    voltage(j)
        Voltage at current density j [V]
    jsc()
        Short-circuit current [A cm^-2]
    voc()
        Open-circuit voltage [V]
    """
```

**Example:**

```python
from simulation.semiconductor.single_junction_cell import SingleJunctionCell

cell = SingleJunctionCell(
    Eg=1.8,
    jsc_ref=0.01,
    voc_ref=1.0,
    ff_ref=0.7,
    n=1.5,
    Ea_eV=0.5,
    alpha_j=1e-5,
    a_ff=-0.002,
    b_ff=1e-4
)

# Update conditions
cell.update_conditions(T=300.0, G=800.0, AM=1.5)

# Query properties
j_sc = cell.jsc()
v_oc = cell.voc()
v_at_j = cell.voltage(j=0.005)
```

---

### `TandemCell`

Two-junction series-connected tandem cell with support for stacked spectral filtering.

**Location:** `simulation.semiconductor.tandem_cell.TandemCell`

```python
class TandemCell(AbstractCell):
    """
    Series-connected two-junction tandem photoabsorber.

    Voltage: V_total(j) = V_top(j) + V_bottom(j)
    Current: Limited by min(j_sc_top, j_sc_bottom)

    Parameters
    ----------
    top_cell : SingleJunctionCell
        Top cell (higher bandgap)
    bottom_cell : SingleJunctionCell
        Bottom cell (lower bandgap)
    tandem_mode : {"parallel_light", "stacked"}, optional
        Illumination mode. Default: "parallel_light"

        - "parallel_light": Both cells receive same light (side-by-side)
        - "stacked": Top cell filters spectrum for bottom cell

    f_stack : Callable[[float], float], optional
        Spectral transmission factor for stacked mode.
        Maps AM → fraction of bottom cell photon flux after top absorption.
        **Required when tandem_mode="stacked"**.

        Create using:
            from simulation.solar.spectral_correction import create_fstack_function_simple
            f_stack = create_fstack_function_simple(Eg_top=1.72, Eg_bottom=1.12)

    Raises
    ------
    ValueError
        If top_cell.Eg <= bottom_cell.Eg (bandgap ordering violation)
        If tandem_mode="stacked" and f_stack is None

    Methods (AbstractCell Protocol)
    --------------------------------
    update_conditions(T, G, AM)
        Update both subcells (applies spectral filtering in stacked mode)
    voltage(j)
        V_top(j) + V_bottom(j) [V]
    jsc()
        min(j_sc_top, j_sc_bottom) [A cm^-2]
    voc()
        V_oc_top + V_oc_bottom [V]
    """
```

**Physics of Stacked Mode:**

In stacked configuration:

- Top cell absorbs all photons with E ≥ Eg_top
- Bottom cell receives only photons with Eg_bottom ≤ E < Eg_top
- Bottom cell effective irradiance: **G_bottom = f_stack(AM) × G**

The transmission factor is:

$$f_{\text{stack}}(\mathrm{AM}) = \frac{\int_{E_{g,\text{bot}}}^{E_{g,\text{top}}} \Phi(E,\mathrm{AM})\,dE}{\int_{E_{g,\text{bot}}}^{\infty} \Phi(E,\mathrm{AM})\,dE}$$

At runtime: **J_sc,bottom^stacked = f_stack(AM) × J_sc,bottom^single**

**No double-counting:** f_stack captures only spectral truncation by top cell;
Mspec(AM) still captures AM-driven shifts within bottom cell's band.

**Example (Parallel Light):**

```python
from simulation.semiconductor.single_junction_cell import SingleJunctionCell
from simulation.semiconductor.tandem_cell import TandemCell

top = SingleJunctionCell(Eg=1.8, ...)
bottom = SingleJunctionCell(Eg=1.1, ...)

# Parallel illumination (default)
tandem = TandemCell(top_cell=top, bottom_cell=bottom, tandem_mode="parallel_light")

tandem.update_conditions(T=300.0, G=1000.0, AM=1.5)
j_sc = tandem.jsc()        # min(top.jsc(), bottom.jsc())
v_oc = tandem.voc()        # top.voc() + bottom.voc()
```

**Example (Stacked with Spectral Filtering):**

```python
from simulation.semiconductor.single_junction_cell import SingleJunctionCell
from simulation.semiconductor.tandem_cell import TandemCell
from simulation.solar.spectral_correction import create_fstack_function_simple

# Create subcells
top = SingleJunctionCell(Eg=1.72, ...)     # Perovskite
bottom = SingleJunctionCell(Eg=1.12, ...)  # Silicon

# Compute spectral transmission factor
f_stack = create_fstack_function_simple(Eg_top=1.72, Eg_bottom=1.12)

# Create stacked tandem
tandem = TandemCell(
    top_cell=top,
    bottom_cell=bottom,
    tandem_mode="stacked",
    f_stack=f_stack
)

# Update conditions
tandem.update_conditions(T=300.0, G=1000.0, AM=1.5)

# Top cell receives full irradiance
print(f"Top Jsc: {tandem.top.jsc():.4f} A/cm²")

# Bottom cell receives filtered irradiance (G_bottom = f_stack(AM) * G)
print(f"Bottom Jsc (reduced): {tandem.bottom.jsc():.4f} A/cm²")

# Tandem limited by weaker cell
print(f"Tandem Jsc: {tandem.jsc():.4f} A/cm²")
```

**Configuration via YAML:**

```yaml
cell_config:
  type: "tandem"
  tandem_mode: "stacked" # or "parallel_light"
  top_cell: "perovskite_top"
  bottom_cell: "silicon_bottom"
```

The `f_stack` function is automatically computed from bandgaps when loading config.

---

### `create_fstack_function_simple()`

Create spectral transmission factor for stacked tandem configuration.

**Location:** `simulation.solar.spectral_correction.create_fstack_function_simple`

```python
def create_fstack_function_simple(
    Eg_top: float,
    Eg_bottom: float,
    AM_range: tuple[float, float] = (1.0, 12.0),
    n_samples: int = 50,
    atmos: Optional[AtmosParams] = None
) -> Callable[[float], float]:
    """
    Create f_stack(AM) for stacked tandem (universal approach).

    Computes the fraction of bottom cell photon flux that survives
    top cell absorption as a function of air mass.

    Parameters
    ----------
    Eg_top : float
        Top cell bandgap [eV]
    Eg_bottom : float
        Bottom cell bandgap [eV]
    AM_range : tuple, optional
        (AM_min, AM_max) to sample. Default: (1.0, 12.0)
    n_samples : int, optional
        Number of AM points. Default: 50
    atmos : AtmosParams, optional
        Atmospheric parameters. Default: ASTM G173 standard

    Returns
    -------
    callable
        Function f_stack(AM) returning transmission factor ∈ [0, 1]

    Raises
    ------
    ValueError
        If Eg_top <= Eg_bottom

    Examples
    --------
    >>> f_stack = create_fstack_function_simple(Eg_top=1.72, Eg_bottom=1.12)
    >>> print(f"AM=1.5: {f_stack(1.5):.3f}")
    AM=1.5: 0.363

    >>> # Use in TandemCell
    >>> tandem = TandemCell(top, bottom, tandem_mode="stacked", f_stack=f_stack)
    """
```

**Physical Interpretation:**

- f_stack(AM) typically ranges from 0.3 to 0.8 for realistic tandem pairs
- May increase or decrease with AM depending on bandgap separation
- Narrower energy window (Eg_top - Eg_bottom) → lower f_stack
- Typical perovskite/silicon (1.72/1.12 eV): f_stack ≈ 0.36

---

## Kinetics Module

Butler-Volmer kinetics for HER and OER.

**Location:** `simulation.kinetics.butler_volmer`

### `ButlerVolmerParams`

```python
@dataclass(frozen=True)
class ButlerVolmerParams:
    """
    Butler-Volmer kinetics parameters.

    Attributes
    ----------
    i0_ref : float
        Exchange current density [A cm^-2] at T_ref
    T_ref : float
        Reference temperature [K]
    Ea_eV : float
        Activation energy [eV]
    alpha : float
        Charge transfer coefficient [0-1]
    """
```

### Key Functions

#### `eta_her()`

```python
def eta_her(j: float, T: float, params: ButlerVolmerParams) -> float:
    """
    Hydrogen evolution reaction (HER) overpotential.

    Parameters
    ----------
    j : float
        Current density [A cm^-2] (must be ≥ 0)
    T : float
        Temperature [K]
    params : ButlerVolmerParams
        HER kinetics parameters

    Returns
    -------
    float
        HER overpotential [V] (negative for cathodic reaction)
    """
```

#### `eta_oer()`

```python
def eta_oer(j: float, T: float, params: ButlerVolmerParams) -> float:
    """
    Oxygen evolution reaction (OER) overpotential.

    Parameters
    ----------
    j : float
        Current density [A cm^-2] (must be ≥ 0)
    T : float
        Temperature [K]
    params : ButlerVolmerParams
        OER kinetics parameters

    Returns
    -------
    float
        OER overpotential [V] (positive for anodic reaction)
    """
```

**Example:**

```python
from simulation.kinetics.butler_volmer import eta_her, eta_oer, ButlerVolmerParams

her_params = ButlerVolmerParams(i0_ref=1e-6, T_ref=298.15, Ea_eV=0.5, alpha=0.5)
oer_params = ButlerVolmerParams(i0_ref=1e-8, T_ref=298.15, Ea_eV=0.6, alpha=0.5)

eta_h = eta_her(j=0.01, T=300.0, params=her_params)  # < 0
eta_o = eta_oer(j=0.01, T=300.0, params=oer_params)  # > 0
```

---

## Ohmic Module

Areal resistance and ohmic voltage drop.

**Location:** `simulation.ohmic.resistance`

### `OhmicParams`

```python
@dataclass(frozen=True)
class OhmicParams:
    """
    Ohmic resistance parameters.

    Attributes
    ----------
    R_ref : float
        Areal resistance [Ω cm²] at T_ref
    T_ref : float
        Reference temperature [K]
    gamma : float
        Temperature coefficient [K^-1]

    Notes
    -----
    R(T) = R_ref * [1 + gamma * (T - T_ref)]
    """
```

### `delta_v_ohm()`

```python
def delta_v_ohm(j: float, T: float, params: OhmicParams) -> float:
    """
    Ohmic voltage drop.

    Parameters
    ----------
    j : float
        Current density [A cm^-2]
    T : float
        Temperature [K]
    params : OhmicParams
        Resistance parameters

    Returns
    -------
    float
        Ohmic voltage drop [V] (always ≥ 0)

    Notes
    -----
    ΔV_ohm = j * R(T)
    """
```

**Example:**

```python
from simulation.ohmic.resistance import delta_v_ohm, OhmicParams

ohmic = OhmicParams(R_ref=1.0, T_ref=298.15, gamma=0.001)
dv = delta_v_ohm(j=0.01, T=300.0, params=ohmic)
```

---

## Thermodynamics Module

Reversible potential for water splitting.

**Location:** `simulation.thermo.reversible_potential`

### `e_rev()`

```python
def e_rev(T: float) -> float:
    """
    Reversible potential for water splitting.

    E_rev = ΔG°(T) / (n * F)

    Uses temperature-dependent Gibbs energy of water formation.

    Parameters
    ----------
    T : float
        Temperature [K]

    Returns
    -------
    float
        Reversible potential [V]

    Notes
    -----
    - E_rev(298.15 K) ≈ 1.229 V
    - E_rev decreases with increasing temperature (~-0.9 mV/K)
    - Valid range: 273-373 K (liquid water)
    """
```

**Example:**

```python
from simulation.thermo.reversible_potential import e_rev

E_rev_25C = e_rev(298.15)  # ≈ 1.229 V
E_rev_60C = e_rev(333.15)  # ≈ 1.198 V
```

---

## Degradation Module

Linear catalyst degradation model with optional temperature acceleration.

**Location:** `simulation.degradation`

### Overview

Degradation is **optional** and controlled via configuration. When enabled, it tracks cumulative charge and applies an additional overpotential offset to both OER and HER.

**Physics:** Catalysts lose active sites due to current flow and chemical degradation. This manifests as increased overpotential for the same current density.

**Model:** Linear overpotential increase with cumulative charge:

```
η_offset = k_deg · Q_cumulative
```

**Optional acceleration:** Arrhenius temperature dependence:

```
dQ/dt = j_op · exp[E_a/k_B · (1/T_ref - 1/T)]
```

### `DegradationTracker`

Stateful tracker that holds cumulative charge and converts it into an overpotential offset. Designed for reuse across multiple simulated years.

```python
tracker = DegradationTracker(k_deg=5e-4, E_a=0.05, T_ref=298.15)
```

**Parameters**

- `k_deg`: Overpotential rise per unit charge [V·cm²/A·h]
- `E_a`: Optional Arrhenius activation energy [eV]; `0.0` disables temperature acceleration
- `T_ref`: Reference temperature [K]
- `Q_cumulative_initial`: Starting charge [A·h/cm²] for checkpoint/resume

#### `calculate_offset()`

Returns the current degradation overpotential [V]:

```
eta_offset = tracker.calculate_offset()
```

#### `update(j_op, dt=1.0, T=298.15)`

Advances cumulative charge by one timestep, applying optional Arrhenius acceleration when `E_a > 0`.

#### `estimate_half_life(j_nominal=0.015, sth_initial=0.12, sth_loss_threshold=0.5)`

Rough lifetime estimate (hours) assuming constant current and linear STH loss. Divide by 8760 for years.

#### `state_dict` / `load_state()`

Serialize/restore tracker state for checkpointing.

#### `from_config(config)`

Factory that returns a tracker when `config.enabled` is true, otherwise `None`.

### Configuration

**Location:** `simulation.config.simulation_config.DegradationConfig`

```yaml
degradation:
  enabled: false # Enable/disable degradation tracking
  k_deg: 5.0e-4 # Degradation rate [V·cm²/A·h]
  E_a: 0.0 # Activation energy [eV] (0 = no T effect)
  T_ref: 298.15 # Reference temperature [K]
```

**Typical scenarios:**

```yaml
# Baseline (no degradation)
degradation:
  enabled: false

# Optimistic (lab champion)
degradation:
  enabled: true
  k_deg: 1.0e-4
  E_a: 0.0

# Realistic (state-of-art)
degradation:
  enabled: true
  k_deg: 5.0e-4
  E_a: 0.05

# Pessimistic (current materials)
degradation:
  enabled: true
  k_deg: 1.0e-3
  E_a: 0.1
```

### Usage in Pipeline

```python
from simulation.degradation import DegradationTracker

tracker = DegradationTracker.from_config(config.degradation)

for hour in range(8760):
    eta_offset = tracker.calculate_offset() if tracker else 0.0

    result = solve_operating_point(
        ...,
        eta_degradation_offset=eta_offset,
        Q_cumulative=tracker.Q_cumulative if tracker else None,
    )

    if tracker:
        tracker.update(result.j_op, dt=1.0, T=T_cell)
```

### Utility: Degradation Lifetime Extrapolation

**Location:** `analysis/utils/degradation_extrapolation.py` (post-processing utility, not core simulation)

For parameter estimation and scenario exploration, use `DegradationExtrapolator` to estimate lifetime from 1-year simulation data:

```python
from analysis.utils import DegradationExtrapolator

# After running 1 year with degradation enabled
extrapolator = DegradationExtrapolator(
    initial_sth=0.120,       # STH at start
    sth_after_1_year=0.110,  # STH after 1 year
)

# Estimate time to 80% efficiency
t_80 = extrapolator.time_to_target_efficiency(0.80)
print(f"Time to 80% efficiency: {t_80:.1f} years")
```

**Key methods:**

- `time_to_target_efficiency(fraction)` — Years to reach target efficiency
- `extrapolate()` — Full analysis with multiple thresholds (80%, 70%, 50%)
- `summary()` — Human-readable report

---

## Solver Module

Operating point solver using voltage balance.

**Location:** `simulation.solver.operating_point`

### `OperatingPointResult`

```python
@dataclass(frozen=True)
class OperatingPointResult:
    """
    Operating point solution.

    Attributes
    ----------
    j_op : float
        Operating current density [A cm^-2]
    V_semi : float
        Semiconductor voltage [V]
    E_rev : float
        Reversible potential [V]
    eta_HER : float
        HER overpotential [V] (includes degradation offset if applicable)
    eta_OER : float
        OER overpotential [V] (includes degradation offset if applicable)
    delta_V_ohm : float
        Ohmic voltage drop [V]
    residual : float
        Voltage balance residual [V] (should be < 1e-6)
    flags : Set[str]
        Diagnostic flags (e.g., 'no_solution', 'low_irradiance')
    iterations : int
        Number of solver iterations used
    Q_cumulative : Optional[float]
        Cumulative charge density [A·h/cm²] (for degradation tracking)
    eta_degradation_offset : float
        Additional overpotential from degradation [V]
    F0 : Optional[float]
        Residual at j=0, F(0) = V_semi(0) − [E_rev + η_deg]. Positive ⇒ over-voltage.
    Fmax : Optional[float]
        Residual at j=j_bracket_max.
    j_bracket_max : Optional[float]
        Upper bracket current density used by solver [A/cm²].
    """

    def calculate_metrics(
        self,
        P_solar_in: float,
        A_cell: float = 1.0,
        sth_basis: Literal["HHV", "LHV"] = "HHV"
    ) -> MetricsResult:
        """
        Calculate hydrogen production metrics for this operating point.

        Convenience method that computes hydrogen production rates and
        solar-to-hydrogen efficiency directly from the operating point solution.

        Parameters
        ----------
        P_solar_in : float
            Incident solar power [W]. Must be >= 0.
        A_cell : float, optional
            Active cell area [m²]. Default: 1.0. Must be > 0.
        sth_basis : {"HHV", "LHV"}, optional
            Heating value basis for STH calculation. Default: "HHV"
            - "HHV": Higher Heating Value (285.83 kJ/mol) — standard for PEC
            - "LHV": Lower Heating Value (241.82 kJ/mol) — ~18% lower than HHV

        Returns
        -------
        MetricsResult
            Hydrogen production and efficiency metrics:
            - n_dot_H2: Molar production rate [mol/s]
            - m_dot_H2: Mass production rate [kg/h]
            - P_H2: Chemical power output [W]
            - P_solar_in: Input solar power [W]
            - sth: Solar-to-hydrogen efficiency [dimensionless, 0–1]
            - sth_basis: Basis used ("HHV" or "LHV")

        Raises
        ------
        ValueError
            If P_solar_in < 0, A_cell <= 0, or sth_basis not in {"HHV", "LHV"}

        Notes
        -----
        This method encapsulates the metrics calculation logic, ensuring
        consistency between the operating point and hydrogen output.

        Examples
        --------
        >>> result = solve_operating_point(cell, T, her, oer, ohmic)
        >>> metrics = result.calculate_metrics(P_solar_in=1000, A_cell=1.0)
        >>> print(f"STH = {metrics.sth:.1%}")
        >>> print(f"H₂ rate = {metrics.m_dot_H2:.4f} kg/h")
        """
```

### `solve_operating_point()`

```python
def solve_operating_point(
    cell: AbstractCell,
    T: float,
    kinetics_her_params: ButlerVolmerParams,
    kinetics_oer_params: ButlerVolmerParams,
    ohmic_params: OhmicParams,
    tol_V: float = 1e-6,
    max_iter: int = 100
) -> OperatingPointResult:
    """
    Solve for steady-state operating point.

    Finds j_op such that:
        V_semi(j_op) = E_rev(T) + η_HER(j_op, T) + η_OER(j_op, T) + ΔV_ohm(j_op, T)

    Uses Brent's method with bracketing in [0, 1.2 * j_sc].

    Parameters
    ----------
    cell : AbstractCell
        Photoabsorber cell (already updated with conditions)
    T : float
        Operating temperature [K]. Must be in range [200, 400] K.
    kinetics_her_params : ButlerVolmerParams
        HER kinetic parameters
    kinetics_oer_params : ButlerVolmerParams
        OER kinetic parameters
    ohmic_params : OhmicParams
        Ohmic resistance parameters
    tol_V : float, optional
        Voltage residual tolerance [V], default 1e-6
    max_iter : int, optional
        Maximum solver iterations, default 100

    Returns
    -------
    OperatingPointResult
        Complete solution with all voltage terms and diagnostic flags

    Notes
    -----
    Flags:
        - 'low_irradiance': j_sc < 1e-9 A/cm², solver skipped
        - 'no_solution': Umbrella flag when no root exists in bracket
        - 'no_solution_over_voltage': F(0) > 0 and F(j_max) > 0 (semiconductor voltage too high across bracket)
        - 'no_solution_under_voltage': F(0) < 0 and F(j_max) < 0 (semiconductor voltage too low across bracket)
        - 'solver_tolerance_exceeded': Convergence not achieved within max_iter
        - 'residual_evaluation_failed': Critical error evaluating voltage balance
    """
```

**Example:**

```python
from simulation.solver.operating_point import solve_operating_point
from simulation.kinetics.butler_volmer import ButlerVolmerParams
from simulation.ohmic.resistance import OhmicParams

# Define parameters
her_params = ButlerVolmerParams(i0_ref=1e-3, T_ref=298.15, E_a=30e3, alpha_a=0.5, alpha_c=0.5, n_electrons=2)
oer_params = ButlerVolmerParams(i0_ref=1e-6, T_ref=298.15, E_a=40e3, alpha_a=0.5, alpha_c=0.5, n_electrons=4)
ohmic = OhmicParams(R_series=1.0, T_ref=298.15, alpha_T=0.0)

# Update cell conditions
cell.update_conditions(T=300.0, G=800.0, AM=1.5)

# Solve operating point
result = solve_operating_point(
    cell=cell,
    T=300.0,
    kinetics_her_params=her_params,
    kinetics_oer_params=oer_params,
    ohmic_params=ohmic
)

print(f"j_op = {result.j_op:.4f} A/cm²")
print(f"V_semi = {result.V_semi:.3f} V")
print(f"Residual = {result.residual:.2e} V")
print(f"Flags: {result.flags}")

# Calculate hydrogen production metrics for this hour
metrics = result.calculate_metrics(
    P_solar_in=800,  # W (incident solar power)
    A_cell=1.0,      # m²
    sth_basis="HHV"
)

print(f"STH efficiency = {metrics.sth:.1%}")
print(f"H₂ production = {metrics.m_dot_H2:.4f} kg/h")
```

---

## Metrics Module

Hydrogen production and efficiency calculations.

**Location:** `simulation.metrics.hydrogen_production`

### Key Functions

#### `MetricsResult`

```python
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
        Heating value basis used: "HHV" or "LHV"
    """
```

#### `calculate_h2_metrics()`

```python
def calculate_h2_metrics(
    j_op: float,
    A_cell: float,
    P_solar_in: float,
    sth_basis: Literal["HHV", "LHV"] = "HHV"
) -> MetricsResult:
    """
    Calculate hydrogen production rate and solar-to-hydrogen efficiency.

    Parameters
    ----------
    j_op : float
        Operating current density [A/cm²]
        Must be >= 0. Values < 1e-12 treated as zero.
    A_cell : float
        Active cell area [m²]
        Must be > 0.
    P_solar_in : float
        Incident solar power [W]
        Must be >= 0.
    sth_basis : {"HHV", "LHV"}, optional
        Heating value basis for STH calculation. Default: "HHV".
        - "HHV": Higher Heating Value (285.83 kJ/mol) - standard for PEC
        - "LHV": Lower Heating Value (241.82 kJ/mol) - gives ~18% lower STH

    Returns
    -------
    MetricsResult
        Dataclass containing production rates, powers, and STH efficiency

    Notes
    -----
    - Uses Faraday's law: n_dot_H2 = I / (2 * F) where I = j_op * A_cell * 1e4
    - STH = P_H2 / P_solar_in where P_H2 = n_dot_H2 * HV
    - HHV is standard for PEC systems (DOE H2A Analysis)
    - Returns STH = 0 if P_solar_in < 1e-6 W (avoid division by zero)
    """
```

**Example:**

```python
from simulation.metrics.hydrogen_production import calculate_h2_metrics

# Single operating point
result = calculate_h2_metrics(
    j_op=0.020,           # 20 mA/cm²
    A_cell=1.0,           # 1 m²
    P_solar_in=1000.0,    # 1000 W (1 sun on 1 m²)
    sth_basis="HHV"       # Standard for PEC
)

print(f"H₂ production: {result.m_dot_H2:.4f} kg/h")
print(f"Chemical power: {result.P_H2:.1f} W")
print(f"STH efficiency: {result.sth:.2%}")

# Compare HHV vs LHV
result_hhv = calculate_h2_metrics(0.020, 1.0, 1000.0, sth_basis="HHV")
result_lhv = calculate_h2_metrics(0.020, 1.0, 1000.0, sth_basis="LHV")
print(f"HHV/LHV ratio: {result_hhv.sth / result_lhv.sth:.3f}")  # ≈ 1.182
```

---

## Pipeline Module

Annual simulation orchestration.

**Location:** `simulation.pipeline.annual_simulation`

### `AnnualResults`

```python
@dataclass(frozen=True)
class AnnualResults:
    """
    Complete annual simulation results.

    Attributes
    ----------
    hourly : pd.DataFrame
        Hourly timeseries with columns:
        - T_amb, T_cell [K]
        - G_poa, dni, dhi, ghi [W m^-2]
        - airmass [-]
        - j_ph, j_op [A cm^-2]
        - V_semi, V_oc [V]
        - E_rev, eta_her, eta_oer, delta_v_ohm [V]
        - h2_mol_per_hour, h2_kg_per_hour
        - sth_hourly
        - flags (boolean columns)

    annual_h2_mol : float
        Total H₂ production [mol/year]
    annual_h2_kg : float
        Total H₂ production [kg/year]
    sth_mean : float
        Average STH efficiency [fraction]
    sth_median : float
        Median STH efficiency [fraction]
    diagnostics : Dict[str, Any]
        Solver statistics and flag summaries
    """
```

### `run_annual_simulation()`

```python
def run_annual_simulation(
    weather_data: pd.DataFrame,
    cell: AbstractCell,
    kinetics_her: ButlerVolmerParams,
    kinetics_oer: ButlerVolmerParams,
    ohmic_params: OhmicParams,
    A_cell: float = 1.0,
    sth_basis: Literal["HHV", "LHV"] = "HHV",
    k_temp: float = 0.01
) -> AnnualResults:
    """
    Run complete annual PEC simulation.

    Parameters
    ----------
    weather_data : pd.DataFrame
        Weather timeseries with columns:
        - "poa_global" [W m^-2]
        - "T_amb" [K]
        - "airmass" [-] (optional, computed if missing)
        Index must be UTC hourly DatetimeIndex
    cell : AbstractCell
        Photoabsorber cell instance
    kinetics_her : ButlerVolmerParams
        HER parameters
    kinetics_oer : ButlerVolmerParams
        OER parameters
    ohmic_params : OhmicParams
        Resistance parameters
    A_cell : float, optional
        Cell area [m²], default 1.0
    sth_basis : {"HHV", "LHV"}, optional
        STH calculation basis, default "HHV"
    k_temp : float, optional
        Thermal resistance coefficient [K/(W/m²)], default 0.01
        Controls cell heating: T_cell = T_amb + k_temp * G_poa
        Set to 0 for ambient approximation (T_cell = T_amb)

    Returns
    -------
    AnnualResults
        Complete simulation results

    Notes
    -----
    Pipeline sequence:
    1. Validate input data
    2. For each hour:
       a. Compute cell temperature: T_cell = T_amb + k_temp * G_poa
       b. Update cell conditions (T_cell, G, AM)
       c. Solve operating point
       d. Calculate metrics
    3. Aggregate annual totals
    4. Compile diagnostics
    """
```

**Example:**

```python
from simulation.pipeline.annual_simulation import run_annual_simulation

# Prepare inputs
weather_df = weather_ts.to_dataframe()
cell = TandemCell(...)

# Run simulation
results = run_annual_simulation(
    weather_data=weather_df,
    cell=cell,
    kinetics_her=config.kinetics.her,
    kinetics_oer=config.kinetics.oer,
    ohmic_params=config.ohmic,
    A_cell=1.0,
    sth_basis="lhv"
)

# Access results
print(f"Annual H₂: {results.annual_h2_kg:.2f} kg")
print(f"STH (mean): {results.sth_mean:.2%}")

# Export hourly data
results.hourly.to_csv("hourly_output.csv")
```

---

## Core Utilities

### Constants

**Location:** `simulation.core.constants`

```python
# Physical constants
k_B = 1.380649e-23    # Boltzmann constant [J K^-1]
q = 1.602176634e-19   # Elementary charge [C]
h = 6.62607015e-34    # Planck constant [J s]
c = 299792458.0       # Speed of light [m s^-1]
N_A = 6.02214076e23   # Avogadro constant [mol^-1]

# Conversion functions
def nm_to_eV(wavelength_nm: float) -> float:
    """Convert wavelength [nm] to photon energy [eV]."""

def eV_to_nm(energy_eV: float) -> float:
    """Convert photon energy [eV] to wavelength [nm]."""
```

### Numerics

**Location:** `simulation.core.numerics`

```python
def trapz_weights(wl: np.ndarray) -> np.ndarray:
    """
    Compute trapezoidal integration weights.

    Parameters
    ----------
    wl : np.ndarray
        Wavelength grid [nm], must be monotonically increasing

    Returns
    -------
    np.ndarray
        Integration weights, shape matches wl
    """
```

---

## Common Usage Patterns

### Pattern 1: Complete Annual Simulation from Config

```python
from simulation.config.simulation_config import SimulationConfig
from simulation.weather.pvgis_api import PVGISWeatherSource
from simulation.pipeline.annual_simulation import run_annual_simulation

# Load configuration
config = SimulationConfig.from_yaml("config/baseline_tandem.yaml")

# Fetch weather
weather_source = PVGISWeatherSource()
weather_ts = weather_source.fetch(
    site=config.site,
    year=2023,
    geometry=config.geometry
)
weather_df = weather_ts.to_dataframe()

# Instantiate cell
if config.cell.cell_type == "tandem":
    from simulation.semiconductor.tandem_cell import TandemCell
    from simulation.semiconductor.single_junction_cell import SingleJunctionCell

    top = SingleJunctionCell(**config.cell.tandem.top_cell.dict())
    bottom = SingleJunctionCell(**config.cell.tandem.bottom_cell.dict())
    cell = TandemCell(top_cell=top, bottom_cell=bottom)
else:
    from simulation.semiconductor.single_junction_cell import SingleJunctionCell
    cell = SingleJunctionCell(**config.cell.single_junction.dict())

# Run simulation
results = run_annual_simulation(
    weather_data=weather_df,
    cell=cell,
    kinetics_her=config.kinetics.her,
    kinetics_oer=config.kinetics.oer,
    ohmic_params=config.ohmic,
    A_cell=config.settings.cell_area,
    sth_basis=config.settings.sth_basis
)

# Analyze
print(f"Annual H₂: {results.annual_h2_kg:.2f} kg/year")
print(f"STH (mean): {results.sth_mean:.2%}")
results.hourly.to_csv("output.csv")
```

### Pattern 2: Custom Cell Implementation

To implement a custom photoabsorber, satisfy the `AbstractCell` protocol:

```python
from simulation.core.interfaces import AbstractCell

class MyCustomCell(AbstractCell):
    """Custom cell implementation."""

    def __init__(self, ...):
        # Initialize parameters
        self._T = None
        self._G = None
        self._AM = None

    def update_conditions(self, T: float, G: float, AM: float) -> None:
        """Store operating conditions."""
        self._T = T
        self._G = G
        self._AM = AM

    def voltage(self, j: float) -> float:
        """Return voltage at current density j [V]."""
        # Your custom V(j) model
        return ...

    def jsc(self) -> float:
        """Return short-circuit current [A cm^-2]."""
        # Your custom j_sc model
        return ...

    def voc(self) -> float:
        """Return open-circuit voltage [V]."""
        # Your custom V_oc model
        return ...

# Use in pipeline
custom_cell = MyCustomCell(...)
results = run_annual_simulation(weather_data=..., cell=custom_cell, ...)
```

### Pattern 3: Accessing Hourly Results

```python
# After running simulation
hourly_df = results.hourly

# Filter daytime hours
daytime = hourly_df[hourly_df["G_poa"] > 50]

# Analyze voltage breakdown
import matplotlib.pyplot as plt

fig, ax = plt.subplots()
ax.plot(daytime["E_rev"], label="E_rev")
ax.plot(daytime["eta_her"].abs(), label="|η_HER|")
ax.plot(daytime["eta_oer"], label="η_OER")
ax.plot(daytime["delta_v_ohm"], label="ΔV_ohm")
ax.plot(daytime["V_semi"], label="V_semi", linewidth=2)
ax.set_ylabel("Voltage [V]")
ax.legend()
plt.show()

# Check flags
flag_columns = [col for col in hourly_df.columns if col.startswith("flag_")]
flag_summary = hourly_df[flag_columns].sum()
print(flag_summary)
```

### Pattern 4: Parametric Study

```python
import pandas as pd

results_list = []

for R_ohm in [0.1, 0.5, 1.0, 2.0]:
    ohmic = OhmicParams(R_ref=R_ohm, T_ref=298.15, gamma=0.0)

    res = run_annual_simulation(
        weather_data=weather_df,
        cell=cell,
        kinetics_her=her_params,
        kinetics_oer=oer_params,
        ohmic_params=ohmic,
        A_cell=1.0
    )

    results_list.append({
        "R_ohm": R_ohm,
        "h2_kg": res.annual_h2_kg,
        "sth_mean": res.sth_mean
    })

summary = pd.DataFrame(results_list)
print(summary)
```

---

## Extension Points

The framework is designed for extensibility via clean interfaces.

### Adding New Cell Models

Implement the `AbstractCell` protocol (see Pattern 2 above). No changes to solver or pipeline required.

### Cell Temperature Model

The `metrics/temperature_models.py` module provides:

```python
def compute_cell_temperature(
    T_amb: np.ndarray,
    G_poa: np.ndarray,
    k_temp: float = 0.01
) -> np.ndarray:
    """
    Compute PEC cell operating temperature.

    T_cell = T_amb + k_temp * G_poa

    Parameters
    ----------
    T_amb : np.ndarray
        Ambient temperature [K].
    G_poa : np.ndarray
        Plane-of-array irradiance [W/m²].
    k_temp : float, default=0.01
        Thermal resistance coefficient [K/(W/m²)].

        Typical values for PEC reactors:
        - k_temp = 0.000: Ambient approximation (T_cell = T_amb)
        - k_temp = 0.005: Well-cooled flow reactor
        - k_temp = 0.010: Moderate cooling (default)
        - k_temp = 0.030: Poor cooling or greenhouse effect

    Returns
    -------
    np.ndarray
        Cell temperature [K].
    """
```

**Configuration:**

```yaml
temperature_model:
  k_temp: 0.01 # K/(W/m²)
```

**Usage in pipeline:**

Pass `k_temp` parameter to `run_annual_simulation()`:

```python
results = run_annual_simulation(
    weather_data=weather_df,
    cell=cell,
    kinetics_her=kinetics_her,
    kinetics_oer=kinetics_oer,
    ohmic_params=ohmic_params,
    k_temp=0.01  # Set to 0 for ambient approximation
)
```

**Physical Notes:**

PEC systems have lower `k_temp` than PV panels (~0.03-0.04) due to water-semiconductor contact providing superior heat transfer. Unlike PV-specific models (Ross, Faiman), this model does not require NOCT or wind speed, which are irrelevant for water-cooled PEC systems.

### Adding Stacked Tandem Optics

The `TandemCell` class accepts `tandem_mode="stacked"`. To implement:

1. Modify `TandemCell.update_conditions()` to filter spectrum:
   - Top cell receives full spectrum
   - Bottom cell receives spectrum filtered by top cell absorption
2. Requires spectral integration (consider reviving IPCE-based approach)

### Alternative Weather Sources

Implement a class with `.fetch()` method returning `WeatherTimeseries`:

```python
class MyWeatherSource:
    def fetch(self, site, year, geometry, **kwargs) -> WeatherTimeseries:
        # Your implementation
        return WeatherTimeseries(...)
```

### Export Formats

Add export functions in `io/` module:

```python
def export_to_hdf5(results: AnnualResults, filepath: str) -> None:
    """Export results to HDF5."""
    ...
```

---

**End of API Reference**

For additional details, consult:

- Module source code (all functions have comprehensive NumPy-style docstrings)
- `GoldenSet.md` for test acceptance criteria
- `Dependencies.md` for package requirements
- `FolderMap.md` for project structure
