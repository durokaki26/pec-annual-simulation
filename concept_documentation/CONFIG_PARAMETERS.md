# PEC YAML Configuration Parameters

Purpose: reference for every YAML field the simulator ingests (validated by `SimulationConfig`), with units and the equations that consume them. Formulas use the same symbols as the code; see the referenced modules for implementation details.

## Top-level YAML layout

- `site`: geographic metadata for weather.
- `cells`: library of absorber definitions; referenced by `cell_config`.
- `geometry`: module tilt/azimuth for irradiance transposition.
- `reference_conditions`: standard test point used for scaling.
- `cell_config`: selects cells and optical coupling mode.
- `kinetics`: Butler–Volmer parameters for HER/OER.
- `ohmic`: area-specific series resistance.
- `temperature_model`: ambient → device temperature mapping.
- `degradation`: optional linear overpotential growth.
- `simulation`: run-time settings (year, area, basis, outputs).

Code: [`src/simulation/config/simulation_config.py`](src/simulation/config/simulation_config.py)

## Blocks and parameters

### site

- `latitude` [°], `longitude` [°], `altitude` [m], `name` [str].
- Used only for weather retrieval/POA; no equations here.

### geometry

- `tilt` [° from horizontal], `azimuth` [° from north].
- Drives plane-of-array irradiance calculation (see `simulation.solar`).

### reference_conditions

- `G_ref` [W m⁻²]: irradiance at which `j_sc_ref`/`V_oc_ref` are defined.
- `T_ref` [K]: temperature at which the reference diode parameters are valid.

### cells (library entries)

Fields per absorber definition:

- `Eg` [eV]: bandgap used by spectral/stacking correction.
- `j_sc_ref` [A cm⁻²]: short-circuit current density at `(G_ref, T_ref)`.
- `V_oc_ref` [V]: open-circuit voltage at `(G_ref, T_ref)`.
- `n` [-]: diode ideality factor.
- `temp_coeff_jsc` [1/K] ≡ $\alpha_J$: relative slope of photocurrent vs. $T$.
- `temp_coeff_voc` [V/K] ≡ $\beta_{\mathrm{Voc}}$: slope of $V_\mathrm{oc}$ vs. $T$.
- `source`, `notes`: free-text provenance.
- `Rs` [Ω·cm², optional]: series resistance for that cell; defaults to 0 if omitted. It only appears inside the diode equation as an ohmic drop term $j R_s$.

Equations (single-junction diode), implemented in [`/src/simulation/semiconductor/single_junction.py`](src/simulation/semiconductor/single_junction.py):

- Photocurrent scaling: $j_{ph}(T,G) = j_{sc,ref}\,\frac{G}{G_{ref}}\,\left[1 + \alpha_J (T - T_{ref})\right]$.
- Open-circuit voltage: $V_{oc}(T) = V_{oc,ref} + \beta_{\mathrm{Voc}} (T - T_{ref})$.
- Saturation current: $j_0(T) = \dfrac{j_{ph}(T,G)}{\exp\!\left(\dfrac{q\,V_{oc}(T)}{n k_B T}\right) - 1}$.
- Diode equation (no shunt, optional series resistance `Rs`): $j = j_{ph} - j_0\,\left[\exp\!\left(\dfrac{V + j R_s}{n V_T}\right) - 1\right]$, with $V_T = k_B T / q$.

### cell_config

- `type`: `"single"` or `"tandem"`.
- `tandem_mode` (tandem only): `"parallel_light"` (both cells see same POA) or `"stacked"` (top filters spectrum; uses `f_stack(Eg_top, Eg_bottom)` from `simulation.solar.spectral_correction`).
- `top_cell`, `bottom_cell`: names pointing into `cells` (tandem).
- `cell`: name pointing into `cells` (single).

### kinetics

Mapped to Butler–Volmer parameters in [`src/simulation/kinetics/butler_volmer.py`](src/simulation/kinetics/butler_volmer.py):

- `j0` [A cm⁻²] ≡ $i_{0,ref}$ at `T_ref`.
- `Ea` [eV]: activation energy for Arrhenius scaling.
- `alpha` [-]: charge-transfer coefficient ($\alpha_a = \alpha_c = \alpha$ in this model).
- `T_ref` [K]: reference temperature for `j0`.

Each electrode has its own block: `kinetics.her` (cathode) and `kinetics.oer` (anode). They are mapped independently into HER/OER Butler–Volmer parameter sets.

Key relations:

- Arrhenius exchange current: $i_0(T) = i_{0,ref} \exp\!\left[-\dfrac{E_a}{R}\left(\dfrac{1}{T} - \dfrac{1}{T_{ref}}\right)\right]$ (with $E_a$ converted from eV to J/mol).
- Butler–Volmer implicit solve for overpotential $\eta$: $j = i_0(T)\,\left[\exp\!\left(\dfrac{\alpha_a n F \eta}{R T}\right) - \exp\!\left(-\dfrac{\alpha_c n F \eta}{R T}\right)\right]$.

### ohmic

Used in [`src/simulation/ohmic/resistance.py`](src/simulation/ohmic/resistance.py):

- `R_series` [Ω·cm²] ≡ $R_{areal,ref}$ at `T_ref = 298.15\,\text{K}`.
- Temperature scaling (α fixed to 0.01 K⁻¹ in `SimulationConfig.create_ohmic_params`): $R_{areal}(T) = \dfrac{R_{areal,ref}}{1 + \alpha\,(T - T_{ref})}$.
- Voltage drop: $\Delta V_{ohm} = j\,R_{areal}(T)$.

### temperature_model

From [`src/simulation/metrics/temperature_models.py`](src/simulation/metrics/temperature_models.py):

- `k_temp` [K/(W m⁻²)]: linear heat-up coefficient for water-cooled PEC.
- Cell temperature: $T_{cell} = T_{amb} + k_{temp}\,G_{poa}$.

Example ranges: `k_temp = 0.000` (ambient approximation), `0.005` (well-cooled flow reactor), `0.010` (default moderate cooling), `0.030` (poor cooling or greenhouse effect).

### degradation (optional)

From [`src/simulation/degradation.py`](src/simulation/degradation.py):

- `enabled` [bool]: turn degradation tracking on/off.
- `k_deg` [V·cm²/A·h]: linear slope that converts cumulative charge passed into extra overpotential.
- Scenario-calibrated values (tested in this repository):
  - Baseline (Scenario 0): `k_deg = 3.33e-2` → ~5.0 years
  - Good (Scenario 1): `k_deg = 2.72e-2` → ~10.0 years
  - Optimistic (Scenario 2): `k_deg = 2.20e-2` → ~20.1 years
  - Standard Rieth reference: `k_deg = 5.0e-4` (minimal degradation)
- `E_a` [eV], `T_ref` [K]: optional Arrhenius acceleration; use when hotter operation is known to speed degradation.

Relations and intent:

- Overpotential offset added to the voltage balance each hour: $\eta_{deg} = k_{deg}\,Q_{cum}$.
- Charge accumulation per time step (default $\Delta t = 1$ h): $Q_{cum}(t+\Delta t) = Q_{cum}(t) + j_{op}\,\Delta t\,\exp\!\left(\dfrac{E_a}{k_B}\left(\dfrac{1}{T_{ref}} - \dfrac{1}{T}\right)\right)$, with $k_B$ in eV/K.
- Use `E_a = 0` to disable temperature acceleration while still tracking linear loss; set `enabled: false` to ignore degradation entirely.

### simulation

- `year` [int]: weather year to fetch/use.
- `cell_area` [m²]: illuminated area; power/current densities are converted internally (metrics handle m² ↔ cm² via $1\,\text{m}^2 = 10^4\,\text{cm}^2$).
- `sth_basis` {`HHV`, `LHV`}: basis for STH conversion factor.
- `output_dir` [path, optional]: where pipeline writes CSV/plots if enabled.

## Notes on units and conventions

- Temperatures are always Kelvin in-core; convert °C → K in inputs.
- Current densities are A cm⁻² everywhere in the core; only metrics convert to m² when needed for annual hydrogen yield.
- Time resolution is hourly (8760/8784 points per year); `dt = 1 h` in the degradation accumulator and solver.

## Minimal example skeleton

```yaml
site:
  latitude: ...
  longitude: ...
  altitude: ...
  name: ...

cells:
  my_top:
    Eg: ...
    j_sc_ref: ...
    V_oc_ref: ...
    n: ...
    temp_coeff_jsc: ...
    temp_coeff_voc: ...

geometry:
  tilt: ...
  azimuth: ...

reference_conditions:
  G_ref: 1000.0
  T_ref: 298.15

cell_config:
  type: tandem
  tandem_mode: stacked
  top_cell: my_top
  bottom_cell: my_bottom

kinetics:
  her: { j0: ..., Ea: ..., alpha: 0.5, T_ref: 298.15 }
  oer: { j0: ..., Ea: ..., alpha: 0.5, T_ref: 298.15 }

ohmic:
  R_series: ...

temperature_model:
  k_temp: 0.01

degradation:
  enabled: false

simulation:
  year: 2023
  cell_area: 1.0
  sth_basis: HHV
```
