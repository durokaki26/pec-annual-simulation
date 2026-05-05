# PEC Simulation Concept (Equation-First)

This document describes the 0D photoelectrochemical (PEC) water‑splitting simulation at the model level. It focuses on governing equations, variables, units, assumptions, and solver criteria, omitting code identifiers. It is designed for LLM ingestion to reproduce the modeling logic accurately.

## Scope & Pipeline

Hourly steady operating point per timestamp (UTC, hourly index):

Weather → Solar → Semiconductor → Kinetics → Ohmic → Thermo → Solver → Metrics → Degradation

## Conventions

- Time: hourly `DatetimeIndex` UTC
- Spectral irradiance: W·m⁻²·nm⁻¹; POA/irradiance `G_poa`: W·m⁻²
- Temperature `T`: K (inputs in °C converted to K upstream)
- Current densities `j`: A·cm⁻²; Voltages: V
- Area `A_cell`: m²; conversion `cm² → m²` only in metrics via ×1e4
- Flags (boolean): `low_irradiance`, `no_solution`, `solver_tolerance_exceeded`, `residual_evaluation_failed`

## Input Data & Configuration

### Weather Timeseries Input

Required fields (hourly, UTC, 8760 or 8784 entries per year):

| Field        | Unit  | Type               | Description                                      |
| ------------ | ----- | ------------------ | ------------------------------------------------ |
| `time_index` | —     | `pd.DatetimeIndex` | UTC hourly, freq='H'                             |
| `poa_global` | W·m⁻² | array              | Plane-of-array global irradiance (G)             |
| `T_amb`      | K     | array              | Ambient temperature (°C converted to K upstream) |
| `airmass`    | —     | array              | Optical airmass (AM); see below                  |

### Airmass Computation

Airmass (AM) is derived from sun position and panel geometry:

- **Formula:** $AM = \dfrac{1}{\cos(\theta_z)}$ where $\theta_z$ is the sun's zenith angle.
- **Solar geometry:** Compute sun position (altitude, azimuth) from latitude, longitude, elevation, and timestamp using standard algorithms (e.g., PVLIB, PySPA).
- **Day/night detection:** Sun elevation $< -0.833°$ or GHI $< 1$ W/m² → classify as night, flag as `low_irradiance`.
- **Reference spectrum:** AM$_{\text{ref}}=1.5$ (standard mid-latitude clear-sky); used as normalization baseline for spectral corrections.

### Configuration File (YAML) — Minimal Example

```yaml
site:
  name: "Example Site"
  latitude: 40.0 # [degrees N]
  longitude: -105.0 # [degrees E]
  elevation: 1600 # [meters]

geometry:
  tilt_deg: 30.0 # [degrees from horizontal]
  azimuth_deg: 180.0 # [degrees; 0=N, 90=E, 180=S, 270=W]

reference:
  T_ref: 298.15 # [K]
  G_ref: 1000.0 # [W m⁻²]
  AM_ref: 1.5

cell:
  cell_type: "single_junction" # or "tandem"
  single_junction:
    top:
      name: "GaAs"
      bandgap_eV: 1.42
      jsc_ref: 0.012 # [A cm⁻²] @ (T_ref, G_ref, AM_ref)
      voc_ref: 1.1 # [V]
      ff_ref: 0.88
      n: 1.0
      Ea_eV: 1.5 # [eV]
      alpha_j: -0.0001 # [A cm⁻² K⁻¹]
      a_ff: -0.002 # [K⁻¹]
      b_ff: -0.0001 # [(W m⁻²)⁻¹]
      beta_am: 0.0 # Spectral correction (0 = disabled)

kinetics:
  her:
    i0_ref: 1e-12 # [A cm⁻²]
    T_ref: 298.15
    Ea_eV: 0.15 # [eV]
    alpha: 0.5
  oer:
    i0_ref: 1e-8
    T_ref: 298.15
    Ea_eV: 0.3
    alpha: 0.5

ohmic:
  R_ref: 10.0 # [Ω cm²]
  T_ref: 298.15
  gamma: 1.0

temperature:
  k_temp: 0.01 # [K/(W m⁻²)]

settings:
  cell_area: 1.0 # [m²]
  sth_basis: "HHV" # or "LHV"

degradation:
  k_deg: 0.001 # [V cm² (A h)⁻¹]
  Ea_deg_eV: 0.0 # [eV]; 0 = no temperature acceleration
```

Scenario-calibrated `k_deg` values (tested in this repository):

- Baseline (Scenario 0): 3.33e-2 → ~5.0 years
- Good (Scenario 1): 2.72e-2 → ~10.0 years
- Optimistic (Scenario 2): 2.20e-2 → ~20.1 years
- Standard Rieth reference: 5.0e-4 (minimal degradation)

## Solar: Spectral Corrections

### Spectral Correction Factor

- Bandgap cutoff wavelength: $\lambda_c(E_g) = \dfrac{hc}{E_g q}$ (reported in nm when multiplied by 1e9)
- Above‑bandgap power for spectrum `(\lambda, S(\lambda))`:
  $P_{\ge E_g} = \int_{\lambda \le \lambda_c} S(\lambda)\, d\lambda$ (numerically trapezoidal)
- Spectral correction vs AM:
  $M_\text{spec}(AM; E_g) = \dfrac{P_{\ge E_g}(AM)}{P_{\ge E_g}(AM=1.5)} \ge 0$
  - Universal method: AM‑sampled spectra under standard atmospheres; linear interpolation; clamp $\ge 0$.
  - Site‑specific method: spectra sampled for given site + geometry; linear interpolation; clamp $\ge 0$.

### SPECTRL2 Spectral Model

Data source and method:

- **Model:** SPECTRL2 (Simple Spectral Model version 2, NREL); clear‑sky direct normal and diffuse spectral irradiance.
- **Pre-computation:** Spectra [W·m⁻²·nm⁻¹] tabulated for discrete airmass values (AM = 0.0, 0.5, 1.0, 1.5, 2.0, ..., 10.0).
- **Wavelength range:** Typically 280–4000 nm at 1 nm resolution.
- **User AM interpolation:** For user airmass AM, interpolate linearly between nearest tabulated spectra.
- **Disabling spectral correction:** Set $\beta_{am} = 0$ in cell config to use $M_{\text{spec}}(AM) = 1$ (ignore spectrum, constant efficiency).
- **Implementation note:** If implementing from scratch, either pre‑tabulate SPECTRL2 spectra (from literature or NREL tools) or use external library (PVLIB-python, Spectrl2 API, etc.).

### Stacked Tandem Transmission

For a stacked tandem with top `E_{g,top}` and bottom `E_{g,bot}`:

- **Computation basis:** $f_\text{stack}(AM)$ is computed from **power spectrum** $S(\lambda)$ [W·m⁻²·nm⁻¹].
  - Conversion to photon flux: $\varphi(\lambda) = S(\lambda) \cdot \lambda / (hc)$ [photons·m⁻²·s⁻¹·nm⁻¹]
  - For current calculations, both power-based and photon-flux-based integrations yield equivalent $f_\text{stack}$ when properly normalized.
- Window power: $P_{[E_{g,bot}, E_{g,top})}(AM) = \int_{\lambda_{low} < \lambda \le \lambda_{high}} S(\lambda,AM)\, d\lambda$
  where $\lambda_{low} = hc/E_{g,top}$ and $\lambda_{high} = hc/E_{g,bot}$
- Full bottom power: $P_{\ge E_{g,bot}}(AM) = \int_{\lambda \le \lambda_{high}} S(\lambda,AM)\, d\lambda$
- Transmission factor: $f_\text{stack}(AM) = \dfrac{P_{[E_{g,bot}, E_{g,top})}(AM)}{P_{\ge E_{g,bot}}(AM)} \in [0,1]$
- Bottom effective irradiance in stacked mode: $G_{\text{bottom}} = f_\text{stack}(AM)\, G$; bottom still applies its own $M_\text{spec}(AM)$.

## Semiconductor: Illuminated Diode Model

### Cell Model Parameter Initialization

**Input parameters** (from CellDefinition in YAML config):

- Bandgap: $E_g$ [eV]
- Reference short‑circuit current: $j_{ph,ref}$ [A·cm⁻²] at $(T_{ref}, G_{ref}, AM_{ref})$
- Reference open‑circuit voltage: $V_{oc,ref}$ [V] at $(T_{ref}, G_{ref})$
- Reference fill factor: $FF_{ref}$ [dimensionless, 0–1] at $(T_{ref}, G_{ref})$
- Temperature coefficient for $j_{ph}$: $\alpha_J$ [A·cm⁻²·K⁻¹] (usually $< 0$)
- Temperature coefficients for FF: $a_{ff}$ [K⁻¹], $b_{ff}$ [(W·m⁻²)⁻¹]
- Ideality factor: $n$ [dimensionless, typically 1]
- Activation energy for saturation current: $E_a$ [eV]

**Derived quantities at reference conditions:**

1. **Saturation current density** (from diode equation inversion):
   $$j_0(T_{ref}, G_{ref}) = \frac{j_{ph,ref}}{\exp(V_{oc,ref} / (n V_T)) - 1}$$
   where $V_T = k_B T_{ref} / q \approx 0.02586$ V at $T_{ref} = 298.15$ K.

2. **Series resistance** (from fill factor):
   $$R_s \approx \frac{n k_B T_{ref}}{q} \cdot \frac{1 - FF_{ref}}{FF_{ref}} \cdot \frac{1}{j_{ph,ref}} \quad [\Omega\text{·cm}^2]$$
   (Alternatively, obtain from datasheet if available.)

**Constants:** $k_B = 1.380649 \times 10^{-23}$ J·K⁻¹, $q = 1.602176634 \times 10^{-19}$ C.

### Illuminated Diode Equation

Variables: `n` (ideality), `R_s` (series resistance, Ω·cm²), `T_ref`, `G_ref`, `j_ph_ref` (A·cm⁻²), `\alpha_J` (K⁻¹), `\beta_{Voc}` (V·K⁻¹). Constants: $k_B$, $q$, $V_T = k_B T / q$.

- Photocurrent scaling (with optional spectral correction):
  Applied to irradiance: $G_{\text{eff}} = G \cdot M_{\text{spec}}(AM; E_g)$

  Then: $j_{ph}(T,G_{\text{eff}}) = j_{ph,ref}\, \Big(\dfrac{G_{\text{eff}}}{G_{ref}}\Big)\, \big[1 + \alpha_J (T - T_{ref})\big]$

  Combined form: $j_{ph}(T,G,AM) = j_{ph,ref}\, \Big(\dfrac{G}{G_{ref}}\Big)\, \big[1 + \alpha_J (T - T_{ref})\big] \cdot M_{\text{spec}}(AM; E_g)$

  where $M_{\text{spec}}(AM; E_g)$ is the spectral correction factor (= 1 if spectral correction disabled).

- Open‑circuit voltage scaling:
  $V_{oc}(T) = V_{oc,ref} + \beta_{Voc} (T - T_{ref})$
- Saturation current from $j_{ph}$ and $V_{oc}$:
  $j_0(T) = \dfrac{j_{ph}(T,G)}{\exp\!\big(\dfrac{V_{oc}(T)}{n V_T}\big) - 1}$
- Illuminated diode with series resistance (current domain):
  $j = j_{ph} - j_0\left[\exp\!\Big(\dfrac{V + j R_s}{n V_T}\Big) - 1\right]$
- Voltage at given `j` (operational constraint $0 \le j \le j_{ph}$): implicit inversion of the above, implemented via the closed form:
  $V(j,T) = n V_T \ln\!\Big(1 + \dfrac{j_{ph} - j}{j_0}\Big) - j R_s$
- Short‑circuit: $j_{sc} = j_{ph}$; Open‑circuit: $V_{oc}(T)$;
- Tandem series connection: $j$ equal through both subcells, $V_{tot}(j) = V_{top}(j) + V_{bottom}(j)$; $j_{sc,tot} = \min(j_{sc,top}, j_{sc,bottom})$, $V_{oc,tot} = V_{oc,top} + V_{oc,bottom}$.

**Electrical power** (used in metrics):
$$P_{\text{elec}}(j) = V_{\text{semi}}(j) \times j \times A_{\text{cell}} \times 10^4 \quad [\text{W}]$$
where $V_{\text{semi}}(j)$ is the semiconductor voltage at current density $j$ [A·cm⁻²], $A_{\text{cell}}$ is the cell area [m²], and $10^4$ is the unit conversion factor [cm²/m²].

## Kinetics: Butler–Volmer + Arrhenius

Constants: Faraday $F$, gas constant $R$.

- Butler–Volmer current–overpotential:
  $j(\eta, T) = i_0(T) \big[\exp(\alpha_a n F \eta / (R T)) - \exp(-\alpha_c n F \eta / (R T))\big]$
- Arrhenius exchange current:
  $i_0(T) = i_{0,ref} \exp\!\Big(-\dfrac{E_a}{R}\big(\dfrac{1}{T} - \dfrac{1}{T_{ref}}\big)\Big)$
  with $E_a$ in J·mol⁻¹ (internal conversion from eV via $E_a[\mathrm{J/mol}] = E_a[\mathrm{eV}]\,F$).
- HER (cathodic) overpotential magnitude for operating $j \ge 0$:
  invert BV with $j_{cat} = -j$ and return $|\eta|$.
- OER (anodic) overpotential for operating $j \ge 0$:
  invert BV with $j_{an} = +j$ and return $\eta \ge 0$.
- Tafel initial guess (used inside inversion): $\eta \approx b\,\log_{10}(\tfrac{|j|}{i_0})$ with $b = \dfrac{2.303 R T}{\alpha_{eff} n F}$ where $\alpha_{eff}=\alpha_a$ for anodic, $\alpha_c$ for cathodic.
- Valid temperature range: $T \in [200, 400]$ K.

## Ohmic Loss: Areal Resistance

- **Temperature scaling (power-law, as implemented):**
  $R_{areal}(T) = R_{areal,ref}\,\Big(\dfrac{T_{ref}}{T}\Big)^{\gamma}$, with $\gamma \ge 0$

  Physical interpretation: $\gamma > 0$ means resistance decreases with temperature (ionic conductivity increases). Typical $\gamma \in [0, 2]$.

- Ohmic drop:
  $\Delta V_{ohm}(j,T) = j\, R_{areal}(T)$, non‑negative for $j\ge 0$.

## Thermodynamics: Reversible Potential

- **Linear temperature dependence (as implemented):**
  $E_{rev}(T) = 1.229\ \text{V} + (-0.84\times10^{-3}\ \text{V·K}^{-1})\, (T - 298.15\ \text{K})$

  This linear approximation around 298.15 K is derived from the temperature-dependent Gibbs free energy of water formation and is accurate to ±1 mV over the range 273–373 K.

  Physical interpretation: $E_{rev}$ decreases with temperature due to the negative entropy change of the water-splitting reaction ($\Delta S^\circ \approx -163$ J·mol⁻¹·K⁻¹).

- Heating values of H₂ (used in metrics): HHV = 285.83 kJ·mol⁻¹, LHV = 241.82 kJ·mol⁻¹.

## Temperature Model (Cell)

- Linear irradiance heating model:
  $T_{cell} = T_{amb} + k_{temp}\, G_{poa}$, with typical $k_{temp}\in[0.005,\ 0.03]$ K·(W·m⁻²)⁻¹ for PEC; default 0.01.

## Operating Point Solver

Solve for $j_{op}$ such that semiconductor voltage balances thermodynamic + kinetic + ohmic + degradation losses:

- Residual:
  $F(j) = V_{semi}(j) - \Big[E_{rev}(T) + \eta_{HER}(j,T) + \eta_{OER}(j,T) + \eta_{deg} + \Delta V_{ohm}(j,T)\Big]$

  where $\eta_{deg}$ is the **single system degradation offset** (not split between HER/OER).

- Solution criteria: find root $F(j)=0$ using Brent's method in bracket $j\in[0, j_{max}]$ where:
  $j_{max} = \beta \cdot j_{sc}$ with $\beta = 1 - 10^{-12}$ (strictly below $j_{sc}=j_{ph}$ to avoid invalid $V_{semi}$ evaluation).
- Tolerance: $|F(j_{op})| < 10^{-6}$ V.
- **Edge cases and error handling:**
  - **No sign change in bracket:** If $F(0) > 0$ and $F(j_{max}) > 0$, no root exists in the bracket. Set $j_{op}=0$ and flag `no_solution` (physical interpretation: cell cannot sustain water splitting at this condition).
  - **Low irradiance:** If $j_{sc} < 10^{-9}$ A·cm⁻² (effectively zero), skip root-finding, set `low_irradiance` flag, and return $j_{op}=0$.
  - **Night or missing weather:** If input data unavailable, flag `input_missing` and return $j_{op}=0$.
  - **Residual evaluation failure:** If any term in $F(j)$ raises an exception (e.g., logarithm of negative in BV inversion, division by zero), catch exception, flag `residual_evaluation_failed`, and return $j_{op}=0$.
  - **Convergence failure:** If Brent's method exhausts max iterations without achieving the tolerance, either accept the best-effort solution or flag `solver_tolerance_exceeded` and return $j_{op}=0$ (depending on implementation choice).

## Metrics: Hydrogen & STH

Convert operating point to hydrogen production and solar‑to‑hydrogen efficiency.

**Constants:** Faraday $F=96485.33$ C·mol⁻¹; molar mass $M_{H2}=2.016\times10^{-3}$ kg·mol⁻¹; HHV = 285.83 kJ·mol⁻¹; LHV = 241.82 kJ·mol⁻¹.

**Step 1: Total current from current density**
$$I = j_{op} \times A_{\text{cell}} \times 10^4 \quad [\text{A}]$$
where $j_{op}$ [A·cm⁻²], $A_{\text{cell}}$ [m²].

**Step 2: Molar H₂ production rate**
$$\dot{n}_{H2} = \frac{I}{2F} \quad [\text{mol·s}^{-1}]$$
(Water splitting: 2 H⁺ + 2 e⁻ → H₂; 2 electrons per molecule.)

**Step 3: Mass production rate**
$$\dot{m}_{H2} = \dot{n}_{H2} \times M_{H2} \times 3600 \quad [\text{kg·h}^{-1}]$$
(Factor 3600 converts s to h.)

**Step 4: Chemical power**
$$P_{H2} = \dot{n}_{H2} \times HV \quad [\text{W}]$$
where HV ∈ {HHV, LHV} chosen from config (sth_basis).

**Step 5: Solar input power**
$$P_{\text{solar,in}} = G_{\text{poa}} \times A_{\text{cell}} \quad [\text{W}]$$

**Step 6: Solar-to-hydrogen efficiency**
$$\mathrm{STH} = \frac{P_{H2}}{P_{\text{solar,in}}} \quad [\text{dimensionless}] \in [0, 1]$$
If $P_{\text{solar,in}} < 1$ W (night, negligible irradiance), set STH = 0 to avoid numerical artifacts.

**Annual aggregation:**

- **Annual Hydrogen Yield (AHY):** Sum hourly $\dot{m}_{H2}$ over 8760 or 8784 hours [kg·year⁻¹].
- **Annual STH:** Average hourly STH over valid (non-night) hours.

## Degradation Model (Catalyst)

- Overpotential offset from cumulative charge:
  $\eta_{deg} = k_{deg}\, Q_{cum}$, with $Q_{cum}$ in A·h·cm⁻² and $k_{deg}$ in V·cm²·(A·h)⁻¹.
- **Placement in voltage balance:** $\eta_{deg}$ is added **once** as a single system offset to the total electrochemical losses (not split between HER and OER). It represents cumulative catalyst degradation affecting the overall cell performance.
- **Initialization:** $Q_{cum}$ starts at 0 A·h·cm⁻² at the beginning of the simulation. If resuming from a prior simulation or checkpoint, load the stored value.
- Cumulative charge update per hour (optionally temperature‑accelerated):
  $Q_{cum}\leftarrow Q_{cum} + j_{op}\, \Delta t \cdot k_T$, with $\Delta t=1$ h.
- Temperature acceleration factor (if $E_a>0$ in eV, read from config as `Ea_deg_eV`):
  $k_T = \exp\!\Big(\dfrac{E_a}{k_B^{(eV)}}\big(\dfrac{1}{T_{ref}} - \dfrac{1}{T}\big)\Big)$, where $k_B^{(eV)} \approx 8.617\times10^{-5}$ eV·K⁻¹.
- If $E_a=0$ (no temperature acceleration): $k_T = 1$.
- **Configuration requirement:** Specify `k_deg` [V·cm²·(A·h)⁻¹] and optionally `Ea_deg_eV` [eV] in the `degradation` section of the YAML config. If degradation section is absent or `k_deg=0`, degradation is **disabled**.

## Hourly Sequence (Operational)

1. Inputs per hour: `T_amb`, `G_poa`, `airmass` (optional `dni`, `dhi`).
2. Compute cell temperature: $T_{cell} = T_{amb} + k_{temp} G_{poa}$.
3. Update absorber conditions with $(T_{cell}, G_{poa}, AM)$ and obtain $j_{sc}=j_{ph}$.
4. Obtain $\eta_{deg}$ from degradation tracker (if enabled).
5. Solve for $j_{op}$ via residual root finding and store voltage breakdown terms.
6. Compute hydrogen metrics and STH.
7. Update degradation state: $Q_{cum} \leftarrow Q_{cum} + j_{op} \cdot \Delta t \cdot k_T$ with $\Delta t=1$ h and $k_T=1$ if $E_a=0$ (no acceleration), else $k_T$ from Arrhenius factor below.

## Invariants & Constraints

**Numerical constraints:**

- Units strictly enforced as listed (no NaNs; use flags for edge cases).
- $0 \le j_{op} \le j_{sc}$; $\Delta V_{ohm} \ge 0$ for $j\ge 0$.
- $E_{rev}(T)$ decreases with $T$; HER/OER overpotentials $\ge 0$.
- Series resistance and areal resistance are non‑negative.
- Temperature range: $T \in [200, 400]$ K for Arrhenius temperature scaling and linear $E_{rev}(T)$ model.
- Spectral correction factor: $M_{\text{spec}}(AM) \in [0, \infty)$; typically [0.9, 1.1] in practice.
- Stack transmission factor: $f_{\text{stack}}(AM) \in [0, 1]$ (power‑based).

**Error handling:**

- If root cannot be bracketed or residual evaluation fails → set flags (`no_solution`, `residual_evaluation_failed`, etc.) and return $j_{op}=0$.
- If solver tolerance not achieved but solution exists → optionally accept best-effort solution or flag `solver_tolerance_exceeded`.
- All intermediate variables (e.g., $j_{ph}$, $V_{oc}$, $\eta_{HER}$) must be non-NaN; if any becomes NaN, flag `residual_evaluation_failed` and return $j_{op}=0$.

**Reproducibility:**

- Hourly UTC index must be consistent (no gaps, duplicates, or timezone ambiguity).
- All configuration parameters must be explicitly specified in YAML (no silent defaults beyond documented values).
- Weather timeseries must have exactly 8760 (non-leap) or 8784 (leap-year) hourly entries aligned to UTC.
- If random seeding or stochastic elements are added, set seeds from config for reproducibility.

---

This concept description matches the implemented equations and assumptions across the modules for Solar, Semiconductor, Kinetics, Ohmic, Thermo, Solver, Metrics, and Degradation. It is deliberately code‑agnostic so the same modeling can be reproduced without relying on function or class names.
