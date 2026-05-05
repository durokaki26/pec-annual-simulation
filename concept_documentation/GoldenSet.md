# Golden Set — Scenarios & Acceptance Criteria (v1.0)

> Structure- and property-based checks; no fixed numbers.

---

## GS-1: Baseline (Moderate Irradiance, 25 °C)

**Input**: Daytime All-Sky POA profile, clear-sky shape (SPECTRL2-Form), simple parameters (Tafel, Rs=0).
**Expectation**:

- `j_ph > 0`, and `j_op < j_ph`.
- **Voltage balance closed**: `|F(j_op)| < 1e-6 V`.
- `STH` is plausible (>0, <<1).

---

## GS-2: Temperature Sweep (0–60 °C)

**Input**: Same spectrum, temperature $T$ varies.
**Expectations (Trends)**:

- $E_{rev}(T)$ **decreases** with $T$.
- $i_0(T)$ **increases** with $T$ → Efficiency $\eta$ **decreases**.
- $R_{areal}(T)$ **decreases** (if $\gamma>0$) → $\Delta V_{ohm}$ **decreases**.
- Resulting $j_{op}(T)$ shows an explainable (physically consistent) trend.

---

## GS-3: Night / Bad Weather

**Input**: $\mathrm{POA}_{\text{global}} \approx 0$.
**Expectation**:

- $j_{ph} = 0$, $j_{op} = 0$, **no NaNs**.
- Flag `low_irradiance` is set (if enabled).

---

## GS-4: No Solution (Extreme Losses)

**Input**: Very high kinetic and/oder ohmic losses.
**Expectation**:

- No intersection $\rightarrow j_{op} = 0$.
- Flag `no_solution` is set, and voltage term magnitudes are consistent with parameters.

---

## GS-5: Energy Plausibility

**Input**: Daily profile (e.g., Summer), normal parameters.
**Expectation**:

- Power $P_{H_2}(t) \le P_{\text{solar\_inc}}(t)$; daily $\text{H}_2$ energy $\le$ daily incident solar energy.
- Integrated totals match sums of time series (no off-by-one or aggregation errors).

---

## GS‑T1: Tandem current limitation

**Input**: Two subcells with different `J_sc` at the same (T,G).  
**Expectation**: `J_sc,tandem == min(J_sc,1, J_sc,2)` within numerical tolerance (e.g., relative tol 1e-6).

## GS‑T2: Open-circuit voltage additivity (Rs→0)

**Input**: Set `R_s,k → 0` (or FF close to FF0) and evaluate Voc.  
**Expectation**: `Voc_tandem ≈ Voc_1 + Voc_2` within ≤1 mV typical numerical tolerance.

## GS‑T3: Operating-point solve

**Input**: Normal parameters; run full balance `F(j)=0`.  
**Expectations**: `|F(j_op)| < 1e-6 V`, and `0 ≤ j_op ≤ J_sc,tandem`.

## GS‑T4: Trends across T and G

**Input**: Sweep T (e.g., 273–333 K) and G (200–1100 W m^-2).  
**Expectations**: With increasing T, `E_rev` decreases; `j_op` trend is explainable by `J0` increase and FF change. With increasing G, `j_op` increases; `Voc_tandem` increases ~log with G.

## GS‑T5: Spectral proxy neutrality (default off)

**Input**: AM varies over the day; beta_AM = 0 for both subcells.  
**Expectation**: Results equal those obtained with AM held at `AM_ref` (within numerical tolerance). Set `am_unused` informational flag.

---

## Energy Consistency (Weather × Solar)

This check ensures the spectrum assembly is correct.

Given **shape** (unit-area) from `Solar` and $\mathrm{POA}_{\text{all-sky}}$ from `Weather`, the assembled spectrum is:

$$
E_{\lambda}(t,\lambda) = \text{shape}(t,\lambda) \cdot \mathrm{POA}_{\text{all-sky}}(t)
$$

**Acceptance** requires that the integration equals the input POA:

$$
\int E_{\lambda}(t,\lambda)\, d\lambda \approx \mathrm{POA}_{\text{all-sky}}(t)
$$

(within the trapezoidal tolerance used in the `Solar` tests).

---

## Cross-Module Checks

- **Semiconductor**: $j_{ph} \propto \mathrm{POA}$ (empirical scaling); $V_{semi}(j)$ is decreasing in operating range; $V_{oc}$ at $j \rightarrow 0$ is consistent with parameters.
- **Solver**: Bracketing $[0, 0.999 \times j_{sc}]$ is always valid (stays below j_sc limit); stopping criterion |residual| < 1e-6 V; flags correctly set.
