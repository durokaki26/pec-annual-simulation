# Adding Real Materials from Literature

This guide explains how to properly document material parameters with literature sources for reproducibility and traceability.

---

## Overview

When running real simulations, it's critical to track where each parameter comes from. The configuration system now supports `source` and `notes` fields for full traceability.

---

## Configuration Structure

### Cell Definition with Metadata

```yaml
cells:
  material_name:
    # Required parameters
    Eg: 2.4 # eV - Bandgap energy
    j_sc_ref: 0.0055 # A/cm² - Short-circuit current
    V_oc_ref: 0.95 # V - Open-circuit voltage
    n: 1.5 # Diode ideality factor
    temp_coeff_jsc: 0.00005 # 1/K - Jsc temperature coefficient
    temp_coeff_voc: -0.002 # V/K - Voc temperature coefficient

    # Metadata (optional but HIGHLY RECOMMENDED)
    source: "doi:10.1038/nmat4738"
    notes: |
      BiVO4 photoanode with Co-Pi catalyst.
      Measured under AM1.5G, 1 sun, pH 7.
      W-doped BiVO4 on FTO substrate.
```

---

## Best Practices for Literature Data

### 1. Source Field Format

**Preferred formats** (in order of preference):

1. **DOI:** `"doi:10.1038/nmat4738"`
2. **Full citation:** `"Kim & Choi, Nature Materials 13, 1038 (2014)"`
3. **Arxiv:** `"arxiv:2301.12345"`
4. **Book/Chapter:** `"Bard & Faulkner, Electrochemical Methods, 2nd Ed., p. 234"`
5. **Unpublished:** `"Internal measurement, Lab X, 2024-01-15"`

**Examples:**

```yaml
# DOI (best)
source: "doi:10.1021/jacs.6b07134"

# Full citation
source: "Boettcher et al., J. Am. Chem. Soc. 138, 15001 (2016)"

# Multiple sources
source: "doi:10.1038/nenergy.2016.9; doi:10.1021/acscatal.8b04326"

# Estimated/calculated
source: "Estimated from bandgap using Shockley-Queisser limit"
```

### 2. Notes Field Best Practices

Include critical experimental conditions:

```yaml
notes: |
  Material: W-doped BiVO4
  Catalyst: Co-Pi oxygen evolution catalyst
  Substrate: FTO glass
  Electrolyte: 0.5 M potassium phosphate, pH 7
  Light source: AM1.5G, 100 mW/cm²
  Measurement: Three-electrode setup
  Active area: 0.25 cm²
  Notable: Record efficiency for BiVO4 photoanodes as of 2014
```

**Minimal acceptable notes:**

```yaml
notes: "State-of-the-art BiVO4 with Co-Pi catalyst, pH 7, AM1.5G"
```

### 3. Parameter Extraction from Papers

When extracting parameters from literature, document the extraction method:

#### From J-V Curves

```yaml
cells:
  extracted_from_jv:
    j_sc_ref: 0.012
    V_oc_ref: 0.85
    source: "doi:10.1016/j.nanoen.2019.103876"
    notes: |
      Extracted from Figure 3b (J-V curve under 1 sun).
      Jsc: read from y-intercept at V=0
      Voc: read from x-intercept at J=0
      Measurement conditions: pH 13, RHE scale
```

#### From Tables

```yaml
cells:
  from_table:
    j_sc_ref: 0.0072
    V_oc_ref: 0.61
    source: "doi:10.1039/C8EE01690A"
    notes: |
      From Table 1, entry for "BiVO4/FeOOH/NiOOH" sample.
      Measured at 1.23 V vs RHE, AM1.5G, pH 7.
```

#### From Multiple Sources

```yaml
cells:
  composite_data:
    Eg: 2.4
    j_sc_ref: 0.0055
    V_oc_ref: 0.95
    n: 1.5
    source: |
      Jsc & Voc: doi:10.1038/nmat4738 (Fig 2)
      Bandgap: doi:10.1021/ja110691t
      Ideality factor: estimated from semi-log J-V slope
    notes: "Combined from multiple high-quality sources"
```

### 4. Temperature Coefficients

Often not reported directly. Document estimation method:

```yaml
temp_coeff_jsc: 0.0001 # 1/K
temp_coeff_voc: -0.002 # V/K
source: "doi:10.1021/jacs.6b07134"
notes: |
  Temperature coefficients estimated from:
  - Fig. S5: J-V curves at 15°C, 25°C, 45°C
  - Linear fit: dJsc/dT ≈ 0.0001 A/(cm²·K)
  - Linear fit: dVoc/dT ≈ -2.0 mV/K
```

If not available, use typical values and document assumption:

```yaml
temp_coeff_voc: -0.002 # V/K
notes: |
  Temperature coefficient not reported in source.
  Using typical value for wide-bandgap semiconductors (-2 mV/K).
  Source for other parameters: doi:10.1038/nmat4738
```

---

## Complete Examples

### Example 1: BiVO4 Photoanode (State-of-the-Art)

```yaml
cells:
  bivo4_kim2014:
    Eg: 2.4
    j_sc_ref: 0.0055
    V_oc_ref: 0.95
    n: 1.5
    temp_coeff_jsc: 0.00005
    temp_coeff_voc: -0.002
    source: "doi:10.1038/nmat4738"
    notes: |
      Material: Gradient W-doped BiVO4
      Catalyst: Dual Co-Pi/FeOOH layers
      Record photocurrent: 5.5 mA/cm² at 1.23 V vs RHE
      Electrolyte: 0.5 M potassium phosphate, pH 7
      Light: AM1.5G, 100 mW/cm²
      Year: 2014 (Nature Materials benchmark)
```

### Example 2: Hematite (α-Fe₂O₃) Photoanode

```yaml
cells:
  hematite_tilley2018:
    Eg: 2.1
    j_sc_ref: 0.0042
    V_oc_ref: 0.75
    n: 2.0
    temp_coeff_jsc: 0.0001
    temp_coeff_voc: -0.0018
    source: "doi:10.1021/jacs.8b03316"
    notes: |
      Material: Sn-doped hematite nanostructures
      Catalyst: Co-Pi oxygen evolution catalyst
      Substrate: FTO glass
      Photocurrent: 4.2 mA/cm² at 1.23 V vs RHE
      Electrolyte: 1 M NaOH, pH 13.6
      Light: Simulated AM1.5G
      Note: Ideality factor n=2 indicates recombination-limited behavior
```

### Example 3: Silicon Photocathode

```yaml
cells:
  si_photocat_boettcher2016:
    Eg: 1.12
    j_sc_ref: 0.035
    V_oc_ref: 0.55
    n: 1.2
    temp_coeff_jsc: 0.0001
    temp_coeff_voc: -0.0023
    source: "doi:10.1021/jacs.6b07134"
    notes: |
      Material: n+p-Si buried junction photocathode
      Catalyst: Pt nanoparticles (2 nm)
      Architecture: n+p-Si/TiO2/Pt
      Electrolyte: 1 M KOH, pH 14
      Light: AM1.5G, 100 mW/cm²
      Photocurrent onset: ~0.65 V vs RHE
      Stability: >2000 hours demonstrated
```

### Example 4: Tandem Configuration (BiVO4/Si)

```yaml
cells:
  bivo4_top:
    Eg: 2.4
    j_sc_ref: 0.0055
    V_oc_ref: 0.95
    n: 1.5
    temp_coeff_jsc: 0.00005
    temp_coeff_voc: -0.002
    source: "doi:10.1038/nmat4738"
    notes: "BiVO4 photoanode (see Example 1)"

  si_bottom:
    Eg: 1.12
    j_sc_ref: 0.035
    V_oc_ref: 0.55
    n: 1.2
    temp_coeff_jsc: 0.0001
    temp_coeff_voc: -0.0023
    source: "doi:10.1021/jacs.6b07134"
    notes: "Si photocathode (see Example 3)"

cell_config:
  type: "tandem"
  top_cell: "bivo4_top"
  bottom_cell: "si_bottom"
```

---

## Validation Checklist

Before running production simulations, verify:

- [ ] **Source field populated** for all cells
- [ ] **DOI or full citation** provided
- [ ] **Measurement conditions documented** (pH, electrolyte, light source)
- [ ] **Reference conditions match** simulation assumptions (typically AM1.5G, 1 sun)
- [ ] **Temperature coefficients** have source or estimation method documented
- [ ] **Units verified** (Jsc in A/cm², not mA/cm²; Voc in V; Eg in eV)
- [ ] **Material/catalyst composition** specified in notes
- [ ] **Year of publication** traceable from DOI

---

## Common Pitfalls

### ❌ Avoid

```yaml
cells:
  my_cell:
    j_sc_ref: 0.01
    V_oc_ref: 0.8
    # Missing source - where did these numbers come from?
    # Missing notes - what material? What conditions?
```

### ✅ Instead

```yaml
cells:
  my_cell:
    j_sc_ref: 0.01
    V_oc_ref: 0.8
    source: "doi:10.1021/acsami.9b12345"
    notes: "CuO photocathode, pH 7, AM1.5G, extracted from Fig 2a"
```

---

## Parameter Ranges (Sanity Checks)

Typical ranges for common PEC materials:

| Material | Eg (eV) | Jsc (mA/cm²) | Voc (V) | Notes                        |
| -------- | ------- | ------------ | ------- | ---------------------------- |
| BiVO₄    | 2.4     | 3-6          | 0.7-1.0 | State-of-the-art photoanodes |
| α-Fe₂O₃  | 2.0-2.2 | 2-4          | 0.5-0.8 | Hematite photoanodes         |
| WO₃      | 2.6-2.8 | 2-4          | 0.8-1.2 | Tungsten oxide               |
| Si       | 1.12    | 30-40        | 0.5-0.6 | Si photocathodes (PEC)       |
| Cu₂O     | 2.0-2.2 | 5-10         | 0.4-0.6 | Cuprous oxide photocathodes  |
| TiO₂     | 3.0-3.2 | 0.5-1.5      | 0.5-0.8 | UV-active only               |

If your values fall outside these ranges, double-check extraction or document why.

---

## Tools & Resources

### Finding Parameters

1. **Published J-V curves:** Use WebPlotDigitizer (https://automeris.io/WebPlotDigitizer/)
2. **Electrochemical data:** Check supporting information
3. **Databases:**
   - Materials Project (materialsproject.org)
   - PV Lighthouse (pvlighthouse.com.au) for Si
4. **Reviews:** Search for recent review articles in Nature Energy, Energy Environ. Sci.

### Citation Tools

- **DOI lookup:** https://doi.org
- **BibTeX:** Google Scholar → Cite → BibTeX
- **CrossRef:** https://search.crossref.org

---

## Updating Documentation

When you add a new material configuration, update:

1. ✅ Config YAML with `source` and `notes`
2. ✅ Create a summary in `config/materials_database.md` (if maintained)
3. ✅ Git commit message: include DOI

   ```
   Add BiVO4 photoanode config from Kim et al. 2014

   Source: doi:10.1038/nmat4738
   Material: Gradient W-doped BiVO4 with Co-Pi/FeOOH
   ```

---

## Questions?

If parameter extraction is ambiguous:

1. Document the ambiguity in `notes`
2. State assumptions clearly
3. Consider sensitivity analysis (vary ±10-20%)

**Example:**

```yaml
notes: |
  Voc not explicitly stated in paper.
  Estimated from J-V curve intercept (Fig 3): Voc ≈ 0.85 ± 0.05 V.
  Recommend sensitivity analysis around this value.
```
