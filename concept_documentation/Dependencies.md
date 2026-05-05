# Dependencies — minimal & sinnvoll (v1.0)

## Python Version

**Target**: Python **≥3.10** (tested with **3.13**)

Minimum versions below are conservative; the project is developed and tested with Python 3.13. Older 3.10+ versions should work but are not actively tested.

## Runtime (no-regret)

- **numpy ≥1.26** — numerische Basis, Vektorisierung.
- **pandas ≥2.0** — Zeitreihen (UTC, Resampling), DataFrames für I/O.
- **scipy ≥1.11** — Optimierung (Brent/Bisektion), Interpolation.
- **scikit-learn ≥1.3** — Sensitivitätsanalyse (PRCC, R² additivity check in LHS).
- **pvlib ≥0.10** — Solargeometrie, Transposition, **SPECTRL2** (Clear-Sky-Spektren).
- **pydantic ≥2.0** + **pydantic-settings ≥2.0** — getypte, validierte Settings.
- **PyYAML ≥6.0** — YAML-Configs laden (optional; JSON ginge auch).

## Dev/Test (optional)

- **pytest** — Tests.
- **ruff** / **mypy** — Linting & Typprüfung.
- **matplotlib** — Diagnoseplots (keine harte Runtime-Abhängigkeit).
- **pint** — Einheiten-Sanity **nur in Tests**.

## Prinzipien

- Eine Verantwortung → eine Lib (max. eine pro Concern).
- Externe Libs **hinter unseren Contracts** kapseln (Adapter/Provider).
- Core bleibt IO-frei; externe Zugriffe in `weather/`, `io/`, `pipeline/`.
