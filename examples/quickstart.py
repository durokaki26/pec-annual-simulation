"""Quickstart: load a YAML config, build the tandem cell, evaluate at STC.

Usage
-----
    uv run python examples/quickstart.py

This is a minimal smoke test that confirms the package installs and the
factory methods work. For a full annual simulation, see
``simulation.pipeline.run_annual_simulation`` and
``simulation.weather.PVGISWeatherSource``.
"""
from __future__ import annotations

from pathlib import Path

from simulation.config import SimulationConfig


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "baseline_tandem.yaml"


def main() -> None:
    config = SimulationConfig.from_yaml(CONFIG_PATH)

    print(f"Site            : {config.site.name} "
          f"({config.site.latitude:.2f}°, {config.site.longitude:.2f}°)")
    print(f"Cell type       : {config.cell_config.type} "
          f"({config.cell_config.tandem_mode})")
    for role, cell_def in config.active_cell_definitions.items():
        print(f"  {role:<7s} : Eg={cell_def.Eg:.2f} eV, "
              f"Jsc_ref={cell_def.j_sc_ref*1000:.1f} mA/cm², "
              f"Voc_ref={cell_def.V_oc_ref:.2f} V")

    cell = config.create_cell()
    cell.update_conditions(
        T=config.reference_conditions.T_ref,
        G=config.reference_conditions.G_ref,
        AM=1.5,
    )
    print()
    print(f"At STC (G={config.reference_conditions.G_ref:.0f} W/m², "
          f"T={config.reference_conditions.T_ref:.2f} K):")
    print(f"  Jsc           : {cell.jsc()*1000:.2f} mA/cm²")
    print(f"  Voc           : {cell.voc():.3f} V")


if __name__ == "__main__":
    main()
