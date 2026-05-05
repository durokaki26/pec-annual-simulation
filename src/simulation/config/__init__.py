# src/simulation/config/__init__.py
"""
Configuration management for PEC simulations.

Provides validated configuration objects and YAML loading/saving.

Main Classes
------------
- SimulationConfig: Complete configuration with factory methods
- SiteConfig, GeometryConfig, ReferenceConditions: Sub-configurations
- CellDefinition, CellUsageConfig: Cell configuration
- KineticsConfig, OhmicConfig: Physics parameters

Recommended Usage
-----------------
>>> from simulation.config import SimulationConfig
>>> config = SimulationConfig.from_yaml("config.yaml")
>>> cell = config.create_cell()  # Factory method!
>>> kinetics_her = config.create_her_kinetics()
>>> kinetics_oer = config.create_oer_kinetics()
"""

from simulation.config.simulation_config import (
    SimulationConfig,
    SiteConfig,
    GeometryConfig,
    ReferenceConditions,
    CellDefinition,
    CellUsageConfig,
    KineticsConfig,
    ButlerVolmerParamConfig,
    OhmicConfig,
    SimulationSettings,
    # Deprecated (keep for backward compatibility):
    SingleJunctionCellConfig,
    TandemCellConfig,
)

__all__ = [
    # Main config class (recommended):
    "SimulationConfig",
    # New config classes:
    "SiteConfig",
    "GeometryConfig",
    "ReferenceConditions",
    "CellDefinition",
    "CellUsageConfig",
    "KineticsConfig",
    "ButlerVolmerParamConfig",
    "OhmicConfig",
    "SimulationSettings",
    # Deprecated (kept for compatibility):
    "SingleJunctionCellConfig",
    "TandemCellConfig",
]
