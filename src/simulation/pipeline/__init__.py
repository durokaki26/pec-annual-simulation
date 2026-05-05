# src/simulation/pipeline/__init__.py
"""
PEC water-splitting simulation pipeline.

Orchestrates complete annual simulations and provides high-level interfaces
for running and analyzing PEC system performance.
"""

from simulation.pipeline.annual_simulation import (
    run_annual_simulation,
    AnnualResults
)

__all__ = [
    "run_annual_simulation",
    "AnnualResults",
]
