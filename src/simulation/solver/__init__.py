# src/simulation/solver/__init__.py
"""
Operating point solver for PEC water splitting.

This module finds the steady-state current density where the photoabsorber
voltage matches the sum of thermodynamic and kinetic overpotentials.
"""

from .operating_point import solve_operating_point, OperatingPointResult

__all__ = ["solve_operating_point", "OperatingPointResult"]
