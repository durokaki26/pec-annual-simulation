# src/simulation/metrics/__init__.py
"""
Metrics for hydrogen production and solar-to-hydrogen efficiency.

This module provides functions to calculate:
- Hydrogen production rates (molar and mass)
- Chemical power output
- Solar-to-hydrogen (STH) efficiency

Public API
----------
calculate_h2_metrics : function
    Main function for computing all H2 metrics from operating point
MetricsResult : dataclass
    Result container for metrics calculation
"""

from simulation.metrics.hydrogen_production import (
    calculate_h2_metrics,
    MetricsResult,
    M_H2,
    CM2_TO_M2,
)

__all__ = [
    "calculate_h2_metrics",
    "MetricsResult",
    "M_H2",
    "CM2_TO_M2",
]
