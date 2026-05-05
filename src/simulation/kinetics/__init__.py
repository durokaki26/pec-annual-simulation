"""
Electrochemical kinetics for HER and OER using Butler-Volmer equation.

This module provides overpotential calculations for hydrogen evolution (HER)
and oxygen evolution (OER) reactions based on the Butler-Volmer equation:

    j = i₀(T) · [exp(α_a·n·F·η/RT) - exp(-α_c·n·F·η/RT)]

where:
    - j: current density [A/cm²]
    - i₀: exchange current density [A/cm²]
    - α_a, α_c: anodic and cathodic charge transfer coefficients
    - n: number of electrons transferred
    - η: overpotential [V]
    - T: temperature [K]

The overpotential η is solved numerically from the Butler-Volmer equation
for a given current density j.

Exports
-------
eta_her : function
    HER overpotential calculation.
eta_oer : function
    OER overpotential calculation.
ButlerVolmerParams : dataclass
    Parameter container for Butler-Volmer kinetics.
backsolve_i0_from_tafel : function
    Calculate i₀ from literature Tafel parameters (η₁₀, b).
"""

from .butler_volmer import (
    eta_her,
    eta_oer,
    eta_her_array,
    eta_oer_array,
    ButlerVolmerParams,
    backsolve_i0_from_tafel,
)

__all__ = [
    "eta_her",
    "eta_oer",
    "eta_her_array",
    "eta_oer_array",
    "ButlerVolmerParams",
    "backsolve_i0_from_tafel",
]
