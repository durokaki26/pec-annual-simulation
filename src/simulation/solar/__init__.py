"""
Solar package.

Public API:
- SPECTRL2SpectrumModel: clear-sky spectral shape model (unit-area rows)
- AtmosParams: atmosphere parameters (ozone, PWV, AOD, albedo)
- create_Mspec_function: create bandgap-specific spectral correction function
"""

from .spectrl2_model import SPECTRL2SpectrumModel, AtmosParams
from .spectral_correction import create_Mspec_function

__all__ = [
    "SPECTRL2SpectrumModel",
    "AtmosParams",
    "create_Mspec_function",
]
