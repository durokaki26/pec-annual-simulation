"""
Ohmic resistance module for PEC water splitting.

This module provides calculations for ohmic voltage losses due to ionic
resistance in the electrolyte and other resistive components.

The ohmic voltage drop is modeled as:
    ΔV_ohm = j · R_areal(T)

where the areal resistance has temperature dependence:
    R_areal(T) = R_areal_ref / (1 + α·(T - T_ref))

Units
-----
- Current density j: A/cm²
- Areal resistance R_areal: Ω·cm²
- Voltage drop ΔV_ohm: V
- Temperature T: K

Exports
-------
delta_v_ohm : function
    Calculate ohmic voltage drop for given current and temperature.
OhmicParams : dataclass
    Parameter container for ohmic resistance model.
"""

from .resistance import delta_v_ohm, OhmicParams

__all__ = ["delta_v_ohm", "OhmicParams"]
