"""
Thermodynamics module for water splitting.

This module provides thermodynamic calculations for the water splitting reaction:
    H₂O → H₂ + ½ O₂

Exports
-------
e_rev : function
    Reversible (thermodynamic) potential for water splitting as a function of temperature.
DELTA_G_H2 : float
    Gibbs free energy of water-splitting reaction [J/mol] — PEC STH reporting standard.
HHV_H2 : float
    Higher heating value of hydrogen [J/mol].
LHV_H2 : float
    Lower heating value of hydrogen [J/mol].
"""

from .reversible_potential import e_rev, DELTA_G_H2, HHV_H2, LHV_H2

__all__ = ["e_rev", "DELTA_G_H2", "HHV_H2", "LHV_H2"]
