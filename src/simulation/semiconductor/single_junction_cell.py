"""
Single-junction photoabsorber implementation for PEC simulation.

This module provides a concrete implementation of the AbstractCell protocol
for single-junction semiconductor absorbers. It manages operating conditions
and provides standardized access to IV characteristics.
"""
from typing import Dict, Optional, Callable
import numpy as np
from simulation.core.interfaces import AbstractCell
from simulation.solar.spectral_correction import create_Mspec_function_simple
from .single_junction import (
    SingleJunctionState,
    validate_params,
    v_semi
)


class SingleJunctionCell(AbstractCell):
    """
    A single-junction photoabsorber for PEC simulation.
    
    This class represents one photoabsorber layer (either standalone or as part
    of a tandem stack) and implements the AbstractCell interface for use in
    PEC simulation.
    
    The photocurrent follows:
        j_ph(T,G,AM) = j_ph_ref * (G/G_ref) * Mspec(AM) * [1 + alpha_J*(T-T_ref)]
    
    Parameters
    ----------
    params : Dict[str, float]
        Material and device parameters (see Notes for required keys)
    Eg : float
        Semiconductor band gap [eV]
    Mspec_function : Optional[Callable[[float], float]]
        Function to calculate spectral correction Mspec(AM).
        If None and use_spectral_correction=True, automatically creates
        a site-independent Mspec function based on Eg.
        If None and use_spectral_correction=False, no correction (Mspec=1).
    use_spectral_correction : bool, optional
        Whether to apply spectral correction. Default: True.
        When True and Mspec_function is None, automatically creates
        a universal (site-independent) Mspec correction function.
    
    Notes
    -----
    Required parameters in params dict:
        n : float
            Ideality factor [-]
        j_ph_ref : float
            Reference photocurrent density at (T_ref, G_ref) [A cm^-2]
        Voc_ref : float
            Reference open-circuit voltage at (T_ref, G_ref) [V]
        alpha_J : float
            Temperature coefficient of j_ph [K^-1]
        beta_Voc : float
            Temperature coefficient of Voc [V/K]
        T_ref : float
            Reference temperature [K]
        G_ref : float
            Reference irradiance [W m^-2]
        Rs : float, optional
            Series resistance [Ω cm²]. Default: 0.
    """
    
    def __init__(self, params: Dict[str, float], Eg: float,
                 Mspec_function: Optional[Callable[[float], float]] = None,
                 use_spectral_correction: bool = True):
        # Validate inputs
        validate_params(params)
        if Eg <= 0:
            raise ValueError("Band gap Eg must be positive")
            
        # Store configuration
        self.params = params.copy()
        self.Eg = Eg
        
        # Set up spectral correction function
        if Mspec_function is not None:
            # User-provided function takes priority
            self.Mspec = Mspec_function
        elif use_spectral_correction:
            # Auto-create site-independent Mspec function
            self.Mspec = create_Mspec_function_simple(self.Eg)
        else:
            # No spectral correction
            self.Mspec = lambda _: 1.0
        
        # Initialize state at reference conditions
        self._state = None  # type: Optional[SingleJunctionState]
        self.update_conditions(params['T_ref'], params['G_ref'], 1.5)
        
    def update_conditions(self, T: float, G: float, AM: float) -> None:
        """
        Update operating conditions and recompute internal state.
        
        Parameters
        ----------
        T : float
            Temperature [K]
        G : float
            Incident irradiance [W m^-2]
        AM : float
            Air mass factor for spectral correction
        """
        # Apply spectral correction to irradiance
        G_eff = G * self.Mspec(AM)
        
        # Update cached state
        self._state = SingleJunctionState(T, G_eff, self.params)
    
    def voltage(self, j: float) -> float:
        """
        Calculate semiconductor voltage at given current density.
        
        Parameters
        ----------
        j : float
            Current density [A cm^-2]
            
        Returns
        -------
        float
            Semiconductor voltage [V]
            
        Raises
        ------
        RuntimeError
            If operating conditions have not been set
        ValueError
            If j is negative or exceeds photocurrent
        """
        if self._state is None:
            raise RuntimeError("Operating conditions not set")
        return v_semi(j, self._state)
    
    def jsc(self) -> float:
        """
        Get short-circuit current density at current conditions.
        
        Returns
        -------
        float
            Short-circuit current density [A cm^-2]
            
        Raises
        ------
        RuntimeError
            If operating conditions have not been set
        """
        if self._state is None:
            raise RuntimeError("Operating conditions not set")
        return self._state.j_ph
    
    def voc(self) -> float:
        """
        Get open-circuit voltage at current conditions.
        
        Returns
        -------
        float
            Open-circuit voltage [V]
            
        Raises
        ------
        RuntimeError
            If operating conditions have not been set
        """
        if self._state is None:
            raise RuntimeError("Operating conditions not set")
        return self._state.voc