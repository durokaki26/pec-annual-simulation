# src/simulation/core/interfaces.py
from __future__ import annotations
from typing import Protocol


class SiteLike(Protocol):
    """
    Structural typing for site input.
    
    Attributes
    ----------
    lat : float
        Latitude in degrees.
    lon : float
        Longitude in degrees.
    elevation : float
        Site elevation in meters.
    """
    lat: float  # degrees
    lon: float  # degrees
    elevation: float  # meters


class GeometryLike(Protocol):
    """
    Structural typing for plane geometry input.
    
    Attributes
    ----------
    tilt_deg : float
        Surface tilt angle in degrees from horizontal.
    azimuth_deg : float
        Surface azimuth angle in degrees (0=N, 90=E, 180=S, 270=W).
    """
    tilt_deg: float  # degrees
    azimuth_deg: float  # degrees


class AbstractCell(Protocol):
    """
    Protocol for photoabsorber cells in PEC simulation.
    
    This defines the interface that all photoabsorber implementations 
    (single junction, tandem, etc.) must satisfy for use in the PEC simulation
    pipeline.
    
    Methods
    -------
    update_conditions(T, G, AM)
        Update operating conditions with new temperature, irradiance and air mass.
    voltage(j)
        Return cell voltage at given current density.
    jsc()
        Return short-circuit current density at current conditions.
    voc()
        Return open-circuit voltage at current conditions.
    """
    
    def update_conditions(self, T: float, G: float, AM: float) -> None:
        """
        Update cell operating conditions.
        
        Parameters
        ----------
        T : float
            Temperature [K]
        G : float
            Incident irradiance [W m^-2]
        AM : float
            Air mass factor for spectral correction
        """
        ...
        
    def voltage(self, j: float) -> float:
        """
        Calculate cell voltage at given current density.
        
        Parameters
        ----------
        j : float
            Current density [A cm^-2]
            
        Returns
        -------
        float
            Cell voltage [V]
        """
        ...
        
    def jsc(self) -> float:
        """
        Get short-circuit current density at current conditions.
        
        Returns
        -------
        float
            Short-circuit current density [A cm^-2]
        """
        ...
        
    def voc(self) -> float:
        """
        Get open-circuit voltage at current conditions.
        
        Returns
        -------
        float
            Open-circuit voltage [V]
        """
        ...