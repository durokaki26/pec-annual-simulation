"""
⚠️ DEPRECATED / LEGACY CODE ⚠️

This module contains old ABC-based classes from an earlier architecture.
DO NOT USE these classes in new code.

Current architecture uses Protocol-based interfaces (see core/interfaces.py):
- AbstractCell (Protocol) - for photoabsorber cells
- SiteLike (Protocol) - for site information
- GeometryLike (Protocol) - for plane geometry

This file is kept temporarily for reference but will be removed in future cleanup.
Consider this entire module deprecated.
"""
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np


class Material(ABC):
    """⚠️ DEPRECATED: Use Protocol-based design instead.
    
    Base class for photocatalytic and PEC materials."""
    
    def __init__(self, name: str):
        self.name = name
        self.properties = {}
    
    @abstractmethod
    def get_quantum_yield(self, wavelength: np.ndarray) -> np.ndarray:
        """Return quantum yield as function of wavelength."""
        pass
    
    @abstractmethod
    def get_absorption_spectrum(self, wavelength: np.ndarray) -> np.ndarray:
        """Return absorption spectrum as function of wavelength."""
        pass


class GeometryBase(ABC):
    """⚠️ DEPRECATED: Use Protocol-based design instead.
    
    Base class for different reactor geometries."""
    
    def __init__(self, area: float):
        self.area = area  # m²
    
    @abstractmethod
    def calculate_light_absorption(self, incident_flux: np.ndarray) -> np.ndarray:
        """Calculate absorbed photon flux."""
        pass


class SimulationBase(ABC):
    """⚠️ DEPRECATED: Use Protocol-based design instead.
    
    Base class for all simulation phases."""
    
    def __init__(self, material: Material, geometry: GeometryBase):
        self.material = material
        self.geometry = geometry
        self.results = {}
    
    @abstractmethod
    def run_simulation(self, **kwargs) -> Dict[str, Any]:
        """Run the simulation and return results."""
        pass
    
    def get_h2_yield(self) -> float:
        """Return H₂ yield in mol H₂ m⁻² day⁻¹."""
        return self.results.get('h2_yield', 0.0)
    
    def get_efficiency(self) -> float:
        """Return solar-to-hydrogen efficiency (%)."""
        return self.results.get('sth_efficiency', 0.0)