"""
TandemCell: Series-connected dual absorber model for PEC hydrogen production.

This module implements a two-junction (tandem) PEC absorber composed of
two subcells (top and bottom). The cells are connected in series, with
total voltage being the sum of subcell voltages at the same current.
"""
from typing import Callable, Literal, Optional
from ..core.interfaces import AbstractCell
from .single_junction_cell import SingleJunctionCell


class TandemCell(AbstractCell):
    """
    A two-junction (tandem) photoabsorber for PEC simulation.
    
    This class represents a tandem device composed of two series-connected 
    subcells, each following the AbstractCell interface. The total voltage
    is the sum of subcell voltages, while current is limited by the weaker cell.
    
    Parameters
    ----------
    top_cell : SingleJunctionCell
        Top absorber cell (typically higher bandgap)
    bottom_cell : SingleJunctionCell
        Bottom absorber cell (typically lower bandgap)
    tandem_mode : {"parallel_light", "stacked"}, optional
        Operating mode. Default: "parallel_light"
        
        - "parallel_light": Both cells receive same illumination (side-by-side)
        - "stacked": Top cell filters spectrum for bottom cell (vertically stacked)
        
    f_stack : Callable[[float], float], optional
        Spectral transmission factor function for stacked mode.
        Maps AM → fraction of bottom cell photon flux after top cell absorption.
        
        **Required when tandem_mode="stacked"**. Must return values in [0, 1].
        
        Create using:
            from simulation.solar.spectral_correction import create_fstack_function_simple
            f_stack = create_fstack_function_simple(Eg_top=1.72, Eg_bottom=1.12)
        
        Default: None (only valid for parallel_light mode)
        
    Notes
    -----
    Series connection enforces:
        - j_top = j_bottom = j
        - V_total(j) = V_top(j) + V_bottom(j)
        - j_sc_total = min(j_sc_top, j_sc_bottom)
        - voc_total = voc_top + voc_bottom
    """
    
    def __init__(self, top_cell: SingleJunctionCell, 
                 bottom_cell: SingleJunctionCell,
                 tandem_mode: Literal["parallel_light", "stacked"] = "parallel_light",
                 f_stack: Optional[Callable[[float], float]] = None):
        # Validate inputs
        if not isinstance(top_cell, SingleJunctionCell):
            raise TypeError("top_cell must be a SingleJunctionCell instance")
        if not isinstance(bottom_cell, SingleJunctionCell):
            raise TypeError("bottom_cell must be a SingleJunctionCell instance")
        if tandem_mode not in ["parallel_light", "stacked"]:
            raise ValueError('tandem_mode must be "parallel_light" or "stacked"')
            
        # Validate stacked mode requirements
        if tandem_mode == "stacked" and f_stack is None:
            raise ValueError(
                "stacked mode requires f_stack callable. "
                "Provide f_stack parameter or use parallel_light mode."
            )
            
        # Validate bandgap ordering
        if top_cell.Eg <= bottom_cell.Eg:
            raise ValueError("Top cell bandgap must be larger than bottom cell")
            
        self.top = top_cell
        self.bottom = bottom_cell
        self.mode = tandem_mode
        self.f_stack = f_stack if f_stack is not None else (lambda _: 1.0)
        
        # Cache for operating point parameters
        self._cached_jsc = None  # type: Optional[float]
        self._cached_voc = None  # type: Optional[float]
        
    def update_conditions(self, T: float, G: float, AM: float) -> None:
        """
        Update operating conditions for both subcells.
        
        Parameters
        ----------
        T : float
            Temperature [K]
        G : float
            Incident irradiance [W m^-2]
        AM : float
            Air mass factor for spectral correction
            
        Notes
        -----
        **Parallel Light Mode:**
            Both cells receive the same G and AM. Suitable for side-by-side
            or mechanically stacked configurations where light splitting is
            handled externally.
        
        **Stacked Mode:**
            Top cell absorbs photons with E ≥ Eg_top, bottom cell receives
            filtered spectrum with Eg_bottom ≤ E < Eg_top.
            
            Bottom cell effective irradiance:
                G_bottom = f_stack(AM) × G
            
            The bottom cell still applies its own Mspec(AM) correction internally,
            so f_stack only represents the spectral truncation by top cell absorption.
            
            Mathematical equivalence:
                J_sc,bottom^stacked = f_stack(AM) × J_sc,bottom^single
            
            This equals directly integrating Φ(E,AM) over [Eg_bottom, Eg_top).
        """
        # Update top cell (always receives full irradiance)
        self.top.update_conditions(T, G, AM)
        
        if self.mode == "parallel_light":
            # Both cells receive same illumination
            self.bottom.update_conditions(T, G, AM)
        else:
            # Stacked mode: apply spectral filtering to bottom cell
            f_val = self.f_stack(AM)
            
            # Validate f_stack output is physically reasonable.
            # With AM=1.5 normalisation f_stack(1.5)=1 by construction; at
            # other AM the value can drift slightly above or below 1 as the
            # bottom-band fraction of the spectrum changes with air mass.
            if f_val < 0.0:
                raise ValueError(
                    f"f_stack(AM={AM:.2f}) returned {f_val:.4f}, "
                    f"expected non-negative value"
                )
            
            # Bottom cell receives filtered irradiance
            G_bottom = f_val * G
            self.bottom.update_conditions(T, G_bottom, AM)
            
        # Update cached values
        self._cached_jsc = min(self.top.jsc(), self.bottom.jsc())
        self._cached_voc = self.top.voc() + self.bottom.voc()
    
    def voltage(self, j: float) -> float:
        """
        Calculate total voltage at given current density.
        
        In series connection, voltages add at same current:
            V_total(j) = V_top(j) + V_bottom(j)
        
        Parameters
        ----------
        j : float
            Current density [A cm^-2]
            
        Returns
        -------
        float
            Total device voltage [V]
            
        Raises
        ------
        ValueError
            If j is negative or exceeds photocurrent
        """
        # Current cannot exceed smaller of the two photocurrents
        if j < 0:
            raise ValueError("Current density cannot be negative")
        if j > self._cached_jsc:
            raise ValueError("Current density cannot exceed photocurrent")
            
        # Sum subcell voltages at same current
        return self.top.voltage(j) + self.bottom.voltage(j)
    
    def jsc(self) -> float:
        """
        Get short-circuit current density.
        
        For series connection, this is limited by the weaker cell:
            j_sc_total = min(j_sc_top, j_sc_bottom)
        
        Returns
        -------
        float
            Short-circuit current density [A cm^-2]
        """
        if self._cached_jsc is None:
            raise RuntimeError("Operating conditions not set")
        return self._cached_jsc
    
    def voc(self) -> float:
        """
        Get open-circuit voltage.
        
        For series connection, the voltages add:
            voc_total = voc_top + voc_bottom
            
        Returns
        -------
        float
            Open-circuit voltage [V]
            
        Raises
        ------
        RuntimeError
            If operating conditions have not been set
        """
        if self._cached_voc is None:
            raise RuntimeError("Operating conditions not set")
        return self._cached_voc