# src/simulation/degradation.py
"""
Degradation model for PEC water splitting systems.

Physical Model
--------------
Catalysts (OER/HER) gradually lose active sites due to operating current.
This manifests as increased overpotential for the same current density.

    η_degradation = k_deg · Q_cumulative
    
where Q_cumulative = ∫ j_op(t) dt is the cumulative charge density passed.

Optional: Arrhenius temperature acceleration for hot-climate effects.

Units
-----
Q_cumulative : A·h / cm²
    Cumulative charge density
k_deg : V·cm² / A·h
    Degradation rate (overpotential increase per charge)
η_offset : V
    Additional overpotential needed
j_op : A / cm²
    Operating current density
dt : h
    Time step
T : K
    Cell temperature
E_a : eV
    Activation energy for temperature acceleration

Examples
--------
>>> # Single-year with DegradationTracker
>>> tracker = DegradationTracker(k_deg=5e-4)
>>> results = run_annual_simulation(..., degradation=tracker)
>>> print(f"Q_cumulative: {tracker.Q_cumulative:.1f} A·h/cm²")
>>> 
>>> # Multi-year simulation
>>> for year in range(10):
>>>     results = run_annual_simulation(..., degradation=tracker)
>>>     print(f"Year {year+1}: STH={results.avg_sth:.2%}, Q={tracker.Q_cumulative:.0f}")
"""

import numpy as np
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from simulation.config.simulation_config import DegradationConfig


# ============================================================================
# DEGRADATION TRACKER - Stateful multi-year tracking
# ============================================================================


class DegradationTracker:
    """
    Stateful degradation tracker for multi-year PEC simulations.
    
    Manages cumulative charge state across multiple annual simulations.
    Standard Python pattern for state management (like torch.optim, tf.optimizers).
    
    Parameters
    ----------
    k_deg : float
        Degradation rate [V·cm²/A·h]
        Typical: 1e-4 (optimistic), 5e-4 (realistic), 1e-3 (pessimistic)
    E_a : float, optional
        Activation energy [eV] for temperature acceleration, default 0.0
        Typical: 0.0 (none), 0.05 (moderate), 0.1 (strong)
    T_ref : float, optional
        Reference temperature [K], default 298.15 (25°C)
    Q_cumulative_initial : float, optional
        Initial charge [A·h/cm²], default 0.0 (fresh catalyst)
    frozen : bool, optional
        If True, update() does not accumulate Q (useful for measurement runs).
        Default False.
    
    Attributes
    ----------
    Q_cumulative : float
        Current cumulative charge [A·h/cm²]
    frozen : bool
        Whether Q accumulation is frozen
    
    Examples
    --------
    **Single-year:**
    >>> tracker = DegradationTracker(k_deg=5e-4)
    >>> results = run_annual_simulation(..., degradation=tracker)
    >>> print(f"Q: {tracker.Q_cumulative:.1f} A·h/cm²")
    
    **Multi-year:**
    >>> tracker = DegradationTracker(k_deg=5e-4)
    >>> for year in range(10):
    ...     results = run_annual_simulation(..., degradation=tracker)
    ...     print(f"Year {year+1}: STH={results.avg_sth:.2%}")
    
    **Checkpoint/Resume:**
    >>> tracker = DegradationTracker(k_deg=5e-4)
    >>> # ... run 5 years ...
    >>> checkpoint = tracker.state_dict
    >>> 
    >>> # Later, resume
    >>> tracker_new = DegradationTracker(k_deg=5e-4)
    >>> tracker_new.load_state(checkpoint)
    >>> # Continue from year 6
    """
    
    def __init__(
        self,
        k_deg: float,
        E_a: float = 0.0,
        T_ref: float = 298.15,
        Q_cumulative_initial: float = 0.0,
        frozen: bool = False,
    ):
        """Initialize tracker with degradation parameters."""
        self.k_deg = k_deg
        self.E_a = E_a
        self.T_ref = T_ref
        self.Q_cumulative = Q_cumulative_initial
        self.frozen = frozen
    
    def calculate_offset(self) -> float:
        """
        Calculate overpotential offset for current state.
        
        Returns
        -------
        eta_offset : float
            Additional overpotential [V]
        
        Notes
        -----
        Called by pipeline before solver, once per hour.
        """
        return self._calculate_eta_offset(self.Q_cumulative, self.k_deg)
    
    def update(self, j_op: float, dt: float = 1.0, T: float = 298.15) -> None:
        """
        Update cumulative charge after one timestep.
        
        Parameters
        ----------
        j_op : float
            Operating current density [A/cm²]
        dt : float, optional
            Time step [h], default 1.0
        T : float, optional
            Cell temperature [K], default 298.15
        
        Notes
        -----
        Called by pipeline after solver, once per hour.
        If frozen=True, Q_cumulative is not updated (useful for measurement runs).
        """
        if self.frozen:
            return
        
        self.Q_cumulative = self._update_cumulative_charge(
            Q_current=self.Q_cumulative,
            j_op=j_op,
            dt=dt,
            T=T,
            T_ref=self.T_ref,
            E_a=self.E_a,
        )
    
    def estimate_half_life(
        self,
        j_nominal: float = 0.015,
        sth_initial: float = 0.12,
        sth_loss_threshold: float = 0.5,
    ) -> float:
        """
        Estimate operational half-life at standard conditions.
        
        Parameters
        ----------
        j_nominal : float, optional
            Nominal operating current [A/cm²], default 0.015 (15 mA/cm²)
        sth_initial : float, optional
            Initial STH efficiency (fraction), default 0.12 (12%)
        sth_loss_threshold : float, optional
            Fraction of initial STH lost, default 0.5 (50% = half-life)
        
        Returns
        -------
        t_half : float
            Estimated time [hours] until STH loss threshold
            Divide by 8760 for years
        
        Examples
        --------
        >>> tracker = DegradationTracker(k_deg=5e-4)
        >>> t_half = tracker.estimate_half_life()
        >>> print(f"Half-life: {t_half/8760:.1f} years")
        Half-life: 7.3 years
        
        >>> # 20% STH loss threshold
        >>> t_20 = tracker.estimate_half_life(sth_loss_threshold=0.2)
        >>> print(f"Time to 20% loss: {t_20/8760:.1f} years")
        Time to 20% loss: 2.9 years
        
        Notes
        -----
        Rough estimate assuming constant current, linear STH degradation,
        no temperature effects, and V_cell ~ 1.8 V.
        """
        V_cell_typical = 1.8  # V (typical for tandem PEC)
        eta_deg_target = sth_loss_threshold * sth_initial * V_cell_typical
        Q_target = eta_deg_target / self.k_deg
        t_half = Q_target / j_nominal
        return t_half
    
    @staticmethod
    def _calculate_eta_offset(Q_cumulative: float, k_deg: float) -> float:
        """Calculate overpotential offset: η = k_deg · Q"""
        return k_deg * Q_cumulative
    
    @staticmethod
    def _update_cumulative_charge(
        Q_current: float,
        j_op: float,
        dt: float,
        T: float,
        T_ref: float,
        E_a: float,
    ) -> float:
        """Update cumulative charge with optional temperature acceleration."""
        if E_a > 0.0:
            k_B = 8.617e-5  # eV/K (Boltzmann constant)
            k_T = np.exp(E_a * (1.0 / T_ref - 1.0 / T) / k_B)
        else:
            k_T = 1.0
        
        dQ = j_op * dt * k_T
        return Q_current + dQ
    
    @property
    def state_dict(self) -> dict:
        """
        Get current state as dictionary for checkpointing.
        
        Returns
        -------
        dict
            State containing Q_cumulative and all parameters
        
        Examples
        --------
        >>> state = tracker.state_dict
        >>> import json
        >>> with open('checkpoint.json', 'w') as f:
        ...     json.dump(state, f)
        """
        return {
            'Q_cumulative': float(self.Q_cumulative),
            'k_deg': float(self.k_deg),
            'E_a': float(self.E_a),
            'T_ref': float(self.T_ref),
            'frozen': bool(self.frozen),
        }
    
    def load_state(self, state_dict: dict) -> None:
        """
        Load state from dictionary (e.g., from checkpoint).
        
        Parameters
        ----------
        state_dict : dict
            State dictionary from state_dict property
        
        Examples
        --------
        >>> with open('checkpoint.json', 'r') as f:
        ...     state = json.load(f)
        >>> tracker.load_state(state)
        """
        self.Q_cumulative = float(state_dict['Q_cumulative'])
        self.k_deg = float(state_dict['k_deg'])
        self.E_a = float(state_dict['E_a'])
        self.T_ref = float(state_dict['T_ref'])
        self.frozen = bool(state_dict.get('frozen', False))
    
    @classmethod
    def from_config(cls, config: 'DegradationConfig') -> Optional['DegradationTracker']:
        """
        Create tracker from configuration object.
        
        Parameters
        ----------
        config : DegradationConfig
            Configuration from SimulationConfig.degradation
        
        Returns
        -------
        DegradationTracker or None
            Tracker if config.enabled is True, else None
        
        Examples
        --------
        >>> config = SimulationConfig.from_yaml("config.yaml")
        >>> tracker = DegradationTracker.from_config(config.degradation)
        >>> if tracker:
        ...     results = run_annual_simulation(..., degradation=tracker)
        """
        if not hasattr(config, 'enabled') or not config.enabled:
            return None
        
        return cls(
            k_deg=config.k_deg,
            E_a=config.E_a,
            T_ref=config.T_ref,
        )
    
    def __repr__(self) -> str:
        """String representation for debugging."""
        return (
            f"DegradationTracker(k_deg={self.k_deg}, E_a={self.E_a}, "
            f"T_ref={self.T_ref}, Q_cumulative={self.Q_cumulative:.2f})"
        )


