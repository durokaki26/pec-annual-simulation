"""
Single-junction illuminated diode model with optional series resistance.

Implements temperature and illumination-dependent photodiode:
    j_ph(T,G) = j_ph_ref * (G/G_ref) * [1 + alpha_J*(T-T_ref)]
    j0_ref = j_ph_ref / (exp(q*Voc_ref/(n*k_B*T_ref)) - 1)
    j = j_ph - j0 * [exp((V + j*Rs)/(n*V_T)) - 1]
"""
from typing import Dict, Union, Optional
import numpy as np
from scipy import constants as const

# Physical constants (in SI)
k_B = const.Boltzmann  # [J/K]
q = const.elementary_charge  # [C]

def validate_params(params: Dict[str, float]) -> None:
    """Validate semiconductor parameters.
    
    Parameters
    ----------
    params : dict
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
            
    Raises
    ------
    ValueError
        If any parameter is outside its valid range.
    """
    required = {'n', 'j_ph_ref', 'Voc_ref', 'alpha_J', 'beta_Voc', 'T_ref', 'G_ref'}
    if not all(k in params for k in required):
        raise ValueError(f"Missing parameters. Required: {required}")
        
    if params['n'] <= 0:
        raise ValueError("Ideality factor n must be positive")
    if params['j_ph_ref'] <= 0:
        raise ValueError("Reference photocurrent j_ph_ref must be positive")
    if params['Voc_ref'] <= 0:
        raise ValueError("Reference Voc must be positive")
    if params.get('Rs', 0) < 0:
        raise ValueError("Series resistance Rs cannot be negative")
    if params['T_ref'] <= 0:
        raise ValueError("Reference temperature T_ref must be positive")
    if params['G_ref'] <= 0:
        raise ValueError("Reference irradiance G_ref must be positive")

def calc_j_ph(T: float, G: float, params: Dict[str, float]) -> float:
    """Calculate photocurrent density with temperature and illumination scaling.
    
    j_ph(T,G) = j_ph_ref * (G/G_ref) * [1 + alpha_J*(T-T_ref)]
    
    Parameters
    ----------
    T : float
        Temperature [K]
    G : float
        Irradiance [W m^-2]
    params : dict
        Parameter dictionary (see validate_params)
    
    Returns
    -------
    float
        Scaled photocurrent density [A cm^-2]
    """
    return (params['j_ph_ref'] * (G/params['G_ref']) * 
            (1 + params['alpha_J']*(T - params['T_ref'])))

def calc_voc(T: float, G: float, params: Dict[str, float]) -> float:
    """Calculate temperature and illumination-dependent open-circuit voltage.
    
    Voc(T) = Voc_ref + beta_Voc * (T-T_ref)
    
    Parameters
    ----------
    T : float
        Temperature [K]
    G : float
        Irradiance [W m^-2]
    params : dict
        Parameter dictionary (see validate_params)
    
    Returns
    -------
    float
        Open-circuit voltage [V]
    """
    return (params['Voc_ref'] + 
            params['beta_Voc'] * (T - params['T_ref']))

def calc_j0(j_ph: float, voc: float, T: float, params: Dict[str, float]) -> float:
    """Calculate temperature-dependent saturation current density.
    
    Uses pre-calculated values of j_ph and Voc to calculate j0:
    j0(T) = j_ph(T,G) / (exp(q*Voc(T)/(n*k_B*T)) - 1)
    
    Parameters
    ----------
    j_ph : float
        Temperature and illumination scaled photocurrent [A cm^-2]
    voc : float
        Temperature-scaled open circuit voltage [V]
    T : float
        Temperature [K]
    params : dict
        Parameter dictionary (see validate_params)
    
    Returns
    -------
    float
        Saturation current density [A cm^-2]
    """
    # Calculate j0 using provided scaled values at T
    V_T = k_B * T / q
    j0 = j_ph / (np.exp(voc/(params['n']*V_T)) - 1)
    
    return j0

class SingleJunctionState:
    """Container for temperature and illumination dependent diode parameters."""
    def __init__(self, T: float, G: float, params: Dict[str, float]):
        """Initialize diode state for given operating conditions.
        
        Parameters
        ----------
        T : float
            Temperature [K]
        G : float
            Irradiance [W m^-2]
        params : dict
            Diode parameters (see validate_params)
        """
        if T <= 0:
            raise ValueError("Temperature T must be positive")
        if G < 0:
            raise ValueError("Irradiance G cannot be negative")
            
        validate_params(params)
        
        self.T = T
        self.G = G
        self.V_T = k_B * T / q  # thermal voltage [V]
        self.Rs = params.get('Rs', 0.0)
        
        # Calculate temperature-scaled values once
        self.j_ph = calc_j_ph(T, G, params)
        self.voc = calc_voc(T, G, params)
        self.j0 = calc_j0(self.j_ph, self.voc, T, params)
        self.params = params


def v_semi(j: float, state: SingleJunctionState) -> float:
    """Compute semiconductor voltage V for given current density j.
    
    Uses pre-calculated temperature and illumination-dependent values from state:
        j_ph(T,G) = j_ph_ref * (G/G_ref) * [1 + alpha_J*(T-T_ref)]
        Voc(T) = Voc_ref + beta_Voc * (T-T_ref)
        j0(T) = j_ph(T,G) / (exp(q*Voc(T)/(n*k_B*T)) - 1)
        j = j_ph - j0 * [exp((V + j*Rs)/(n*V_T)) - 1]
        
    Parameters
    ----------
    j : float
        Current density [A cm^-2]
    state : SingleJunctionState
        Pre-calculated state for given T and G
    
    Returns
    -------
    float
        Semiconductor voltage [V]
        
    Notes
    -----
    - j_ph scales linearly with G/G_ref and has temperature coefficient alpha_J
    - Voc scales linearly with temperature (beta_Voc coefficient)
    - j0 is derived from scaled j_ph and Voc values
    - Rs is optional (default 0)
    """
    # Validate inputs
    if j < 0:
        raise ValueError("Current density j cannot be negative")
    
    if j > state.j_ph:
        raise ValueError("Operating current j cannot exceed photocurrent j_ph")
    
    eps = 1e-15  # much smaller than typical j0
    
    V = (state.params['n'] * state.V_T * np.log1p((state.j_ph - j)/(state.j0)) - 
         j * state.Rs)
         
    return V