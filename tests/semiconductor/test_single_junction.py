"""
Tests for single-junction semiconductor model.
"""
import numpy as np
import pytest
from simulation.semiconductor.single_junction import (
    v_semi, calc_j_ph, SingleJunctionState
)

# Test parameters (roughly realistic values)
test_params = {
    'n': 1.5,           # ideality factor
    'j_ph_ref': 0.040,  # reference photocurrent [A cm^-2]
    'Voc_ref': 0.7,     # reference open-circuit voltage [V]
    'alpha_J': 0.0004,  # temperature coefficient [K^-1]
    'beta_Voc': -0.002, # temperature coefficient [V/K]
    'T_ref': 298.15,    # reference temperature [K]
    'G_ref': 1000.0,    # reference irradiance [W m^-2]
    'Rs': 0.5           # optional series resistance [Ω cm²]
}

def test_v_semi_basic():
    """Test voltage calculation at reference conditions."""
    j = 0.020  # [A cm^-2]
    T = 298.15  # [K]
    G = 1000.0  # [W m^-2]
    
    state = SingleJunctionState(T, G, test_params)
    v = v_semi(j, state)
    
    assert v > 0  # voltage should be positive
    assert isinstance(v, float)  # should return scalar float
    
    # Check state values
    assert state.T == T
    assert state.G == G
    assert state.j_ph > 0
    assert state.j0 > 0

def test_v_semi_monotonic():
    """Verify V decreases with increasing j."""
    T = 298.15  # [K]
    G = 1000.0  # [W m^-2]
    
    state = SingleJunctionState(T, G, test_params)
    j_values = np.linspace(0, 0.99*state.j_ph, 100)
    v_values = [v_semi(j, state) for j in j_values]
    
    # Check monotonic decrease
    assert np.all(np.diff(v_values) < 0)

def test_temperature_scaling():
    """Check temperature dependence (GS-2).
    
    - V decreases with T (thermal voltage effect)
    - j_ph increases with T (if alpha_J > 0)
    - Voc decreases with T (if beta_Voc < 0)
    """
    j = 0.020  # [A cm^-2]
    G = 1000.0  # [W m^-2]
    T_values = np.linspace(273.15, 333.15, 20)
    
    # Create states for each temperature
    states = [SingleJunctionState(T, G, test_params) for T in T_values]
    v_values = [v_semi(j, state) for state in states]
    
    # Check j_ph temperature scaling
    j_ph_values = [state.j_ph for state in states]
    assert np.all(np.diff(j_ph_values) > 0)  # j_ph increases with T
    
    # Check Voc temperature scaling
    voc_values = [state.voc for state in states]
    assert np.all(np.diff(voc_values) < 0)  # Voc decreases with T (beta_Voc < 0)
    
    # Voltage should decrease with T due to thermal voltage effect
    assert np.all(np.diff(v_values) < 0)  # V decreases with T

def test_illumination_scaling():
    """Test photocurrent scales linearly with irradiance."""
    T = 298.15  # [K]
    G_values = np.linspace(0, 2000, 10)
    
    states = [SingleJunctionState(T, G, test_params) for G in G_values]
    j_ph_values = [state.j_ph for state in states]
    
    # Check linear scaling with G
    j_ph_norm = np.array(j_ph_values) / test_params['j_ph_ref']
    G_norm = G_values / test_params['G_ref']
    
    assert np.allclose(j_ph_norm, G_norm, rtol=1e-10)

def test_input_validation():
    """Test parameter validation."""
    j = 0.020  # [A cm^-2]
    T = 298.15  # [K]
    G = 1000.0  # [W m^-2]
    
    state = SingleJunctionState(T, G, test_params)
    
    # Test j validation
    with pytest.raises(ValueError):
        v_semi(-0.1, state)
        
    # Test state creation validation
    with pytest.raises(ValueError):
        SingleJunctionState(0, G, test_params)  # invalid T
        
    with pytest.raises(ValueError):
        SingleJunctionState(T, -100, test_params)  # invalid G
        
    # Test parameter validation
    invalid_params = test_params.copy()
    
    # Test each required parameter
    for key in ['n', 'j_ph_ref', 'Voc_ref', 'T_ref', 'G_ref']:
        invalid_params[key] = -1.0  # make invalid
        with pytest.raises(ValueError):
            SingleJunctionState(T, G, invalid_params)
        invalid_params[key] = test_params[key]  # restore

def test_optional_rs():
    """Test behavior with and without series resistance."""
    j = 0.020  # [A cm^-2]
    T = 298.15  # [K]
    G = 1000.0  # [W m^-2]
    
    # Reference with Rs
    state1 = SingleJunctionState(T, G, test_params)
    v1 = v_semi(j, state1)
    
    # Without Rs
    no_rs_params = test_params.copy()
    del no_rs_params['Rs']
    state2 = SingleJunctionState(T, G, no_rs_params)
    v2 = v_semi(j, state2)
    
    # With explicit Rs=0
    zero_rs_params = test_params.copy()
    zero_rs_params['Rs'] = 0.0
    state3 = SingleJunctionState(T, G, zero_rs_params)
    v3 = v_semi(j, state3)
    
    # v2 and v3 should be equal and larger than v1
    assert np.isclose(v2, v3)
    assert v2 > v1

def test_state_reuse():
    """Test that state can be reused efficiently."""
    T = 298.15  # [K]
    G = 1000.0  # [W m^-2]
    
    # Create state once
    state = SingleJunctionState(T, G, test_params)
    
    # Use same state for multiple j values
    j_values = np.linspace(0, 0.9*state.j_ph, 1000)
    _ = [v_semi(j, state) for j in j_values]  # should be fast
    
    # Values should be cached
    assert hasattr(state, 'j_ph')
    assert hasattr(state, 'voc')
    assert hasattr(state, 'j0')

def test_voc_reference():
    """Verify we recover Voc_ref at reference conditions."""
    T = test_params['T_ref']
    G = test_params['G_ref']
    
    state = SingleJunctionState(T, G, test_params)
    
    # At reference conditions:
    # 1. State should have Voc equal to Voc_ref
    assert np.isclose(state.voc, test_params['Voc_ref'], rtol=1e-6)
    
    # 2. At j=0, v_semi should give same value
    v = v_semi(0, state)
    assert np.isclose(v, test_params['Voc_ref'], rtol=1e-6)