"""
Tests for SingleJunctionCell high-level interface.
"""
import pytest
import numpy as np
from typing import Callable
from simulation.semiconductor.single_junction_cell import SingleJunctionCell


# Test parameters (same as test_single_junction.py for consistency)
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


@pytest.fixture
def cell() -> SingleJunctionCell:
    """Create a test cell with default parameters (no spectral correction for testing)."""
    return SingleJunctionCell(test_params, Eg=1.1, use_spectral_correction=False)


def test_initialization():
    """Test cell initialization and validation."""
    # Basic initialization should work
    cell = SingleJunctionCell(test_params, Eg=1.1)
    assert cell.Eg == 1.1
    assert cell._state is not None  # Should be initialized at reference conditions
    
    # Invalid bandgap
    with pytest.raises(ValueError, match="Band gap Eg must be positive"):
        SingleJunctionCell(test_params, Eg=-1.0)
    
    # Missing parameters
    bad_params = test_params.copy()
    del bad_params['n']
    with pytest.raises(ValueError, match="Missing parameters"):
        SingleJunctionCell(bad_params, Eg=1.1)


def test_spectral_correction():
    """Test AM-dependent spectral correction."""
    T = 298.15
    G = 1000.0
    
    # No correction baseline
    cell_no_corr = SingleJunctionCell(test_params, Eg=1.1, use_spectral_correction=False)
    cell_no_corr.update_conditions(T, G, AM=1.5)
    jsc_no_corr = cell_no_corr.jsc()
    
    # Custom correction function (50% reduction)
    def scale_am(am: float) -> float:
        return 0.5
    
    cell_custom = SingleJunctionCell(test_params, Eg=1.1, Mspec_function=scale_am)
    cell_custom.update_conditions(T, G, AM=1.5)
    assert cell_custom.jsc() == pytest.approx(0.5 * jsc_no_corr)
    
    # Auto-created spectral correction
    cell_auto = SingleJunctionCell(test_params, Eg=1.1, use_spectral_correction=True)
    cell_auto.update_conditions(T, G, AM=1.5)
    jsc_auto = cell_auto.jsc()
    
    # Auto-created should give a value close to 1.0 at AM=1.5 (reference)
    # but not exactly equal due to spectral effects
    assert jsc_auto == pytest.approx(jsc_no_corr, rel=0.01)  # within 1%


def test_state_updates(cell: SingleJunctionCell):
    """Test operating condition updates."""
    T1, G1, AM1 = 298.15, 1000.0, 1.5
    T2, G2, AM2 = 308.15, 800.0, 2.0
    
    # Initial conditions
    cell.update_conditions(T1, G1, AM1)
    jsc1 = cell.jsc()
    voc1 = cell.voc()
    
    # New conditions
    cell.update_conditions(T2, G2, AM2)
    jsc2 = cell.jsc()
    voc2 = cell.voc()
    
    # Should have different values
    assert jsc1 != jsc2
    assert voc1 != voc2


def test_iv_characteristics(cell: SingleJunctionCell):
    """Test current-voltage relationship."""
    cell.update_conditions(T=298.15, G=1000.0, AM=1.5)
    
    # From open circuit (j=0) to short circuit (j=jsc)
    jsc = cell.jsc()
    j_values = np.linspace(0, jsc, 50)  # increasing current
    v_values = [cell.voltage(j) for j in j_values]
    
    # Voltage should decrease as current increases (diode characteristic)
    assert np.all(np.diff(v_values) < 0)  # dV/dj < 0
    
    # Open circuit: j=0 at V=voc
    assert cell.voc() > 0
    
    # Maximum current is jsc
    with pytest.raises(ValueError):
        cell.voltage(1.1 * jsc)


def test_temperature_response(cell: SingleJunctionCell):
    """Test temperature dependence of IV curve."""
    G = 1000.0
    AM = 1.5
    j = 0.020  # test current density
    
    T_values = np.linspace(273.15, 333.15, 20)
    voc_values = []
    v_values = []
    
    for T in T_values:
        cell.update_conditions(T, G, AM)
        voc_values.append(cell.voc())
        v_values.append(cell.voltage(j))
    
    # Temperature coefficients should be respected
    assert np.all(np.diff(voc_values) < 0)  # Voc decreases with T
    assert np.all(np.diff(v_values) < 0)    # V decreases with T


def test_illumination_response(cell: SingleJunctionCell):
    """Test irradiance scaling of photocurrent."""
    T = 298.15
    AM = 1.5
    G_values = np.linspace(0, 2000, 10)
    jsc_values = []
    
    for G in G_values:
        cell.update_conditions(T, G, AM)
        jsc_values.append(cell.jsc())
    
    # Linear scaling with irradiance
    jsc_norm = np.array(jsc_values) / test_params['j_ph_ref']
    G_norm = G_values / test_params['G_ref']
    assert np.allclose(jsc_norm, G_norm, rtol=1e-10)


def test_auto_mspec_creation():
    """Test automatic Mspec function creation."""
    # Default: auto-create spectral correction
    cell_default = SingleJunctionCell(test_params, Eg=1.1)
    assert cell_default.Mspec is not None
    assert callable(cell_default.Mspec)
    
    # Mspec should vary with AM
    mspec_am1 = cell_default.Mspec(1.0)
    mspec_am15 = cell_default.Mspec(1.5)
    mspec_am2 = cell_default.Mspec(2.0)
    
    # All should be valid values (between 0 and ~1.1)
    assert 0 < mspec_am1 < 1.2
    assert 0 < mspec_am15 < 1.2
    assert 0 < mspec_am2 < 1.2
    
    # AM=1.5 should be close to 1.0 (reference condition)
    assert mspec_am15 == pytest.approx(1.0, abs=0.01)
    
    # Explicit disable
    cell_no_corr = SingleJunctionCell(test_params, Eg=1.1, use_spectral_correction=False)
    assert cell_no_corr.Mspec(1.0) == 1.0  # Always returns 1
    assert cell_no_corr.Mspec(5.0) == 1.0

    # Test with different bandgaps
    cell_bandgap = SingleJunctionCell(test_params, Eg=1.4)
    assert cell_bandgap.Mspec(1.0) is not None
    assert cell_bandgap.Mspec(1.5) is not None
    assert cell_bandgap.Mspec(2.0) is not None


def test_error_handling(cell: SingleJunctionCell):
    """Test error conditions and state validation."""
    # Operations before setting conditions
    cell._state = None
    with pytest.raises(RuntimeError, match="Operating conditions not set"):
        cell.voltage(0.01)
    with pytest.raises(RuntimeError, match="Operating conditions not set"):
        cell.jsc()
    with pytest.raises(RuntimeError, match="Operating conditions not set"):
        cell.voc()
    
    # Invalid current density
    cell.update_conditions(298.15, 1000.0, 1.5)
    with pytest.raises(ValueError):
        cell.voltage(-0.1)  # negative current
    with pytest.raises(ValueError):
        cell.voltage(1.1 * cell.jsc())  # exceeds photocurrent