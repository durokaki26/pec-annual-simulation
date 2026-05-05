"""
Tests for TandemCell series-connected absorber model.
"""
import pytest
import numpy as np
from simulation.semiconductor.single_junction_cell import SingleJunctionCell
from simulation.semiconductor.tandem_cell import TandemCell


# Test parameters for top cell (larger bandgap)
top_params = {
    'n': 1.5,           # ideality factor
    'j_ph_ref': 0.015,  # reference photocurrent [A cm^-2]
    'Voc_ref': 1.2,     # reference open-circuit voltage [V]
    'alpha_J': 0.0004,  # temperature coefficient [K^-1]
    'beta_Voc': -0.002, # temperature coefficient [V/K]
    'T_ref': 298.15,    # reference temperature [K]
    'G_ref': 1000.0,    # reference irradiance [W m^-2]
    'Rs': 0.5           # optional series resistance [Ω cm²]
}

# Test parameters for bottom cell (smaller bandgap)
bottom_params = {
    'n': 1.3,           # ideality factor
    'j_ph_ref': 0.020,  # reference photocurrent [A cm^-2]
    'Voc_ref': 0.7,     # reference open-circuit voltage [V]
    'alpha_J': 0.0004,  # temperature coefficient [K^-1]
    'beta_Voc': -0.002, # temperature coefficient [V/K]
    'T_ref': 298.15,    # reference temperature [K]
    'G_ref': 1000.0,    # reference irradiance [W m^-2]
    'Rs': 0.3           # optional series resistance [Ω cm²]
}


@pytest.fixture
def subcells():
    """Create test subcells with default parameters (no spectral correction for testing)."""
    top = SingleJunctionCell(top_params, Eg=1.8, use_spectral_correction=False)
    bottom = SingleJunctionCell(bottom_params, Eg=1.1, use_spectral_correction=False)
    return top, bottom


@pytest.fixture
def tandem(subcells):
    """Create a test tandem device."""
    top, bottom = subcells
    return TandemCell(top, bottom)


def test_initialization(subcells):
    """Test tandem cell initialization and validation."""
    top, bottom = subcells
    
    # Valid initialization
    device = TandemCell(top, bottom)
    assert device.mode == "parallel_light"
    
    # Invalid cell types
    with pytest.raises(TypeError, match="must be a SingleJunctionCell"):
        TandemCell("not a cell", bottom)
    with pytest.raises(TypeError, match="must be a SingleJunctionCell"):
        TandemCell(top, "not a cell")
        
    # Invalid mode
    with pytest.raises(ValueError, match="tandem_mode must be"):
        TandemCell(top, bottom, tandem_mode="invalid")
        
    # Wrong bandgap ordering
    wrong_top = SingleJunctionCell(top_params, Eg=1.0)  # too small
    with pytest.raises(ValueError, match="Top cell bandgap must be larger"):
        TandemCell(wrong_top, bottom)


def test_series_connection(tandem):
    """Test series connection constraints."""
    # Set operating conditions
    T, G, AM = 298.15, 1000.0, 1.5
    tandem.update_conditions(T, G, AM)
    
    # Current should be limited by smaller of two currents
    assert tandem.jsc() == min(tandem.top.jsc(), tandem.bottom.jsc())
    
    # Voltage should be sum of subcell voltages
    j_test = 0.5 * tandem.jsc()  # test at some current
    v_total = tandem.voltage(j_test)
    v_expected = tandem.top.voltage(j_test) + tandem.bottom.voltage(j_test)
    assert v_total == pytest.approx(v_expected)
    
    # Open circuit voltage should be sum
    assert tandem.voc() == pytest.approx(tandem.top.voc() + tandem.bottom.voc())


def test_iv_characteristics(tandem):
    """Test IV curve behavior."""
    tandem.update_conditions(T=298.15, G=1000.0, AM=1.5)
    
    # Sample IV curve
    j_values = np.linspace(0, tandem.jsc(), 50)
    v_values = [tandem.voltage(j) for j in j_values]
    
    # Voltage should decrease with increasing current
    assert np.all(np.diff(v_values) < 0)
    
    # Check endpoints
    assert v_values[0] == pytest.approx(tandem.voc())  # j=0
    assert v_values[-1] > 0  # j=jsc. Would be 0 with perfect matching cells


def test_condition_updates(tandem):
    """Test operating condition updates."""
    # Initial conditions
    T1, G1, AM1 = 298.15, 1000.0, 1.5
    tandem.update_conditions(T1, G1, AM1)
    jsc1 = tandem.jsc()
    voc1 = tandem.voc()
    
    # New conditions
    T2, G2, AM2 = 308.15, 800.0, 2.0
    tandem.update_conditions(T2, G2, AM2)
    jsc2 = tandem.jsc()
    voc2 = tandem.voc()
    
    # Values should change
    assert jsc1 != jsc2
    assert voc1 != voc2
    
    # Cached values should be consistent
    assert tandem._cached_jsc == jsc2
    assert tandem._cached_voc == voc2


def test_error_conditions(tandem):
    """Test error handling."""
    tandem.update_conditions(T=298.15, G=1000.0, AM=1.5)
    jsc = tandem.jsc()
    
    # Invalid current values
    with pytest.raises(ValueError, match="cannot be negative"):
        tandem.voltage(-0.1)
    with pytest.raises(ValueError, match="cannot exceed photocurrent"):
        tandem.voltage(1.1 * jsc)
        
    # Operation without conditions
    tandem._cached_jsc = None
    tandem._cached_voc = None
    with pytest.raises(RuntimeError, match="Operating conditions not set"):
        tandem.jsc()
    with pytest.raises(RuntimeError, match="Operating conditions not set"):
        tandem.voc()


def test_temperature_response(tandem):
    """Test temperature dependence of IV characteristics."""
    G = 1000.0
    AM = 1.5
    j_test = 0.01  # test current density
    
    T_values = np.linspace(273.15, 333.15, 20)
    voc_values = []
    v_values = []
    
    for T in T_values:
        tandem.update_conditions(T, G, AM)
        voc_values.append(tandem.voc())
        v_values.append(tandem.voltage(j_test))
    
    # Both Voc and V should decrease with temperature (negative beta_Voc)
    assert np.all(np.diff(voc_values) < 0)
    assert np.all(np.diff(v_values) < 0)


def test_illumination_response(tandem):
    """Test irradiance scaling of photocurrent."""
    T = 298.15
    AM = 1.5
    G_values = np.linspace(0, 2000, 10)
    jsc_values = []
    
    for G in G_values:
        tandem.update_conditions(T, G, AM)
        jsc_values.append(tandem.jsc())
    
    # Should scale linearly with light intensity
    jsc_norm = np.array(jsc_values) / min(top_params['j_ph_ref'], 
                                         bottom_params['j_ph_ref'])
    G_norm = G_values / top_params['G_ref']
    assert np.allclose(jsc_norm, G_norm, rtol=1e-10)


def test_spectral_correction():
    """Test AM-dependent spectral correction in tandem cell."""
    # Create tandem with spectral correction enabled
    top_with_mspec = SingleJunctionCell(top_params, Eg=1.8, use_spectral_correction=True)
    bottom_with_mspec = SingleJunctionCell(bottom_params, Eg=1.1, use_spectral_correction=True)
    tandem_with_mspec = TandemCell(top_with_mspec, bottom_with_mspec)
    
    # Create reference tandem without spectral correction
    top_no_mspec = SingleJunctionCell(top_params, Eg=1.8, use_spectral_correction=False)
    bottom_no_mspec = SingleJunctionCell(bottom_params, Eg=1.1, use_spectral_correction=False)
    tandem_no_mspec = TandemCell(top_no_mspec, bottom_no_mspec)
    
    T = 298.15
    G = 1000.0
    
    # Test at different air masses
    AM_values = [1.0, 1.5, 2.0, 3.0]
    
    for AM in AM_values:
        tandem_with_mspec.update_conditions(T, G, AM)
        tandem_no_mspec.update_conditions(T, G, AM)
        
        jsc_with = tandem_with_mspec.jsc()
        jsc_without = tandem_no_mspec.jsc()
        
        # With spectral correction, jsc should differ from reference (unless AM=1.5)
        if AM == 1.5:
            # At reference AM=1.5, Mspec ≈ 1.0, so should be very close
            assert jsc_with == pytest.approx(jsc_without, rel=0.01)  # within 1%
        else:
            # At other AM values, there should be a measurable difference
            # (but not too large - spectral effects are typically a few percent)
            rel_diff = abs(jsc_with - jsc_without) / jsc_without
            assert 0.0001 < rel_diff < 0.1  # between 0.01% and 10%
    
    # Check that subcells respond differently to AM
    # High Eg (top cell) should be more sensitive to AM changes
    tandem_with_mspec.update_conditions(T, G, AM=1.0)
    jsc_am1_top = top_with_mspec.jsc()
    jsc_am1_bottom = bottom_with_mspec.jsc()
    
    tandem_with_mspec.update_conditions(T, G, AM=3.0)
    jsc_am3_top = top_with_mspec.jsc()
    jsc_am3_bottom = bottom_with_mspec.jsc()
    
    # Calculate relative change for each cell
    rel_change_top = abs(jsc_am3_top - jsc_am1_top) / jsc_am1_top
    rel_change_bottom = abs(jsc_am3_bottom - jsc_am1_bottom) / jsc_am1_bottom
    
    # Top cell (Eg=1.8) should be more sensitive than bottom (Eg=1.1)
    assert rel_change_top > rel_change_bottom
    
    # Both changes should be reasonable (few percent)
    assert 0.001 < rel_change_top < 0.15  # 0.1% to 15%
    assert 0.0001 < rel_change_bottom < 0.05  # 0.01% to 5%
    
    # Check that tandem jsc is still limited by minimum of subcells
    tandem_with_mspec.update_conditions(T, G, AM=1.5)
    assert tandem_with_mspec.jsc() == pytest.approx(
        min(top_with_mspec.jsc(), bottom_with_mspec.jsc())
    )


def test_stacked_mode_requires_f_stack(subcells):
    """Test that stacked mode requires f_stack parameter."""
    top, bottom = subcells
    
    # Stacked mode without f_stack should raise ValueError
    with pytest.raises(ValueError, match="stacked mode requires f_stack"):
        TandemCell(top, bottom, tandem_mode="stacked")
    
    # Parallel mode without f_stack should work fine
    tandem_parallel = TandemCell(top, bottom, tandem_mode="parallel_light")
    assert tandem_parallel.mode == "parallel_light"


def test_stacked_mode_f_stack_filtering():
    """Test that stacked mode correctly applies f_stack filtering to bottom cell."""
    # Create fresh cells for each configuration to avoid state sharing
    top_stacked = SingleJunctionCell(top_params, Eg=1.8, use_spectral_correction=False)
    bottom_stacked = SingleJunctionCell(bottom_params, Eg=1.1, use_spectral_correction=False)
    
    top_parallel = SingleJunctionCell(top_params, Eg=1.8, use_spectral_correction=False)
    bottom_parallel = SingleJunctionCell(bottom_params, Eg=1.1, use_spectral_correction=False)
    
    # Create a simple f_stack that reduces bottom irradiance by 50%
    def f_stack_half(AM):
        return 0.5
    
    # Create stacked tandem
    tandem_stacked = TandemCell(top_stacked, bottom_stacked, tandem_mode="stacked", f_stack=f_stack_half)
    
    # Create parallel tandem for comparison
    tandem_parallel = TandemCell(top_parallel, bottom_parallel, tandem_mode="parallel_light")
    
    # Update both at same conditions
    T, G, AM = 298.15, 1000.0, 1.5
    tandem_stacked.update_conditions(T, G, AM)
    tandem_parallel.update_conditions(T, G, AM)
    
    # Top cells should have same Jsc (both receive full G)
    assert tandem_stacked.top.jsc() == pytest.approx(tandem_parallel.top.jsc())
    
    # Bottom cell in stacked mode should have ~50% of parallel mode Jsc
    # (because it receives 50% of the irradiance)
    jsc_bottom_stacked = tandem_stacked.bottom.jsc()
    jsc_bottom_parallel = tandem_parallel.bottom.jsc()
    assert jsc_bottom_stacked == pytest.approx(0.5 * jsc_bottom_parallel, rel=0.01)
    
    # Tandem Jsc should be limited by bottom cell in stacked mode
    # (since bottom is now weaker due to filtering)
    assert tandem_stacked.jsc() == pytest.approx(jsc_bottom_stacked)


def test_stacked_mode_am_dependent_f_stack(subcells):
    """Test stacked mode with AM-dependent f_stack."""
    top, bottom = subcells
    
    # Realistic f_stack: decreases with AM (redder spectrum has less overlap)
    def f_stack_realistic(AM):
        # Simple model: more red spectrum at high AM means less for bottom cell
        return max(0.3, 0.8 - 0.1 * (AM - 1.5))
    
    tandem = TandemCell(top, bottom, tandem_mode="stacked", f_stack=f_stack_realistic)
    
    T, G = 298.15, 1000.0
    
    # At AM=1.0, f_stack should be higher (more blue light)
    tandem.update_conditions(T, G, AM=1.0)
    jsc_am1 = tandem.bottom.jsc()
    
    # At AM=3.0, f_stack should be lower (more red light filtered by top)
    tandem.update_conditions(T, G, AM=3.0)
    jsc_am3 = tandem.bottom.jsc()
    
    # Bottom Jsc should decrease with AM in stacked mode
    assert jsc_am3 < jsc_am1


def test_stacked_mode_f_stack_bounds_validation(subcells):
    """Test that f_stack values outside [0,1] are rejected."""
    top, bottom = subcells
    
    # f_stack returning value > 1
    def f_stack_invalid_high(AM):
        return 1.5
    
    tandem_high = TandemCell(top, bottom, tandem_mode="stacked", f_stack=f_stack_invalid_high)
    
    with pytest.raises(ValueError, match="f_stack.*returned.*expected value in"):
        tandem_high.update_conditions(T=298.15, G=1000.0, AM=1.5)
    
    # f_stack returning value < 0
    def f_stack_invalid_low(AM):
        return -0.1
    
    tandem_low = TandemCell(top, bottom, tandem_mode="stacked", f_stack=f_stack_invalid_low)
    
    with pytest.raises(ValueError, match="f_stack.*returned.*expected value in"):
        tandem_low.update_conditions(T=298.15, G=1000.0, AM=1.5)


def test_stacked_mode_current_matching(subcells):
    """Test that current matching still works correctly in stacked mode."""
    top, bottom = subcells
    
    # f_stack that makes bottom limiting
    def f_stack_bottom_limiting(AM):
        return 0.4  # Bottom gets only 40% of light
    
    tandem = TandemCell(top, bottom, tandem_mode="stacked", f_stack=f_stack_bottom_limiting)
    tandem.update_conditions(T=298.15, G=1000.0, AM=1.5)
    
    # Tandem Jsc should equal minimum of subcells
    expected_jsc = min(tandem.top.jsc(), tandem.bottom.jsc())
    assert tandem.jsc() == pytest.approx(expected_jsc)
    
    # In this case, bottom should be limiting
    assert tandem.jsc() == pytest.approx(tandem.bottom.jsc())
    assert tandem.jsc() < tandem.top.jsc()
