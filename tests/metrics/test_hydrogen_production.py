# tests/metrics/test_hydrogen_production.py
"""
Tests for hydrogen production and STH efficiency calculations.

Test Coverage:
- Normal operating conditions
- Edge cases (zero current, zero solar)
- Input validation
- HHV vs LHV comparison
- Unit conversions
- Physical sanity checks
"""

import pytest
import warnings
import numpy as np

from simulation.metrics import calculate_h2_metrics, MetricsResult, M_H2, CM2_TO_M2
from simulation.thermo.reversible_potential import HHV_H2, LHV_H2, FARADAY_CONSTANT


class TestBasicCalculation:
    """Test basic hydrogen production calculations."""
    
    def test_normal_operating_point(self):
        """Test typical PEC operating conditions."""
        # Typical values: 20 mA/cm², 1 m² cell, 1 sun
        result = calculate_h2_metrics(
            j_op=0.020,       # A/cm²
            A_cell=1.0,       # m²
            P_solar_in=1000.0 # W
        )
        
        # Check all fields are present
        assert isinstance(result, MetricsResult)
        assert result.sth_basis == "deltaG"

        # Check production rate (order of magnitude)
        # I = 0.020 * 1e4 * 1.0 = 200 A
        # n_dot = 200 / (2 * 96485) ≈ 1.036e-3 mol/s
        assert 1.0e-3 < result.n_dot_H2 < 1.1e-3

        # Check mass rate
        # m_dot = 1.036e-3 * 2.016e-3 * 3600 ≈ 7.5e-3 kg/h
        assert 7.0e-3 < result.m_dot_H2 < 8.0e-3

        # Check power (deltaG basis)
        # P_H2 = 1.036e-3 * 237140 ≈ 245.7 W
        assert 240 < result.P_H2 < 250

        # Check STH (deltaG basis)
        # STH = 245.7 / 1000 ≈ 0.246 = 24.6%
        assert 0.24 < result.sth < 0.25
        assert result.P_solar_in == 1000.0
    
    def test_half_current_half_sth(self):
        """Test that STH scales linearly with current."""
        result_full = calculate_h2_metrics(0.020, 1.0, 1000.0)
        result_half = calculate_h2_metrics(0.010, 1.0, 1000.0)
        
        # STH should be proportional to j_op (at constant P_solar)
        assert abs(result_half.sth / result_full.sth - 0.5) < 0.01
        assert abs(result_half.n_dot_H2 / result_full.n_dot_H2 - 0.5) < 0.01
    
    def test_double_area_double_h2(self):
        """Test that production scales linearly with area."""
        result_1m2 = calculate_h2_metrics(0.020, 1.0, 1000.0)
        result_2m2 = calculate_h2_metrics(0.020, 2.0, 2000.0)  # Scale P_solar too
        
        # Production should double
        assert abs(result_2m2.n_dot_H2 / result_1m2.n_dot_H2 - 2.0) < 0.01
        assert abs(result_2m2.P_H2 / result_1m2.P_H2 - 2.0) < 0.01
        
        # STH should remain constant (both scale proportionally)
        assert abs(result_2m2.sth - result_1m2.sth) < 1e-6


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_zero_current(self):
        """Test with zero operating current."""
        result = calculate_h2_metrics(
            j_op=0.0,
            A_cell=1.0,
            P_solar_in=1000.0
        )
        
        assert result.n_dot_H2 == 0.0
        assert result.m_dot_H2 == 0.0
        assert result.P_H2 == 0.0
        assert result.sth == 0.0
        assert result.P_solar_in == 1000.0
    
    def test_very_small_current(self):
        """Test that very small currents are treated as zero."""
        result = calculate_h2_metrics(
            j_op=1e-15,  # Below J_OP_MIN threshold
            A_cell=1.0,
            P_solar_in=1000.0
        )
        
        assert result.n_dot_H2 == 0.0
        assert result.sth == 0.0
    
    def test_zero_solar_power(self):
        """Test with zero solar input (nighttime)."""
        result = calculate_h2_metrics(
            j_op=0.020,
            A_cell=1.0,
            P_solar_in=0.0
        )
        
        # Production should still be calculated
        assert result.n_dot_H2 > 0
        assert result.P_H2 > 0
        
        # But STH should be zero (avoid division by zero)
        assert result.sth == 0.0
        assert result.P_solar_in == 0.0
    
    def test_very_small_solar_power(self):
        """Test with very small solar power."""
        result = calculate_h2_metrics(
            j_op=0.001,
            A_cell=1.0,
            P_solar_in=1e-9  # Below P_SOLAR_MIN
        )
        
        # Should still calculate production
        assert result.n_dot_H2 > 0
        # But STH forced to zero
        assert result.sth == 0.0


class TestInputValidation:
    """Test input validation and error handling."""
    
    def test_negative_current_raises(self):
        """Test that negative current density raises ValueError."""
        with pytest.raises(ValueError, match="must be >= 0"):
            calculate_h2_metrics(j_op=-0.01, A_cell=1.0, P_solar_in=1000.0)
    
    def test_zero_area_raises(self):
        """Test that zero area raises ValueError."""
        with pytest.raises(ValueError, match="must be > 0"):
            calculate_h2_metrics(j_op=0.02, A_cell=0.0, P_solar_in=1000.0)
    
    def test_negative_area_raises(self):
        """Test that negative area raises ValueError."""
        with pytest.raises(ValueError, match="must be > 0"):
            calculate_h2_metrics(j_op=0.02, A_cell=-1.0, P_solar_in=1000.0)
    
    def test_negative_solar_power_raises(self):
        """Test that negative solar power raises ValueError."""
        with pytest.raises(ValueError, match="must be >= 0"):
            calculate_h2_metrics(j_op=0.02, A_cell=1.0, P_solar_in=-100.0)
    
    def test_invalid_sth_basis_raises(self):
        """Test that invalid STH basis raises ValueError."""
        with pytest.raises(ValueError, match="must be 'HHV' or 'LHV'"):
            calculate_h2_metrics(
                j_op=0.02,
                A_cell=1.0,
                P_solar_in=1000.0,
                sth_basis="INVALID"
            )


class TestHHVvsLHV:
    """Test HHV vs LHV comparison."""
    
    def test_hhv_default(self):
        """Test that HHV is the default basis."""
        result = calculate_h2_metrics(0.020, 1.0, 1000.0)
        assert result.sth_basis == "HHV"
    
    def test_hhv_higher_than_lhv(self):
        """Test that HHV gives higher STH than LHV."""
        result_hhv = calculate_h2_metrics(0.020, 1.0, 1000.0, sth_basis="HHV")
        result_lhv = calculate_h2_metrics(0.020, 1.0, 1000.0, sth_basis="LHV")
        
        # Production rates should be identical
        assert result_hhv.n_dot_H2 == result_lhv.n_dot_H2
        assert result_hhv.m_dot_H2 == result_lhv.m_dot_H2
        
        # But STH should differ
        assert result_hhv.sth > result_lhv.sth
        assert result_hhv.P_H2 > result_lhv.P_H2
    
    def test_hhv_lhv_ratio(self):
        """Test that HHV/LHV ratio matches heating value ratio."""
        result_hhv = calculate_h2_metrics(0.020, 1.0, 1000.0, sth_basis="HHV")
        result_lhv = calculate_h2_metrics(0.020, 1.0, 1000.0, sth_basis="LHV")
        
        # Ratio should equal heating value ratio
        expected_ratio = HHV_H2 / LHV_H2  # ≈ 1.182
        actual_ratio = result_hhv.sth / result_lhv.sth
        
        assert abs(actual_ratio - expected_ratio) < 1e-6
        assert abs(actual_ratio - 1.182) < 0.001  # ~18.2% difference


class TestUnitConversions:
    """Test that unit conversions are correct."""
    
    def test_cm2_to_m2_conversion(self):
        """Test cm² to m² conversion factor."""
        # 1 A/cm² over 1 m² should give 1e4 A total
        I_expected = 1.0 * CM2_TO_M2 * 1.0  # j * factor * A
        assert I_expected == 1e4
    
    def test_mol_s_to_kg_h_conversion(self):
        """Test mol/s to kg/h conversion."""
        result = calculate_h2_metrics(0.020, 1.0, 1000.0)
        
        # Manual calculation
        n_dot_expected = (0.020 * 1e4 * 1.0) / (2.0 * FARADAY_CONSTANT)
        m_dot_expected = n_dot_expected * M_H2 * 3600.0
        
        assert abs(result.n_dot_H2 - n_dot_expected) < 1e-12
        assert abs(result.m_dot_H2 - m_dot_expected) < 1e-12
    
    def test_faraday_law(self):
        """Test that Faraday's law is correctly applied."""
        # Known: 1 Faraday (96485 C) produces 0.5 mol H₂
        # Therefore: 1 A for 96485 s produces 0.5 mol H₂
        # Or: 1 A = 0.5/96485 mol/s ≈ 5.18e-6 mol/s
        
        result = calculate_h2_metrics(
            j_op=0.001,  # 1 mA/cm²
            A_cell=1.0,  # 1 m²
            P_solar_in=100.0
        )
        
        I_total = 0.001 * 1e4 * 1.0  # = 10 A
        n_dot_expected = I_total / (2.0 * FARADAY_CONSTANT)
        
        assert abs(result.n_dot_H2 - n_dot_expected) < 1e-15


class TestPhysicalSanity:
    """Test physical sanity checks."""
    
    def test_sth_warning_when_exceeds_unity(self):
        """Test that STH > 1.0 issues a warning."""
        # Create impossible scenario: very high current, low solar input
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            
            result = calculate_h2_metrics(
                j_op=1.0,      # Unrealistically high
                A_cell=1.0,
                P_solar_in=10.0  # Very low
            )
            
            # Should have issued warning
            assert len(w) == 1
            assert issubclass(w[0].category, RuntimeWarning)
            assert "STH efficiency" in str(w[0].message)
            assert "> 1.0" in str(w[0].message)
            
            # But still returns result
            assert result.sth > 1.0
    
    def test_sth_less_than_one_normal(self):
        """Test that normal conditions give STH < 1."""
        result = calculate_h2_metrics(0.020, 1.0, 1000.0)
        assert 0 < result.sth < 1.0
    
    def test_production_proportional_to_current(self):
        """Test that production scales linearly with current."""
        currents = [0.005, 0.010, 0.020, 0.040]
        results = [calculate_h2_metrics(j, 1.0, 1000.0) for j in currents]
        
        # Check linearity
        for i in range(len(results) - 1):
            ratio_j = currents[i+1] / currents[i]
            ratio_n = results[i+1].n_dot_H2 / results[i].n_dot_H2
            assert abs(ratio_j - ratio_n) < 1e-6


class TestResultStructure:
    """Test MetricsResult dataclass."""
    
    def test_result_is_frozen(self):
        """Test that MetricsResult is immutable."""
        result = calculate_h2_metrics(0.020, 1.0, 1000.0)
        
        with pytest.raises(Exception):  # FrozenInstanceError
            result.sth = 0.5
    
    def test_result_has_all_fields(self):
        """Test that result has all expected fields."""
        result = calculate_h2_metrics(0.020, 1.0, 1000.0)
        
        assert hasattr(result, 'n_dot_H2')
        assert hasattr(result, 'm_dot_H2')
        assert hasattr(result, 'P_H2')
        assert hasattr(result, 'P_solar_in')
        assert hasattr(result, 'sth')
        assert hasattr(result, 'sth_basis')
    
    def test_result_types(self):
        """Test that result fields have correct types."""
        result = calculate_h2_metrics(0.020, 1.0, 1000.0, sth_basis="HHV")
        
        assert isinstance(result.n_dot_H2, float)
        assert isinstance(result.m_dot_H2, float)
        assert isinstance(result.P_H2, float)
        assert isinstance(result.P_solar_in, float)
        assert isinstance(result.sth, float)
        assert isinstance(result.sth_basis, str)
        assert result.sth_basis in ("HHV", "LHV")
