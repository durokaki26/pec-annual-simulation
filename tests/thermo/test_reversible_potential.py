"""
Unit tests for thermodynamics module (reversible potential and constants).

Test Coverage
-------------
1. Basic functionality: E_rev at reference conditions
2. Temperature dependence: monotonicity and sign of derivative
3. Edge cases: temperature range validation
4. Vectorized operation
5. Constants: HHV and LHV values
6. Invariants from Contracts.md
"""

import pytest
import numpy as np
from simulation.thermo import e_rev, HHV_H2, LHV_H2
from simulation.thermo.reversible_potential import e_rev_array, E_REV_REF, T_REF, D_E_REV_DT


class TestReversiblePotential:
    """Tests for e_rev(T) function."""

    def test_reference_value(self):
        """E_rev at 298.15 K should be approximately 1.229 V."""
        result = e_rev(T_REF)
        assert abs(result - E_REV_REF) < 1e-9, f"Expected {E_REV_REF} V, got {result} V"
        assert abs(result - 1.229) < 1e-3, "Reference value should be 1.229 V ± 1 mV"

    def test_temperature_decrease(self):
        """E_rev should decrease with increasing temperature (dE/dT < 0)."""
        T_low = 273.15  # 0°C
        T_high = 373.15  # 100°C

        e_low = e_rev(T_low)
        e_ref = e_rev(T_REF)
        e_high = e_rev(T_high)

        # Monotonic decrease
        assert e_low > e_ref, "E_rev(0°C) should be higher than E_rev(25°C)"
        assert e_ref > e_high, "E_rev(25°C) should be higher than E_rev(100°C)"

        # Check derivative sign
        assert e_low > e_high, "E_rev should decrease with temperature"

    def test_linear_temperature_dependence(self):
        """E_rev should follow linear model with correct slope."""
        T1 = 298.15
        T2 = 323.15  # +25 K
        delta_T = T2 - T1

        e1 = e_rev(T1)
        e2 = e_rev(T2)
        
        observed_slope = (e2 - e1) / delta_T
        expected_slope = D_E_REV_DT

        assert abs(observed_slope - expected_slope) < 1e-10, \
            f"Slope should be {expected_slope} V/K, got {observed_slope} V/K"

    def test_typical_range(self):
        """E_rev should be in reasonable range for typical electrolysis temperatures."""
        # Test across typical operating range
        temperatures = [273.15, 298.15, 323.15, 353.15, 373.15]  # 0°C to 100°C
        
        for T in temperatures:
            e = e_rev(T)
            # Should be roughly in range [1.15, 1.25] V
            assert 1.15 <= e <= 1.25, \
                f"E_rev({T} K) = {e} V is outside typical range [1.15, 1.25] V"

    def test_invalid_temperature_low(self):
        """Should raise ValueError for temperature below 200 K."""
        with pytest.raises(ValueError, match="outside the valid range"):
            e_rev(199.0)

    def test_invalid_temperature_high(self):
        """Should raise ValueError for temperature above 400 K."""
        with pytest.raises(ValueError, match="outside the valid range"):
            e_rev(401.0)

    def test_boundary_temperatures(self):
        """Should accept temperatures at range boundaries."""
        # Boundary values should work
        e_min = e_rev(200.0)
        e_max = e_rev(400.0)
        
        assert isinstance(e_min, float)
        assert isinstance(e_max, float)
        assert e_min > e_max  # Still monotonic

    def test_typical_ambient_temperatures(self):
        """Test with typical ambient temperature range from weather data."""
        # From Contracts.md: T_amb ∈ [200, 330] K
        T_cold = 250.0  # -23°C (cold winter)
        T_moderate = 293.15  # 20°C (typical)
        T_warm = 320.0  # 47°C (hot summer)

        e_cold = e_rev(T_cold)
        e_mod = e_rev(T_moderate)
        e_warm = e_rev(T_warm)

        assert e_cold > e_mod > e_warm, "Monotonic decrease across ambient range"
        
        # All should be close to nominal 1.23 V
        for e, label in [(e_cold, "cold"), (e_mod, "moderate"), (e_warm, "warm")]:
            assert 1.20 <= e <= 1.28, f"E_rev for {label} conditions outside expected range"


class TestReversiblePotentialVectorized:
    """Tests for vectorized e_rev_array function."""

    def test_vectorized_operation(self):
        """e_rev_array should handle numpy arrays correctly."""
        T_array = np.array([273.15, 298.15, 323.15, 348.15, 373.15])
        result = e_rev_array(T_array)

        # Should return numpy array of same shape
        assert isinstance(result, np.ndarray)
        assert result.shape == T_array.shape

        # Should match scalar version
        for i, T in enumerate(T_array):
            expected = e_rev(T)
            assert abs(result[i] - expected) < 1e-10, \
                f"Vectorized result at T={T} K differs from scalar version"

    def test_vectorized_monotonicity(self):
        """Vectorized version should preserve monotonicity."""
        T_array = np.linspace(273.15, 373.15, 21)  # 21 points from 0°C to 100°C
        result = e_rev_array(T_array)

        # Check monotonic decrease
        differences = np.diff(result)
        assert np.all(differences < 0), "E_rev should decrease monotonically with T"

    def test_vectorized_invalid_temperatures(self):
        """e_rev_array should raise ValueError for any invalid temperature."""
        T_array = np.array([273.15, 298.15, 450.0])  # One invalid
        
        with pytest.raises(ValueError, match="outside valid range"):
            e_rev_array(T_array)

    def test_vectorized_edge_case_single_element(self):
        """e_rev_array should handle single-element arrays."""
        T_array = np.array([298.15])
        result = e_rev_array(T_array)

        assert result.shape == (1,)
        assert abs(result[0] - E_REV_REF) < 1e-9

    def test_vectorized_large_array(self):
        """e_rev_array should efficiently handle large arrays (8760 hours)."""
        # Typical annual simulation size
        T_array = np.random.uniform(273.15, 323.15, size=8760)
        result = e_rev_array(T_array)

        assert result.shape == (8760,)
        assert np.all((result >= 1.19) & (result <= 1.25))  # All in reasonable range


class TestHeatingValues:
    """Tests for HHV and LHV constants."""

    def test_hhv_value(self):
        """HHV should be 285.83 kJ/mol."""
        assert abs(HHV_H2 - 285.83e3) < 1.0, \
            f"HHV should be 285.83 kJ/mol, got {HHV_H2/1e3:.2f} kJ/mol"

    def test_lhv_value(self):
        """LHV should be 241.82 kJ/mol."""
        assert abs(LHV_H2 - 241.82e3) < 1.0, \
            f"LHV should be 241.82 kJ/mol, got {LHV_H2/1e3:.2f} kJ/mol"

    def test_hhv_greater_than_lhv(self):
        """HHV should be greater than LHV (accounts for water condensation)."""
        assert HHV_H2 > LHV_H2, "HHV must be greater than LHV"

    def test_heating_value_difference(self):
        """Difference between HHV and LHV should be heat of vaporization of water."""
        # The difference is approximately the latent heat of vaporization
        # for one mole of water: ~44 kJ/mol
        difference = (HHV_H2 - LHV_H2) / 1e3  # kJ/mol
        
        # Should be approximately 44 kJ/mol (enthalpy of vaporization at 298 K)
        assert 40 <= difference <= 50, \
            f"HHV - LHV = {difference:.2f} kJ/mol, expected ~44 kJ/mol"

    def test_constants_are_positive(self):
        """Both heating values should be positive."""
        assert HHV_H2 > 0, "HHV must be positive"
        assert LHV_H2 > 0, "LHV must be positive"

    def test_constants_are_float(self):
        """Heating values should be float type."""
        assert isinstance(HHV_H2, (int, float))
        assert isinstance(LHV_H2, (int, float))


class TestContractsCompliance:
    """Tests ensuring compliance with Contracts.md specifications."""

    def test_contract_reference_value(self):
        """Contract: E_rev ≈ 1.229 V @ 298 K."""
        e = e_rev(298.15)
        assert abs(e - 1.229) < 0.001, \
            "Contract violation: E_rev(298.15 K) should be 1.229 V ± 1 mV"

    def test_contract_derivative_sign(self):
        """Contract: dE_rev/dT < 0 (decreases with temperature)."""
        T1 = 290.0
        T2 = 310.0
        
        e1 = e_rev(T1)
        e2 = e_rev(T2)
        
        derivative = (e2 - e1) / (T2 - T1)
        assert derivative < 0, "Contract violation: dE_rev/dT must be negative"

    def test_contract_hhv_value(self):
        """Contract: HHV = 285.83 kJ/mol."""
        expected = 285.83e3  # J/mol
        assert abs(HHV_H2 - expected) < 100, \
            f"Contract violation: HHV should be 285.83 kJ/mol"

    def test_contract_lhv_value(self):
        """Contract: LHV = 241.82 kJ/mol."""
        expected = 241.82e3  # J/mol
        assert abs(LHV_H2 - expected) < 100, \
            f"Contract violation: LHV should be 241.82 kJ/mol"

    def test_contract_temperature_input_kelvin(self):
        """Contract: Temperature input in Kelvin."""
        # Function should work with Kelvin values
        T_kelvin = 298.15
        e = e_rev(T_kelvin)
        
        # Should give reasonable voltage
        assert 1.2 <= e <= 1.3
        
        # Using Celsius directly should give unreasonable result or error
        # (this is a defensive check that we're not accidentally accepting °C)
        T_celsius = 25.0  # Would be 25 K if interpreted as Kelvin
        with pytest.raises(ValueError):
            e_rev(T_celsius)  # Should fail because 25 K is below 200 K limit


class TestNumericalProperties:
    """Tests for numerical stability and precision."""

    def test_float_precision(self):
        """Results should have sufficient precision for voltage calculations."""
        T = 298.15
        e1 = e_rev(T)
        e2 = e_rev(T)
        
        # Should be exactly reproducible
        assert e1 == e2, "Calculation should be deterministic"

    def test_small_temperature_differences(self):
        """Should handle small temperature steps correctly (solver refinement)."""
        T_base = 298.15
        delta_T = 0.01  # 10 mK step
        
        e1 = e_rev(T_base)
        e2 = e_rev(T_base + delta_T)
        
        # Difference should be proportional to slope
        expected_diff = D_E_REV_DT * delta_T
        actual_diff = e2 - e1
        
        assert abs(actual_diff - expected_diff) < 1e-12, \
            "Should maintain precision for small temperature steps"

    def test_consistency_across_range(self):
        """Linear model should be consistent across full temperature range."""
        temperatures = np.linspace(200.0, 400.0, 201)
        results = e_rev_array(temperatures)
        
        # Check that differences between consecutive points follow slope
        dT = temperatures[1] - temperatures[0]
        expected_step = D_E_REV_DT * dT
        
        actual_steps = np.diff(results)
        
        # All steps should be equal (linear model)
        assert np.allclose(actual_steps, expected_step, rtol=1e-10), \
            "Linear model should produce uniform steps"
