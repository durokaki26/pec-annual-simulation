"""
Unit tests for ohmic resistance module.

Test Coverage
-------------
1. Parameter validation
2. Areal resistance temperature dependence (linear conductivity correction)
3. Ohmic voltage drop calculation
4. Edge cases and numerical stability
5. Contracts compliance
"""

import pytest
import numpy as np
from simulation.ohmic import delta_v_ohm, OhmicParams
from simulation.ohmic.resistance import calc_r_areal, T_REF_DEFAULT


class TestOhmicParams:
    """Tests for parameter dataclass and validation."""

    def test_valid_params_basic(self):
        """Should accept valid parameters."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
        assert params.R_areal_ref == 1.0
        assert params.alpha == 0.01
        assert params.T_ref == T_REF_DEFAULT

    def test_valid_params_custom_tref(self):
        """Should accept custom reference temperature."""
        params = OhmicParams(R_areal_ref=0.5, T_ref=323.15, alpha=0.015)
        assert params.T_ref == 323.15

    def test_invalid_r_areal_negative(self):
        """Should reject negative R_areal_ref."""
        with pytest.raises(ValueError, match="R_areal_ref must be non-negative"):
            OhmicParams(R_areal_ref=-0.5, alpha=0.01)

    def test_invalid_alpha_negative(self):
        """Should reject negative alpha."""
        with pytest.raises(ValueError, match="alpha must be non-negative"):
            OhmicParams(R_areal_ref=1.0, alpha=-0.005)

    def test_invalid_alpha_too_large(self):
        """Should warn about unusually large alpha."""
        with pytest.raises(ValueError, match="unusually high"):
            OhmicParams(R_areal_ref=1.0, alpha=0.06)

    def test_zero_resistance(self):
        """Should accept zero resistance (ideal case)."""
        params = OhmicParams(R_areal_ref=0.0, alpha=0.0)
        assert params.R_areal_ref == 0.0

    def test_zero_alpha(self):
        """Should accept alpha=0 (temperature-independent)."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.0)
        assert params.alpha == 0.0

    def test_typical_electrolyte_values(self):
        """Should accept typical electrolyte parameters."""
        # KOH electrolyte
        params_koh = OhmicParams(R_areal_ref=0.5, alpha=0.015)
        assert 0.1 <= params_koh.R_areal_ref <= 2.0

        # Membrane
        params_mem = OhmicParams(R_areal_ref=0.3, alpha=0.008)
        assert 0.1 <= params_mem.R_areal_ref <= 1.0


class TestArealResistanceCalculation:
    """Tests for R_areal(T) calculation."""

    def test_r_areal_at_reference_temperature(self):
        """R_areal(T_ref) should equal R_areal_ref."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
        r = calc_r_areal(T_REF_DEFAULT, params)
        assert abs(r - params.R_areal_ref) < 1e-15

    def test_r_areal_decreases_with_temperature(self):
        """With α > 0, R should decrease as T increases."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)

        r_cold = calc_r_areal(273.15, params)
        r_ref = calc_r_areal(298.15, params)
        r_hot = calc_r_areal(323.15, params)

        assert r_cold > r_ref > r_hot

    def test_r_areal_temperature_independent_alpha_zero(self):
        """With α = 0, R should be constant."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.0)

        r_1 = calc_r_areal(273.15, params)
        r_2 = calc_r_areal(323.15, params)

        assert abs(r_1 - params.R_areal_ref) < 1e-15
        assert abs(r_2 - params.R_areal_ref) < 1e-15

    def test_r_areal_linear_conductivity_scaling(self):
        """Should follow R = R_ref / (1 + α·(T - T_ref))."""
        params = OhmicParams(R_areal_ref=1.0, T_ref=298.15, alpha=0.01)

        # At T_ref + 25 K: R = 1.0 / (1 + 0.01*25) = 1.0 / 1.25 = 0.8
        r = calc_r_areal(323.15, params)
        assert abs(r - 0.8) < 1e-10

        # At T_ref - 25 K: R = 1.0 / (1 + 0.01*(-25)) = 1.0 / 0.75 = 1.333...
        r_cold = calc_r_areal(273.15, params)
        assert abs(r_cold - 1.0 / 0.75) < 1e-10

    def test_r_areal_invalid_temperature_low(self):
        """Should raise error for T < 200 K."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
        with pytest.raises(ValueError, match="outside valid range"):
            calc_r_areal(150.0, params)

    def test_r_areal_invalid_temperature_high(self):
        """Should raise error for T > 400 K."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
        with pytest.raises(ValueError, match="outside valid range"):
            calc_r_areal(450.0, params)

    def test_r_areal_unphysical_denominator(self):
        """Should raise error if denominator ≤ 0 (unphysical)."""
        # alpha=0.05, T_ref=298.15, T=200 → 1 + 0.05*(200-298.15) = 1 - 4.9075 < 0
        params = OhmicParams(R_areal_ref=1.0, T_ref=298.15, alpha=0.05)
        with pytest.raises(ValueError, match="Unphysical denominator"):
            calc_r_areal(200.0, params)


class TestOhmicVoltageDrop:
    """Tests for ΔV_ohm calculation."""

    def test_delta_v_basic(self):
        """Should calculate ΔV = j · R correctly."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.0)  # Constant R
        j = 0.01  # 10 mA/cm²
        T = 298.15

        dv = delta_v_ohm(j, T, params)

        expected = j * params.R_areal_ref
        assert abs(dv - expected) < 1e-15

    def test_delta_v_proportional_to_current(self):
        """ΔV should be linearly proportional to j."""
        params = OhmicParams(R_areal_ref=0.5, alpha=0.0)
        T = 298.15

        dv_1 = delta_v_ohm(0.01, T, params)
        dv_2 = delta_v_ohm(0.02, T, params)
        dv_3 = delta_v_ohm(0.05, T, params)

        # Should be exactly linear
        assert abs(dv_2 / dv_1 - 2.0) < 1e-10
        assert abs(dv_3 / dv_1 - 5.0) < 1e-10

    def test_delta_v_zero_current(self):
        """ΔV should be zero for j = 0."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
        dv = delta_v_ohm(0.0, 298.15, params)
        assert dv == 0.0

    def test_delta_v_zero_resistance(self):
        """ΔV should be zero for R = 0 (ideal case)."""
        params = OhmicParams(R_areal_ref=0.0, alpha=0.0)
        dv = delta_v_ohm(0.05, 298.15, params)
        assert dv == 0.0

    def test_delta_v_decreases_with_temperature(self):
        """With α > 0, ΔV should decrease as T increases (R decreases)."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.015)
        j = 0.02

        dv_cold = delta_v_ohm(j, 273.15, params)
        dv_ref = delta_v_ohm(j, 298.15, params)
        dv_hot = delta_v_ohm(j, 323.15, params)

        assert dv_cold > dv_ref > dv_hot

    def test_delta_v_rejects_negative_current(self):
        """Should raise error for negative current."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
        with pytest.raises(ValueError, match="must be non-negative"):
            delta_v_ohm(-0.01, 298.15, params)

    def test_delta_v_typical_values(self):
        """Should give reasonable voltage drops for typical conditions."""
        # Typical: 0.5 Ω·cm², 10 mA/cm² at T_ref → 5 mV
        params = OhmicParams(R_areal_ref=0.5, alpha=0.01)
        dv = delta_v_ohm(0.01, 298.15, params)

        assert 0.004 <= dv <= 0.006  # ~5 mV

        # Higher current: 100 mA/cm² → 50 mV
        dv_high = delta_v_ohm(0.1, 298.15, params)
        assert 0.04 <= dv_high <= 0.06  # ~50 mV


class TestContractsCompliance:
    """Tests ensuring compliance with Contracts.md."""

    def test_contract_input_units(self):
        """Contract: j in A/cm², T in K, ΔV in V."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)

        j = 0.01  # A/cm²
        T = 298.15  # K

        dv = delta_v_ohm(j, T, params)

        # Should be in Volts (reasonable: 0-0.1 V for typical j)
        assert isinstance(dv, float)
        assert 0.0 <= dv <= 0.1

    def test_contract_formula_r_areal(self):
        """Contract: R_areal(T) = R_areal_ref / (1 + α·(T - T_ref))."""
        params = OhmicParams(R_areal_ref=2.0, T_ref=300.0, alpha=0.015)
        T = 350.0

        r = calc_r_areal(T, params)

        # Manual calculation
        expected = 2.0 / (1.0 + 0.015 * (350.0 - 300.0))

        assert abs(r - expected) < 1e-15

    def test_contract_formula_delta_v(self):
        """Contract: ΔV_ohm = j · R_areal(T)."""
        params = OhmicParams(R_areal_ref=1.0, T_ref=298.15, alpha=0.01)
        j = 0.025
        T = 310.0

        dv = delta_v_ohm(j, T, params)

        # Manual calculation
        r = params.R_areal_ref / (1.0 + params.alpha * (T - params.T_ref))
        expected = j * r

        assert abs(dv - expected) < 1e-15

    def test_contract_always_positive(self):
        """Contract: ΔV_ohm ≥ 0 for j ≥ 0."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)

        j_values = np.linspace(0, 0.1, 50)
        T = 298.15

        for j in j_values:
            dv = delta_v_ohm(j, T, params)
            assert dv >= 0, f"ΔV should be ≥ 0, got {dv} for j={j}"

    def test_contract_linear_with_current(self):
        """Contract: ΔV is linear in j (Ohm's law)."""
        params = OhmicParams(R_areal_ref=0.8, alpha=0.005)
        T = 298.15

        j_values = np.array([0.01, 0.02, 0.05, 0.1])
        dv_values = np.array([delta_v_ohm(j, T, params) for j in j_values])

        # Check linearity: dV/dj should be constant
        slopes = dv_values / j_values
        assert np.allclose(slopes, slopes[0], rtol=1e-10)


class TestNumericalStability:
    """Tests for edge cases and numerical stability."""

    def test_very_small_current(self):
        """Should handle very small current (μA range)."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)
        dv = delta_v_ohm(1e-6, 298.15, params)  # 1 μA/cm²

        assert dv >= 0
        assert dv < 1e-5  # Should be very small

    def test_very_large_current(self):
        """Should handle large current (A range)."""
        params = OhmicParams(R_areal_ref=0.5, alpha=0.01)
        dv = delta_v_ohm(1.0, 298.15, params)  # 1 A/cm²

        assert 0.4 <= dv <= 0.6  # ~0.5 V

    def test_extreme_resistance_low(self):
        """Should handle very low resistance (ideal case)."""
        params = OhmicParams(R_areal_ref=1e-6, alpha=0.0)
        dv = delta_v_ohm(0.1, 298.15, params)

        assert dv < 1e-5  # Negligible loss

    def test_extreme_resistance_high(self):
        """Should handle high resistance (poor cell)."""
        params = OhmicParams(R_areal_ref=5.0, alpha=0.0)
        dv = delta_v_ohm(0.01, 298.15, params)

        assert 0.04 <= dv <= 0.06  # ~50 mV for 10 mA/cm²

    def test_temperature_boundaries(self):
        """Should work at temperature range boundaries."""
        params = OhmicParams(R_areal_ref=1.0, alpha=0.01)

        dv_min = delta_v_ohm(0.01, 200.0, params)
        dv_max = delta_v_ohm(0.01, 400.0, params)

        assert dv_min > 0
        assert dv_max > 0
        assert dv_min > dv_max  # Higher T → lower R

    def test_high_alpha_near_denominator_limit(self):
        """Test edge case where denominator approaches zero."""
        # alpha=0.04, T_ref=298.15, T=273.15 → 1 + 0.04*(-25) = 0.0
        # This should raise because denominator = 0
        params = OhmicParams(R_areal_ref=1.0, T_ref=298.15, alpha=0.04)
        with pytest.raises(ValueError, match="Unphysical denominator"):
            calc_r_areal(273.15, params)
