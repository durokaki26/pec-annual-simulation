"""
Unit tests for Butler-Volmer electrochemical kinetics.

Test Coverage
-------------
1. Parameter validation
2. Arrhenius temperature dependence
3. Butler-Volmer current calculation
4. Overpotential inversion (η from j)
5. HER and OER specific functions
6. Vectorized operations
7. Back-solve from Tafel parameters
8. Edge cases and numerical stability
9. Contracts compliance
"""

import pytest
import numpy as np
from simulation.kinetics import (
    eta_her,
    eta_oer,
    eta_her_array,
    eta_oer_array,
    ButlerVolmerParams,
    backsolve_i0_from_tafel,
)
from simulation.kinetics.butler_volmer import (
    calc_i0_arrhenius,
    butler_volmer_current,
    eta_from_j_bv,
    T_REF_DEFAULT,
    J_MIN,
)

# Legacy tests below use n_e=2/4 (HER/OER total-electron convention), which now
# triggers a UserWarning in favor of n_e=1 (IUPAC single-electron RDS). The
# behavior still works; silence the noise here. The dedicated
# test_legacy_convention_warns test explicitly verifies the warning fires.
pytestmark = pytest.mark.filterwarnings(
    "ignore:n_e=.*total-electron convention:UserWarning"
)


class TestButlerVolmerParams:
    """Tests for parameter dataclass and validation."""

    def test_valid_params_her(self):
        """Should accept valid HER parameters."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        assert params.i0_ref == 1e-6
        assert params.Ea == 0.1
        assert params.n_e == 2

    def test_valid_params_oer(self):
        """Should accept valid OER parameters."""
        params = ButlerVolmerParams(
            i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4
        )
        assert params.n_e == 4

    def test_invalid_i0_negative(self):
        """Should reject negative i0_ref."""
        with pytest.raises(ValueError, match="i0_ref must be positive"):
            ButlerVolmerParams(i0_ref=-1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2)

    def test_invalid_ea_negative(self):
        """Should reject negative Ea."""
        with pytest.raises(ValueError, match="Ea must be non-negative"):
            ButlerVolmerParams(i0_ref=1e-6, Ea=-0.1, alpha_a=0.5, alpha_c=0.5, n_e=2)

    def test_invalid_alpha_a_range(self):
        """Should reject alpha_a outside [0, 5]."""
        with pytest.raises(ValueError, match="alpha_a must be in"):
            ButlerVolmerParams(i0_ref=1e-6, Ea=0.1, alpha_a=5.5, alpha_c=0.5, n_e=1)

    def test_invalid_alpha_c_range(self):
        """Should reject alpha_c outside [0, 5]."""
        with pytest.raises(ValueError, match="alpha_c must be in"):
            ButlerVolmerParams(i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=-0.1, n_e=1)

    def test_invalid_n_e(self):
        """Should reject n_e other than 1, 2, or 4."""
        with pytest.raises(ValueError, match="n_e must be 1, 2, or 4"):
            ButlerVolmerParams(i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=3)

    def test_haussener_convention_her(self):
        """IUPAC single-electron RDS convention (n_e=1) is accepted without warning."""
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("error")
            params = ButlerVolmerParams(
                i0_ref=1e-3, Ea=0.299, alpha_a=1.0, alpha_c=1.0, n_e=1
            )
        assert params.n_e == 1
        assert params.alpha_a == 1.0

    def test_haussener_convention_oer(self):
        """Asymmetric alpha (Haussener OER) in n_e=1 convention."""
        import warnings as _w
        with _w.catch_warnings():
            _w.simplefilter("error")
            params = ButlerVolmerParams(
                i0_ref=1.88e-11, Ea=0.504, alpha_a=1.7, alpha_c=0.1, n_e=1
            )
        assert params.alpha_a == 1.7
        assert params.alpha_c == 0.1

    def test_legacy_convention_warns(self):
        """n_e=2 or 4 is still accepted but triggers a UserWarning."""
        with pytest.warns(UserWarning, match="IUPAC"):
            ButlerVolmerParams(
                i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
            )

    def test_asymmetric_alpha(self):
        """Should accept asymmetric charge transfer coefficients."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.3, alpha_c=0.7, n_e=2
        )
        assert params.alpha_a == 0.3
        assert params.alpha_c == 0.7

    def test_default_t_ref(self):
        """Should use default T_ref = 298.15 K."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        assert params.T_ref == T_REF_DEFAULT


class TestArrheniusTemperatureDependence:
    """Tests for i₀(T) Arrhenius behavior."""

    def test_i0_at_reference_temperature(self):
        """i₀(T_ref) should equal i₀_ref."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        i0 = calc_i0_arrhenius(T_REF_DEFAULT, params)
        assert abs(i0 - params.i0_ref) < 1e-15

    def test_i0_increases_with_temperature(self):
        """i₀ should increase with temperature (faster kinetics)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        i0_cold = calc_i0_arrhenius(273.15, params)
        i0_ref = calc_i0_arrhenius(298.15, params)
        i0_hot = calc_i0_arrhenius(323.15, params)

        assert i0_cold < i0_ref < i0_hot

    def test_i0_arrhenius_zero_activation_energy(self):
        """With Ea=0, i₀ should be constant with temperature."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.0, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        i0_1 = calc_i0_arrhenius(273.15, params)
        i0_2 = calc_i0_arrhenius(323.15, params)

        assert abs(i0_1 - params.i0_ref) < 1e-15
        assert abs(i0_2 - params.i0_ref) < 1e-15

    def test_i0_typical_activation_energy(self):
        """Test i₀ ratio for typical Ea = 0.1 eV over 50 K range."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        T1 = 298.15
        T2 = 348.15  # +50 K

        i0_1 = calc_i0_arrhenius(T1, params)
        i0_2 = calc_i0_arrhenius(T2, params)

        # Ratio should be exp(Ea/R * (1/T1 - 1/T2))
        # For Ea=0.1 eV, ΔT=50K: ratio ≈ 1.7-2.0
        ratio = i0_2 / i0_1
        assert 1.5 < ratio < 2.5


class TestButlerVolmerCurrent:
    """Tests for forward Butler-Volmer: j(η)."""

    def test_zero_overpotential_zero_current(self):
        """At η=0, j should be zero (equilibrium)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        j = butler_volmer_current(0.0, 298.15, params)
        assert abs(j) < 1e-15

    def test_positive_overpotential_positive_current(self):
        """Positive η (anodic) should give positive j."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        j = butler_volmer_current(0.2, 298.15, params)
        assert j > 0

    def test_negative_overpotential_negative_current(self):
        """Negative η (cathodic) should give negative j."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        j = butler_volmer_current(-0.2, 298.15, params)
        assert j < 0

    def test_current_magnitude_increases_with_overpotential(self):
        """|j| should increase monotonically with |η|."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta_values = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
        j_values = np.array(
            [butler_volmer_current(eta, 298.15, params) for eta in eta_values]
        )

        # Should be strictly increasing
        assert np.all(np.diff(j_values) > 0)

    def test_symmetric_alpha_symmetric_response(self):
        """With α_a = α_c, response should be symmetric around η=0."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta_test = 0.2
        j_positive = butler_volmer_current(eta_test, 298.15, params)
        j_negative = butler_volmer_current(-eta_test, 298.15, params)

        # Should be opposite sign, equal magnitude
        assert abs(j_positive + j_negative) < abs(j_positive) * 1e-10


class TestOverpotentialInversion:
    """Tests for inverse Butler-Volmer: η(j)."""

    def test_inversion_small_current(self):
        """Should return η≈0 for very small current."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        eta = eta_from_j_bv(1e-15, 298.15, params)
        assert abs(eta) < 1e-6

    def test_inversion_round_trip_anodic(self):
        """Forward then inverse should return original η (anodic)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta_original = 0.3
        j = butler_volmer_current(eta_original, 298.15, params)
        eta_recovered = eta_from_j_bv(j, 298.15, params)

        assert abs(eta_recovered - eta_original) < 1e-6

    def test_inversion_round_trip_cathodic(self):
        """Forward then inverse should return original η (cathodic)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta_original = -0.3
        j = butler_volmer_current(eta_original, 298.15, params)
        eta_recovered = eta_from_j_bv(j, 298.15, params)

        assert abs(eta_recovered - eta_original) < 1e-6

    def test_inversion_invalid_temperature_low(self):
        """Should raise error for T < 200 K."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        with pytest.raises(ValueError, match="outside valid range"):
            eta_from_j_bv(0.01, 150.0, params)

    def test_inversion_invalid_temperature_high(self):
        """Should raise error for T > 400 K."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        with pytest.raises(ValueError, match="outside valid range"):
            eta_from_j_bv(0.01, 450.0, params)


class TestHERFunction:
    """Tests for HER-specific overpotential function."""

    def test_her_basic_functionality(self):
        """Should calculate HER overpotential for typical conditions."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        eta = eta_her(0.01, 298.15, params)  # 10 mA/cm²

        # Should be positive and reasonable
        assert 0.1 < eta < 0.5

    def test_her_increases_with_current(self):
        """HER overpotential should increase with current density."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta_1 = eta_her(0.001, 298.15, params)
        eta_10 = eta_her(0.01, 298.15, params)
        eta_100 = eta_her(0.1, 298.15, params)

        assert eta_1 < eta_10 < eta_100

    def test_her_decreases_with_temperature(self):
        """HER overpotential should decrease with temperature at high enough Ea."""
        # Note: With low Ea, the RT term can dominate and η can increase slightly with T
        # Use higher Ea to see clear decrease
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.3, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta_cold = eta_her(0.01, 273.15, params)
        eta_ref = eta_her(0.01, 298.15, params)
        eta_hot = eta_her(0.01, 323.15, params)

        assert eta_cold > eta_ref > eta_hot

    def test_her_rejects_negative_current(self):
        """Should raise error for negative current."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        with pytest.raises(ValueError, match="must be positive"):
            eta_her(-0.01, 298.15, params)

    def test_her_very_active_catalyst(self):
        """High i₀ (Pt-like) should give low overpotential."""
        params_pt = ButlerVolmerParams(
            i0_ref=1e-3, Ea=0.05, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        eta = eta_her(0.01, 298.15, params_pt)

        # Pt is very active: η should be small
        assert eta < 0.1

    def test_her_poor_catalyst(self):
        """Low i₀ should give high overpotential."""
        params_poor = ButlerVolmerParams(
            i0_ref=1e-9, Ea=0.3, alpha_a=0.5, alpha_c=0.5, n_e=2
        )
        eta = eta_her(0.01, 298.15, params_poor)

        # Poor catalyst: η should be large
        assert eta > 0.3


class TestOERFunction:
    """Tests for OER-specific overpotential function."""

    def test_oer_basic_functionality(self):
        """Should calculate OER overpotential for typical conditions."""
        params = ButlerVolmerParams(
            i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4
        )
        eta = eta_oer(0.01, 298.15, params)

        # OER is sluggish: η typically > 0.15 V for 10 mA/cm²
        assert 0.15 < eta < 0.6

    def test_oer_increases_with_current(self):
        """OER overpotential should increase with current density."""
        params = ButlerVolmerParams(
            i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4
        )

        eta_1 = eta_oer(0.001, 298.15, params)
        eta_10 = eta_oer(0.01, 298.15, params)
        eta_100 = eta_oer(0.1, 298.15, params)

        assert eta_1 < eta_10 < eta_100

    def test_oer_rejects_negative_current(self):
        """Should raise error for negative current."""
        params = ButlerVolmerParams(
            i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4
        )
        with pytest.raises(ValueError, match="must be positive"):
            eta_oer(-0.01, 298.15, params)


class TestVectorizedOperations:
    """Tests for array-based calculations."""

    def test_her_array_basic(self):
        """Should handle arrays of j and T."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        j_array = np.array([0.001, 0.01, 0.1])
        T_array = np.array([273.15, 298.15, 323.15])

        eta_array = eta_her_array(j_array, T_array, params)

        assert eta_array.shape == (3,)
        assert np.all(eta_array > 0)

    def test_her_array_matches_scalar(self):
        """Vectorized version should match scalar results."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        j_array = np.array([0.001, 0.01, 0.1])
        T_array = np.array([298.15, 298.15, 298.15])

        eta_array = eta_her_array(j_array, T_array, params)
        eta_scalar = np.array([eta_her(j, T, params) for j, T in zip(j_array, T_array)])

        np.testing.assert_allclose(eta_array, eta_scalar, rtol=1e-10)

    def test_oer_array_basic(self):
        """Should handle arrays for OER."""
        params = ButlerVolmerParams(
            i0_ref=1e-9, Ea=0.2, alpha_a=0.5, alpha_c=0.5, n_e=4
        )

        j_array = np.array([0.001, 0.01, 0.1])
        T_array = np.array([273.15, 298.15, 323.15])

        eta_array = eta_oer_array(j_array, T_array, params)

        assert eta_array.shape == (3,)
        assert np.all(eta_array > 0)

    def test_array_shape_mismatch(self):
        """Should raise error for mismatched array shapes."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        j_array = np.array([0.01, 0.02])
        T_array = np.array([298.15, 298.15, 298.15])

        with pytest.raises(ValueError, match="Shape mismatch"):
            eta_her_array(j_array, T_array, params)

    def test_array_annual_simulation_size(self):
        """Should efficiently handle 8760 hours (annual simulation)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        # Typical annual simulation
        j_array = np.random.uniform(0.001, 0.05, size=8760)
        T_array = np.random.uniform(273.15, 323.15, size=8760)

        eta_array = eta_her_array(j_array, T_array, params)

        assert eta_array.shape == (8760,)
        assert np.all(eta_array >= 0)
        assert np.all(eta_array < 1.0)  # Reasonable range


class TestBacksolveTafel:
    """Tests for back-solving i₀ from literature Tafel parameters."""

    def test_backsolve_typical_pt_her(self):
        """Typical Pt HER: η₁₀=30 mV, b=30 mV/dec → i₀≈1 mA/cm²."""
        i0 = backsolve_i0_from_tafel(eta_10=0.030, b=0.030, n_e=2)
        assert 5e-4 < i0 < 2e-3  # Around 1 mA/cm²

    def test_backsolve_typical_nife_oer(self):
        """Typical NiFe OER: η₁₀=300 mV, b=40 mV/dec."""
        i0 = backsolve_i0_from_tafel(eta_10=0.300, b=0.040, n_e=4)
        assert 1e-10 < i0 < 1e-8  # Very low exchange current

    def test_backsolve_round_trip(self):
        """Back-solved i₀ should reproduce η₁₀ in Tafel equation."""
        eta_10_target = 0.250  # 250 mV
        b_tafel = 0.040  # 40 mV/dec
        j_10 = 0.01  # 10 mA/cm²

        i0 = backsolve_i0_from_tafel(eta_10=eta_10_target, b=b_tafel, n_e=2)

        # Verify: η₁₀ = b · log₁₀(j₁₀ / i₀)
        eta_check = b_tafel * np.log10(j_10 / i0)

        assert abs(eta_check - eta_10_target) < 1e-9

    def test_backsolve_with_mv_input(self):
        """Should work when user forgets to convert mV to V (common error check)."""
        # Typical values in mV
        eta_10_mV = 30.0  # mV
        b_mV = 30.0  # mV/dec

        # Convert to V for function
        i0 = backsolve_i0_from_tafel(eta_10=eta_10_mV / 1000, b=b_mV / 1000, n_e=2)

        assert i0 > 0
        assert 1e-4 < i0 < 1e-2


class TestContractsCompliance:
    """Tests ensuring compliance with Contracts.md."""

    def test_contract_overpotential_always_positive(self):
        """Contract: η ≥ 0 for j > 0."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        j_values = np.logspace(-4, -1, 20)  # 0.1 to 100 mA/cm²

        for j in j_values:
            eta = eta_her(j, 298.15, params)
            assert eta >= 0, f"Overpotential should be ≥ 0, got {eta} for j={j}"

    def test_contract_eta_increases_with_j(self):
        """Contract: η is monotonically increasing with j."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        j_values = np.logspace(-4, -1, 20)
        eta_values = np.array([eta_her(j, 298.15, params) for j in j_values])

        # Should be strictly increasing
        assert np.all(np.diff(eta_values) > 0)

    def test_contract_eta_decreases_with_T(self):
        """Contract: η decreases with T when Ea is high enough."""
        # Note: With low Ea (0.1 eV), the BV equation's RT term can dominate
        # Use higher Ea to demonstrate temperature effect
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.4, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        T_values = np.linspace(273.15, 373.15, 11)
        eta_values = np.array([eta_her(0.01, T, params) for T in T_values])

        # Should be strictly decreasing
        assert np.all(np.diff(eta_values) < 0)

    def test_contract_input_units(self):
        """Contract: j in A/cm², T in K, η in V."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        # j = 10 mA/cm² = 0.01 A/cm²
        j = 0.01
        # T = 25°C = 298.15 K
        T = 298.15

        eta = eta_her(j, T, params)

        # η should be in V (reasonable range: 0.1 to 0.5 V)
        assert 0.05 < eta < 0.6, "Overpotential should be in Volts"


class TestNumericalStability:
    """Tests for numerical edge cases and stability."""

    def test_very_small_current(self):
        """Should handle j → 0 gracefully."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta = eta_her(J_MIN / 10, 298.15, params)
        assert abs(eta) < 0.01  # Near equilibrium

    def test_very_large_current(self):
        """Should handle large j (e.g., 1 A/cm²)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta = eta_her(1.0, 298.15, params)
        assert 0.3 < eta < 0.8  # Large but finite (BV gives lower η than Tafel at very high j)

    def test_extreme_temperature_cold(self):
        """Should handle cold temperatures (200 K)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta = eta_her(0.01, 200.0, params)
        assert eta > 0

    def test_extreme_temperature_hot(self):
        """Should handle hot temperatures (400 K)."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        eta = eta_her(0.01, 400.0, params)
        assert eta > 0

    def test_consistency_across_implementations(self):
        """Scalar and array versions should be consistent."""
        params = ButlerVolmerParams(
            i0_ref=1e-6, Ea=0.1, alpha_a=0.5, alpha_c=0.5, n_e=2
        )

        j_test = 0.025
        T_test = 310.0

        eta_scalar = eta_her(j_test, T_test, params)
        eta_array = eta_her_array(np.array([j_test]), np.array([T_test]), params)[0]

        assert abs(eta_scalar - eta_array) < 1e-12
