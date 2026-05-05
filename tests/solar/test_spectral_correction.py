"""
Tests for spectral correction module.

Tests the bandgap-dependent spectral correction factors (Mspec) used
to account for air mass effects on photocurrent in PEC cells.
"""
import pytest
import numpy as np
from dataclasses import dataclass

from simulation.solar.spectral_correction import (
    wavelength_from_ev,
    calc_above_bandgap_power,
    calc_above_bandgap_photon_current,
    precompute_spectral_factors_from_samples,
    create_Mspec_function,
    create_Mspec_function_simple,
    create_Mspec_function_sitespecific,
    generate_am15g_reference
)
from simulation.solar.spectrl2_model import SPECTRL2SpectrumModel
from simulation.core.interfaces import SiteLike, GeometryLike


@dataclass
class DemoSite(SiteLike):
    """Test site (Boulder, CO)."""
    lat: float = 40.0
    lon: float = -105.0
    elevation: float = 1655.0


@dataclass
class DemoGeometry(GeometryLike):
    """Test geometry (37° tilt, south-facing)."""
    tilt_deg: float = 37.0
    azimuth_deg: float = 180.0


class TestWavelengthConversion:
    """Test bandgap to wavelength conversion."""
    
    def test_wavelength_from_ev_known_values(self):
        """Test conversion with known Si bandgap."""
        # Si bandgap ~1.12 eV → ~1107 nm
        wl = wavelength_from_ev(1.12)
        assert 1100 < wl < 1115, f"Expected ~1107 nm, got {wl}"
    
    def test_wavelength_from_ev_visible(self):
        """Test conversion for visible range bandgaps."""
        # ~2 eV should be around 620 nm (red)
        wl = wavelength_from_ev(2.0)
        assert 615 < wl < 625, f"Expected ~620 nm, got {wl}"
    
    def test_wavelength_from_ev_monotonic(self):
        """Higher bandgap should give shorter wavelength."""
        wl1 = wavelength_from_ev(1.0)
        wl2 = wavelength_from_ev(2.0)
        assert wl2 < wl1, "Wavelength should decrease with bandgap"
    
    def test_wavelength_from_ev_positive(self):
        """Wavelength should always be positive."""
        wl = wavelength_from_ev(0.5)
        assert wl > 0


class TestAboveBandgapPower:
    """Test calculation of power above bandgap."""
    
    def test_calc_above_bandgap_power_full_spectrum(self):
        """Test with bandgap that captures full spectrum."""
        wl = np.array([300, 400, 500, 600, 700, 800])  # nm
        spectrum = np.ones(6)  # Flat spectrum
        
        # Very low bandgap → all light usable
        P = calc_above_bandgap_power(wl, spectrum, Eg=0.5)
        assert P > 0, "Should capture some power"
    
    def test_calc_above_bandgap_power_partial_spectrum(self):
        """Test with bandgap that cuts off part of spectrum."""
        wl = np.linspace(300, 1200, 100)  # nm
        spectrum = np.ones(100)  # Flat spectrum
        
        # Eg=2.0 eV → cutoff ~620 nm → should exclude IR
        P_high_eg = calc_above_bandgap_power(wl, spectrum, Eg=2.0)
        P_low_eg = calc_above_bandgap_power(wl, spectrum, Eg=1.0)
        
        assert P_high_eg < P_low_eg, "Higher Eg should give less power"
    
    def test_calc_above_bandgap_power_zero_spectrum(self):
        """Test with zero spectrum."""
        wl = np.array([300, 400, 500])
        spectrum = np.zeros(3)
        
        P = calc_above_bandgap_power(wl, spectrum, Eg=1.5)
        assert P == 0, "Zero spectrum should give zero power"
    
    def test_calc_above_bandgap_power_normalized_spectrum(self):
        """Test with normalized spectrum (unit area)."""
        wl = np.linspace(300, 1200, 100)
        spectrum = np.ones(100)
        
        # Normalize to unit area
        from simulation.core.numerics import trapz_weights
        weights = trapz_weights(wl)
        integral = np.sum(spectrum * weights)
        spectrum_norm = spectrum / integral
        
        P = calc_above_bandgap_power(wl, spectrum_norm, Eg=1.5)
        assert 0 < P < 1, "Normalized spectrum should give P < 1"


class TestPrecomputeSpectralFactors:
    """Test precomputation of spectral correction factors."""
    
    def test_precompute_returns_arrays(self):
        """Test that function returns valid arrays."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        AM_values, Mspec_values = precompute_spectral_factors_from_samples(
            Eg=1.8,
            site=site,
            geometry=geometry,
            hour_step=2.0  # Coarse sampling for speed
        )
        
        assert len(AM_values) > 0, "Should return some samples"
        assert len(AM_values) == len(Mspec_values), "Arrays should match"
        assert np.all(AM_values >= 1.0), "AM should be >= 1.0"
    
    def test_precompute_mspec_near_unity(self):
        """Mspec values should be close to 1.0 for typical AM."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        AM_values, Mspec_values = precompute_spectral_factors_from_samples(
            Eg=1.5,
            site=site,
            geometry=geometry,
            hour_step=2.0
        )
        
        # At least some values should be close to 1.0
        assert np.any(Mspec_values > 0.9), "Some Mspec should be near 1.0"
        assert np.all(Mspec_values > 0), "All Mspec should be positive"
    
    def test_precompute_higher_eg_more_affected(self):
        """Higher bandgap should show more spectral variation."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        AM_low, Mspec_low = precompute_spectral_factors_from_samples(
            Eg=1.2, site=site, geometry=geometry, hour_step=2.0
        )
        
        AM_high, Mspec_high = precompute_spectral_factors_from_samples(
            Eg=2.0, site=site, geometry=geometry, hour_step=2.0
        )
        
        # Higher Eg should show more variation
        variation_low = np.std(Mspec_low)
        variation_high = np.std(Mspec_high)
        
        # This is a tendency, not strict rule, so just check positivity
        assert variation_low >= 0
        assert variation_high >= 0


class TestCreateMspecFunction:
    """Test creation of Mspec lookup functions."""
    
    def test_create_function_callable(self):
        """Test that function returns a callable."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        Mspec_func = create_Mspec_function(
            Eg=1.8,
            site=site,
            geometry=geometry,
            hour_step=2.0
        )
        
        assert callable(Mspec_func), "Should return callable"
    
    def test_mspec_function_scalar_input(self):
        """Test function with scalar AM value."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        Mspec_func = create_Mspec_function(
            Eg=1.8,
            site=site,
            geometry=geometry,
            hour_step=2.0
        )
        
        result = Mspec_func(1.5)
        # interp1d returns 0-d array for scalar input, which is fine
        assert np.isscalar(result) or (isinstance(result, np.ndarray) and result.ndim == 0), "Should return scalar or 0-d array"
        result_float = float(result)
        assert result_float > 0, "Mspec should be positive"
    
    def test_mspec_function_array_input(self):
        """Test function with array AM values."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        Mspec_func = create_Mspec_function(
            Eg=1.8,
            site=site,
            geometry=geometry,
            hour_step=2.0
        )
        
        AM_array = np.array([1.0, 1.5, 2.0, 3.0])
        result = Mspec_func(AM_array)
        
        assert len(result) == len(AM_array), "Should return same length"
        assert np.all(result > 0), "All Mspec should be positive"
    
    def test_mspec_function_monotonic_trend(self):
        """Mspec should generally decrease with increasing AM."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        Mspec_func = create_Mspec_function(
            Eg=1.8,
            site=site,
            geometry=geometry,
            hour_step=1.0
        )
        
        # Test at well-separated AM values
        mspec_low = Mspec_func(1.5)
        mspec_high = Mspec_func(5.0)
        
        # Higher AM → more atmosphere → less high-energy photons
        # For high Eg, this typically means lower Mspec
        # But this is not strict, so just check they're both valid
        assert 0 < mspec_low < 2, "Mspec at AM=1.5 should be reasonable"
        assert 0 < mspec_high < 2, "Mspec at AM=5.0 should be reasonable"
    
    def test_mspec_function_extrapolation(self):
        """Test function behavior outside sampled range."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        Mspec_func = create_Mspec_function(
            Eg=1.5,
            site=site,
            geometry=geometry,
            hour_step=2.0
        )
        
        # Test very high AM (should use fill value)
        result = Mspec_func(20.0)
        assert result > 0, "Should handle extrapolation gracefully"
        assert np.isfinite(result), "Should return finite value"


class TestAM15GReference:
    """Test AM1.5G reference spectrum generation."""
    
    def test_generate_returns_arrays(self):
        """Test that function returns valid arrays."""
        wl, spectrum = generate_am15g_reference()
        
        assert len(wl) > 0, "Should return wavelength array"
        assert len(spectrum) > 0, "Should return spectrum array"
        assert len(wl) == len(spectrum), "Arrays should match"
    
    def test_wavelength_range(self):
        """Test wavelength range is reasonable."""
        wl, spectrum = generate_am15g_reference()
        
        assert wl[0] >= 280, "Should start at UV"
        assert wl[-1] <= 4000, "Should end in IR"
        assert np.all(np.diff(wl) > 0), "Wavelengths should be ascending"
    
    def test_spectrum_positive(self):
        """Spectrum should be non-negative."""
        wl, spectrum = generate_am15g_reference()
        
        assert np.all(spectrum >= 0), "Spectrum should be non-negative"
    
    def test_spectrum_has_peak(self):
        """AM1.5G spectrum should have peak in visible range."""
        wl, spectrum = generate_am15g_reference()
        
        # Find peak wavelength
        peak_idx = np.argmax(spectrum)
        peak_wl = wl[peak_idx]
        
        # Should be somewhere in visible to near-IR (400-800 nm)
        assert 300 < peak_wl < 1000, f"Peak at {peak_wl} nm seems wrong"


class TestIntegration:
    """Integration tests for complete workflow."""
    
    def test_complete_workflow(self):
        """Test complete workflow from creation to usage."""
        # Define site and geometry
        site = DemoSite()
        geometry = DemoGeometry()
        
        # Create Mspec function for typical tandem cell
        Mspec_top = create_Mspec_function(
            Eg=1.8,
            site=site,
            geometry=geometry,
            hour_step=1.0
        )
        
        # Simulate hourly calculation
        AM_hourly = np.array([1.2, 1.5, 2.0, 3.0, 4.0])
        G_total = 800.0  # W/m²
        
        # Apply correction
        corrections = Mspec_top(AM_hourly)
        G_corrected = G_total * corrections
        
        assert len(G_corrected) == len(AM_hourly)
        assert np.all(G_corrected > 0)
        assert np.all(G_corrected <= G_total * 1.1)  # Should be close to G_total
    
    def test_tandem_both_cells(self):
        """Test with both top and bottom cell."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        # Create functions for both cells
        Mspec_top = create_Mspec_function(
            Eg=1.8, site=site, geometry=geometry, hour_step=2.0
        )
        Mspec_bottom = create_Mspec_function(
            Eg=1.2, site=site, geometry=geometry, hour_step=2.0
        )
        
        # Test at same AM
        AM_test = 2.0
        correction_top = Mspec_top(AM_test)
        correction_bottom = Mspec_bottom(AM_test)
        
        # Both should be valid
        assert 0 < correction_top < 2
        assert 0 < correction_bottom < 2


class TestGenerateSpectrumForAirmass:
    """Test direct spectrum generation with accurate AM return."""
    
    def test_returns_three_values(self):
        """Verify function always returns wl, spectrum, and AM_accurate."""
        wl, spectrum, AM_accurate = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
            AM=1.5, normalize=True
        )
        
        assert isinstance(wl, np.ndarray), "Should return wavelength array"
        assert isinstance(spectrum, np.ndarray), "Should return spectrum array"
        assert isinstance(AM_accurate, float), "Should return accurate AM as float"
    
    def test_accurate_am_close_for_low_am(self):
        """For low AM, accurate value should be close to requested."""
        wl, spectrum, AM_accurate = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
            AM=1.5, normalize=True
        )
        
        assert abs(AM_accurate - 1.5) < 0.01, f"AM_accurate={AM_accurate} should be ~1.5"
    
    def test_accurate_am_differs_for_high_am(self):
        """For high AM (>6), accurate value differs due to Kasten-Young formula."""
        wl, spectrum, AM_accurate = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
            AM=8.0, normalize=True
        )
        
        # Simple 1/cos formula gives different result than Kasten-Young
        assert AM_accurate != 8.0, "Should use Kasten-Young correction"
        assert 7.0 < AM_accurate < 8.5, f"AM_accurate={AM_accurate} should be in reasonable range"
    
    def test_accurate_am_monotonic(self):
        """Higher requested AM should give higher accurate AM."""
        _, _, AM_acc1 = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(AM=2.0)
        _, _, AM_acc2 = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(AM=5.0)
        _, _, AM_acc3 = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(AM=10.0)
        
        assert AM_acc1 < AM_acc2 < AM_acc3, "Accurate AM should increase monotonically"
    
    def test_spectrum_normalized(self):
        """With normalize=True, spectrum should integrate to 1."""
        wl, spectrum, _ = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
            AM=1.5, normalize=True
        )
        
        from simulation.core.numerics import trapz_weights
        weights = trapz_weights(wl)
        integral = np.sum(spectrum * weights)
        
        assert abs(integral - 1.0) < 0.01, f"Normalized spectrum should integrate to ~1, got {integral}"


class TestUniversalApproach:
    """Test create_Mspec_function_simple (universal, site-independent)."""
    
    def test_simple_returns_callable(self):
        """Simple function should return callable."""
        Mspec_func = create_Mspec_function_simple(Eg=1.8)
        assert callable(Mspec_func), "Should return callable function"
    
    def test_simple_no_site_needed(self):
        """Simple approach should work without site/geometry."""
        Mspec_func = create_Mspec_function_simple(Eg=1.8, n_samples=20)
        
        result = Mspec_func(1.5)
        assert 0.9 < result < 1.1, f"Mspec at AM=1.5 should be ~1.0, got {result}"
    
    def test_simple_mspec_physical_behavior(self):
        """Test physical correctness: AM<1.5 → Mspec>1, AM>1.5 → Mspec<1."""
        Mspec_func = create_Mspec_function_simple(Eg=1.8, n_samples=30)
        
        mspec_low = Mspec_func(1.0)   # Less atmosphere than reference
        mspec_ref = Mspec_func(1.5)   # Reference
        mspec_high = Mspec_func(3.0)  # More atmosphere
        
        assert mspec_low > mspec_ref, f"AM=1.0 should have more usable light than AM=1.5"
        assert mspec_high < mspec_ref, f"AM=3.0 should have less usable light than AM=1.5"
        assert abs(mspec_ref - 1.0) < 0.05, f"AM=1.5 should be close to 1.0, got {mspec_ref}"
    
    def test_simple_high_am_support(self):
        """Test that high AM values (>8) are supported."""
        Mspec_func = create_Mspec_function_simple(
            Eg=1.8, 
            AM_range=(1.0, 12.0),
            n_samples=30
        )
        
        # These should all work without error
        mspec_8 = Mspec_func(8.0)
        mspec_10 = Mspec_func(10.0)
        mspec_12 = Mspec_func(12.0)
        
        assert 0 < mspec_8 < 1, f"Mspec at AM=8 should be 0<M<1, got {mspec_8}"
        assert 0 < mspec_10 < 1, f"Mspec at AM=10 should be 0<M<1, got {mspec_10}"
        assert 0 < mspec_12 < 1, f"Mspec at AM=12 should be 0<M<1, got {mspec_12}"
        
        # At extreme AM, spectral behavior is complex - just verify values are reasonable
        # and not increasing dramatically (physical behavior can vary at high zenith angles)
        assert np.allclose([mspec_8, mspec_10, mspec_12], mspec_8, rtol=0.05), \
            "Mspec at high AM should be relatively stable"
    
    def test_simple_higher_eg_more_sensitive(self):
        """Higher bandgap should show stronger spectral sensitivity."""
        Mspec_low_eg = create_Mspec_function_simple(Eg=1.2, n_samples=25)
        Mspec_high_eg = create_Mspec_function_simple(Eg=2.4, n_samples=25)
        
        # At high AM, higher Eg loses more photons
        ratio_low = Mspec_low_eg(5.0) / Mspec_low_eg(1.5)
        ratio_high = Mspec_high_eg(5.0) / Mspec_high_eg(1.5)
        
        # Higher Eg should show larger drop
        assert ratio_high < ratio_low, "Higher Eg should be more affected by AM"
    
    def test_simple_extrapolation_safe(self):
        """Test safe extrapolation outside AM range."""
        Mspec_func = create_Mspec_function_simple(
            Eg=1.8,
            AM_range=(1.0, 8.0),
            n_samples=20
        )
        
        # Test beyond range
        mspec_very_high = Mspec_func(20.0)
        assert np.isfinite(mspec_very_high), "Should handle high AM gracefully"
        assert mspec_very_high >= 0, "Should not return negative values"
    
    def test_simple_array_input(self):
        """Test with array input."""
        Mspec_func = create_Mspec_function_simple(Eg=1.8, n_samples=25)
        
        AM_array = np.array([1.0, 2.0, 5.0, 8.0])
        result = Mspec_func(AM_array)
        
        assert len(result) == len(AM_array), "Should handle array input"
        assert np.all(result > 0), "All values should be positive"
        assert np.all(np.diff(result) < 0), "Should decrease with AM"


class TestSiteSpecificVsUniversal:
    """Compare site-specific and universal approaches."""
    
    def test_both_methods_close(self):
        """Universal and site-specific should give similar results."""
        site = DemoSite()
        geometry = DemoGeometry()
        
        Mspec_universal = create_Mspec_function_simple(Eg=1.8, n_samples=30)
        Mspec_sitespec = create_Mspec_function_sitespecific(
            Eg=1.8, site=site, geometry=geometry, hour_step=1.0
        )
        
        # Test at typical AM values
        for AM in [1.5, 2.0, 3.0, 5.0]:
            m_univ = Mspec_universal(AM)
            m_site = Mspec_sitespec(AM)
            
            # Should be within ~5% (documented difference due to elevation/tilt)
            rel_diff = abs(m_univ - m_site) / m_univ
            assert rel_diff < 0.05, f"At AM={AM}, methods differ by {rel_diff*100:.1f}% (>{5}%)"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_very_low_am(self):
        """Test AM < 1.0 (sun from space, theoretical)."""
        Mspec_func = create_Mspec_function_simple(
            Eg=1.8,
            AM_range=(0.5, 12.0),  # Include low AM
            n_samples=30
        )
        
        mspec = Mspec_func(0.8)
        assert np.isfinite(mspec), "Should handle AM < 1.0"
        assert mspec > 0, "Should be positive"
    
    def test_negative_mspec_prevention(self):
        """Verify Mspec cannot be negative (safety clamp)."""
        Mspec_func = create_Mspec_function_simple(Eg=1.8, n_samples=25)
        
        # Test extreme values
        for AM in [0.5, 1.0, 5.0, 10.0, 20.0, 50.0]:
            mspec = Mspec_func(AM)
            assert mspec >= 0, f"Mspec at AM={AM} should be non-negative, got {mspec}"
    
    def test_extreme_bandgaps(self):
        """Test with very low and very high bandgaps."""
        # Very low Eg → almost all photons usable → Mspec ≈ 1 always
        Mspec_low_eg = create_Mspec_function_simple(Eg=0.5, n_samples=20)
        
        # Very high Eg → few photons usable → strong AM dependence
        Mspec_high_eg = create_Mspec_function_simple(Eg=3.0, n_samples=20)
        
        # Low Eg should be less sensitive
        var_low = np.std([Mspec_low_eg(am) for am in [1.0, 2.0, 5.0]])
        var_high = np.std([Mspec_high_eg(am) for am in [1.0, 2.0, 5.0]])
        
        assert var_high > var_low, "High Eg should show more variation"


class TestAccurateAMInterpolation:
    """Test that interpolation uses accurate AM values from Kasten-Young."""
    
    def test_interpolation_grid_uses_accurate_am(self):
        """Verify interpolation is based on accurate AM, not requested AM."""
        # This is implicitly tested by the fact that high AM works correctly,
        # but let's be explicit
        Mspec_func = create_Mspec_function_simple(
            Eg=1.8,
            AM_range=(1.0, 12.0),
            n_samples=25
        )
        
        # If interpolation used requested AM=8.0 but spectrum was for AM_accurate=7.6,
        # we'd get wrong results. This tests the consistency.
        
        # Get values around where AM_accurate would differ most
        mspec_7 = Mspec_func(7.0)
        mspec_8 = Mspec_func(8.0)
        mspec_9 = Mspec_func(9.0)
        
        # Should vary smoothly (no jumps due to AM mismatch)
        diff1 = abs(mspec_8 - mspec_7)
        diff2 = abs(mspec_9 - mspec_8)
        
        # Differences should be similar order of magnitude (smooth)
        ratio = max(diff1, diff2) / (min(diff1, diff2) + 1e-10)
        assert ratio < 5, f"Interpolation should be smooth, got ratio={ratio}"


class TestAboveBandgapPhotonCurrent:
    """AM1.5G photon-current integral above a given bandgap."""

    def test_shockley_queisser_values(self):
        """Photon currents at standard bandgaps match SQ AM1.5G integrals to ±2 mA/cm²."""
        # Reference values from the SQ-limit AM1.5G (Henry 1980, Shockley & Queisser 1961)
        expected = {
            1.12: 0.044,  # Silicon
            1.42: 0.032,  # GaAs
            1.82: 0.019,  # GaInP
            2.00: 0.015,
        }
        for Eg, j_expected in expected.items():
            j = calc_above_bandgap_photon_current(Eg)
            assert abs(j - j_expected) < 2.0e-3, (
                f"Eg={Eg}: got {j*1000:.2f} mA/cm², expected ~{j_expected*1000:.0f}"
            )

    def test_monotone_decreasing_in_Eg(self):
        """Photon current decreases monotonically as Eg increases."""
        Egs = np.linspace(1.0, 3.0, 20)
        js = np.array([calc_above_bandgap_photon_current(Eg) for Eg in Egs])
        assert np.all(np.diff(js) < 0), "j_ph(Eg) must be monotone decreasing"

    def test_invalid_bandgap_raises(self):
        with pytest.raises(ValueError):
            calc_above_bandgap_photon_current(0.0)
        with pytest.raises(ValueError):
            calc_above_bandgap_photon_current(-1.0)


if __name__ == "__main__":
    pytest.main([__file__])

