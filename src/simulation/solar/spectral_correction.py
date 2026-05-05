"""
Spectral correction factors for PEC absorbers based on bandgap and AM.

This module provides functionality to:
1. Generate reference AM1.5 spectrum using SPECTRL2
2. Precompute spectral correction factors (Mspec) for different bandgaps
3. Create efficient lookup functions for hourly calculations

The spectral correction Mspec(AM, Eg) represents how the usable portion
of the spectrum (E ≥ Eg) changes with air mass relative to AM=1.5 conditions.

Two approaches are available:

**Universal Approach (Recommended for most cases):**
    Use `create_Mspec_function_simple(Eg)` for a site-independent correction.
    - Assumes standard atmospheric conditions (ASTM G173)
    - Assumes sea-level pressure and horizontal surface
    - Provides ~1% accuracy for sites 0-500m elevation
    - Ideal for comparative studies and general applications
    
**Site-Specific Approach (For maximum accuracy):**
    Use `create_Mspec_function_sitespecific(Eg, site, geometry)` for 
    location-specific corrections.
    - Accounts for local elevation and pressure
    - Accounts for panel tilt and orientation
    - Recommended for elevations >500m or when modeling real installations
    - Provides maximum accuracy but requires site information

Examples
--------
# Universal approach (simple, recommended)
>>> Mspec_func = create_Mspec_function_simple(Eg=1.8)
>>> correction = Mspec_func(2.5)  # Works anywhere

# Site-specific approach (maximum accuracy)
>>> from dataclasses import dataclass
>>> @dataclass
... class MySite:
...     lat: float = 40.0
...     lon: float = -105.0
...     elevation: float = 1655.0  # Boulder, CO
>>> Mspec_func = create_Mspec_function_sitespecific(
...     Eg=1.8, site=MySite(), geometry=MyGeometry()
... )
>>> correction = Mspec_func(2.5)  # Site-specific

# Automatic selection (convenience)
>>> Mspec_func = create_Mspec_function(Eg=1.8)  # Universal by default
>>> Mspec_func = create_Mspec_function(Eg=1.8, site=site, geometry=geom)  # Site-specific
"""
from typing import Callable, Optional, Tuple
import numpy as np
from scipy.interpolate import interp1d

from .spectrl2_model import AtmosParams, SPECTRL2SpectrumModel
from simulation.core.numerics import trapz_weights
from simulation.core.constants import h, c, ELEMENTARY_CHARGE, NM_TO_M
from simulation.core.interfaces import SiteLike, GeometryLike

def wavelength_from_ev(Eg: float) -> float:
    """Convert bandgap energy to wavelength cutoff.
    
    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]
        
    Returns
    -------
    float
        Cutoff wavelength [nm]
    """
    return (h * c / (Eg * 1.602176634e-19)) * 1e9  # Convert m to nm

def generate_am15g_reference() -> Tuple[np.ndarray, np.ndarray]:
    """Generate reference AM1.5G spectrum.
    
    Returns
    -------
    wavelengths : np.ndarray
        Wavelength grid [nm]
    irradiance : np.ndarray
        Normalized spectral shape (integrates to 1)
        
    Notes
    -----
    The spectrum is normalized to unit area for use in spectral correction
    ratios. This ensures Mspec values are meaningful (Mspec=1 at AM1.5).
    """
    return SPECTRL2SpectrumModel.generate_am15g_reference(normalize=True)

def calc_above_bandgap_power(wavelengths: np.ndarray,
                           spectrum: np.ndarray,
                           Eg: float) -> float:
    """Calculate total power in spectrum above bandgap.

    Parameters
    ----------
    wavelengths : np.ndarray
        Wavelength grid [nm]
    spectrum : np.ndarray
        Spectral irradiance [W/m²/nm]
    Eg : float
        Bandgap energy [eV]

    Returns
    -------
    float
        Total power above bandgap [W/m²]
    """
    cutoff = wavelength_from_ev(Eg)
    mask = wavelengths <= cutoff
    weights = trapz_weights(wavelengths[mask])
    return np.sum(spectrum[mask] * weights)


def calc_above_bandgap_photon_current(Eg: float) -> float:
    """Above-bandgap photon current density under standard AM1.5G.

    Integrates the AM1.5G photon flux over wavelengths shorter than the
    bandgap cutoff and returns the resulting electron current density per
    unit area, assuming unity internal quantum efficiency:

        j_ph = q * ∫_{λ ≤ λ_g} E(λ) · λ / (h·c) dλ        [A/m²]

    where E(λ) is the absolute AM1.5G spectral irradiance [W/m²/nm] and
    λ_g = h·c / (Eg · q) is the bandgap-cutoff wavelength.

    Used by the bandgap-design-map analysis (Ch. 7 §7.2) to derive
    consistent (V_oc, j_sc) pairs for varied tandem bandgaps. Independent
    of site, season, or atmosphere — the standard AM1.5G reference is the
    correct anchor for an STC-referenced reparameterization.

    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]. Must be positive.

    Returns
    -------
    float
        Above-bandgap photon current density [A/cm²].

    Examples
    --------
    >>> # GaAs, ~32 mA/cm² under ideal SQ AM1.5G assumption
    >>> j = calc_above_bandgap_photon_current(1.42)
    >>> 0.030 < j < 0.034
    True
    """
    if Eg <= 0:
        raise ValueError("Bandgap Eg must be positive [eV]")

    wavelengths_nm, irradiance = SPECTRL2SpectrumModel.generate_am15g_reference(
        normalize=False
    )
    cutoff_nm = wavelength_from_ev(Eg)
    mask = wavelengths_nm <= cutoff_nm
    if not np.any(mask):
        return 0.0

    wl_m = wavelengths_nm[mask] * NM_TO_M
    photon_flux_per_nm = irradiance[mask] * wl_m / (h * c)
    weights_nm = trapz_weights(wavelengths_nm[mask])
    j_per_m2 = ELEMENTARY_CHARGE * np.sum(photon_flux_per_nm * weights_nm)
    return float(j_per_m2 * 1.0e-4)  # A/m² → A/cm²

def precompute_spectral_factors_from_samples(
    Eg: float,
    site: SiteLike,
    geometry: GeometryLike,
    atmos: Optional[AtmosParams] = None,
    reference_date: str = "2020-06-21",
    hour_step: float = 0.5
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute spectral correction factors by sampling a reference day.
    
    Generates spectra at different times throughout a day and calculates
    the spectral correction factor for each based on the given bandgap.
    
    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]
    site : SiteLike
        Site location (lat, lon, elevation)
    geometry : GeometryLike
        Surface geometry (tilt, azimuth)
    atmos : AtmosParams, optional
        Atmospheric conditions. If None, use AM1.5G standard values.
    reference_date : str, optional
        Reference date in 'YYYY-MM-DD' format.
        Default: "2020-06-21" (summer solstice)
    hour_step : float, optional
        Hour step size, by default 0.5 (every 30 minutes)
        
    Returns
    -------
    AM_values : np.ndarray
        Air mass values sampled from the reference day
    Mspec_values : np.ndarray
        Spectral correction factors corresponding to each AM value
        
    Notes
    -----
    This function uses realistic AM-spectrum pairs from actual sun positions
    throughout a day, providing more accurate correction factors than
    artificially constructed AM values.
    """
    # Use standard atmos if not provided
    if atmos is None:
        atmos = AtmosParams(
            ozone_atm_cm=0.34,
            pwv_cm=1.42,
            aod500=0.084,
            albedo=0.2
        )
    
    # Get reference AM=1.5 spectrum for normalization (use direct generation for consistency)
    wl_ref, spectrum_ref, _ = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
        AM=1.5,
        atmos=atmos,
        normalize=True
    )
    P_ref = calc_above_bandgap_power(wl_ref, spectrum_ref, Eg)
    
    # Sample AM and spectrum pairs from reference day
    AM_values, wl, spectra = SPECTRL2SpectrumModel.sample_am_spectrum_pairs(
        site=site,
        geometry=geometry,
        atmos=atmos,
        reference_date=reference_date,
        hour_step=hour_step
    )
    
    # Calculate correction factors for each sample
    Mspec_values = np.zeros(len(AM_values))
    for i in range(len(AM_values)):
        P = calc_above_bandgap_power(wl, spectra[i], Eg)
        Mspec_values[i] = P / P_ref if P_ref > 0 else 0.0
        
    return AM_values, Mspec_values

def create_Mspec_function_sitespecific(
    Eg: float,
    site: SiteLike,
    geometry: GeometryLike,
    atmos: Optional[AtmosParams] = None,
    reference_date: str = "2020-06-21",
    hour_step: float = 0.5
) -> Callable[[float], float]:
    """Create site-specific Mspec(AM) lookup function for given bandgap.
    
    This function samples spectra from a reference day at the specified site
    and creates a fast interpolation function accounting for local elevation,
    pressure, and panel geometry.
    
    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]
    site : SiteLike
        Site location for sampling spectra
    geometry : GeometryLike
        Surface geometry for sampling spectra
    atmos : AtmosParams, optional
        Atmospheric conditions. If None, use AM1.5G standard values.
    reference_date : str, optional
        Reference date for sampling, by default "2020-06-21" (summer solstice)
    hour_step : float, optional
        Sampling interval in hours, by default 0.5 (every 30 minutes)
        
    Returns
    -------
    callable
        Function that takes AM (float or array) and returns Mspec correction factor
        
    Examples
    --------
    >>> from dataclasses import dataclass
    >>> @dataclass
    ... class Site:
    ...     lat: float = 40.0
    ...     lon: float = -105.0
    ...     elevation: float = 1655.0
    >>> @dataclass
    ... class Geometry:
    ...     tilt_deg: float = 37.0
    ...     azimuth_deg: float = 180.0
    >>> Mspec_func = create_Mspec_function(Eg=1.8, site=Site(), geometry=Geometry())
    >>> correction = Mspec_func(2.5)  # Get correction for AM=2.5
    """
    # Sample AM-spectrum pairs and compute correction factors
    AM_values, Mspec_values = precompute_spectral_factors_from_samples(
        Eg=Eg,
        site=site,
        geometry=geometry,
        atmos=atmos,
        reference_date=reference_date,
        hour_step=hour_step
    )
    
    if len(AM_values) == 0:
        # No valid samples, return function that always returns 1.0
        return lambda AM: np.ones_like(AM) if hasattr(AM, '__len__') else 1.0
    
    # Sort by AM value for interpolation
    sort_idx = np.argsort(AM_values)
    AM_sorted = AM_values[sort_idx]
    Mspec_sorted = Mspec_values[sort_idx]
    
    # Create interpolation function
    f_interp = interp1d(
        AM_sorted,
        Mspec_sorted,
        kind='linear',
        bounds_error=False,
        fill_value=(Mspec_sorted[0], Mspec_sorted[-1]),
        assume_sorted=True
    )
    
    # Wrap with safety clamp to ensure physical bounds
    def f_safe(AM):
        """Mspec function with safety clamping to physical bounds [0, inf)."""
        result = f_interp(AM)
        return np.maximum(result, 0.0)
    
    return f_safe

def create_Mspec_function_simple(
    Eg: float,
    AM_range: tuple[float, float] = (1.0, 12.0),
    n_samples: int = 50,
    atmos: Optional[AtmosParams] = None
) -> Callable[[float], float]:
    """Create Mspec(AM) function without requiring site/geometry.
    
    This function directly samples AM values and generates corresponding
    spectra using standard atmospheric conditions. It does not require
    site or geometry information, making it simpler and more universal.
    
    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]
    AM_range : tuple[float, float], optional
        (AM_min, AM_max) range to sample, by default (1.0, 8.0)
    n_samples : int, optional
        Number of AM points to sample, by default 50
    atmos : AtmosParams, optional
        Atmospheric conditions. If None, use ASTM G173 standard values.
        
    Returns
    -------
    callable
        Function that takes AM (float or array) and returns Mspec correction factor
        
    Notes
    -----
    This approach generates spectra for uniformly-spaced AM values using
    standard conditions (horizontal surface, sea level, summer solstice).
    The resulting Mspec(AM) function is universal and independent of location.
    
    Examples
    --------
    >>> # Create Mspec function for 1.8 eV bandgap
    >>> Mspec_func = create_Mspec_function_simple(Eg=1.8)
    >>> correction = Mspec_func(2.5)  # Get correction for AM=2.5
    >>> # Works with arrays too
    >>> AM_array = np.array([1.0, 1.5, 2.0, 3.0])
    >>> corrections = Mspec_func(AM_array)
    """
    # Sample AM values uniformly
    AM_samples = np.linspace(AM_range[0], AM_range[1], n_samples)
    
    # Get reference AM1.5 spectrum (use direct generation for consistency)
    wl_ref, spectrum_ref, _ = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
        AM=1.5,
        atmos=atmos,
        normalize=True
    )
    P_ref = calc_above_bandgap_power(wl_ref, spectrum_ref, Eg)
    
    # Generate spectrum for each AM value and calculate Mspec
    # Use the accurate AM values from Kasten-Young formula for interpolation
    AM_accurate_list = []
    Mspec_values = []
    
    for AM_requested in AM_samples:
        wl, spectrum, AM_actual = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
            AM=AM_requested,
            atmos=atmos,
            normalize=True
        )
        P = calc_above_bandgap_power(wl, spectrum, Eg)
        Mspec = P / P_ref if P_ref > 0 else 0.0
        
        AM_accurate_list.append(AM_actual)
        Mspec_values.append(Mspec)
    
    AM_accurate_array = np.array(AM_accurate_list)
    Mspec_array = np.array(Mspec_values)
    
    # Create interpolation function using the accurate AM values
    f_interp = interp1d(
        AM_accurate_array,  # Use accurate AM for interpolation
        Mspec_array,
        kind='linear',
        bounds_error=False,
        fill_value=(Mspec_array[0], Mspec_array[-1]),
        assume_sorted=True  # Should be sorted since input AM_samples was sorted
    )
    
    # Wrap with safety clamp to ensure physical bounds
    def f_safe(AM):
        """Mspec function with safety clamping to physical bounds [0, inf)."""
        result = f_interp(AM)
        # Clamp to non-negative (Mspec can't be negative)
        return np.maximum(result, 0.0)
    
    return f_safe

def create_Mspec_function(
    Eg: float,
    site: Optional[SiteLike] = None,
    geometry: Optional[GeometryLike] = None,
    atmos: Optional[AtmosParams] = None,
    AM_range: tuple[float, float] = (1.0, 12.0),
    n_samples: int = 50,
    reference_date: str = "2020-06-21",
    hour_step: float = 0.5
) -> Callable[[float], float]:
    """Create Mspec(AM) correction function (automatic method selection).
    
    This convenience function automatically chooses between universal and
    site-specific approaches based on whether site/geometry are provided.
    
    **Without site/geometry (Universal approach - RECOMMENDED):**
        Returns a universal Mspec function valid for any location near sea level.
        Fast, simple, and suitable for most applications.
        
    **With site/geometry (Site-specific approach):**
        Returns a site-specific Mspec function accounting for local elevation
        and panel geometry. More accurate for high-elevation sites (>500m) or
        when modeling specific real installations.
    
    Parameters
    ----------
    Eg : float
        Bandgap energy [eV]
    site : SiteLike, optional
        Site location. If provided, uses site-specific method.
    geometry : GeometryLike, optional
        Surface geometry. If provided with site, uses site-specific method.
    atmos : AtmosParams, optional
        Atmospheric conditions. If None, use ASTM G173 standard values.
    AM_range : tuple[float, float], optional
        (AM_min, AM_max) for universal method. Default: (1.0, 8.0)
    n_samples : int, optional
        Number of AM samples for universal method. Default: 50
    reference_date : str, optional
        Reference date for site-specific method. Default: "2020-06-21"
    hour_step : float, optional
        Hour step for site-specific method. Default: 0.5
        
    Returns
    -------
    callable
        Function that takes AM (float or array) and returns Mspec correction factor
        
    Examples
    --------
    # Universal approach (recommended for most cases)
    >>> Mspec_func = create_Mspec_function(Eg=1.8)
    >>> correction = Mspec_func(2.5)
    
    # Site-specific approach
    >>> Mspec_func = create_Mspec_function(
    ...     Eg=1.8,
    ...     site=my_site,
    ...     geometry=my_geometry
    ... )
    >>> correction = Mspec_func(2.5)
    
    Notes
    -----
    **When to use Universal vs Site-Specific:**
    
    Use **Universal** (no site/geometry) when:
        - Comparing different absorber materials on equal footing
        - Site elevation < 500m above sea level
        - Performing sensitivity studies or generic analysis
        - Simplicity and speed are valued
        - Uncertainty ~1% is acceptable
        
    Use **Site-Specific** (provide site/geometry) when:
        - Modeling a specific real installation
        - Site elevation > 500m (pressure effects significant)
        - Maximum accuracy is required
        - Panel has significant tilt (>20°)
    """
    if site is None or geometry is None:
        # Universal approach (recommended default)
        return create_Mspec_function_simple(
            Eg=Eg,
            AM_range=AM_range,
            n_samples=n_samples,
            atmos=atmos
        )
    else:
        # Site-specific approach
        return create_Mspec_function_sitespecific(
            Eg=Eg,
            site=site,
            geometry=geometry,
            atmos=atmos,
            reference_date=reference_date,
            hour_step=hour_step
        )


# ==============================================================================
# STACKED TANDEM SPECTRAL FILTERING
# ==============================================================================

def calc_bandgap_limited_power(
    wavelengths: np.ndarray,
    spectrum: np.ndarray,
    Eg_low: float,
    Eg_high: float
) -> float:
    """Calculate power in spectrum between two bandgap limits.
    
    Integrates spectral irradiance over energy window [Eg_low, Eg_high).
    Used for stacked tandem bottom cell photon flux calculation.
    
    Parameters
    ----------
    wavelengths : np.ndarray
        Wavelength grid [nm]
    spectrum : np.ndarray
        Spectral irradiance [W/m²/nm]
    Eg_low : float
        Lower bandgap energy cutoff [eV]
    Eg_high : float
        Upper bandgap energy cutoff [eV]
        
    Returns
    -------
    float
        Total power in energy window [W/m²]
        
    Notes
    -----
    Energy window corresponds to wavelength range:
        λ_high = hc/Eg_low  (long wavelength, low energy)
        λ_low = hc/Eg_high  (short wavelength, high energy)
    
    Photons with E ∈ [Eg_low, Eg_high) have λ ∈ (λ_low, λ_high].
    """
    lambda_low = wavelength_from_ev(Eg_high)   # Short λ (high E)
    lambda_high = wavelength_from_ev(Eg_low)   # Long λ (low E)
    
    # Select wavelengths in window (lambda_low < λ <= lambda_high)
    mask = (wavelengths > lambda_low) & (wavelengths <= lambda_high)
    
    if not np.any(mask):
        return 0.0
    
    weights = trapz_weights(wavelengths[mask])
    return np.sum(spectrum[mask] * weights)


def create_fstack_function_simple(
    Eg_top: float,
    Eg_bottom: float,
    AM_range: tuple[float, float] = (1.0, 12.0),
    n_samples: int = 50,
    atmos: Optional[AtmosParams] = None
) -> Callable[[float], float]:
    """Create f_stack(AM) for stacked tandem configuration (universal approach).
    
    This function computes the spectral transmission factor for a stacked tandem
    absorber where the top cell filters the spectrum seen by the bottom cell.
    
    **Physical Model:**
    
    In a stacked tandem configuration:
    - Top cell absorbs all photons with E ≥ Eg_top
    - Bottom cell receives only photons with Eg_bottom ≤ E < Eg_top
    - Bottom cell's effective irradiance is reduced by factor f_stack(AM)
    
    **Mathematical Derivation:**
    
    The bottom cell photocurrent in stacked mode is:
        J_sc,bottom^stack(AM) ∝ ∫[Eg_bot to Eg_top] Φ(E,AM) dE
    
    The bottom cell photocurrent in single-junction mode is:
        J_sc,bottom^single(AM) ∝ ∫[Eg_bot to ∞] Φ(E,AM) dE
    
    Define the transmission factor:
        f_stack(AM) = ∫[Eg_bot to Eg_top] Φ(E,AM) dE / ∫[Eg_bot to ∞] Φ(E,AM) dE
    
    Then the stacked bottom cell current is:
        J_sc,bottom^stack(AM) = f_stack(AM) × J_sc,bottom^single(AM)
    
    **Implementation in TandemCell:**
    
    At runtime, TandemCell passes reduced irradiance to bottom cell:
        G_bottom = f_stack(AM) × G
    
    The bottom cell then applies its own M_spec(AM) correction:
        J_sc,bottom^stack = (G_bottom) × M_spec,bottom(AM)
                          = f_stack(AM) × G × M_spec,bottom(AM)
                          = f_stack(AM) × J_sc,bottom^single(AM)
    
    This is mathematically equivalent to directly integrating Φ(E,AM) over
    [Eg_bottom, Eg_top) with the correct reference spectrum normalization.
    
    **No Double-Counting:**
    
    - f_stack(AM) captures only the spectral truncation by top cell absorption
    - M_spec,bottom(AM) captures AM-driven spectral shifts within bottom cell's band
    - These are independent effects that multiply correctly
    
    Parameters
    ----------
    Eg_top : float
        Top cell bandgap energy [eV]
    Eg_bottom : float
        Bottom cell bandgap energy [eV]
    AM_range : tuple[float, float], optional
        (AM_min, AM_max) range to sample. Default: (1.0, 12.0)
    n_samples : int, optional
        Number of AM points to sample. Default: 50
    atmos : AtmosParams, optional
        Atmospheric conditions. If None, use ASTM G173 standard values.
        
    Returns
    -------
    callable
        Function f_stack(AM) normalised so that f_stack(1.5) = 1.
        Values typically lie close to 1 (slightly above or below depending
        on whether the bottom band gains or loses share of the spectrum
        at the requested air mass relative to AM=1.5).
        
    Raises
    ------
    ValueError
        If Eg_top <= Eg_bottom (invalid bandgap ordering)
        
    Examples
    --------
    >>> # Create f_stack for typical perovskite/silicon tandem
    >>> f_stack = create_fstack_function_simple(Eg_top=1.72, Eg_bottom=1.12)
    >>> 
    >>> # At AM=1.5, ~60-70% of bottom cell photons survive top cell filtering
    >>> print(f"f_stack(1.5) = {f_stack(1.5):.3f}")
    >>> 
    >>> # At higher AM, redder spectrum means less overlap, lower transmission
    >>> print(f"f_stack(3.0) = {f_stack(3.0):.3f}")
    >>> 
    >>> # Use in TandemCell
    >>> from simulation.semiconductor import TandemCell
    >>> tandem = TandemCell(top, bottom, tandem_mode="stacked", f_stack=f_stack)
    
    Notes
    -----
    **Physical Interpretation:**
    
    f_stack(AM) typically:
    - Decreases with increasing AM (redder spectrum has less overlap with bottom band)
    - Is larger for wider bandgap separation (more spectrum passes through)
    - Ranges from ~0.3 to ~0.8 for typical tandem configurations
    
    **Computational Approach:**
    
    This function mirrors the pattern of create_Mspec_function_simple():
    - Same AM sampling strategy
    - Same SPECTRL2 spectral model
    - Same interpolation method (linear)
    - Same handling of bounds and edge cases
    """
    # Validate inputs
    if Eg_top <= Eg_bottom:
        raise ValueError(
            f"Top cell bandgap ({Eg_top:.2f} eV) must be larger than "
            f"bottom cell bandgap ({Eg_bottom:.2f} eV)"
        )
    
    # Sample AM values uniformly
    AM_samples = np.linspace(AM_range[0], AM_range[1], n_samples)
    
    # Generate reference spectrum at each AM and compute f_stack
    AM_accurate_list = []
    fstack_values = []
    
    for AM_requested in AM_samples:
        # Generate spectrum at this AM
        wl, spectrum, AM_actual = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
            AM=AM_requested,
            atmos=atmos,
            normalize=True
        )
        
        # Compute bottom cell flux in stacked config: ∫[Eg_bot to Eg_top] Φ dE
        P_window = calc_bandgap_limited_power(wl, spectrum, Eg_bottom, Eg_top)
        
        # Compute bottom cell flux in single-junction config: ∫[Eg_bot to ∞] Φ dE
        P_full = calc_above_bandgap_power(wl, spectrum, Eg_bottom)
        
        # f_stack = (stacked flux) / (single-junction flux)
        f_stack_val = P_window / P_full if P_full > 0 else 0.0
        
        AM_accurate_list.append(AM_actual)
        fstack_values.append(f_stack_val)
    
    AM_accurate_array = np.array(AM_accurate_list)
    fstack_array = np.array(fstack_values)

    # Normalise to AM=1.5 so that f_stack(1.5) = 1 by construction.
    # This makes the per-subcell j_sc_ref values directly compatible with
    # measured tandem-IV data at STC: at AM=1.5 the stacked-mode bottom cell
    # current equals j_sc_ref_bot exactly, while at other AM the deviation
    # (above or below 1) captures the spectral filtering effect.
    # Mathematically: f_stack_norm(AM) * M_spec_bot(AM) gives B(AM)/B(1.5)
    # (B = bottom-band flux), regardless of the F(AM) terms cancelling.
    wl_ref, spec_ref, _ = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
        AM=1.5, atmos=atmos, normalize=True
    )
    P_window_ref = calc_bandgap_limited_power(wl_ref, spec_ref, Eg_bottom, Eg_top)
    P_full_ref = calc_above_bandgap_power(wl_ref, spec_ref, Eg_bottom)
    fstack_at_15 = P_window_ref / P_full_ref if P_full_ref > 0 else 1.0
    if fstack_at_15 > 0:
        fstack_array = fstack_array / fstack_at_15

    # Create interpolation function
    f_interp = interp1d(
        AM_accurate_array,
        fstack_array,
        kind='linear',
        bounds_error=False,
        fill_value=(fstack_array[0], fstack_array[-1]),
        assume_sorted=True
    )

    # Wrap with safety clamp to ensure non-negative output. After AM=1.5
    # normalisation the function can exceed 1 (when the bottom band gains
    # share of the spectrum at high AM), so we clamp only the lower bound.
    def f_safe(AM):
        """f_stack function with safety clamping (non-negative)."""
        result = f_interp(AM)
        return np.maximum(result, 0.0)

    return f_safe
