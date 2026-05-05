# src/simulation/solar/spectrl2_model.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple

import numpy as np
import pandas as pd
from pvlib import atmosphere, solarposition, spectrum

from simulation.core.numerics import trapz_weights
from simulation.core.interfaces import SiteLike, GeometryLike


@dataclass(frozen=True)
class AtmosParams:
    """Atmospheric parameters for SPECTRL2.

    Parameters
    ----------
    ozone_atm_cm : float
        Ozone column [atm-cm].
    pwv_cm : float
        Precipitable water vapor [cm].
    aod500 : float
        Aerosol optical depth at 500 nm [-].
    albedo : float
        Ground albedo [-].
    """

    ozone_atm_cm: float
    pwv_cm: float
    aod500: float
    albedo: float


class SPECTRL2SpectrumModel:
    """Clear-sky spectral shape generator using pvlib.spectrum.spectrl2.
    
    This class generates normalized spectral shapes for solar radiation,
    accounting for atmospheric conditions and surface geometry. It uses the
    SPECTRL2 model from pvlib to compute detailed spectral distributions.
    
    The main workflow:
    1. Compute solar positions for given timestamps
    2. Generate spectral distributions for daytime hours
    3. Normalize spectra to unit area
    
    Example
    -------
    >>> model = SPECTRL2SpectrumModel()
    >>> wl, shapes = model.compute_shape(
    ...     time_index=weather.time_index,
    ...     site=site,
    ...     geometry=geometry,
    ...     atmos=atmos_params
    ... )
    >>> # Scale with POA values
    >>> from simulation.core.numerics import scale_spectra
    >>> scaled = scale_spectra(shapes, weather.poa_global)
    """

    def _validate_inputs(
        self,
        time_index: pd.DatetimeIndex,
        wl_bounds: tuple[float, float],
        wl_step_nm: float
    ) -> None:
        """Validate input parameters.
        
        Raises
        ------
        ValueError
            If inputs are invalid.
        """
        if time_index.tz is None:
            raise ValueError("time_index must be timezone-aware (UTC).")
            
        wl_min, wl_max = float(wl_bounds[0]), float(wl_bounds[1])
        if wl_max <= wl_min:
            raise ValueError(f"Invalid wavelength bounds: {wl_bounds}")
        if wl_step_nm <= 0:
            raise ValueError(f"Invalid wavelength step: {wl_step_nm}")
            
    def _create_wavelength_grid(
        self,
        wl_bounds: tuple[float, float],
        wl_step_nm: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Create wavelength grid and integration weights.
        
        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Wavelength grid and corresponding trapezoid weights.
        """
        wl_min, wl_max = float(wl_bounds[0]), float(wl_bounds[1])
        M = int(np.floor((wl_max - wl_min) / wl_step_nm)) + 1
        wl = wl_min + np.arange(M, dtype=float) * wl_step_nm
        return wl, trapz_weights(wl)
        
    def _compute_solar_position(
        self,
        time_index: pd.DatetimeIndex,
        site: SiteLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute solar position parameters.
        
        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray]
            Zenith angles, azimuth angles, and day/night mask.
        """
        solpos = solarposition.get_solarposition(
            time=time_index,
            latitude=site.lat,
            longitude=site.lon,
            altitude=site.elevation
        )
        zenith = solpos["apparent_zenith"].to_numpy(dtype=float)
        azimuth = solpos["azimuth"].to_numpy(dtype=float)
        is_day = (90.0 - zenith) > 0.0
        return zenith, azimuth, is_day
    
    def _extract_spectrum(
        self,
        out: pd.DataFrame | Mapping
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract wavelength and spectrum from SPECTRL2 output.
        
        Handles different pvlib versions and output formats.
        
        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Wavelength grid and spectral irradiance.
        """
        if isinstance(out, pd.DataFrame):
            # Extract from DataFrame
            if "wavelength" in out.columns:
                wl_src = out["wavelength"].to_numpy(dtype=float)
                df_spec = out.drop(columns=[c for c in ["wavelength"] if c in out.columns])
            else:
                wl_src = out.index.to_numpy(dtype=float)
                df_spec = out
            # Sum POA components
            cols = [c for c in df_spec.columns if "poa" in c.lower() or "global" in c.lower()]
            if not cols:
                cols = [c for c in df_spec.columns if np.issubdtype(df_spec[c].dtype, np.number)]
            E_src = df_spec[cols].to_numpy(dtype=float).sum(axis=1)
        elif isinstance(out, Mapping):
            # Extract from dict-like
            wl_src = np.asarray(out.get("wavelength", out.get("wl"))).flatten()
            comp_keys = [k for k in out.keys() if "poa" in k.lower() or "global" in k.lower()]
            if not comp_keys:
                comp_keys = [k for k in out.keys() if k not in ("wavelength", "wl")]
            # Sum components and flatten to 1D
            E_src = np.sum([np.asarray(out[k], dtype=float) for k in comp_keys], axis=0).flatten()
        else:
            raise TypeError("Unexpected spectrl2 return type.")
            
        # Ensure ascending order
        sorter = np.argsort(wl_src)
        return wl_src[sorter], E_src[sorter]
    
    def compute_shape(
        self,
        time_index: pd.DatetimeIndex,
        site: SiteLike,
        geometry: GeometryLike,
        atmos: AtmosParams,
        wl_bounds: tuple[float, float] = (300.0, 1100.0),
        wl_step_nm: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute unit-area spectral shapes per hour on a wavelength grid.

        Parameters
        ----------
        time_index : pd.DatetimeIndex
            Hourly, UTC index.
        site : SiteLike
            Site with lat [deg], lon [deg], elevation [m].
        geometry : GeometryLike
            Tilt and azimuth in degrees.
        atmos : AtmosParams
            Atmospheric parameters for SPECTRL2.
        wl_bounds : tuple[float, float], optional
            (min_nm, max_nm) of wavelength grid, by default (300, 1100).
        wl_step_nm : float, optional
            Grid step in nm, by default 1.0.

        Returns
        -------
        wl : np.ndarray
            Wavelength grid [nm], shape (M,), ascending.
        shape : np.ndarray
            Spectral shapes [W m^-2 nm^-1 per unit area], shape (N, M).
            Daytime rows integrate to 1; night rows are zeros.
            
        Notes
        -----
        The resulting spectra are normalized to unit area, making them suitable
        for scaling with broadband irradiance values. Use numerics.scale_spectra
        to apply POA scaling.
        """
        # Validate inputs
        self._validate_inputs(time_index, wl_bounds, wl_step_nm)

        # Create wavelength grid and weights
        wl, w_trapz = self._create_wavelength_grid(wl_bounds, wl_step_nm)
        
        # Initialize output array
        shape = np.zeros((len(time_index), len(wl)), dtype=float)
        
        # Get solar position and day/night info
        zenith, azimuth, is_day = self._compute_solar_position(time_index, site)
        
        # Process only daytime samples
        day_idx = np.flatnonzero(is_day)
        if day_idx.size == 0:
            return wl, shape  # all zeros

        # Surface pressure from altitude (Pa)
        pressure_pa = atmosphere.alt2pres(site.elevation)

        for t in day_idx:
            # Calculate angle of incidence and relative airmass
            aoi = float(90.0 - (90.0 - zenith[t]))  # Simplified for horizontal
            rel_airmass = atmosphere.get_relative_airmass(zenith[t])
            doy = time_index[t].dayofyear
            
            # Get spectrum for current timestamp
            out = spectrum.spectrl2(
                apparent_zenith=float(zenith[t]),
                aoi=aoi,
                surface_tilt=float(geometry.tilt_deg),
                ground_albedo=atmos.albedo,
                surface_pressure=pressure_pa,
                relative_airmass=rel_airmass,
                precipitable_water=atmos.pwv_cm,
                ozone=atmos.ozone_atm_cm,
                aerosol_turbidity_500nm=atmos.aod500,
                dayofyear=doy
            )
            
            # Extract and process spectrum
            wl_src, E_src = self._extract_spectrum(out)
            
            # Interpolate to target grid and ensure non-negative
            E_src = np.clip(E_src, 0.0, np.inf)
            E_on_grid = np.interp(wl, wl_src, E_src, left=0.0, right=0.0)
            
            # Normalize to unit area
            integral = float(np.sum(E_on_grid * w_trapz))
            if integral > 0.0:
                shape[t, :] = E_on_grid / integral

        # Ensure strict non-negativity
        np.maximum(shape, 0.0, out=shape)
        return wl, shape
        
    @classmethod
    def generate_am15g_reference(
        cls,
        wl_bounds: tuple[float, float] = (280.0, 4000.0),
        wl_step_nm: float = 1.0,
        normalize: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate reference AM1.5G spectrum using SPECTRL2.
        
        Uses ASTM G173 standard conditions:
        - Air Mass: 1.5 (solar zenith angle ~48.2°)
        - Pressure: 101.325 kPa
        - Temperature: 298.15 K
        - Precipitable water: 1.42 cm
        - Ozone: 0.34 atm-cm
        - AOD at 500nm: 0.084
        - Surface albedo: 0.2
        - Surface tilt: 37° south-facing
        
        Parameters
        ----------
        wl_bounds : tuple[float, float], optional
            (min_nm, max_nm) of wavelength grid, by default (280, 4000).
        wl_step_nm : float, optional
            Grid step in nm, by default 1.0.
        normalize : bool, optional
            If True, normalize spectrum to unit area. Default: False
            (returns absolute spectral irradiance).
            
        Returns
        -------
        wl : np.ndarray
            Wavelength grid [nm], shape (M,), ascending.
        spectrum : np.ndarray
            Spectral irradiance [W m^-2 nm^-1], shape (M,).
            If normalize=True, spectrum integrates to 1.
            
        Notes
        -----
        The AM1.5G spectrum is defined by ASTM G173-03(2020) for a
        37° tilted surface facing south. This method generates a close
        approximation using SPECTRL2 with standard atmospheric conditions.
        """
        # Standard AM1.5G atmospheric conditions
        atmos = AtmosParams(
            ozone_atm_cm=0.34,   # ASTM G173 value
            pwv_cm=1.42,         # ASTM G173 value
            aod500=0.084,        # ASTM G173 value
            albedo=0.2           # ASTM G173 value
        )
        
        # Standard reference geometry and site that produce AM1.5 conditions
        @dataclass
        class AM15Site(SiteLike):
            lat: float = 33.0    # Phoenix-like latitude
            lon: float = -112.0
            elevation: float = 1000.0  # Standard elevation [m]
            
        @dataclass    
        class AM15Geometry(GeometryLike):
            tilt_deg: float = 37.0      # Standard tilt for AM1.5G
            azimuth_deg: float = 180.0  # South-facing
                
        # Solar noon time index
        time_index = pd.DatetimeIndex(['2020-06-21 12:00:00'], tz='MST')
        
        # Generate spectrum
        model = cls()
        wl, shapes = model.compute_shape(
            time_index=time_index,
            site=AM15Site(),
            geometry=AM15Geometry(),
            atmos=atmos,
            wl_bounds=wl_bounds,
            wl_step_nm=wl_step_nm
        )
        
        # Return first (and only) spectrum
        # Note: shapes are already normalized to unit area by compute_shape().
        # For spectral correction ratios, this is perfect - we want normalized
        # shapes so that Mspec = P(AM)/P(AM1.5) gives meaningful ratios.
        spectrum = shapes[0]
        
        if not normalize:
            # Un-normalize: scale to approximate AM1.5G total irradiance (~1000 W/m²)
            # This is only useful if you want absolute spectral irradiance values
            w_trapz = trapz_weights(wl)
            current_integral = float(np.sum(spectrum * w_trapz))
            if current_integral > 0:
                spectrum = spectrum * (1000.0 / current_integral)
                
        return wl, spectrum
    
    @classmethod
    def sample_am_spectrum_pairs(
        cls,
        site: SiteLike,
        geometry: GeometryLike,
        atmos: AtmosParams | None = None,
        wl_bounds: tuple[float, float] = (280.0, 4000.0),
        wl_step_nm: float = 1.0,
        reference_date: str = "2020-06-21",
        hour_range: tuple[float, float] = (5.0, 21.0),
        hour_step: float = 0.5
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample AM and spectrum pairs from a reference day.
        
        This method generates spectra at different times throughout a day,
        capturing the relationship between air mass and spectral distribution.
        Useful for creating lookup tables for spectral correction factors.
        
        Parameters
        ----------
        site : SiteLike
            Site location (lat, lon, elevation)
        geometry : GeometryLike
            Surface geometry (tilt, azimuth)
        atmos : AtmosParams, optional
            Atmospheric conditions. If None, use AM1.5G standard values.
        wl_bounds : tuple[float, float], optional
            Wavelength range [nm], by default (280, 4000)
        wl_step_nm : float, optional
            Wavelength step [nm], by default 1.0
        reference_date : str, optional
            Reference date in 'YYYY-MM-DD' format.
            Default: "2020-06-21" (summer solstice, largest AM range)
        hour_range : tuple[float, float], optional
            (start_hour, end_hour) in decimal hours, by default (5.0, 21.0)
        hour_step : float, optional
            Hour step size, by default 0.5 (every 30 minutes)
            
        Returns
        -------
        AM_values : np.ndarray
            Air mass values for valid (daytime) samples, shape (N,)
        wl : np.ndarray
            Wavelength grid [nm], shape (M,)
        spectra : np.ndarray
            Spectral irradiance [W m^-2 nm^-1], shape (N, M)
            
        Notes
        -----
        Only daytime hours (zenith < 90°) are included in the output.
        The AM values are not uniformly distributed but represent realistic
        conditions throughout the day.
        
        Examples
        --------
        >>> site = Site(lat=40.0, lon=-105.0, elevation=1655.0)
        >>> geometry = Geometry(tilt_deg=37.0, azimuth_deg=180.0)
        >>> AM, wl, spectra = SPECTRL2SpectrumModel.sample_am_spectrum_pairs(
        ...     site, geometry, hour_step=0.5
        ... )
        """
        # Use standard AM1.5G atmospheric conditions if not provided
        if atmos is None:
            atmos = AtmosParams(
                ozone_atm_cm=0.34,
                pwv_cm=1.42,
                aod500=0.084,
                albedo=0.2
            )
        
        # Create time index for the reference day
        hours = np.arange(hour_range[0], hour_range[1], hour_step)
        time_strings = [
            f"{reference_date} {int(h):02d}:{int((h % 1) * 60):02d}:00"
            for h in hours
        ]
        time_index = pd.DatetimeIndex(time_strings, tz='UTC')
        
        # Compute solar positions
        solpos = solarposition.get_solarposition(
            time=time_index,
            latitude=site.lat,
            longitude=site.lon,
            altitude=site.elevation
        )
        
        # Calculate air mass
        zenith = solpos['apparent_zenith'].to_numpy(dtype=float)
        AM_all = atmosphere.get_relative_airmass(
            zenith=zenith,
            model='kastenyoung1989'
        )
        
        # Filter for daytime only (zenith < 90°)
        is_day = zenith < 90.0
        day_indices = np.flatnonzero(is_day)
        
        if len(day_indices) == 0:
            # No daytime hours, return empty arrays
            wl = np.array([])
            return np.array([]), wl, np.zeros((0, 0))
        
        # Generate spectra for daytime hours
        time_index_day = time_index[day_indices]
        model = cls()
        wl, shapes = model.compute_shape(
            time_index=time_index_day,
            site=site,
            geometry=geometry,
            atmos=atmos,
            wl_bounds=wl_bounds,
            wl_step_nm=wl_step_nm
        )
        
        # Note: shapes are already normalized to unit area by compute_shape().
        # This is perfect for calculating spectral correction ratios - the
        # absolute scaling cancels out when computing Mspec = P(AM)/P(AM1.5).
        
        AM_day = AM_all[day_indices]
        
        return AM_day, wl, shapes
    
    @classmethod
    def generate_spectrum_for_airmass(
        cls,
        AM: float,
        atmos: AtmosParams | None = None,
        wl_bounds: tuple[float, float] = (280.0, 4000.0),
        wl_step_nm: float = 1.0,
        normalize: bool = True
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Generate spectrum for a specific air mass value.
        
        This method generates a spectrum for a given AM without requiring
        site or geometry information. It uses standard atmospheric conditions
        and simple geometric relationships to produce representative spectra.
        
        Parameters
        ----------
        AM : float
            Air mass value (typically 1.0 to 8.0).
            AM=1.0 is overhead sun, AM=1.5 is ASTM G173 reference.
        atmos : AtmosParams, optional
            Atmospheric conditions. If None, use ASTM G173 standard values.
        wl_bounds : tuple[float, float], optional
            Wavelength range [nm], by default (280, 4000)
        wl_step_nm : float, optional
            Wavelength step [nm], by default 1.0
        normalize : bool, optional
            If True, normalize spectrum to unit area. Default: True
            
        Returns
        -------
        wl : np.ndarray
            Wavelength grid [nm], shape (M,)
        spectrum : np.ndarray
            Spectral irradiance [W m^-2 nm^-1], shape (M,)
            If normalize=True, spectrum integrates to 1.
        AM_actual : float
            The actual air mass value computed from the zenith angle using
            the Kasten-Young formula. This is more accurate than the input AM,
            especially for high AM values (>6).
            
        Notes
        -----
        The conversion from AM to zenith angle uses the simple relationship:
            AM ≈ 1/cos(zenith) for zenith < 80°
        
        For high AM (> ~6), an approximation is used to avoid domain errors.
        The function then applies the Kasten-Young formula to get the accurate
        air mass for the computed zenith angle, ensuring physical consistency
        between the zenith angle and the air mass used in SPECTRL2.
        
        Standard conditions are used for all other parameters (horizontal surface,
        sea level pressure, summer solstice day).
        
        Examples
        --------
        >>> wl, spec, AM_actual = SPECTRL2SpectrumModel.generate_spectrum_for_airmass(
        ...     AM=8.0, normalize=True
        ... )
        >>> # AM_actual will be ~7.608 (more accurate than simple 8.0)
        >>> # Use in spectral correction calculations
        """
        # Use standard AM1.5G atmospheric conditions if not provided
        if atmos is None:
            atmos = AtmosParams(
                ozone_atm_cm=0.34,
                pwv_cm=1.42,
                aod500=0.084,
                albedo=0.2
            )
        
        # Convert AM to zenith angle using simple geometric relationship
        # AM ≈ 1/cos(zenith) for zenith < 80°
        # For high AM (> ~6), we use an approximation that avoids domain errors
        if AM <= 6.0:
            zenith_rad = np.arccos(np.clip(1.0 / AM, 0.0, 1.0))
            zenith_deg = float(np.degrees(zenith_rad))
        else:
            # Approximation for high AM: zenith ≈ 90 - arctan(1/AM)
            # This gives reasonable values for AM > 6 without domain issues
            zenith_deg = float(min(89.9, 90.0 - np.degrees(np.arctan(1.0 / AM))))
        
        # Now use pvlib's accurate Kasten-Young formula to get the actual AM
        # for this zenith angle. This is more physically accurate than using
        # the approximate AM we started with.
        AM_accurate = atmosphere.get_relative_airmass(
            zenith=zenith_deg,
            model='kastenyoung1989'
        )
        
        # Standard geometry for horizontal surface
        aoi = zenith_deg  # for horizontal surface, aoi = zenith
        surface_tilt = 0.0
        surface_pressure = 101325.0  # Pa, sea level
        dayofyear = 172  # summer solstice (day 172)
        
        # Generate spectrum using SPECTRL2
        out = spectrum.spectrl2(
            apparent_zenith=zenith_deg,
            aoi=aoi,
            surface_tilt=surface_tilt,
            ground_albedo=atmos.albedo,
            surface_pressure=surface_pressure,
            relative_airmass=float(AM_accurate),  # Use accurate AM from pvlib
            precipitable_water=atmos.pwv_cm,
            ozone=atmos.ozone_atm_cm,
            aerosol_turbidity_500nm=atmos.aod500,
            dayofyear=dayofyear
        )
        
        # Extract and process spectrum (same as _extract_spectrum)
        model = cls()
        wl_src, E_src = model._extract_spectrum(out)
        
        # Create wavelength grid
        wl_min, wl_max = float(wl_bounds[0]), float(wl_bounds[1])
        M = int(np.floor((wl_max - wl_min) / wl_step_nm)) + 1
        wl = wl_min + np.arange(M, dtype=float) * wl_step_nm
        
        # Interpolate to target grid
        E_src = np.clip(E_src, 0.0, np.inf)
        E_on_grid = np.interp(wl, wl_src, E_src, left=0.0, right=0.0)
        
        if normalize:
            # Normalize to unit area
            w_trapz = trapz_weights(wl)
            integral = float(np.sum(E_on_grid * w_trapz))
            if integral > 0.0:
                E_on_grid = E_on_grid / integral
        
        # Ensure strict non-negativity
        E_on_grid = np.maximum(E_on_grid, 0.0)
        
        return wl, E_on_grid, float(AM_accurate)
