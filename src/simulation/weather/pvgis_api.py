# src/simulation/weather/pvgis_api.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from pvlib import irradiance, iotools, solarposition

from simulation.core.interfaces import SiteLike, GeometryLike


@dataclass(frozen=True)
class WeatherTimeseries:
    """
    Complete input data container for PEC simulation.
    
    Contains weather data (measured/modeled) and computed solar position.
    This is the standardized interface between data providers and simulation pipeline.

    Parameters
    ----------
    time_index : pd.DatetimeIndex
        Hourly, UTC, gap-free index for the target year (8760/8784).
    T_amb : np.ndarray
        Ambient temperature [K], shape (N,).
    poa_global : np.ndarray
        Plane-of-array global irradiance [W m^-2], shape (N,).
    ghi : Optional[np.ndarray]
        Global horizontal irradiance [W m^-2], if available.
    dni : Optional[np.ndarray]
        Direct normal irradiance [W m^-2], if available.
    dhi : Optional[np.ndarray]
        Diffuse horizontal irradiance [W m^-2], if available.
    solar_elevation : np.ndarray
        Solar elevation angle [°], shape (N,). Computed from site location and time.
    solar_azimuth : np.ndarray
        Solar azimuth angle [°], shape (N,). Computed from site location and time.
    airmass : np.ndarray
        Relative optical air mass [-], shape (N,). Computed from solar zenith angle.
        Clipped to [1.0, 20.0] to avoid unphysical values at night.
    flags : Dict[str, np.ndarray]
        Dictionary of boolean arrays with flags (e.g., 'night', 'input_missing').
    meta : Dict[str, Any]
        Metadata, including source and PVGIS payload subset.
    """

    time_index: pd.DatetimeIndex
    T_amb: np.ndarray
    poa_global: np.ndarray
    ghi: Optional[np.ndarray]
    dni: Optional[np.ndarray]
    dhi: Optional[np.ndarray]
    solar_elevation: np.ndarray
    solar_azimuth: np.ndarray
    airmass: np.ndarray
    flags: Dict[str, np.ndarray]
    meta: Dict[str, Any]
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Convert to DataFrame for pipeline consumption.
        
        Returns
        -------
        pd.DataFrame
            Standardized DataFrame with all required columns:
            - T_amb [K]
            - poa_global, dni, dhi, ghi [W/m²]
            - solar_elevation, solar_azimuth [°]
            - airmass [-]
            - Flags (night, input_missing, etc.)
            
        Examples
        --------
        >>> weather_ts = source.fetch(site, 2023, geometry)
        >>> df = weather_ts.to_dataframe()
        >>> print(df.columns)
        Index(['T_amb', 'poa_global', 'dni', 'dhi', 'ghi', 
               'solar_elevation', 'solar_azimuth', 'airmass',
               'night', 'input_missing'])
        """
        df = pd.DataFrame({
            'T_amb': self.T_amb,
            'poa_global': self.poa_global,
            'dni': self.dni if self.dni is not None else np.zeros_like(self.poa_global),
            'dhi': self.dhi if self.dhi is not None else np.zeros_like(self.poa_global),
            'ghi': self.ghi if self.ghi is not None else np.zeros_like(self.poa_global),
            'solar_elevation': self.solar_elevation,
            'solar_azimuth': self.solar_azimuth,
            'airmass': self.airmass,
        }, index=self.time_index)
        
        # Add flags as columns
        for flag_name, flag_array in self.flags.items():
            df[flag_name] = flag_array
        
        return df


class PVGISWeatherSource:
    """PVGIS-backed weather source producing hourly POA and ambient temperature."""

    # Known column name variants from PVGIS/iotools
    _COL_MAP = {
        "poa": ["G(i)", "poa_global", "POA", "Gpoa", "poa"],  # plane-of-array global
        "ghi": ["G(h)", "ghi", "GHI"],
        "dni": ["Gb(n)", "dni", "DNI", "Gbn"],
        "dhi": ["Gd(h)", "dhi", "DHI", "Gdh"],
        "temp_c": ["T2m", "temp_air", "Temp", "temperature", "Ta"],
    }

    def fetch(self, site: SiteLike, year: int, geometry: GeometryLike) -> WeatherTimeseries:
        """Fetch hourly all-sky POA and ambient temperature for a full year from PVGIS.

        Parameters
        ----------
        site : SiteLike
            Site with attributes lat [deg], lon [deg], elevation [m].
        year : int
            Calendar year to fetch (UTC).
        geometry : GeometryLike
            Plane geometry with tilt_deg [°] and azimuth_deg [°].

        Returns
        -------
        WeatherTimeseries
            Gap-free hourly POA [W m^-2], ambient temperature [K], and flags.
        """
        # 1) Canonical UTC hourly index for the entire year (ZoneInfo to ensure tz.key is present)
        tz_utc = ZoneInfo("UTC")
        start = pd.Timestamp(f"{year}-01-01 00:00:00", tz=tz_utc)
        end_excl = pd.Timestamp(f"{year+1}-01-01 00:00:00", tz=tz_utc)
        canonical_index = pd.date_range(start, end_excl, freq="h", inclusive="left")

        # 2) Retrieve PVGIS hourly data
        data, meta = iotools.get_pvgis_hourly(
            latitude=site.lat,
            longitude=site.lon,
            start=year,
            end=year,
            outputformat="json",
            raddatabase="PVGIS-SARAH3",
            components=False,
            surface_tilt=float(geometry.tilt_deg),
            surface_azimuth=float(geometry.azimuth_deg),
        )

        df = data.copy()

        # 3) Round timestamps to nearest hour and ensure UTC timezone
        df.index = df.index.round('h')
        if df.index.tz is None:
            df.index = df.index.tz_localize(tz_utc)
        else:
            df.index = df.index.tz_convert(tz_utc)

        # Save original UTC index BEFORE reindexing, to build the input_missing flag
        original_index_utc = df.index

        # 4) Collect raw columns by flexible names
        def pick(colnames: list[str], frame: pd.DataFrame) -> Optional[pd.Series]:
            for name in colnames:
                if name in frame.columns:
                    return frame[name]
            return None

        poa_series = pick(self._COL_MAP["poa"], df)
        ghi_series = pick(self._COL_MAP["ghi"], df)
        dni_series = pick(self._COL_MAP["dni"], df)
        dhi_series = pick(self._COL_MAP["dhi"], df)
        temp_c_series = pick(self._COL_MAP["temp_c"], df)

        # 5) Reindex to canonical (hourly, gap-free)
        df = df.reindex(canonical_index)

        # Build input_missing flag based on data presence
        present = pd.Series(False, index=canonical_index)
        present.loc[original_index_utc.intersection(canonical_index)] = True
        input_missing = (~present).to_numpy()

        # 6) Compute solar position ONCE (needed for POA transposition and output)
        solpos = solarposition.get_solarposition(
            time=canonical_index, latitude=site.lat, longitude=site.lon, altitude=site.elevation
        )

        # 7) If no direct POA, compute from GHI/DNI/DHI using transposition
        if poa_series is None:
            ghi = (
                ghi_series.reindex(canonical_index) if ghi_series is not None else pd.Series(0.0, index=canonical_index)
            ).astype(float)
            dni = (
                dni_series.reindex(canonical_index) if dni_series is not None else pd.Series(0.0, index=canonical_index)
            ).astype(float)
            dhi = (
                dhi_series.reindex(canonical_index) if dhi_series is not None else pd.Series(0.0, index=canonical_index)
            ).astype(float)

            # Use already-computed solpos for transposition
            poa_components = irradiance.get_total_irradiance(
                surface_tilt=float(geometry.tilt_deg),
                surface_azimuth=float(geometry.azimuth_deg),
                solar_zenith=solpos["apparent_zenith"],
                solar_azimuth=solpos["azimuth"],
                dni=dni,
                ghi=ghi,
                dhi=dhi,
                albedo=0.2,
            )
            poa = poa_components["poa_global"].astype(float).to_numpy()
            ghi_arr = ghi.to_numpy()
            dni_arr = dni.to_numpy()
            dhi_arr = dhi.to_numpy()
        else:
            # Use provided POA; also carry optional components if present
            poa = poa_series.reindex(canonical_index).astype(float).to_numpy()
            ghi_arr = ghi_series.reindex(canonical_index).astype(float).to_numpy() if ghi_series is not None else None
            dni_arr = dni_series.reindex(canonical_index).astype(float).to_numpy() if dni_series is not None else None
            dhi_arr = dhi_series.reindex(canonical_index).astype(float).to_numpy() if dhi_series is not None else None

        # 8) Ambient temperature [K] with forward fill and fallback
        if temp_c_series is not None:
            # Forward fill missing values first
            temp_filled = temp_c_series.ffill().reindex(canonical_index).ffill().bfill()
            T_amb = temp_filled.astype(float).to_numpy() + 273.15
        else:
            # Use 273.15 K (0°C) as fallback per contract
            T_amb = np.full(canonical_index.size, 273.15, dtype=float)

        # 9) Clip irradiances and fill NaNs per policy
        poa = np.clip(poa, 0.0, np.inf)
        if ghi_arr is not None:
            ghi_arr = np.clip(ghi_arr, 0.0, np.inf)
        if dni_arr is not None:
            dni_arr = np.clip(dni_arr, 0.0, np.inf)
        if dhi_arr is not None:
            dhi_arr = np.clip(dhi_arr, 0.0, np.inf)

        # Replace NaNs: irradiances -> 0
        nan_poa = ~np.isfinite(poa)
        if nan_poa.any():
            poa[nan_poa] = 0.0
        if ghi_arr is not None:
            ghi_arr[~np.isfinite(ghi_arr)] = 0.0
        if dni_arr is not None:
            dni_arr[~np.isfinite(dni_arr)] = 0.0
        if dhi_arr is not None:
            dhi_arr[~np.isfinite(dhi_arr)] = 0.0

        # Temperatures: ffill then fallback to 273.15 K
        if np.isnan(T_amb).any():
            T_series = pd.Series(T_amb, index=canonical_index).ffill()
            T_amb = T_series.to_numpy()
            T_amb[~np.isfinite(T_amb)] = 273.15

        # 10) Extract solar position and compute airmass
        # Solar position was already computed in step 6 (for POA transposition if needed)
        
        # Extract solar position arrays
        solar_elevation = solpos["apparent_elevation"].to_numpy(dtype=float)
        solar_azimuth = solpos["azimuth"].to_numpy(dtype=float)
        
        # Compute relative air mass
        from pvlib import atmosphere
        airmass = atmosphere.get_relative_airmass(solpos["apparent_zenith"]).to_numpy(dtype=float)
        
        # Clip airmass to physically reasonable range
        # Values > 20 occur at very low sun angles (near horizon) and are numerically unstable
        airmass = np.clip(airmass, 1.0, 20.0)
        
        # Night flag: sun below horizon
        night = solar_elevation <= 0.0

        # 10) Combine all flags
        flags = {
            "night": night,  # True when sun is below horizon
            "input_missing": input_missing,  # True for hours missing in original data
            "unit_mismatch": np.zeros_like(night, dtype=bool),  # Always False as we handle conversions
        }

        meta_out: Dict[str, Any] = {
            "source": "PVGIS",
            "site": {"lat": site.lat, "lon": site.lon, "elevation": site.elevation},
            "geometry": {"tilt_deg": geometry.tilt_deg, "azimuth_deg": geometry.azimuth_deg},
            "pvgis": {"meta": meta},
        }

        return WeatherTimeseries(
            time_index=canonical_index,
            T_amb=T_amb,
            poa_global=poa,
            ghi=ghi_arr,
            dni=dni_arr,
            dhi=dhi_arr,
            solar_elevation=solar_elevation,
            solar_azimuth=solar_azimuth,
            airmass=airmass,
            flags=flags,
            meta=meta_out,
        )
