"""
Weather package.

Public API:
- PVGISWeatherSource: fetch hourly weather data + solar position from PVGIS
- WeatherTimeseries: complete input data container (weather + solar position)

WeatherTimeseries includes:
- Weather: T_amb, POA, DNI, DHI, GHI
- Solar position: elevation, azimuth, airmass
- Flags: night, input_missing
"""

from .pvgis_api import PVGISWeatherSource, WeatherTimeseries

__all__ = ["PVGISWeatherSource", "WeatherTimeseries"]
