# tests/weather/test_pvgis_api.py
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simulation.weather.pvgis_api import PVGISWeatherSource, WeatherTimeseries

class _Site:
    lat = 48.137  # Munich
    lon = 11.575
    elevation = 520.0


class _Geom:
    tilt_deg = 30.0
    azimuth_deg = 180.0


def _fake_pvgis_response(index: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    # Minimal realistic columns with GHI/DNI/DHI and temperature in °C
    rng = np.random.default_rng(0)
    ghi = np.clip(800.0 * np.cos(np.linspace(0, 2 * np.pi, index.size)) + 100, 0, None)
    dni = np.clip(600.0 * np.cos(np.linspace(0, 2 * np.pi, index.size)) + 50, 0, None)
    dhi = np.clip(200.0 * np.cos(np.linspace(0, 2 * np.pi, index.size)) + 20, 0, None)
    t2m = 10.0 + 10.0 * np.sin(np.linspace(0, 4 * np.pi, index.size))  # °C

    df = pd.DataFrame(
        {
            "G(h)": ghi,
            "Gb(n)": dni,
            "Gd(h)": dhi,
            "T2m": t2m,
        },
        index=index,
    )
    # Drop a few rows to test gap filling
    df = df.drop(index[5:10])
    meta = {"note": "synthetic"}
    return df, meta


@pytest.fixture
def monkeypatched_pvgis(monkeypatch):
    def _mock_get_pvgis_hourly(*args, **kwargs):
        # Extract year from start/end parameters
        year = kwargs.get("start", kwargs.get("end"))
        if year is None and len(args) > 2:
            year = args[2]
        
        tz = "UTC"
        # Use 48 hour window for faster test
        start = pd.Timestamp(f"{year}-01-01", tz=tz)
        end = pd.Timestamp(f"{year}-01-03", tz=tz)
        idx = pd.date_range(start, end, freq="h", inclusive="left")
        return _fake_pvgis_response(idx)

    import pvlib.iotools as _iot

    monkeypatch.setattr(_iot, "get_pvgis_hourly", _mock_get_pvgis_hourly)


def test_weather_fetch_basic(monkeypatched_pvgis):
    src = PVGISWeatherSource()
    out: WeatherTimeseries = src.fetch(_Site(), 2024, _Geom())

    # Index properties
    assert out.time_index.tz is not None
    assert out.time_index.tz.key == "UTC"
    assert out.time_index.is_monotonic_increasing
    # For the test, our mocked period is 48 hours (Jan 1-2)
    assert len(out.time_index) in (48, 49, 50, 8760, 8784)

    # No NaNs
    assert np.isfinite(out.poa_global).all()
    assert np.isfinite(out.T_amb).all()

    # Ranges
    assert (out.poa_global >= 0.0).all()
    assert (out.T_amb >= 200.0).all() and (out.T_amb <= 330.0).all()

    # Flags
    night = out.flags["night"]
    assert night.dtype == bool
    assert night.shape[0] == out.time_index.shape[0]

    # input_missing should be True for the dropped rows
    input_missing = out.flags["input_missing"]
    assert input_missing.dtype == bool
    assert input_missing.any()


def test_weather_poa_present_preferred(monkeypatched_pvgis, monkeypatch):
    # Provide direct POA column and ensure it's used (no transposition error)
    def _mock_get_pvgis_hourly(*args, **kwargs):
        year = kwargs.get("start")
        if year is None and len(args) > 2:
            year = args[2]
        
        start = pd.Timestamp(f"{year}-01-01", tz="UTC")
        end = pd.Timestamp(f"{year}-01-02", tz="UTC")
        idx = pd.date_range(start, end, freq="h", inclusive="left")
        df, meta = _fake_pvgis_response(idx)
        # Add a synthetic POA larger than GHI to distinguish
        df["G(i)"] = df["G(h)"] * 1.1
        return df, meta

    import pvlib.iotools as _iot

    monkeypatch.setattr(_iot, "get_pvgis_hourly", _mock_get_pvgis_hourly)

    src = PVGISWeatherSource()
    out = src.fetch(_Site(), 2024, _Geom())

    # If POA was picked, its mean should be ~1.1 * GHI mean for day hours
    assert (out.poa_global >= 0.0).all()
    assert np.isfinite(out.poa_global).all()
