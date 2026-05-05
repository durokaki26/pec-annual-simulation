# tests/solar/test_spectrl2_model.py
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from simulation.core.numerics import trapz_weights
from simulation.solar.spectrl2_model import AtmosParams, SPECTRL2SpectrumModel


class _Site:
    lat = 48.137
    lon = 11.575
    elevation = 520.0


class _Geom:
    tilt_deg = 30.0
    azimuth_deg = 180.0


@pytest.fixture
def time_index_utc():
    # Use a short 24h index to keep tests fast
    return pd.date_range("2024-06-21 00:00", "2024-06-22 00:00", freq="h", tz="UTC", inclusive="left")


@pytest.fixture
def atmos():
    return AtmosParams(ozone_atm_cm=0.3, pwv_cm=1.5, aod500=0.1, albedo=0.2)


def test_shape_properties(time_index_utc, atmos, monkeypatch):
    # Monkeypatch pvlib.spectrum.spectrl2 to return a simple synthetic spectrum
    def _fake_spectrl2(**kwargs):
        wl = np.linspace(280, 2000, 500)
        # Simple bell-shaped spectrum; separate components
        poa_direct = np.exp(-0.5 * ((wl - 600) / 150) ** 2)
        poa_sky_diffuse = 0.3 * np.exp(-0.5 * ((wl - 700) / 200) ** 2)
        poa_ground_diffuse = 0.05 * np.ones_like(wl)
        return pd.DataFrame(
            {
                "wavelength": wl,
                "poa_direct": poa_direct,
                "poa_sky_diffuse": poa_sky_diffuse,
                "poa_ground_diffuse": poa_ground_diffuse,
            }
        )

    import pvlib.spectrum as _spec

    monkeypatch.setattr(_spec, "spectrl2", _fake_spectrl2)

    model = SPECTRL2SpectrumModel()
    wl, shape = model.compute_shape(
        time_index=time_index_utc, site=_Site(), geometry=_Geom(), atmos=atmos, wl_bounds=(300, 1100), wl_step_nm=5.0
    )

    # Grid correctness
    assert wl.ndim == 1 and wl.size > 0
    assert np.all(np.diff(wl) > 0)
    assert shape.shape == (len(time_index_utc), wl.size)

    # Non-negativity
    assert (shape >= 0.0).all()

    # Integrals
    w = trapz_weights(wl)
    # Identify day hours roughly: take any row with non-zero sum
    sums = shape.sum(axis=1)
    day_rows = np.where(sums > 0)[0]
    night_rows = np.where(sums == 0)[0]

    for t in day_rows[:5]:  # sample a few rows
        integral = float(np.sum(shape[t] * w))
        assert abs(1.0 - integral) <= 1e-6

    for t in night_rows:
        assert np.all(shape[t] == 0.0)


def test_all_night(time_index_utc, atmos, monkeypatch):
    # Force all-night by placing site at extreme latitude and date in polar night
    class _SitePolar:
        lat = 75.0
        lon = 0.0
        elevation = 0.0

    def _fake_spectrl2(**kwargs):
        # Should not be called for night rows, but keep a stub
        wl = np.linspace(300, 1100, 10)
        return pd.DataFrame({"wavelength": wl, "poa_direct": np.zeros_like(wl)})

    import pvlib.spectrum as _spec

    monkeypatch.setattr(_spec, "spectrl2", _fake_spectrl2)

    model = SPECTRL2SpectrumModel()
    wl, shape = model.compute_shape(
        time_index=pd.date_range("2024-12-21", periods=24, freq="h", tz="UTC"),
        site=_SitePolar(),
        geometry=_Geom(),
        atmos=atmos,
        wl_bounds=(300, 1100),
        wl_step_nm=10.0,
    )

    assert np.all(shape.sum(axis=1) == 0.0)
