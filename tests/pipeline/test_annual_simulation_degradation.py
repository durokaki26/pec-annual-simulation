"""
Integration tests for DegradationTracker in annual pipeline simulation.

Tests verify:
- Degradation tracking with DegradationTracker
- Single-year and multi-year simulations
- Scenario differentiation (different k_deg values)
- State persistence across years
- Checkpointing (state_dict save/load)
"""

import pytest
import numpy as np
import pandas as pd
from datetime import datetime

from simulation.pipeline.annual_simulation import run_annual_simulation
from simulation.degradation import DegradationTracker
from simulation.semiconductor import TandemCell, SingleJunctionCell
from simulation.kinetics.butler_volmer import ButlerVolmerParams
from simulation.ohmic.resistance import OhmicParams


class TestDegradationTracker:
    """Test DegradationTracker class functionality."""
    
    def test_tracker_initialization(self):
        """Test: Tracker initializes with correct state."""
        tracker = DegradationTracker(k_deg=5e-4, E_a=0.0, T_ref=298.15)
        
        assert tracker.k_deg == 5e-4
        assert tracker.E_a == 0.0
        assert tracker.T_ref == 298.15
        assert tracker.Q_cumulative == 0.0
    
    def test_tracker_calculate_offset(self):
        """Test: calculate_offset() returns correct value."""
        tracker = DegradationTracker(k_deg=1e-4)
        
        # Fresh catalyst
        eta_offset = tracker.calculate_offset()
        assert eta_offset == pytest.approx(0.0, abs=1e-9)
        
        # Manually set Q_cumulative and check
        tracker.Q_cumulative = 100.0  # A·h/cm²
        eta_offset = tracker.calculate_offset()
        assert eta_offset == pytest.approx(1e-2, rel=1e-9)  # 1e-4 * 100 = 0.01 V
    
    def test_tracker_update(self):
        """Test: update() increments Q_cumulative correctly."""
        tracker = DegradationTracker(k_deg=5e-4)
        
        # Initial state
        assert tracker.Q_cumulative == 0.0
        
        # Update for 1 hour at 10 mA/cm², 25°C, no temperature effect
        tracker.update(j_op=0.010, dt=1.0, T=298.15)
        assert tracker.Q_cumulative == pytest.approx(0.010, rel=1e-9)
        
        # Update again
        tracker.update(j_op=0.010, dt=1.0, T=298.15)
        assert tracker.Q_cumulative == pytest.approx(0.020, rel=1e-9)
    
    def test_tracker_state_dict(self):
        """Test: state_dict property returns correct state."""
        tracker = DegradationTracker(k_deg=5e-4, E_a=0.05, T_ref=298.15)
        tracker.Q_cumulative = 42.5
        
        state = tracker.state_dict
        
        assert isinstance(state, dict)
        assert state['Q_cumulative'] == 42.5
        assert state['k_deg'] == 5e-4
        assert state['E_a'] == 0.05
        assert state['T_ref'] == 298.15
    
    def test_tracker_load_state(self):
        """Test: load_state() restores tracker state."""
        tracker1 = DegradationTracker(k_deg=1e-4)
        tracker1.Q_cumulative = 123.45
        
        # Save state
        state = tracker1.state_dict
        
        # Create new tracker and load state
        tracker2 = DegradationTracker(k_deg=5e-4)  # Different k_deg initially
        tracker2.load_state(state)
        
        # Should match tracker1
        assert tracker2.k_deg == 1e-4
        assert tracker2.Q_cumulative == 123.45
    
    def test_tracker_from_config(self):
        """Test: from_config() creates tracker from config object."""
        from simulation.config.simulation_config import DegradationConfig
        
        # Enabled config
        config_enabled = DegradationConfig(enabled=True, k_deg=5e-4, E_a=0.05)
        tracker = DegradationTracker.from_config(config_enabled)
        
        assert tracker is not None
        assert tracker.k_deg == 5e-4
        assert tracker.E_a == 0.05
        
        # Disabled config
        config_disabled = DegradationConfig(enabled=False)
        tracker_none = DegradationTracker.from_config(config_disabled)
        
        assert tracker_none is None


class TestAnnualSimulationWithDegradation:
    """Integration tests for degradation in annual simulation."""
    
    @pytest.fixture
    def weather_data(self):
        """Synthetic annual weather data."""
        hours = 720  # one month to keep test runtime low
        dates = pd.date_range('2023-01-01', periods=hours, freq='h', tz='UTC')
        
        # Sinusoidal irradiance (summer peak, winter low)
        day_of_year = np.arange(hours) / 24
        G_poa = 800 + 400 * np.sin(2 * np.pi * day_of_year / 365)
        G_poa[G_poa < 0] = 0  # No negative irradiance
        
        # Temperature variation
        T_amb = 288 + 15 * np.sin(2 * np.pi * day_of_year / 365)
        
        df = pd.DataFrame({
            'T_amb': T_amb,
            'poa_global': G_poa,
            'airmass': np.ones(hours) * 1.5,
            'ni': np.ones(hours) * 800,
            'dhi': np.ones(hours) * 100,
        }, index=dates)
        
        return df
    
    @pytest.fixture
    def cell(self):
        """Standard tandem cell."""
        params_top = {
            'n': 1.5,
            'j_ph_ref': 18.0e-3,
            'Voc_ref': 1.0,
            'alpha_J': 0.0004,
            'beta_Voc': -0.002,
            'T_ref': 298.15,
            'G_ref': 1000.0,
            'Rs': 0.5
        }
        params_bot = {
            'n': 1.5,
            'j_ph_ref': 20.0e-3,
            'Voc_ref': 0.8,
            'alpha_J': 0.0004,
            'beta_Voc': -0.002,
            'T_ref': 298.15,
            'G_ref': 1000.0,
            'Rs': 0.5
        }
        top = SingleJunctionCell(params=params_top, Eg=1.9, use_spectral_correction=False)
        bottom = SingleJunctionCell(params=params_bot, Eg=1.1, use_spectral_correction=False)
        return TandemCell(top_cell=top, bottom_cell=bottom)
    
    @pytest.fixture
    def kinetics_params(self):
        """Standard kinetics."""
        return {
            'her': ButlerVolmerParams(
                i0_ref=1e-6,
                Ea=0.1,
                alpha_a=0.5,
                alpha_c=0.5,
                n_e=2,
            ),
            'oer': ButlerVolmerParams(
                i0_ref=1e-9,
                Ea=0.15,
                alpha_a=0.5,
                alpha_c=0.5,
                n_e=4,
            ),
        }
    
    @pytest.fixture
    def ohmic_params(self):
        """Standard ohmic resistance."""
        return OhmicParams(R_areal_ref=0.5, alpha=0.01, T_ref=298.15)
    
    def test_no_degradation_backward_compatible(self, weather_data, cell, kinetics_params, ohmic_params):
        """Test: degradation=None is backward compatible (no degradation)."""
        results = run_annual_simulation(
            weather_data=weather_data,
            cell=cell,
            kinetics_her=kinetics_params['her'],
            kinetics_oer=kinetics_params['oer'],
            ohmic_params=ohmic_params,
            degradation=None  # Explicit
        )
        
        # Should produce valid results
        assert results.avg_sth > 0
        assert results.annual_h2_kg > 0
        assert len(results.hourly) == len(weather_data)
        
        # Degradation columns should NOT be present
        assert 'eta_degradation' not in results.hourly.columns
        assert 'Q_cumulative' not in results.hourly.columns
    
    def test_degradation_reduces_sth(self, weather_data, cell, kinetics_params, ohmic_params):
        """Test: Degradation reduces STH compared to no degradation."""
        # No degradation
        results_no_deg = run_annual_simulation(
            weather_data=weather_data,
            cell=cell,
            kinetics_her=kinetics_params['her'],
            kinetics_oer=kinetics_params['oer'],
            ohmic_params=ohmic_params,
            degradation=None
        )
        
        # With degradation
        tracker = DegradationTracker(k_deg=5e-4)
        results_with_deg = run_annual_simulation(
            weather_data=weather_data,
            cell=cell,
            kinetics_her=kinetics_params['her'],
            kinetics_oer=kinetics_params['oer'],
            ohmic_params=ohmic_params,
            degradation=tracker
        )
        
        # Degradation should reduce STH
        assert results_no_deg.avg_sth > results_with_deg.avg_sth
        
        # Gap should be measurable; tolerance relaxed for shorter run
        # Note: Threshold reduced to 2.5e-4 after fixing double-counting bug in degradation
        gap = results_no_deg.avg_sth - results_with_deg.avg_sth
        assert gap > 2.5e-4, f"STH gap too small: {gap:.6f}"
    
    def test_scenario_ordering(self, weather_data, cell, kinetics_params, ohmic_params):
        """Test: Optimistic < Realistic < Pessimistic (in STH values)."""
        scenarios = {
            'optimistic': 1e-4,
            'realistic': 5e-4,
            'pessimistic': 1e-3,
        }
        
        results = {}
        for name, k_deg in scenarios.items():
            tracker = DegradationTracker(k_deg=k_deg)
            results[name] = run_annual_simulation(
                weather_data=weather_data,
                cell=cell,
                kinetics_her=kinetics_params['her'],
                kinetics_oer=kinetics_params['oer'],
                ohmic_params=ohmic_params,
                degradation=tracker
            )
        
        sth_opt = results['optimistic'].avg_sth
        sth_real = results['realistic'].avg_sth
        sth_pess = results['pessimistic'].avg_sth
        
        # STH should decrease with higher degradation
        assert sth_opt > sth_real > sth_pess, \
            f"STH ordering wrong: opt={sth_opt:.4f}, real={sth_real:.4f}, pess={sth_pess:.4f}"
        
        # Gaps should be noticeable; tolerance relaxed for shorter run
        # Note: Thresholds reduced to 1e-3 after fixing double-counting bug in degradation
        # (degradation offset now added once instead of twice)
        gap_opt_real = sth_opt - sth_real
        gap_real_pess = sth_real - sth_pess

        assert gap_opt_real > 1e-3, f"Gap opt-real too small: {gap_opt_real}"
        assert gap_real_pess > 1e-3, f"Gap real-pess too small: {gap_real_pess}"
    
    def test_degradation_columns_present(self, weather_data, cell, kinetics_params, ohmic_params):
        """Test: eta_degradation and Q_cumulative columns are present."""
        tracker = DegradationTracker(k_deg=5e-4)
        results = run_annual_simulation(
            weather_data=weather_data,
            cell=cell,
            kinetics_her=kinetics_params['her'],
            kinetics_oer=kinetics_params['oer'],
            ohmic_params=ohmic_params,
            degradation=tracker
        )
        
        # Degradation columns should exist
        assert 'eta_degradation' in results.hourly.columns
        assert 'Q_cumulative' in results.hourly.columns
        
        # Both should have one value per weather step
        expected_len = len(weather_data)
        assert len(results.hourly['eta_degradation']) == expected_len
        assert len(results.hourly['Q_cumulative']) == expected_len
    
    def test_q_cumulative_monotonic(self, weather_data, cell, kinetics_params, ohmic_params):
        """Test: Q_cumulative increases monotonically."""
        tracker = DegradationTracker(k_deg=5e-4)
        results = run_annual_simulation(
            weather_data=weather_data,
            cell=cell,
            kinetics_her=kinetics_params['her'],
            kinetics_oer=kinetics_params['oer'],
            ohmic_params=ohmic_params,
            degradation=tracker
        )
        
        Q = results.hourly['Q_cumulative'].values
        
        # Q should be monotonically non-decreasing
        dQ = np.diff(Q)
        assert np.all(dQ >= -1e-6), "Q_cumulative not monotonically increasing"
        
        # Q should grow over year
        assert Q[-1] > Q[0], "Q_cumulative should increase over year"
        
        # Final Q should match tracker state
        assert tracker.Q_cumulative == pytest.approx(Q[-1], rel=1e-4, abs=2e-2)


class TestMultiYearSimulation:
    """Test multi-year simulations with DegradationTracker."""
    
    @pytest.fixture
    def minimal_weather(self):
        """Minimal weather data for quick tests (100 hours)."""
        hours = 100
        dates = pd.date_range('2023-01-01', periods=hours, freq='h', tz='UTC')
        
        df = pd.DataFrame({
            'T_amb': np.ones(hours) * 298.15 + 10 * np.sin(2 * np.pi * np.arange(hours) / 24),
            'poa_global': np.ones(hours) * 800,
            'airmass': np.ones(hours) * 1.5,
            'ni': np.ones(hours) * 800,
            'dhi': np.ones(hours) * 100,
        }, index=dates)
        
        return df
    
    @pytest.fixture
    def cell(self):
        params_top = {
            'n': 1.5,
            'j_ph_ref': 18.0e-3,
            'Voc_ref': 1.0,
            'alpha_J': 0.0004,
            'beta_Voc': -0.002,
            'T_ref': 298.15,
            'G_ref': 1000.0,
            'Rs': 0.5
        }
        params_bot = {
            'n': 1.5,
            'j_ph_ref': 20.0e-3,
            'Voc_ref': 0.8,
            'alpha_J': 0.0004,
            'beta_Voc': -0.002,
            'T_ref': 298.15,
            'G_ref': 1000.0,
            'Rs': 0.5
        }
        top = SingleJunctionCell(params=params_top, Eg=1.9, use_spectral_correction=False)
        bottom = SingleJunctionCell(params=params_bot, Eg=1.1, use_spectral_correction=False)
        return TandemCell(top_cell=top, bottom_cell=bottom)
    
    def test_q_cumulative_persistence_across_years(self, minimal_weather, cell):
        """Test: Q_cumulative persists across multiple years."""
        tracker = DegradationTracker(k_deg=5e-4)
        
        Q_end_per_year = []
        
        # Simulate 3 years
        for year in range(3):
            results = run_annual_simulation(
                weather_data=minimal_weather,
                cell=cell,
                kinetics_her=ButlerVolmerParams(
                    i0_ref=1e-6,
                    Ea=0.1,
                    alpha_a=0.5,
                    alpha_c=0.5,
                    n_e=2,
                ),
                kinetics_oer=ButlerVolmerParams(
                    i0_ref=1e-9,
                    Ea=0.15,
                    alpha_a=0.5,
                    alpha_c=0.5,
                    n_e=4,
                ),
                ohmic_params=OhmicParams(R_areal_ref=0.5, alpha=0.01, T_ref=298.15),
                degradation=tracker
            )
            
            Q_end = tracker.Q_cumulative
            Q_end_per_year.append(Q_end)
        
        # Q should increase each year (accumulate)
        assert Q_end_per_year[0] > 0
        assert Q_end_per_year[1] > Q_end_per_year[0]
        assert Q_end_per_year[2] > Q_end_per_year[1]
        
        # Increments should be approximately equal (same weather)
        increment_1 = Q_end_per_year[1] - Q_end_per_year[0]
        increment_2 = Q_end_per_year[2] - Q_end_per_year[1]
        
        assert increment_1 == pytest.approx(increment_2, rel=0.05)
    
    def test_state_dict_checkpoint_round_trip(self, minimal_weather, cell):
        """Test: state_dict can be saved and restored."""
        tracker1 = DegradationTracker(k_deg=5e-4, E_a=0.05)
        
        # Simulate year 1
        results1 = run_annual_simulation(
            weather_data=minimal_weather,
            cell=cell,
            kinetics_her=ButlerVolmerParams(
                i0_ref=1e-6,
                Ea=0.1,
                alpha_a=0.5,
                alpha_c=0.5,
                n_e=2,
            ),
            kinetics_oer=ButlerVolmerParams(
                i0_ref=1e-9,
                Ea=0.15,
                alpha_a=0.5,
                alpha_c=0.5,
                n_e=4,
            ),
            ohmic_params=OhmicParams(R_areal_ref=0.5, alpha=0.01, T_ref=298.15),
            degradation=tracker1
        )
        
        Q_after_year1 = tracker1.Q_cumulative
        
        # Save checkpoint
        checkpoint = tracker1.state_dict
        
        # Create new tracker and restore
        tracker2 = DegradationTracker(k_deg=1e-4)  # Different params initially
        tracker2.load_state(checkpoint)
        
        # Should match tracker1
        assert tracker2.Q_cumulative == Q_after_year1
        assert tracker2.k_deg == 5e-4
        assert tracker2.E_a == 0.05
        
        # Simulate year 2 with restored tracker
        results2 = run_annual_simulation(
            weather_data=minimal_weather,
            cell=cell,
            kinetics_her=ButlerVolmerParams(
                i0_ref=1e-6,
                Ea=0.1,
                alpha_a=0.5,
                alpha_c=0.5,
                n_e=2,
            ),
            kinetics_oer=ButlerVolmerParams(
                i0_ref=1e-9,
                Ea=0.15,
                alpha_a=0.5,
                alpha_c=0.5,
                n_e=4,
            ),
            ohmic_params=OhmicParams(R_areal_ref=0.5, alpha=0.01, T_ref=298.15),
            degradation=tracker2
        )
        
        # Year 2 Q should be higher than year 1
        assert tracker2.Q_cumulative > Q_after_year1
