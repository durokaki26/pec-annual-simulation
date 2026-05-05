# tests/test_degradation.py
"""
Tests for degradation module.

Tests cover:
1. Unit tests for calculate_offset()
2. Unit tests for update()
3. Temperature acceleration (Arrhenius)
4. Edge cases and validation
"""

import pytest
import numpy as np

from simulation.degradation import DegradationTracker


# ============================================================================
# UNIT TESTS: calculate_offset
# ============================================================================

def test_eta_offset_zero_charge():
    """Zero cumulative charge should give zero offset."""
    tracker = DegradationTracker(k_deg=1e-4)
    eta = tracker.calculate_offset()
    assert eta == 0.0


def test_eta_offset_linear_scaling():
    """Overpotential should scale linearly with Q_cumulative."""
    k_deg = 1e-4  # V·cm²/A·h
    tracker = DegradationTracker(k_deg=k_deg)

    tracker.Q_cumulative = 10.0
    eta1 = tracker.calculate_offset()
    assert eta1 == pytest.approx(0.001, abs=1e-9)  # 1 mV

    tracker.Q_cumulative = 100.0
    eta2 = tracker.calculate_offset()
    assert eta2 == pytest.approx(0.01, abs=1e-9)  # 10 mV
    
    # Should be exactly 10× ratio
    assert eta2 / eta1 == pytest.approx(10.0, abs=1e-9)


def test_eta_offset_different_k_deg():
    """Different k_deg values should give proportional results."""
    Q = 50.0  # A·h/cm²
    tracker_opt = DegradationTracker(k_deg=1e-4)
    tracker_real = DegradationTracker(k_deg=5e-4)
    tracker_pess = DegradationTracker(k_deg=1e-3)
    tracker_opt.Q_cumulative = Q
    tracker_real.Q_cumulative = Q
    tracker_pess.Q_cumulative = Q

    eta_optimistic = tracker_opt.calculate_offset()
    eta_realistic = tracker_real.calculate_offset()
    eta_pessimistic = tracker_pess.calculate_offset()
    
    # Ratios should match k_deg ratios
    assert eta_realistic / eta_optimistic == pytest.approx(5.0, abs=1e-6)
    assert eta_pessimistic / eta_optimistic == pytest.approx(10.0, abs=1e-6)


def test_eta_offset_typical_values():
    """Test with typical operational values."""
    # After 1 year at 15 mA/cm² average
    # Q ≈ 15 mA/cm² × 8760 h = 131.4 A·h/cm²
    Q_typical_year = 131.4
    k_deg_realistic = 5e-4
    tracker = DegradationTracker(k_deg=k_deg_realistic)
    tracker.Q_cumulative = Q_typical_year

    eta = tracker.calculate_offset()
    
    # Expected: ~66 mV
    assert eta == pytest.approx(0.0657, abs=1e-3)
    assert 0.05 < eta < 0.10  # Reasonable range


# ============================================================================
# UNIT TESTS: update (no temperature)
# ============================================================================

def test_charge_accumulation_single_step():
    """Single time step should accumulate j_op × dt."""
    tracker = DegradationTracker(k_deg=1e-4)
    tracker.update(j_op=0.01, dt=1.0)
    assert tracker.Q_cumulative == pytest.approx(0.01, abs=1e-9)


def test_charge_accumulation_multiple_steps():
    """Multiple steps should accumulate correctly."""
    tracker = DegradationTracker(k_deg=1e-4)

    for _ in range(10):
        tracker.update(j_op=0.01, dt=1.0)

    assert tracker.Q_cumulative == pytest.approx(0.1, abs=1e-9)


def test_charge_accumulation_varying_current():
    """Should work with varying current densities."""
    tracker = DegradationTracker(k_deg=1e-4)

    tracker.update(j_op=0.005, dt=1.0)
    assert tracker.Q_cumulative == pytest.approx(0.005, abs=1e-9)

    tracker.update(j_op=0.015, dt=1.0)
    assert tracker.Q_cumulative == pytest.approx(0.020, abs=1e-9)

    tracker.update(j_op=0.020, dt=1.0)
    assert tracker.Q_cumulative == pytest.approx(0.040, abs=1e-9)


def test_charge_accumulation_fractional_timestep():
    """Should work with dt ≠ 1 hour."""
    tracker = DegradationTracker(k_deg=1e-4)

    tracker.update(j_op=0.01, dt=0.5)
    assert tracker.Q_cumulative == pytest.approx(0.005, abs=1e-9)

    tracker = DegradationTracker(k_deg=1e-4)
    tracker.update(j_op=0.01, dt=2.0)
    assert tracker.Q_cumulative == pytest.approx(0.02, abs=1e-9)


def test_charge_accumulation_zero_current():
    """Zero current should not accumulate charge."""
    tracker = DegradationTracker(k_deg=1e-4)
    tracker.Q_cumulative = 5.0
    tracker.update(j_op=0.0, dt=1.0)
    assert tracker.Q_cumulative == 5.0  # Unchanged


# ============================================================================
# TEMPERATURE ACCELERATION TESTS
# ============================================================================

def test_temperature_no_acceleration_at_Tref():
    """At T = T_ref, no acceleration should occur."""
    T_ref = 298.15  # K
    E_a = 0.05  # eV
    tracker = DegradationTracker(k_deg=1e-4, E_a=E_a, T_ref=T_ref)
    tracker.update(j_op=0.01, dt=1.0, T=T_ref)

    # Should be same as without acceleration
    assert tracker.Q_cumulative == pytest.approx(0.01, abs=1e-9)


def test_temperature_acceleration_higher_T():
    """Higher temperature should accelerate degradation (k_T > 1)."""
    T_ref = 298.15  # 25°C
    T_hot = 323.15  # 50°C
    E_a = 0.05  # eV
    
    tracker_ref = DegradationTracker(k_deg=1e-4, E_a=E_a, T_ref=T_ref)
    tracker_hot = DegradationTracker(k_deg=1e-4, E_a=E_a, T_ref=T_ref)
    tracker_ref.update(j_op=0.01, dt=1.0, T=T_ref)
    tracker_hot.update(j_op=0.01, dt=1.0, T=T_hot)
    
    # Hot should accumulate more
    assert tracker_hot.Q_cumulative > tracker_ref.Q_cumulative
    
    # With E_a = 0.05 eV, 25°C → 50°C should give ~20% increase
    ratio = tracker_hot.Q_cumulative / tracker_ref.Q_cumulative
    assert 1.15 < ratio < 1.30


def test_temperature_acceleration_lower_T():
    """Lower temperature should slow degradation (k_T < 1)."""
    T_ref = 298.15  # 25°C
    T_cold = 273.15  # 0°C
    E_a = 0.05  # eV
    tracker_ref = DegradationTracker(k_deg=1e-4, E_a=E_a, T_ref=T_ref)
    tracker_cold = DegradationTracker(k_deg=1e-4, E_a=E_a, T_ref=T_ref)
    tracker_ref.update(j_op=0.01, dt=1.0, T=T_ref)
    tracker_cold.update(j_op=0.01, dt=1.0, T=T_cold)

    # Cold should accumulate less
    assert tracker_cold.Q_cumulative < tracker_ref.Q_cumulative


def test_temperature_acceleration_disabled():
    """E_a = 0 should disable temperature effects."""
    T_ref = 298.15
    T_hot = 323.15
    tracker_ref = DegradationTracker(k_deg=1e-4, E_a=0.0, T_ref=T_ref)
    tracker_hot = DegradationTracker(k_deg=1e-4, E_a=0.0, T_ref=T_ref)
    tracker_ref.update(j_op=0.01, dt=1.0, T=T_ref)
    tracker_hot.update(j_op=0.01, dt=1.0, T=T_hot)

    # Should be identical (no acceleration)
    assert tracker_hot.Q_cumulative == pytest.approx(tracker_ref.Q_cumulative, abs=1e-12)


def test_temperature_acceleration_strong_Ea():
    """Higher E_a should give stronger temperature dependence."""
    T_ref = 298.15
    T_hot = 323.15
    tracker_weak = DegradationTracker(k_deg=1e-4, E_a=0.01, T_ref=T_ref)
    tracker_strong = DegradationTracker(k_deg=1e-4, E_a=0.1, T_ref=T_ref)
    tracker_weak.update(j_op=0.01, dt=1.0, T=T_hot)
    tracker_strong.update(j_op=0.01, dt=1.0, T=T_hot)

    # Strong E_a should accelerate more
    assert tracker_strong.Q_cumulative > tracker_weak.Q_cumulative


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

def test_full_degradation_cycle():
    """Simulate realistic degradation over 1000 hours."""
    tracker = DegradationTracker(k_deg=5e-4)
    j_op = 0.015  # 15 mA/cm²
    T = 298.15  # K

    eta_values = []
    for _ in range(1000):
        tracker.update(j_op=j_op, dt=1.0, T=T)
        eta_values.append(tracker.calculate_offset())

    assert tracker.Q_cumulative == pytest.approx(15.0, abs=1e-6)

    eta_final = eta_values[-1]
    assert eta_final == pytest.approx(0.0075, abs=1e-6)

    assert all(eta_values[i] <= eta_values[i+1] for i in range(len(eta_values)-1))


def test_scenario_comparison():
    """Compare optimistic vs pessimistic degradation scenarios."""
    hours = 8760  # 1 year
    j_op_avg = 0.012  # 12 mA/cm² average
    
    scenarios = {
        "optimistic": 1e-4,
        "realistic": 5e-4,
        "pessimistic": 1e-3,
    }
    
    results = {}
    
    for name, k_deg in scenarios.items():
        tracker = DegradationTracker(k_deg=k_deg)
        for _ in range(hours):
            tracker.update(j_op=j_op_avg, dt=1.0)
        
        results[name] = tracker.calculate_offset()
    
    # Sanity checks
    assert results["optimistic"] < results["realistic"] < results["pessimistic"]
    
    # Ratios should match k_deg ratios
    ratio = results["pessimistic"] / results["optimistic"]
    assert ratio == pytest.approx(10.0, abs=1e-6)


def test_climate_comparison():
    """Compare hot vs cool climate degradation."""
    hours = 8760
    j_op = 0.015  # 15 mA/cm²
    k_deg = 5e-4
    E_a = 0.05  # eV
    
    tracker_cool = DegradationTracker(k_deg=k_deg, E_a=E_a, T_ref=298.15)
    tracker_hot = DegradationTracker(k_deg=k_deg, E_a=E_a, T_ref=298.15)
    for _ in range(hours):
        tracker_cool.update(j_op=j_op, dt=1.0, T=293.15)
        tracker_hot.update(j_op=j_op, dt=1.0, T=303.15)
    
    assert tracker_hot.Q_cumulative > tracker_cool.Q_cumulative
    
    eta_cool = tracker_cool.calculate_offset()
    eta_hot = tracker_hot.calculate_offset()
    
    assert eta_hot > eta_cool
    
    ratio = eta_hot / eta_cool
    assert 1.05 < ratio < 1.30  # 5-30% more degradation


# ============================================================================
# EDGE CASES AND VALIDATION
# ============================================================================

def test_negative_Q_not_possible():
    """Charge cannot go negative (physical constraint)."""
    # Starting from 0, even with negative j (which shouldn't happen)
    tracker = DegradationTracker(k_deg=1e-4)
    tracker.update(j_op=-0.01, dt=1.0)

    # Function doesn't prevent this, but in real simulation j_op >= 0
    # This documents expected behavior
    assert tracker.Q_cumulative < 0  # Would need validation at pipeline level


def test_very_large_Q():
    """Function should handle large Q values (multi-year)."""
    tracker = DegradationTracker(k_deg=5e-4)
    tracker.Q_cumulative = 1000.0
    eta = tracker.calculate_offset()
    
    assert eta == pytest.approx(0.5, abs=1e-6)  # 500 mV
    assert np.isfinite(eta)


def test_very_small_k_deg():
    """Very stable catalyst (k_deg → 0) should give negligible degradation."""
    tracker = DegradationTracker(k_deg=1e-10)
    tracker.Q_cumulative = 100.0
    eta = tracker.calculate_offset()
    
    assert eta < 1e-6  # < 1 µV, effectively zero


def test_temperature_extreme_hot():
    """Very hot temperature should give strong acceleration."""
    T_extreme = 373.15  # 100°C (boiling water)
    T_ref = 298.15
    E_a = 0.1
    tracker = DegradationTracker(k_deg=1e-4, E_a=E_a, T_ref=T_ref)
    tracker.update(j_op=0.01, dt=1.0, T=T_extreme)

    # Should be significantly accelerated
    assert tracker.Q_cumulative > 0.02  # More than 2× normal


def test_unit_consistency():
    """Verify unit consistency: [V] = [V·cm²/A·h] × [A·h/cm²]"""
    # Dimensional analysis
    Q_units = "A·h/cm²"  # Charge density
    k_deg_units = "V·cm²/A·h"  # Degradation rate
    eta_units = "V"  # Result
    
    # Units cancel: V·cm²/A·h × A·h/cm² = V ✓
    
    # Numeric check
    Q = 10.0  # A·h/cm²
    k_deg = 1e-4  # V·cm²/A·h
    tracker = DegradationTracker(k_deg=k_deg)
    tracker.Q_cumulative = Q
    eta = tracker.calculate_offset()
    
    # Result in V
    assert isinstance(eta, float)
    assert 0.0 <= eta <= 10.0  # Reasonable voltage range


def test_estimate_half_life_defaults():
    """Half-life estimate should decrease with larger k_deg."""
    tracker_fast = DegradationTracker(k_deg=5e-4)
    tracker_slow = DegradationTracker(k_deg=1e-4)

    t_half_fast = tracker_fast.estimate_half_life()
    t_half_slow = tracker_slow.estimate_half_life()

    # Higher k_deg shortens half-life
    assert t_half_fast < t_half_slow

    # Sanity check against analytical value (hours)
    assert t_half_fast == pytest.approx(14400.0, rel=1e-3)
