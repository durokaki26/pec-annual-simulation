# tests/solver/test_operating_point.py
"""
Tests for operating point solver.

These tests verify that the solver correctly finds the current density where
the voltage balance equation is satisfied, handles edge cases gracefully, and
sets appropriate diagnostic flags.
"""

import pytest
import numpy as np
from typing import Set

from simulation.solver.operating_point import (
    solve_operating_point,
    OperatingPointResult,
    J_SC_MIN
)
from simulation.semiconductor.single_junction_cell import SingleJunctionCell
from simulation.kinetics.butler_volmer import ButlerVolmerParams
from simulation.ohmic.resistance import OhmicParams


# Test parameters (realistic values for PEC system)
# Design principle: Voc should be just enough to overcome E_rev + losses
# At max current (jsc), expect ~200mV losses -> need Voc ≈ 1.23 + 0.2 = 1.43V minimum
# For comfortable operation, use Voc ≈ 1.6V for tandem cell
TEST_CELL_PARAMS = {
    'n': 1.5,
    'j_ph_ref': 0.030,  # 30 mA/cm²
    'Voc_ref': 1.6,     # Tandem cell Voc (realistic value)
    'alpha_J': 0.0004,
    'beta_Voc': -0.002,
    'T_ref': 298.15,
    'G_ref': 1000.0,
    'Rs': 0.2  
}

TEST_HER_PARAMS = ButlerVolmerParams(
    i0_ref=1e-3,   # A/cm² - moderate exchange current
    Ea=0.1,        # eV - lower activation energy
    alpha_a=0.5,
    alpha_c=0.5,
    n_e=2,
    T_ref=298.15
)

TEST_OER_PARAMS = ButlerVolmerParams(
    i0_ref=1e-4,   # A/cm² - moderate exchange current
    Ea=0.15,       # eV - lower activation energy
    alpha_a=0.5,
    alpha_c=0.5,
    n_e=4,
    T_ref=298.15
)

TEST_OHMIC_PARAMS = OhmicParams(
    R_areal_ref=0.1,  # Ω·cm² - low resistance
    T_ref=298.15,
    alpha=0.01  # K⁻¹
)


@pytest.fixture
def cell() -> SingleJunctionCell:
    """Create test cell."""
    return SingleJunctionCell(TEST_CELL_PARAMS, Eg=1.8, use_spectral_correction=False)


class TestBasicSolve:
    """Test basic solver functionality."""
    
    def test_normal_conditions(self, cell: SingleJunctionCell):
        """Test solver under normal operating conditions."""
        # Set typical conditions
        T, G, AM = 298.15, 1000.0, 1.5
        cell.update_conditions(T, G, AM)
        
        result = solve_operating_point(
            cell, T,
            TEST_HER_PARAMS,
            TEST_OER_PARAMS,
            TEST_OHMIC_PARAMS
        )
        
        # Basic checks
        assert result.j_op >= 0
        assert result.j_op <= cell.jsc()
        assert len(result.flags) == 0  # No errors
        
    def test_voltage_balance_closed(self, cell: SingleJunctionCell):
        """Test that voltage balance equation is satisfied."""
        T, G, AM = 298.15, 1000.0, 1.5
        cell.update_conditions(T, G, AM)
        
        result = solve_operating_point(
            cell, T,
            TEST_HER_PARAMS,
            TEST_OER_PARAMS,
            TEST_OHMIC_PARAMS,
            tol_V=1e-6
        )
        
        # Check residual
        assert result.residual < 1e-6
        
        # Verify balance: V_semi ≈ E_rev + eta_HER + eta_OER + dV_ohm
        loss_sum = result.E_rev + result.eta_HER + result.eta_OER + result.delta_V_ohm
        assert abs(result.V_semi - loss_sum) < 1e-6
        
    def test_j_op_within_bounds(self, cell: SingleJunctionCell):
        """Test that j_op is physically reasonable."""
        T, G, AM = 298.15, 1000.0, 1.5
        cell.update_conditions(T, G, AM)
        
        result = solve_operating_point(
            cell, T,
            TEST_HER_PARAMS,
            TEST_OER_PARAMS,
            TEST_OHMIC_PARAMS
        )
        
        # Must be between 0 and j_sc
        assert 0 <= result.j_op <= cell.jsc()
        
        # Should be below j_sc (losses reduce operating point)
        assert result.j_op < cell.jsc()


class TestEdgeCases:
    """Test edge cases and error handling."""
    
    def test_low_irradiance(self, cell: SingleJunctionCell):
        """Test behavior with very low irradiance (night)."""
        T, G, AM = 298.15, 0.0, 1.5  # No light
        cell.update_conditions(T, G, AM)
        
        result = solve_operating_point(
            cell, T,
            TEST_HER_PARAMS,
            TEST_OER_PARAMS,
            TEST_OHMIC_PARAMS
        )
        
        # Should return zero with flag
        assert result.j_op == 0.0
        assert "low_irradiance" in result.flags
        assert result.iterations == 0  # Solver not called
        
    def test_no_solution_high_losses(self, cell: SingleJunctionCell):
        """Test case where losses exceed available voltage."""
        T, G, AM = 298.15, 1000.0, 1.5
        cell.update_conditions(T, G, AM)
        
        # Extremely high kinetic losses
        high_loss_her = ButlerVolmerParams(
            i0_ref=1e-12,  # Very low i0 → high overpotential
            Ea=0.5,
            alpha_a=0.5,
            alpha_c=0.5,
            n_e=2,
            T_ref=298.15
        )
        
        high_loss_oer = ButlerVolmerParams(
            i0_ref=1e-13,
            Ea=0.6,
            alpha_a=0.5,
            alpha_c=0.5,
            n_e=4,
            T_ref=298.15
        )
        
        result = solve_operating_point(
            cell, T,
            high_loss_her,
            high_loss_oer,
            TEST_OHMIC_PARAMS
        )
        
        # Should return j_op ≈ 0 (practically zero, may be small numerical value)
        assert result.j_op < 1e-6, f"Expected near-zero j_op, got {result.j_op}"
        # Voltage terms should be defined
        assert result.V_semi > 0
        assert result.E_rev > 0
        
    def test_temperature_variation(self, cell: SingleJunctionCell):
        """Test solver across temperature range."""
        G, AM = 1000.0, 1.5
        temperatures = [273.15, 298.15, 323.15, 348.15]  # 0°C to 75°C
        
        results = []
        for T in temperatures:
            cell.update_conditions(T, G, AM)
            result = solve_operating_point(
                cell, T,
                TEST_HER_PARAMS,
                TEST_OER_PARAMS,
                TEST_OHMIC_PARAMS
            )
            results.append(result)
        
        # All should converge
        for result in results:
            assert result.residual < 1e-6
            assert "no_solution" not in result.flags
            
        # E_rev should decrease with temperature
        e_revs = [r.E_rev for r in results]
        assert e_revs[0] > e_revs[-1]  # Higher at low T
        
    def test_irradiance_scaling(self, cell: SingleJunctionCell):
        """Test solver response to varying irradiance."""
        T, AM = 298.15, 1.5
        # Use irradiances above low-irradiance threshold
        irradiances = [400, 600, 800, 1000, 1200]  
        
        j_ops = []
        for G in irradiances:
            cell.update_conditions(T, G, AM)
            result = solve_operating_point(
                cell, T,
                TEST_HER_PARAMS,
                TEST_OER_PARAMS,
                TEST_OHMIC_PARAMS
            )
            j_ops.append(result.j_op)
        
        # j_op should increase with irradiance
        assert all(j_ops[i] < j_ops[i+1] for i in range(len(j_ops)-1)), \
            f"j_op should increase with G, got {j_ops}"
        
        # Should be roughly proportional to G (with some non-linearity from losses)
        j_ops_norm = np.array(j_ops) / np.array(irradiances)
        cv = np.std(j_ops_norm) / np.mean(j_ops_norm)  # Coefficient of variation
        assert cv < 0.15, f"Expected <15% variation in normalized j_op, got {cv:.2%}"


class TestInputValidation:
    """Test input validation and error handling."""
    
    def test_invalid_temperature(self, cell: SingleJunctionCell):
        """Test that invalid temperatures are rejected."""
        cell.update_conditions(298.15, 1000.0, 1.5)
        
        with pytest.raises(ValueError, match="Temperature.*outside valid range"):
            solve_operating_point(
                cell, 150.0,  # Too low
                TEST_HER_PARAMS,
                TEST_OER_PARAMS,
                TEST_OHMIC_PARAMS
            )
            
        with pytest.raises(ValueError, match="Temperature.*outside valid range"):
            solve_operating_point(
                cell, 500.0,  # Too high
                TEST_HER_PARAMS,
                TEST_OER_PARAMS,
                TEST_OHMIC_PARAMS
            )


class TestResultStructure:
    """Test the structure and content of results."""
    
    def test_result_attributes(self, cell: SingleJunctionCell):
        """Test that result has all expected attributes."""
        cell.update_conditions(298.15, 1000.0, 1.5)
        
        result = solve_operating_point(
            cell, 298.15,
            TEST_HER_PARAMS,
            TEST_OER_PARAMS,
            TEST_OHMIC_PARAMS
        )
        
        # Check all attributes exist and have correct types
        assert isinstance(result.j_op, float)
        assert isinstance(result.V_semi, float)
        assert isinstance(result.E_rev, float)
        assert isinstance(result.eta_HER, float)
        assert isinstance(result.eta_OER, float)
        assert isinstance(result.delta_V_ohm, float)
        assert isinstance(result.residual, float)
        assert isinstance(result.flags, set)
        assert isinstance(result.iterations, int)
        
    def test_voltage_terms_positive(self, cell: SingleJunctionCell):
        """Test that loss terms are non-negative."""
        cell.update_conditions(298.15, 1000.0, 1.5)
        
        result = solve_operating_point(
            cell, 298.15,
            TEST_HER_PARAMS,
            TEST_OER_PARAMS,
            TEST_OHMIC_PARAMS
        )
        
        # All loss terms should be >= 0
        assert result.E_rev > 0  # Thermodynamic minimum
        assert result.eta_HER >= 0  # Overpotentials are positive
        assert result.eta_OER >= 0
        assert result.delta_V_ohm >= 0  # Ohmic drop is positive
        assert result.residual >= 0  # Absolute value


class TestMonotonicity:
    """Test that residual function has expected monotonic behavior."""
    
    def test_residual_decreasing(self, cell: SingleJunctionCell):
        """
        Test that F(j) decreases with j (V_semi decreases faster than losses increase).
        
        This is a critical assumption for the solver's bracketing strategy.
        """
        from simulation.kinetics.butler_volmer import eta_her, eta_oer
        from simulation.ohmic.resistance import delta_v_ohm
        from simulation.thermo.reversible_potential import e_rev
        
        T, G, AM = 298.15, 1000.0, 1.5
        cell.update_conditions(T, G, AM)
        
        E_rev_val = e_rev(T)
        j_sc = cell.jsc()
        j_values = np.linspace(0, 0.9 * j_sc, 20)
        
        residuals = []
        for j in j_values:
            V_cell = cell.voltage(j)
            eta_h = eta_her(j, T, TEST_HER_PARAMS)
            eta_o = eta_oer(j, T, TEST_OER_PARAMS)
            dV_ohm = delta_v_ohm(j, T, TEST_OHMIC_PARAMS)
            F = V_cell - (E_rev_val + eta_h + eta_o + dV_ohm)
            residuals.append(F)
        
        # Residual should be monotonically decreasing
        for i in range(len(residuals) - 1):
            assert residuals[i] > residuals[i+1], \
                f"Residual not decreasing: F({j_values[i]:.4f})={residuals[i]:.4f}, F({j_values[i+1]:.4f})={residuals[i+1]:.4f}"


class TestGoldenSetScenarios:
    """Test scenarios from GoldenSet.md acceptance criteria."""
    
    def test_gs1_baseline(self, cell: SingleJunctionCell):
        """GS-1: Baseline moderate irradiance case."""
        T, G, AM = 298.15, 1000.0, 1.5
        cell.update_conditions(T, G, AM)
        
        result = solve_operating_point(
            cell, T,
            TEST_HER_PARAMS,
            TEST_OER_PARAMS,
            TEST_OHMIC_PARAMS
        )
        
        # Expectations from GS-1
        assert result.j_op > 0, "j_op should be positive"
        assert result.j_op < cell.jsc(), "j_op should be less than j_ph"
        assert result.residual < 1e-6, "Voltage balance should be closed"
        
        # STH plausibility (very rough check, no full metrics yet)
        # P_H2 = j_op * E_rev, P_solar ≈ G * A (assuming A=1 for this test)
        # STH ≈ j_op * E_rev / (G * conversion_factor)
        # Just check it's between 0 and 1
        rough_sth = (result.j_op * 1e4 * result.E_rev) / (G)  # Very rough
        assert 0 < rough_sth < 1, "STH should be plausible (>0, <1)"
        
    def test_gs4_no_solution(self, cell: SingleJunctionCell):
        """GS-4: Extreme losses, no solution."""
        T, G, AM = 298.15, 1000.0, 1.5
        cell.update_conditions(T, G, AM)
        
        # Extreme losses
        extreme_her = ButlerVolmerParams(
            i0_ref=1e-15, Ea=0.8, alpha_a=0.5, alpha_c=0.5, n_e=2, T_ref=298.15
        )
        extreme_oer = ButlerVolmerParams(
            i0_ref=1e-16, Ea=0.9, alpha_a=0.5, alpha_c=0.5, n_e=4, T_ref=298.15
        )
        
        result = solve_operating_point(
            cell, T,
            extreme_her,
            extreme_oer,
            TEST_OHMIC_PARAMS
        )
        
        # Expectations from GS-4: nearly zero current (may be small numerical value)
        assert result.j_op < 1e-6, f"Expected near-zero j_op for extreme losses, got {result.j_op}"
        # Large residual indicates poor voltage balance (losses too high)
        assert result.residual > 0.0001, f"Expected large residual, got {result.residual}"
