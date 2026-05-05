# tests/metrics/test_temperature_models.py
"""
Tests for PEC cell temperature models.
"""
import numpy as np
import pytest

from simulation.metrics.temperature_models import compute_cell_temperature


class TestComputeCellTemperature:
    """Test suite for compute_cell_temperature function."""
    
    def test_ambient_approximation(self):
        """k_temp=0 should return T_amb unchanged."""
        T_amb = np.array([298.15, 303.15, 310.0])
        G_poa = np.array([1000.0, 500.0, 800.0])
        
        T_cell = compute_cell_temperature(T_amb, G_poa, k_temp=0.0)
        
        np.testing.assert_array_equal(T_cell, T_amb)
    
    def test_linear_heating(self):
        """Temperature rise should be linear in G_poa."""
        T_amb = np.array([298.15])
        G_poa = np.array([1000.0])
        k_temp = 0.01
        
        T_cell = compute_cell_temperature(T_amb, G_poa, k_temp)
        
        expected = 298.15 + 0.01 * 1000.0  # +10 K
        assert T_cell[0] == pytest.approx(expected)
    
    def test_vectorization(self):
        """Should handle array inputs correctly."""
        T_amb = np.array([298.15, 300.0, 305.0])
        G_poa = np.array([1000.0, 500.0, 0.0])
        k_temp = 0.02
        
        T_cell = compute_cell_temperature(T_amb, G_poa, k_temp)
        
        expected = np.array([318.15, 310.0, 305.0])
        np.testing.assert_array_almost_equal(T_cell, expected)
    
    def test_zero_irradiance(self):
        """Night conditions should give T_cell = T_amb."""
        T_amb = np.array([295.0])
        G_poa = np.array([0.0])
        
        T_cell = compute_cell_temperature(T_amb, G_poa, k_temp=0.03)
        
        assert T_cell[0] == 295.0
    
    def test_default_k_temp(self):
        """Default k_temp should be 0.01."""
        T_amb = np.array([298.15])
        G_poa = np.array([1000.0])
        
        T_cell = compute_cell_temperature(T_amb, G_poa)
        
        expected = 298.15 + 0.01 * 1000.0
        assert T_cell[0] == pytest.approx(expected)
    
    def test_realistic_pec_heating(self):
        """Test realistic PEC heating scenario."""
        # Moderate summer day
        T_amb = np.array([303.15])  # 30°C ambient
        G_poa = np.array([900.0])   # 900 W/m² irradiance
        k_temp = 0.01               # Moderate cooling
        
        T_cell = compute_cell_temperature(T_amb, G_poa, k_temp)
        
        # Expected: 30°C + 9°C = 39°C
        expected = 312.15
        assert T_cell[0] == pytest.approx(expected)
        
        # Cell should be hotter than ambient but not by much (water cooling)
        assert T_cell[0] > T_amb[0]
        assert T_cell[0] < T_amb[0] + 15  # Sanity check: less than 15 K rise
    
    def test_different_cooling_scenarios(self):
        """Compare different cooling efficiencies."""
        T_amb = np.array([298.15])
        G_poa = np.array([1000.0])
        
        # Well-cooled flow reactor
        T_well_cooled = compute_cell_temperature(T_amb, G_poa, k_temp=0.005)
        
        # Moderate cooling
        T_moderate = compute_cell_temperature(T_amb, G_poa, k_temp=0.01)
        
        # Poor cooling (greenhouse effect)
        T_poor_cooling = compute_cell_temperature(T_amb, G_poa, k_temp=0.03)
        
        # Verify ordering
        assert T_well_cooled[0] < T_moderate[0] < T_poor_cooling[0]
        
        # Verify realistic ranges
        assert T_well_cooled[0] == pytest.approx(303.15)   # +5 K
        assert T_moderate[0] == pytest.approx(308.15)      # +10 K
        assert T_poor_cooling[0] == pytest.approx(328.15)  # +30 K
    
    def test_type_conversion(self):
        """Should handle list inputs and convert to arrays."""
        T_amb = [298.15, 300.0]
        G_poa = [1000.0, 500.0]
        
        T_cell = compute_cell_temperature(T_amb, G_poa, k_temp=0.01)
        
        assert isinstance(T_cell, np.ndarray)
        expected = np.array([308.15, 305.0])
        np.testing.assert_array_almost_equal(T_cell, expected)
    
    def test_broadcasting(self):
        """Should handle broadcasting for scalar inputs."""
        T_amb = 298.15
        G_poa = 1000.0
        
        T_cell = compute_cell_temperature(T_amb, G_poa, k_temp=0.01)
        
        # Scalar inputs result in scalar output after array conversion
        # This is fine - the function handles scalars gracefully
        assert float(T_cell) == pytest.approx(308.15)
