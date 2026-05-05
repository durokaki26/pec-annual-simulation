# tests/test_numerics.py
from __future__ import annotations

import numpy as np
import pytest

from simulation.core.numerics import scale_spectra


def test_scale_spectra():
    """Test scaling of spectral shapes with POA values."""
    # Create sample data
    shape = np.array([
        [0.2, 0.3, 0.5],  # sums to 1.0
        [0.4, 0.4, 0.2],  # sums to 1.0
    ])
    poa = np.array([1000.0, 500.0])  # W/m²
    
    # Scale spectra
    result = scale_spectra(shape, poa)
    
    # Check shape
    assert result.shape == shape.shape
    
    # Check scaling
    np.testing.assert_allclose(result[0], shape[0] * 1000.0)
    np.testing.assert_allclose(result[1], shape[1] * 500.0)
    
    # Check error handling
    with pytest.raises(ValueError, match="shape must be 2D array"):
        scale_spectra(shape[0], poa)  # 1D shape
        
    with pytest.raises(ValueError, match="poa_global must be 1D array"):
        scale_spectra(shape, poa.reshape(-1, 1))  # 2D POA
        
    with pytest.raises(ValueError, match="Number of POA values must match"):
        scale_spectra(shape, poa[:-1])  # Length mismatch