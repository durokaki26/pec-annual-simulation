"""
Test configuration loading and cell creation from YAML.
"""
from pathlib import Path

from simulation.config import SimulationConfig
from simulation.semiconductor import TandemCell, SingleJunctionCell


def test_config_loads_from_yaml():
    """Test that baseline config loads successfully."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    assert config.site.name == "Berlin"
    assert config.site.latitude == 52.52
    assert config.site.longitude == 13.41


def test_config_has_cell_definitions():
    """Test that cell definitions are present in config."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    assert "high_eg_cell" in config.cells
    assert "low_eg_cell" in config.cells
    assert config.cells["high_eg_cell"].Eg == 1.8
    assert config.cells["low_eg_cell"].Eg == 1.1


def test_config_has_geometry():
    """Test that geometry configuration is present."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    assert config.geometry.tilt == 35.0
    assert config.geometry.azimuth == 180.0


def test_config_has_reference_conditions():
    """Test that reference conditions are present."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    assert config.reference_conditions.G_ref == 1000.0
    assert config.reference_conditions.T_ref == 298.15


def test_cell_config_references_valid_cells():
    """Test that cell_config references exist in cells dict."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    assert config.cell_config.type == "tandem"
    assert config.cell_config.top_cell == "high_eg_cell"
    assert config.cell_config.bottom_cell == "low_eg_cell"
    assert config.cell_config.top_cell in config.cells
    assert config.cell_config.bottom_cell in config.cells


def test_config_properties():
    """Test config property methods for introspection."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    # Test cell_library property
    assert list(config.cell_library.keys()) == ["high_eg_cell", "low_eg_cell"]
    
    # Test active_cell_names property
    assert config.active_cell_names == {
        'top': 'high_eg_cell',
        'bottom': 'low_eg_cell'
    }
    
    # Test active_cell_definitions property
    active = config.active_cell_definitions
    assert 'top' in active
    assert 'bottom' in active
    assert active['top'].Eg == 1.8
    assert active['bottom'].Eg == 1.1


def test_create_tandem_cell_from_config():
    """Test creating a TandemCell using config.create_cell() method."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    cell = config.create_cell()
    
    assert isinstance(cell, TandemCell)
    assert isinstance(cell.top, SingleJunctionCell)
    assert isinstance(cell.bottom, SingleJunctionCell)
    assert cell.top.Eg == 1.8
    assert cell.bottom.Eg == 1.1


def test_tandem_cell_has_correct_bandgap_order():
    """Test that top cell has higher bandgap than bottom cell."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    cell = config.create_cell()
    
    assert cell.top.Eg > cell.bottom.Eg


def test_create_kinetics_parameters():
    """Test creating kinetics parameters using factory methods."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    # Test HER kinetics
    kinetics_her = config.create_her_kinetics()
    assert kinetics_her.i0_ref == 1.0e-7  # j0 from config -> i0_ref
    assert kinetics_her.alpha_a == 0.5
    assert kinetics_her.alpha_c == 0.5
    assert kinetics_her.n_e == 2  # HER: 2 electrons
    
    # Test OER kinetics
    kinetics_oer = config.create_oer_kinetics()
    assert kinetics_oer.i0_ref == 1.0e-10
    assert kinetics_oer.alpha_a == 0.5
    assert kinetics_oer.alpha_c == 0.5
    assert kinetics_oer.n_e == 4  # OER: 4 electrons


def test_create_ohmic_params():
    """Test creating ohmic resistance parameters."""
    config_path = Path(__file__).parent.parent.parent / "config" / "baseline_tandem.yaml"
    config = SimulationConfig.from_yaml(config_path)
    
    ohmic = config.create_ohmic_params()
    assert ohmic.R_areal_ref == 0.5  # R_series from config -> R_areal_ref in model
    assert ohmic.alpha == 0.01  # Default conductivity temperature coefficient [K⁻¹]

