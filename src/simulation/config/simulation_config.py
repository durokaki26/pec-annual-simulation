# src/simulation/config/simulation_config.py
"""
Configuration schema for PEC simulations using Pydantic.

Provides validated, type-safe configuration objects that can be loaded from
YAML files and used to configure simulation runs.

Design
------
- Pydantic BaseModel for validation, defaults, and serialization
- Support for YAML loading/saving
- Nested structure: SimulationConfig contains sub-configs
- Validation ensures physical constraints (positive values, ranges, etc.)
- Factory methods to create runtime objects from configuration

New Features
------------
- Reusable cell library: define cells once, reference by name
- Flexible cell configuration: easily switch between single/tandem
- Factory methods: config.create_cell(), config.create_her_kinetics(), etc.
- Introspection properties: config.active_cell_definitions, config.cell_library

Example YAML
------------
```yaml
site:
  latitude: 52.52
  longitude: 13.41
  altitude: 34.0
  name: "Berlin"

# Reusable cell definitions
cells:
  high_eg_cell:
    Eg: 1.8  # eV
    j_sc_ref: 0.018  # A/cm²
    V_oc_ref: 1.08  # V
    n: 1.0
    temp_coeff_jsc: 0.0001  # 1/K
    temp_coeff_voc: -0.0011  # V/K
  
  low_eg_cell:
    Eg: 1.1  # eV
    j_sc_ref: 0.020  # A/cm²
    V_oc_ref: 0.72  # V
    n: 1.0
    temp_coeff_jsc: 0.0001  # 1/K
    temp_coeff_voc: -0.0009  # V/K

# Cell geometry
geometry:
  tilt: 35.0  # degrees from horizontal
  azimuth: 180.0  # degrees (south-facing)

# Reference test conditions
reference_conditions:
  G_ref: 1000.0  # W/m²
  T_ref: 298.15  # K

# How cells are connected
cell_config:
  type: "tandem"  # or "single"
  top_cell: "high_eg_cell"
  bottom_cell: "low_eg_cell"

kinetics:
  her:
    j0: 1.0e-6  # A/cm²
    alpha: 0.5
    T_ref: 298.15  # K
  oer:
    j0: 1.0e-9  # A/cm²
    alpha: 0.5
    T_ref: 298.15  # K

ohmic:
  R_series: 0.5  # Ω·cm²

temperature_model:
  k_temp: 0.01  # K/(W/m²)

simulation:
  year: 2023
  cell_area: 1.0  # m²
  sth_basis: "HHV"
```

Usage Example
-------------
```python
# Load and create objects
config = SimulationConfig.from_yaml("config.yaml")

# Factory methods (recommended!)
cell = config.create_cell()
kinetics_her = config.create_her_kinetics()
kinetics_oer = config.create_oer_kinetics()
ohmic = config.create_ohmic_params()

# Introspection
print(f"Available cells: {list(config.cell_library.keys())}")
print(f"Active cells: {config.active_cell_names}")
for name, cell_def in config.active_cell_definitions.items():
    print(f"  {name}: Eg={cell_def.Eg} eV, Jsc={cell_def.j_sc_ref*1000:.1f} mA/cm²")
```
"""

from pathlib import Path
from typing import Literal, Optional, Union
from dataclasses import dataclass

from pydantic import BaseModel, Field, field_validator
import yaml


# ============================================================================
# SITE CONFIGURATION
# ============================================================================

class SiteConfig(BaseModel):
    """
    Geographic site location configuration.
    
    Attributes
    ----------
    latitude : float
        Latitude in decimal degrees [-90, 90]. North is positive.
    longitude : float
        Longitude in decimal degrees [-180, 180]. East is positive.
    altitude : float
        Altitude above sea level [m]. Must be >= 0.
    name : str, optional
        Descriptive name for the site (e.g., "Berlin", "Phoenix").
    """
    latitude: float = Field(..., ge=-90, le=90, description="Latitude [°]")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude [°]")
    altitude: float = Field(default=0.0, ge=0, description="Altitude [m]")
    name: Optional[str] = Field(default=None, description="Site name")


# ============================================================================
# CELL CONFIGURATION
# ============================================================================

class CellDefinition(BaseModel):
    """
    Single absorber cell definition (reusable building block).
    
    Attributes
    ----------
    Eg : float
        Bandgap energy [eV]. Must be > 0.
    j_sc_ref : float
        Short-circuit current density at reference conditions [A/cm²].
    V_oc_ref : float
        Open-circuit voltage at reference conditions [V].
    n : float
        Diode ideality factor [-]. Default: 1.0.
    temp_coeff_jsc : float
        Temperature coefficient for Jsc [1/K]. Default: 0.0.
    temp_coeff_voc : float
        Temperature coefficient for Voc [V/K]. Default: -0.002.
    source : Optional[str]
        Data source reference (DOI, paper citation, or description). Default: None.
    notes : Optional[str]
        Additional notes about the material or parameters. Default: None.
    """
    Eg: float = Field(..., gt=0, description="Bandgap energy [eV]")
    j_sc_ref: float = Field(..., gt=0, description="Short-circuit current density at ref [A/cm²]")
    V_oc_ref: float = Field(..., gt=0, description="Open-circuit voltage at ref [V]")
    n: float = Field(default=1.0, gt=0, description="Diode ideality factor [-]")
    temp_coeff_jsc: float = Field(default=0.0, description="Temperature coefficient for Jsc [1/K]")
    temp_coeff_voc: float = Field(default=-0.002, description="Temperature coefficient for Voc [V/K]")
    source: Optional[str] = Field(default=None, description="Data source (DOI, citation, or description)")
    notes: Optional[str] = Field(default=None, description="Additional notes")


class GeometryConfig(BaseModel):
    """
    Cell geometry configuration.
    
    Attributes
    ----------
    tilt : float
        Tilt angle from horizontal [degrees]. 0 = horizontal, 90 = vertical.
    azimuth : float
        Azimuth angle [degrees]. 0 = north, 90 = east, 180 = south, 270 = west.
    """
    tilt: float = Field(..., ge=0, le=90, description="Tilt angle [°]")
    azimuth: float = Field(..., ge=0, le=360, description="Azimuth angle [°]")


class ReferenceConditions(BaseModel):
    """
    Reference test conditions.
    
    Attributes
    ----------
    G_ref : float
        Reference irradiance [W/m²]. Default: 1000.0 (STC).
    T_ref : float
        Reference temperature [K]. Default: 298.15 (25°C).
    """
    G_ref: float = Field(default=1000.0, gt=0, description="Reference irradiance [W/m²]")
    T_ref: float = Field(default=298.15, gt=0, description="Reference temperature [K]")


class CellUsageConfig(BaseModel):
    """
    Cell configuration - how cells are connected.
    
    Attributes
    ----------
    type : {"tandem", "single"}
        Cell configuration type.
    tandem_mode : {"parallel_light", "stacked"}, optional
        Tandem illumination mode. Only used when type="tandem".
        
        - "parallel_light": Both cells receive same light (side-by-side)
        - "stacked": Top cell filters spectrum for bottom cell
        
        Default: "parallel_light"
    top_cell : str, optional
        Name of cell to use as top cell (required for tandem).
    bottom_cell : str, optional
        Name of cell to use as bottom cell (required for tandem).
    cell : str, optional
        Name of cell to use (required for single).
    """
    type: Literal["tandem", "single"]
    tandem_mode: Literal["parallel_light", "stacked"] = Field(
        default="parallel_light",
        description="Tandem illumination mode (parallel_light or stacked)"
    )
    top_cell: Optional[str] = Field(default=None, description="Top cell name (for tandem)")
    bottom_cell: Optional[str] = Field(default=None, description="Bottom cell name (for tandem)")
    cell: Optional[str] = Field(default=None, description="Cell name (for single)")
    
    @field_validator("top_cell", "bottom_cell")
    @classmethod
    def validate_tandem_cells(cls, v, info):
        """Ensure tandem cells are specified for tandem type."""
        # Access values dict to check the 'type' field
        if info.data.get("type") == "tandem" and v is None:
            raise ValueError("top_cell and bottom_cell must be specified for tandem type")
        return v
    
    @field_validator("cell")
    @classmethod
    def validate_single_cell(cls, v, info):
        """Ensure cell is specified for single type."""
        if info.data.get("type") == "single" and v is None:
            raise ValueError("cell must be specified for single type")
        return v


class SingleJunctionCellConfig(BaseModel):
    """Single-junction PEC cell configuration."""
    type: Literal["single"] = "single"
    j_sc_ref: float = Field(..., gt=0, description="Short-circuit current density at STC [A/cm²]")
    V_oc_ref: float = Field(..., gt=0, description="Open-circuit voltage at STC [V]")
    n: float = Field(default=1.0, gt=0, description="Diode ideality factor [-]")
    G_ref: float = Field(default=1000.0, gt=0, description="Reference irradiance [W/m²]")
    T_ref: float = Field(default=298.15, gt=0, description="Reference temperature [K]")
    temp_coeff_jsc: float = Field(default=0.0, description="Temperature coefficient for Jsc [1/K]")
    temp_coeff_voc: float = Field(default=-0.002, description="Temperature coefficient for Voc [V/K]")
    source: Optional[str] = Field(default=None, description="Data source (DOI, citation, or description)")
    notes: Optional[str] = Field(default=None, description="Additional notes")


class TandemCellConfig(BaseModel):
    """Tandem (2-terminal) PEC cell configuration."""
    type: Literal["tandem"] = "tandem"
    j_sc_ref_top: float = Field(..., gt=0, description="Top cell Jsc at STC [A/cm²]")
    j_sc_ref_bot: float = Field(..., gt=0, description="Bottom cell Jsc at STC [A/cm²]")
    V_oc_ref: float = Field(..., gt=0, description="Total open-circuit voltage at STC [V]")
    n_top: float = Field(default=1.0, gt=0, description="Top cell ideality factor [-]")
    n_bot: float = Field(default=1.0, gt=0, description="Bottom cell ideality factor [-]")
    G_ref: float = Field(default=1000.0, gt=0, description="Reference irradiance [W/m²]")
    T_ref: float = Field(default=298.15, gt=0, description="Reference temperature [K]")
    temp_coeff_jsc_top: float = Field(default=0.0, description="Top Jsc temp coeff [1/K]")
    temp_coeff_jsc_bot: float = Field(default=0.0, description="Bottom Jsc temp coeff [1/K]")
    temp_coeff_voc: float = Field(default=-0.002, description="Voc temp coeff [V/K]")
    source: Optional[str] = Field(default=None, description="Data source (DOI, citation, or description)")
    notes: Optional[str] = Field(default=None, description="Additional notes")


# ============================================================================
# KINETICS CONFIGURATION
# ============================================================================

class ButlerVolmerParamConfig(BaseModel):
    """
    Butler-Volmer kinetics parameters for one electrode.

    Either supply a single symmetric ``alpha`` (legacy) or the
    asymmetric pair ``alpha_a``/``alpha_c`` (IUPAC single-electron RDS
    convention, n_e=1). ``n_e`` defaults to 1 (single-electron RDS, with
    mechanistic details absorbed into alpha); n_e=2 (HER) or n_e=4 (OER)
    are accepted for backward compatibility but trigger a warning.
    """
    j0: float = Field(..., gt=0, description="Exchange current density [A/cm²]")
    Ea: float = Field(default=0.0, ge=0, description="Activation energy [eV]")
    alpha: Optional[float] = Field(
        default=None, gt=0, le=5,
        description="Symmetric charge-transfer coefficient (legacy)"
    )
    alpha_a: Optional[float] = Field(
        default=None, ge=0, le=5,
        description="Anodic charge-transfer coefficient [-]"
    )
    alpha_c: Optional[float] = Field(
        default=None, ge=0, le=5,
        description="Cathodic charge-transfer coefficient [-]"
    )
    n_e: int = Field(
        default=1, ge=1, le=4,
        description="Electrons transferred in the rate-determining step (default 1)"
    )
    T_ref: float = Field(default=298.15, gt=0, description="Reference temperature [K]")

    def resolved_alphas(self) -> tuple[float, float]:
        """Return (alpha_a, alpha_c), falling back to ``alpha`` if either is missing."""
        a_a = self.alpha_a if self.alpha_a is not None else self.alpha
        a_c = self.alpha_c if self.alpha_c is not None else self.alpha
        if a_a is None or a_c is None:
            raise ValueError(
                "Must specify either 'alpha' (symmetric) or both "
                "'alpha_a' and 'alpha_c' in kinetics config."
            )
        return a_a, a_c


class KineticsConfig(BaseModel):
    """
    Electrode kinetics configuration.
    
    Attributes
    ----------
    her : ButlerVolmerParamConfig
        Hydrogen evolution reaction (cathode) parameters.
    oer : ButlerVolmerParamConfig
        Oxygen evolution reaction (anode) parameters.
    """
    her: ButlerVolmerParamConfig
    oer: ButlerVolmerParamConfig


# ============================================================================
# OHMIC CONFIGURATION
# ============================================================================

class OhmicConfig(BaseModel):
    """
    Ohmic resistance configuration.
    
    Attributes
    ----------
    R_series : float
        Series resistance [Ω·cm²].
    """
    R_series: float = Field(..., ge=0, description="Series resistance [Ω·cm²]")


# ============================================================================
# TEMPERATURE MODEL CONFIGURATION
# ============================================================================

class TemperatureModelConfig(BaseModel):
    """
    Temperature model configuration.
    
    Attributes
    ----------
    k_temp : float
        Thermal resistance coefficient [K/(W/m²)].
        Default: 0.01 (moderate cooling).
        Set to 0 for ambient approximation.
    """
    k_temp: float = Field(
        default=0.01,
        ge=0.0,
        le=0.1,
        description="Thermal resistance coefficient [K/(W/m²)]"
    )


class DegradationConfig(BaseModel):
    """
    Degradation model configuration.
    
    Linear catalyst degradation: overpotential increases with cumulative charge.
    Optional temperature acceleration via Arrhenius equation.
    
    Attributes
    ----------
    enabled : bool
        Enable degradation tracking. Default: False.
    k_deg : float
        Degradation rate [V·cm²/A·h].
        Overpotential increase per charge density.
        Typical values:
        - 1e-4 : optimistic (lab champion)
        - 5e-4 : realistic (state-of-art)
        - 1e-3 : pessimistic (current materials)
    E_a : float
        Activation energy [eV] for temperature acceleration.
        Default: 0.0 (no temperature effect).
        Typical values:
        - 0.0  : no acceleration
        - 0.05 : moderate (~20% faster at 50°C)
        - 0.1  : strong (~2× faster at 50°C)
    T_ref : float
        Reference temperature [K] for Arrhenius equation.
        Default: 298.15 K (25°C).
    
    Examples
    --------
    ```yaml
    # No degradation (baseline)
    degradation:
      enabled: false
    
    # Linear degradation (no temperature effect)
    degradation:
      enabled: true
      k_deg: 5.0e-4
      E_a: 0.0
    
    # Temperature-accelerated degradation
    degradation:
      enabled: true
      k_deg: 5.0e-4
      E_a: 0.05
      T_ref: 298.15
    ```
    """
    enabled: bool = Field(default=False, description="Enable degradation tracking")
    k_deg: float = Field(
        default=5.0e-4,
        gt=0.0,
        le=5e-2,
        description="Degradation rate [V·cm²/A·h]"
    )
    E_a: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Activation energy [eV]"
    )
    T_ref: float = Field(
        default=298.15,
        ge=250.0,
        le=350.0,
        description="Reference temperature [K]"
    )


# ============================================================================
# SIMULATION CONFIGURATION
# ============================================================================

class SimulationSettings(BaseModel):
    """
    Simulation execution settings.
    
    Attributes
    ----------
    year : int
        Year for weather data (e.g., 2023).
    cell_area : float
        Active cell area [m²]. Must be > 0.
    sth_basis : {"deltaG", "HHV", "LHV"}
        Energy-per-mol basis for STH calculation. Default: "deltaG"
        (Gibbs free energy; PEC STH reporting standard per Chen et al. 2010).
    output_dir : Path, optional
        Directory for saving results. If None, results not saved automatically.
    """
    year: int = Field(..., ge=1900, le=2100, description="Weather data year")
    cell_area: float = Field(default=1.0, gt=0, description="Cell area [m²]")
    sth_basis: Literal["deltaG", "HHV", "LHV"] = Field(default="deltaG", description="STH energy-per-mol basis")
    output_dir: Optional[Path] = Field(default=None, description="Output directory")


# ============================================================================
# MAIN CONFIGURATION
# ============================================================================

class SimulationConfig(BaseModel):
    """
    Complete PEC simulation configuration.
    
    Top-level configuration object containing all sub-configurations.
    Can be loaded from YAML and validated.
    
    Attributes
    ----------
    site : SiteConfig
        Geographic location.
    cells : dict[str, CellDefinition]
        Dictionary of named cell definitions (reusable building blocks).
    geometry : GeometryConfig
        Cell geometry (tilt, azimuth).
    reference_conditions : ReferenceConditions
        Reference test conditions (G_ref, T_ref).
    cell_config : CellUsageConfig
        How cells are connected (single or tandem).
    kinetics : KineticsConfig
        Electrode kinetics parameters.
    ohmic : OhmicConfig
        Ohmic resistance parameters.
    temperature_model : TemperatureModelConfig
        Temperature model parameters.
    degradation : DegradationConfig
        Degradation model parameters (optional).
    simulation : SimulationSettings
        Simulation execution settings.
    """
    site: SiteConfig
    cells: dict[str, CellDefinition]
    geometry: GeometryConfig
    reference_conditions: ReferenceConditions
    cell_config: CellUsageConfig
    kinetics: KineticsConfig
    ohmic: OhmicConfig
    temperature_model: TemperatureModelConfig = Field(default_factory=TemperatureModelConfig)
    degradation: DegradationConfig = Field(default_factory=DegradationConfig)
    simulation: SimulationSettings
    
    @field_validator("cell_config")
    @classmethod
    def validate_cell_references(cls, v, info):
        """Ensure referenced cells exist in cells dict."""
        cells = info.data.get("cells", {})
        
        if v.type == "tandem":
            if v.top_cell not in cells:
                raise ValueError(f"top_cell '{v.top_cell}' not found in cells dict")
            if v.bottom_cell not in cells:
                raise ValueError(f"bottom_cell '{v.bottom_cell}' not found in cells dict")
        elif v.type == "single":
            if v.cell not in cells:
                raise ValueError(f"cell '{v.cell}' not found in cells dict")
        
        return v
    
    # ========================================================================
    # PROPERTIES FOR INTROSPECTION
    # ========================================================================
    
    @property
    def cell_library(self) -> dict[str, CellDefinition]:
        """
        Access to all available cell definitions.
        
        Returns
        -------
        dict[str, CellDefinition]
            Dictionary of all defined cells.
            
        Examples
        --------
        >>> config = SimulationConfig.from_yaml("config.yaml")
        >>> print(list(config.cell_library.keys()))
        ['high_eg_cell', 'low_eg_cell']
        """
        return self.cells
    
    @property
    def active_cell_names(self) -> dict[str, str]:
        """
        Names of cells currently in use.
        
        Returns
        -------
        dict[str, str]
            For tandem: {'top': 'name1', 'bottom': 'name2'}
            For single: {'single': 'name'}
            
        Examples
        --------
        >>> config.active_cell_names
        {'top': 'high_eg_cell', 'bottom': 'low_eg_cell'}
        """
        if self.cell_config.type == "tandem":
            return {
                'top': self.cell_config.top_cell,
                'bottom': self.cell_config.bottom_cell
            }
        else:
            return {'single': self.cell_config.cell}
    
    @property
    def active_cell_definitions(self) -> dict[str, CellDefinition]:
        """
        Cell definitions currently in use.
        
        Returns
        -------
        dict[str, CellDefinition]
            Dictionary mapping position to cell definition.
            
        Examples
        --------
        >>> for name, cell_def in config.active_cell_definitions.items():
        ...     print(f"{name}: Eg={cell_def.Eg} eV")
        top: Eg=1.8 eV
        bottom: Eg=1.1 eV
        """
        names = self.active_cell_names
        return {key: self.cells[name] for key, name in names.items()}
    
    # ========================================================================
    # FACTORY METHODS
    # ========================================================================
    
    def create_cell(self):
        """
        Create cell instance from this configuration.
        
        Factory method that builds the appropriate cell type (single or tandem)
        using the cell definitions and configuration.
        
        Returns
        -------
        AbstractCell
            Ready-to-use cell instance (SingleJunctionCell or TandemCell).
            
        Examples
        --------
        >>> config = SimulationConfig.from_yaml("config.yaml")
        >>> cell = config.create_cell()
        >>> cell.update_conditions(T=298, G=1000, AM=1.5)
        >>> j_sc = cell.jsc()
        """
        from simulation.semiconductor import SingleJunctionCell, TandemCell
        
        def build_single_junction(cell_def: CellDefinition) -> SingleJunctionCell:
            """Helper to build SingleJunctionCell from CellDefinition."""
            params = {
                "j_ph_ref": cell_def.j_sc_ref,
                "Voc_ref": cell_def.V_oc_ref,
                "n": cell_def.n,
                "G_ref": self.reference_conditions.G_ref,
                "T_ref": self.reference_conditions.T_ref,
                "alpha_J": cell_def.temp_coeff_jsc,
                "beta_Voc": cell_def.temp_coeff_voc,
            }
            return SingleJunctionCell(params=params, Eg=cell_def.Eg)
        
        if self.cell_config.type == "single":
            # Single junction: lookup cell and build
            cell_name = self.cell_config.cell
            cell_def = self.cells[cell_name]
            return build_single_junction(cell_def)
            
        elif self.cell_config.type == "tandem":
            # Tandem: lookup both cells, build both, compose
            top_def = self.cells[self.cell_config.top_cell]
            bot_def = self.cells[self.cell_config.bottom_cell]
            
            top_cell = build_single_junction(top_def)
            bottom_cell = build_single_junction(bot_def)
            
            # Compute f_stack for stacked mode
            f_stack = None
            if self.cell_config.tandem_mode == "stacked":
                from simulation.solar.spectral_correction import create_fstack_function_simple
                f_stack = create_fstack_function_simple(
                    Eg_top=top_def.Eg,
                    Eg_bottom=bot_def.Eg
                )
            
            return TandemCell(
                top_cell=top_cell,
                bottom_cell=bottom_cell,
                tandem_mode=self.cell_config.tandem_mode,
                f_stack=f_stack
            )
            
        else:
            raise ValueError(f"Unknown cell type: {self.cell_config.type}")
    
    def create_her_kinetics(self):
        """
        Create HER (cathode) kinetics parameters.
        
        Returns
        -------
        ButlerVolmerParams
            Configured HER kinetics object.
            
        Examples
        --------
        >>> kinetics_her = config.create_her_kinetics()
        >>> print(kinetics_her.i0_ref)
        1e-06
        """
        from simulation.kinetics.butler_volmer import ButlerVolmerParams
        alpha_a, alpha_c = self.kinetics.her.resolved_alphas()
        return ButlerVolmerParams(
            i0_ref=self.kinetics.her.j0,
            Ea=self.kinetics.her.Ea,
            alpha_a=alpha_a,
            alpha_c=alpha_c,
            n_e=self.kinetics.her.n_e,
            T_ref=self.kinetics.her.T_ref,
        )
    
    def create_oer_kinetics(self):
        """
        Create OER (anode) kinetics parameters.
        
        Returns
        -------
        ButlerVolmerParams
            Configured OER kinetics object.
            
        Examples
        --------
        >>> kinetics_oer = config.create_oer_kinetics()
        >>> print(kinetics_oer.i0_ref)
        1e-09
        """
        from simulation.kinetics.butler_volmer import ButlerVolmerParams
        alpha_a, alpha_c = self.kinetics.oer.resolved_alphas()
        return ButlerVolmerParams(
            i0_ref=self.kinetics.oer.j0,
            Ea=self.kinetics.oer.Ea,
            alpha_a=alpha_a,
            alpha_c=alpha_c,
            n_e=self.kinetics.oer.n_e,
            T_ref=self.kinetics.oer.T_ref,
        )
    
    def create_ohmic_params(self):
        """
        Create ohmic resistance parameters.
        
        Returns
        -------
        OhmicParams
            Configured ohmic resistance object.
            
        Examples
        --------
        >>> ohmic = config.create_ohmic_params()
        >>> print(ohmic.R_areal_ref)
        0.5
        """
        from simulation.ohmic.resistance import OhmicParams
        return OhmicParams(
            R_areal_ref=self.ohmic.R_series,
            alpha=0.01  # Default conductivity temperature coefficient [K⁻¹]
        )
    
    # ========================================================================
    # FILE I/O
    # ========================================================================
    
    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "SimulationConfig":
        """
        Load configuration from YAML file.
        
        Parameters
        ----------
        path : str or Path
            Path to YAML configuration file.
            
        Returns
        -------
        SimulationConfig
            Validated configuration object.
            
        Raises
        ------
        FileNotFoundError
            If file does not exist.
        yaml.YAMLError
            If YAML is malformed.
        pydantic.ValidationError
            If configuration is invalid.
            
        Examples
        --------
        >>> config = SimulationConfig.from_yaml("config/baseline.yaml")
        >>> print(config.site.latitude)
        52.52
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        
        return cls(**data)
    
    def to_yaml(self, path: Union[str, Path]) -> None:
        """
        Save configuration to YAML file.
        
        Parameters
        ----------
        path : str or Path
            Path where YAML file will be written.
            
        Examples
        --------
        >>> config.to_yaml("config/modified.yaml")
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, "w") as f:
            # Use model_dump() to convert to dict, excluding None values
            data = self.model_dump(exclude_none=True)
            yaml.safe_dump(data, f, default_flow_style=False, sort_keys=False)
