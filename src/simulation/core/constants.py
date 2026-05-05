"""
Physical constants and unit conversions for solar water splitting simulations.
"""

from scipy.constants import h as PLANCK_CONSTANT, c as SPEED_OF_LIGHT, N_A as AVOGADRO_NUMBER, e as ELEMENTARY_CHARGE

# Export short names for convenience
h = PLANCK_CONSTANT  # Planck constant [J·s]
c = SPEED_OF_LIGHT   # Speed of light [m/s]

# Energy conversions
EV_TO_JOULE = ELEMENTARY_CHARGE   # 1 eV in Joules

# Solar reference values
AM15G_TOTAL_IRRADIANCE = 1000.4   # W/m² (ASTM G173-03)
AM15G_INTEGRATED_PHOTONS = 4.87e21  # photons/m²/s (280-4000 nm)

# Water splitting thermodynamics
H2O_SPLITTING_POTENTIAL = 1.23    # V (thermodynamic potential)
H2_HHV = 286.0e3                  # J/mol (higher heating value of H₂)
H2_LHV = 242.0e3                  # J/mol (lower heating value of H₂)

# Unit conversions
NM_TO_M = 1e-9
CM_TO_M = 1e-2
L_TO_M3 = 1e-3

def nm_to_eV(wavelength_nm):
    """Convert wavelength in nm to photon energy in eV."""
    return PLANCK_CONSTANT * SPEED_OF_LIGHT / (wavelength_nm * NM_TO_M) / EV_TO_JOULE

def eV_to_nm(energy_eV):
    """Convert photon energy in eV to wavelength in nm."""
    return PLANCK_CONSTANT * SPEED_OF_LIGHT / (energy_eV * EV_TO_JOULE) / NM_TO_M

def photon_flux_to_irradiance(wavelength_nm, photon_flux):
    """Convert photon flux (photons/m²/s/nm) to irradiance (W/m²/nm)."""
    photon_energy_J = PLANCK_CONSTANT * SPEED_OF_LIGHT / (wavelength_nm * NM_TO_M)
    return photon_flux * photon_energy_J