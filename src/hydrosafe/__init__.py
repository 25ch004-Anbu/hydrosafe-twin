"""HydroSafe-Twin: coupled PEM electrolyzer physics, crossover safety, and control."""

from hydrosafe.cell_electrochem import (
    cell_voltage,
    concentration_overpotential,
    nernst_reversible_potential,
    ohmic_resistance,
    thermoneutral_voltage,
    water_vapor_pressure_pa,
)
from hydrosafe.crossover_safety import (
    crossover_fluxes,
    h2_in_o2_steady_state,
    hydrogen_permeability_mol_m_s_pa,
    water_dynamic_viscosity_pa_s,
)
from hydrosafe.params import (
    FARADAY,
    R_GAS,
    EconomicsParams,
    SafetyLimits,
    StackParams,
    StackState,
)
from hydrosafe.thermal_bop import stack_heat_balance_w, temperature_derivative_k_s

__all__ = [
    "FARADAY",
    "R_GAS",
    "EconomicsParams",
    "SafetyLimits",
    "StackParams",
    "StackState",
    "cell_voltage",
    "concentration_overpotential",
    "crossover_fluxes",
    "h2_in_o2_steady_state",
    "hydrogen_permeability_mol_m_s_pa",
    "nernst_reversible_potential",
    "ohmic_resistance",
    "stack_heat_balance_w",
    "temperature_derivative_k_s",
    "thermoneutral_voltage",
    "water_dynamic_viscosity_pa_s",
    "water_vapor_pressure_pa",
]
