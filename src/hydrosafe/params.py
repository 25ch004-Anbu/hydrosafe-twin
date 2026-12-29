"""Physical constants and typed parameter containers for HydroSafe-Twin.

All internal quantities use SI units (m, s, kg, mol, K, Pa, A, V, W, J) unless an
attribute suffix explicitly states otherwise (e.g. ``_bar`` or ``_a_cm2``).
Parameter sources are cited inline or marked ``[PARAMETER_ASSUMPTION]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# CODATA 2018 fundamental physical constants
FARADAY: float = 96485.33212  # C/mol
R_GAS: float = 8.314462618  # J/(mol*K)
T_REF: float = 298.15  # K
P_REF: float = 101325.0  # Pa (1 atm)

# Molar masses [kg/mol]
M_H2: float = 2.01588e-3
M_O2: float = 31.9988e-3
M_H2O: float = 18.01528e-3

# H2 higher heating value [J/kg] (~39.41 kWh/kg)
H2_HHV_J_PER_KG: float = 141.88e6
H2_LHV_J_PER_KG: float = 119.96e6
H2_KG_PER_NM3: float = 0.08988  # kg/Nm^3 at 0 C, 101.325 kPa


@dataclass(frozen=True)
class StackParams:
    """Electrochemical, crossover, thermal, and degradation parameters for one PEM stack."""

    # Geometry and rating
    n_cells: int = 140
    cell_area_m2: float = 0.05  # 500 cm^2 active area per cell
    i_nom_a_cm2: float = 2.0  # 1000 A nominal per stack (~250 kW)
    i_max_a_cm2: float = 2.2
    delta_m0_m: float = 1.78e-4  # Nafion 117 wet thickness [m]
    delta_m_eol_fraction: float = 0.60  # End-of-life thinning cutoff [-]
    lambda_hydration: float = 22.0  # Springer et al. (1991) liquid-water equilibrated [-]

    # Butler-Volmer kinetics (IrO2 OER anode, Pt/C HER cathode)
    # Effective geometric exchange current densities at T_kinetics_ref = 353.15 K [A/m^2]
    # [PARAMETER_ASSUMPTION] calibrated within reported porous-electrode PEMWE bounds
    t_kinetics_ref_k: float = 353.15
    i0_anode_ref_a_m2: float = 0.05  # 5.0e-6 A/cm^2 geometric
    i0_cathode_ref_a_m2: float = 500.0  # 0.05 A/cm^2 geometric
    alpha_anode: float = 1.2  # ~58 mV/dec OER Tafel slope at 80 C
    alpha_cathode: float = 1.0
    e_act_anode_j_mol: float = 67000.0  # IrO2 OER activation energy [J/mol]
    e_act_cathode_j_mol: float = 18000.0  # Pt HER activation energy [J/mol]

    # Ohmic and mass-transport losses
    r_contact_ohm_m2: float = 4.0e-6  # 0.040 Ohm*cm^2 PTL/BPP interfacial [PARAMETER_ASSUMPTION]
    i_lim_a_m2: float = 4.5e4  # 4.5 A/cm^2 limiting current density [PARAMETER_ASSUMPTION]

    # H2/O2 crossover parameters (Schalenbach et al.: wet Nafion 2.0-5.0e-9 mol/(m*s*bar) at 80 C;
    # Franz, Papakonstantinou & Sundmacher, J. Power Sources 559, 232582, 2023)
    eps_h2_ref_mol_m_s_pa: float = 2.0e-14  # 2.0e-9 mol/(m*s*bar) at 353.15 K
    eps_o2_ratio: float = 0.50  # O2/H2 wet Nafion permeability ratio
    e_perm_h2_j_mol: float = 18000.0  # Wet Nafion permeation activation energy [J/mol]
    s_h2_ref_mol_m3_pa: float = 7.8e-6  # Henry coeff (~7.8e-4 mol/L/bar) [PARAMETER_ASSUMPTION]
    supersat_coeff: float = 0.25  # Cathode CL supersaturation at i_nom [PARAMETER_ASSUMPTION]
    k_p_intact_m2: float = 0.0  # Dense intact Nafion: negligible Darcy flow (Schalenbach et al.)
    k_p_pinhole_unit_m2: float = 1.0e-19  # Effective Darcy K_p per unit pinhole_factor [m^2]

    # Operating pressures and separator gas holdup
    p_cathode_bar: float = 30.0
    p_cathode_min_bar: float = 10.0
    p_anode_bar: float = 1.0
    v_sep_m3: float = 0.025  # Anode separator gas headspace volume [m^3]

    # Thermal balance (lumped stack + water recirculation loop) [PARAMETER_ASSUMPTION]
    t_init_k: float = 348.15  # 75 C
    t_cool_nominal_k: float = 327.15  # 54 C cooling water inlet
    t_max_k: float = 363.15  # 90 C thermal safety limit
    c_th_j_k: float = 4.5e5  # Thermal capacitance [J/K]
    ua_cool_w_k: float = 2500.0  # Heat exchanger conductance [W/K]
    ua_amb_w_k: float = 60.0  # Enclosure ambient heat-loss conductance [W/K]

    # Degradation kinetics: chemical thinning + load-cycling thinning + voltage fade
    # Calibrated to ~2-10 um/kh thinning and 20-50 mV/kh fade (Maoulida et al., RSER 225, 2025)
    # [PARAMETER_ASSUMPTION] with documented sensitivity range in README
    k_chem_ref_m_s: float = 8.0e-13  # ~2.9 um/kh at reference flux and 80 C
    j_h2_ref_mol_m2_s: float = 3.3e-4  # Reference crossover flux at 30 bar, 80 C, 178 um
    gamma_cross: float = 1.5  # Positive feedback exponent on crossover flux
    e_deg_j_mol: float = 32000.0  # Chemical membrane degradation activation energy [J/mol]
    k_cyc_m_per_a: float = 1.5e-11  # Thinning per A of current swing (|dI/dt| integrated)
    r_base_v_s: float = 6.5e-9  # ~23.4 mV/kh at i_nom, 80 C
    e_vdeg_j_mol: float = 22000.0  # Voltage-fade thermal activation energy [J/mol]
    r_cyc_v_per_a: float = 1.8e-8  # Voltage fade per A of current swing

    @property
    def i_nom_a(self) -> float:
        """Nominal stack current [A]."""
        return self.i_nom_a_cm2 * 1.0e4 * self.cell_area_m2

    @property
    def i_max_a(self) -> float:
        """Maximum stack current [A]."""
        return self.i_max_a_cm2 * 1.0e4 * self.cell_area_m2

    @property
    def total_area_m2(self) -> float:
        """Total membrane area across all cells in the stack [m^2]."""
        return self.n_cells * self.cell_area_m2

    @property
    def delta_m_eol_m(self) -> float:
        """End-of-life membrane thickness threshold [m]."""
        return self.delta_m0_m * self.delta_m_eol_fraction


@dataclass(frozen=True)
class SafetyLimits:
    """Gas-crossover and ramp safety limits for supervisory control."""

    h2_in_o2_alarm_mol_frac: float = 0.020  # 2.0 mol%
    h2_in_o2_lel_mol_frac: float = 0.040  # 4.0 mol%
    h2_in_o2_target_mol_frac: float = 0.017  # 1.7 mol% supervisory target
    max_purge_mol_s: float = 0.06  # [mol/s] N2 purge per stack
    max_ramp_a_s: float = 150.0  # [A/s] current ramp cap per stack


@dataclass(frozen=True)
class EconomicsParams:
    """India Green Hydrogen techno-economic inputs (NITI Aayog / SECI 2025 ranges)."""

    inr_per_usd: float = 83.5
    capex_inr_per_kw: float = 75000.0  # Midpoint of ~60k-85k+ INR/kW PEM range
    stack_replacement_fraction: float = 0.40
    fixed_om_fraction: float = 0.03
    discount_rate: float = 0.08
    plant_life_years: int = 20
    solar_tariff_inr_per_kwh: float = 2.60  # Utility solar midpoint 2.40-2.80 INR/kWh
    water_inr_per_kg_h2: float = 0.60  # ~12 L/kg DI water total [PARAMETER_ASSUMPTION]
    n2_purge_inr_per_mol: float = 0.55  # ~19.6 INR/kg bulk N2 [PARAMETER_ASSUMPTION]

    def capital_recovery_factor(self) -> float:
        """Annualized capital recovery factor [-]."""
        r = self.discount_rate
        n = self.plant_life_years
        if r == 0.0:
            return 1.0 / n
        factor = (1.0 + r) ** n
        return r * factor / (factor - 1.0)


@dataclass
class StackState:
    """Dynamic physical state of a single PEM electrolyzer stack."""

    t_k: float = 348.15  # Stack temperature [K]
    y_h2_o2: float = 0.005  # Anode headspace H2 mole fraction [mol/mol]
    delta_m_m: float = 1.78e-4  # Membrane thickness [m]
    delta_v_deg_v: float = 0.0  # Accumulated irreversible voltage fade [V]
    pinhole_factor: float = 0.0  # Fault multiplier for convective pinhole leak [-]
    operating_hours: float = 0.0  # Cumulative energized hours [h]
    prev_current_a: float = 0.0  # Previous step current [A]
    meta: dict[str, Any] = field(default_factory=dict)


def load_plant_config(path: str | Path) -> tuple[StackParams, SafetyLimits, EconomicsParams, int]:
    """Load plant YAML configuration into typed parameter dataclasses."""
    cfg_path = Path(path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}")

    plant = raw.get("plant", {})
    stk = raw.get("stack", {})
    saf = raw.get("safety", {})
    eco = raw.get("economics", {})

    n_stacks = int(plant.get("n_stacks", 4))
    stack_params = StackParams(
        n_cells=int(stk.get("n_cells", 140)),
        cell_area_m2=float(stk.get("cell_area_m2", 0.05)),
        i_nom_a_cm2=float(stk.get("i_nom_a_cm2", 2.0)),
        i_max_a_cm2=float(stk.get("i_max_a_cm2", 2.2)),
        delta_m0_m=float(stk.get("delta_m0_m", 1.78e-4)),
        delta_m_eol_fraction=float(stk.get("delta_m_eol_fraction", 0.60)),
        lambda_hydration=float(stk.get("lambda_hydration", 22.0)),
        p_cathode_bar=float(stk.get("p_cathode_bar", 30.0)),
        p_cathode_min_bar=float(stk.get("p_cathode_min_bar", 10.0)),
        p_anode_bar=float(stk.get("p_anode_bar", 1.0)),
        t_init_k=float(stk.get("t_init_k", 348.15)),
        t_cool_nominal_k=float(stk.get("t_cool_nominal_k", 327.15)),
        t_max_k=float(stk.get("t_max_k", 363.15)),
        c_th_j_k=float(stk.get("c_th_j_k", 4.5e5)),
        ua_cool_w_k=float(stk.get("ua_cool_w_k", 2500.0)),
        ua_amb_w_k=float(stk.get("ua_amb_w_k", 60.0)),
        v_sep_m3=float(stk.get("v_sep_m3", 0.025)),
    )
    safety = SafetyLimits(
        h2_in_o2_alarm_mol_frac=float(saf.get("h2_in_o2_alarm_mol_frac", 0.020)),
        h2_in_o2_lel_mol_frac=float(saf.get("h2_in_o2_lel_mol_frac", 0.040)),
        h2_in_o2_target_mol_frac=float(saf.get("h2_in_o2_target_mol_frac", 0.017)),
        max_purge_mol_s=float(saf.get("max_purge_mol_s", 0.06)),
        max_ramp_a_s=float(saf.get("max_ramp_a_s", 150.0)),
    )
    economics = EconomicsParams(
        inr_per_usd=float(eco.get("inr_per_usd", 83.5)),
        capex_inr_per_kw=float(eco.get("capex_inr_per_kw", 75000.0)),
        stack_replacement_fraction=float(eco.get("stack_replacement_fraction", 0.40)),
        fixed_om_fraction=float(eco.get("fixed_om_fraction", 0.03)),
        discount_rate=float(eco.get("discount_rate", 0.08)),
        plant_life_years=int(eco.get("plant_life_years", 20)),
        solar_tariff_inr_per_kwh=float(eco.get("solar_tariff_inr_per_kwh", 2.60)),
        water_inr_per_kg_h2=float(eco.get("water_inr_per_kg_h2", 0.60)),
        n2_purge_inr_per_mol=float(eco.get("n2_purge_inr_per_mol", 0.55)),
    )
    return stack_params, safety, economics, n_stacks
