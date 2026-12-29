"""Single-cell PEM electrolyzer electrochemical polarization model.

Implements the governing equation from Section 2.1 of the project specification:
    V_cell = E_rev(T, P) + eta_act_a(i, T) + eta_act_c(i, T)
             + i * R_ohm(T, delta_m) + eta_conc(i, T) + delta_V_deg

References:
- LeRoy et al. (1980), J. Electrochem. Soc. 127, 1954 (thermoneutral/reversible potentials)
- Springer, Zawodzinski, and Gottesfeld (1991), J. Electrochem. Soc. 138, 2334 (Nafion sigma)
- Maoulida et al. (2025/2026), RSER 225, 116170, doi:10.1016/j.rser.2025.116170
"""

from __future__ import annotations

import math

from hydrosafe.params import FARADAY, P_REF, R_GAS, T_REF, StackParams

# Standard liquid-water reaction enthalpy H2O(l) -> H2(g) + 0.5 O2(g) at 298.15 K [J/mol]
_DELTA_H_REF_J_MOL: float = 285830.0
# Approximate constant reaction heat capacity change Cp(H2) + 0.5*Cp(O2) - Cp(H2O,l) [J/(mol*K)]
_DELTA_CP_J_MOL_K: float = -31.8


def water_vapor_pressure_pa(t_k: float) -> float:
    """Saturation vapor pressure of liquid water [Pa] via Alduchov-Eskridge Magnus fit.

    Valid over 273-373 K (~0.1% accuracy relative to IAPWS steam tables).
    """
    if t_k <= 200.0:
        raise ValueError(f"Temperature out of physical range: {t_k:.2f} K")
    t_c = t_k - 273.15
    return 610.94 * math.exp(17.625 * t_c / (t_c + 243.04))


def thermoneutral_voltage(t_k: float) -> float:
    """Thermoneutral cell voltage V_tn(T) [V] for liquid water feed.

    Computed from enthalpy of water splitting delta_H(T) / (2F).
    At 298.15 K: 1.4812 V; at 353.15 K: 1.4721 V.
    """
    delta_h = _DELTA_H_REF_J_MOL + _DELTA_CP_J_MOL_K * (t_k - T_REF)
    return delta_h / (2.0 * FARADAY)


def nernst_reversible_potential(
    t_k: float,
    p_cathode_bar: float,
    p_anode_bar: float,
) -> float:
    """Reversible cell potential E_rev(T, P_c, P_a) [V] with water-vapor correction.

    Standard potential uses LeRoy et al. (1980) empirical correlation:
        E0(T) = 1.5184 - 1.5421e-3*T + 9.523e-5*T*ln(T) + 9.84e-8*T^2
    Dry gas partial pressures subtract p_sat_H2O(T); liquid water activity is 1.0.
    """
    if t_k <= 273.15:
        raise ValueError(f"Temperature must exceed 273.15 K for liquid feed, got {t_k:.2f} K")
    p_c_pa = p_cathode_bar * 1.0e5
    p_a_pa = p_anode_bar * 1.0e5
    p_vap = water_vapor_pressure_pa(t_k)

    p_h2_dry = max(p_c_pa - p_vap, 1.0e3)
    p_o2_dry = max(p_a_pa - p_vap, 1.0e3)

    e0_v = (
        1.5184
        - 1.5421e-3 * t_k
        + 9.523e-5 * t_k * math.log(t_k)
        + 9.84e-8 * t_k * t_k
    )
    nernst_term = (R_GAS * t_k / (2.0 * FARADAY)) * math.log(
        (p_h2_dry / P_REF) * math.sqrt(p_o2_dry / P_REF)
    )
    return e0_v + nernst_term


def nafion_conductivity_s_m(t_k: float, lambda_hydration: float) -> float:
    """Proton conductivity sigma_m(T, lambda) [S/m] from Springer et al. (1991).

    Original correlation outputs S/cm:
        sigma = (0.005139 * lambda - 0.00326) * exp(1268 * (1/303.15 - 1/T))
    Converted here to SI units [S/m] by multiplying by 100.
    """
    if lambda_hydration <= 1.0:
        raise ValueError(f"Membrane hydration lambda must exceed 1, got {lambda_hydration}")
    sigma_s_cm = (0.005139 * lambda_hydration - 0.00326) * math.exp(
        1268.0 * (1.0 / 303.15 - 1.0 / t_k)
    )
    return max(sigma_s_cm * 100.0, 1.0e-3)


def ohmic_resistance(t_k: float, delta_m_m: float, params: StackParams) -> float:
    """Area-specific ohmic resistance R_ohm(T, delta_m) [Ohm*m^2]."""
    if delta_m_m <= 0.0:
        raise ValueError(f"Membrane thickness must be positive, got {delta_m_m}")
    sigma_s_m = nafion_conductivity_s_m(t_k, params.lambda_hydration)
    return delta_m_m / sigma_s_m + params.r_contact_ohm_m2


def activation_overpotential(
    i_a_m2: float,
    t_k: float,
    i0_ref_a_m2: float,
    e_act_j_mol: float,
    alpha: float,
    t_ref_k: float,
) -> float:
    """Symmetric hyperbolic-sine Butler-Volmer activation overpotential [V]."""
    if i_a_m2 <= 0.0:
        return 0.0
    i0 = i0_ref_a_m2 * math.exp(-(e_act_j_mol / R_GAS) * (1.0 / t_k - 1.0 / t_ref_k))
    return (R_GAS * t_k / (alpha * FARADAY)) * math.asinh(i_a_m2 / (2.0 * i0))


def concentration_overpotential(i_a_m2: float, t_k: float, i_lim_a_m2: float) -> float:
    """Mass-transport concentration overpotential eta_conc(i, T) [V].

    Caps the ratio i / i_lim below 0.999 to avoid singular log divergence at extreme spikes.
    """
    if i_a_m2 <= 0.0:
        return 0.0
    ratio = min(i_a_m2 / i_lim_a_m2, 0.999)
    return -(R_GAS * t_k / (2.0 * FARADAY)) * math.log(1.0 - ratio)


def cell_voltage_breakdown(
    current_a: float,
    t_k: float,
    delta_m_m: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    delta_v_deg_v: float = 0.0,
) -> dict[str, float]:
    """Return total single-cell voltage [V] and individual loss terms [V]."""
    if current_a < 0.0:
        raise ValueError(f"Stack current must be non-negative, got {current_a}")
    p_c = params.p_cathode_bar if p_cathode_bar is None else p_cathode_bar
    p_a = params.p_anode_bar if p_anode_bar is None else p_anode_bar

    i_a_m2 = current_a / params.cell_area_m2
    e_rev = nernst_reversible_potential(t_k, p_c, p_a)
    eta_act_a = activation_overpotential(
        i_a_m2,
        t_k,
        params.i0_anode_ref_a_m2,
        params.e_act_anode_j_mol,
        params.alpha_anode,
        params.t_kinetics_ref_k,
    )
    eta_act_c = activation_overpotential(
        i_a_m2,
        t_k,
        params.i0_cathode_ref_a_m2,
        params.e_act_cathode_j_mol,
        params.alpha_cathode,
        params.t_kinetics_ref_k,
    )
    r_ohm = ohmic_resistance(t_k, delta_m_m, params)
    eta_ohm = i_a_m2 * r_ohm
    eta_conc = concentration_overpotential(i_a_m2, t_k, params.i_lim_a_m2)

    v_total = e_rev + eta_act_a + eta_act_c + eta_ohm + eta_conc + delta_v_deg_v
    return {
        "v_cell_v": v_total,
        "e_rev_v": e_rev,
        "eta_act_a_v": eta_act_a,
        "eta_act_c_v": eta_act_c,
        "eta_ohm_v": eta_ohm,
        "eta_conc_v": eta_conc,
        "delta_v_deg_v": delta_v_deg_v,
        "r_ohm_ohm_m2": r_ohm,
    }


def cell_voltage(
    current_a: float,
    t_k: float,
    delta_m_m: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    delta_v_deg_v: float = 0.0,
) -> float:
    """Single-cell PEM voltage V_cell [V] including accumulated voltage fade."""
    return cell_voltage_breakdown(
        current_a,
        t_k,
        delta_m_m,
        params,
        p_cathode_bar=p_cathode_bar,
        p_anode_bar=p_anode_bar,
        delta_v_deg_v=delta_v_deg_v,
    )["v_cell_v"]


def stack_power_w(
    current_a: float,
    t_k: float,
    delta_m_m: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    delta_v_deg_v: float = 0.0,
) -> float:
    """Stack DC electrical power input P = N_c * I * V_cell [W]."""
    if current_a <= 0.0:
        return 0.0
    v_cell = cell_voltage(
        current_a,
        t_k,
        delta_m_m,
        params,
        p_cathode_bar=p_cathode_bar,
        p_anode_bar=p_anode_bar,
        delta_v_deg_v=delta_v_deg_v,
    )
    return params.n_cells * current_a * v_cell


def solve_current_for_power(
    target_power_w: float,
    t_k: float,
    delta_m_m: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    delta_v_deg_v: float = 0.0,
    max_current_a: float | None = None,
) -> float:
    """Invert P(I) = N_c * I * V_cell(I) via safeguarded bisection.

    Since V_cell(I) is strictly increasing for I > 0, P(I) is strictly increasing and
    inversion has a unique root on [0, i_max].
    """
    if target_power_w <= 0.0:
        return 0.0
    i_hi = params.i_max_a if max_current_a is None else min(max_current_a, params.i_max_a)
    if i_hi <= 0.0:
        return 0.0
    p_hi = stack_power_w(
        i_hi,
        t_k,
        delta_m_m,
        params,
        p_cathode_bar=p_cathode_bar,
        p_anode_bar=p_anode_bar,
        delta_v_deg_v=delta_v_deg_v,
    )
    if target_power_w >= p_hi:
        return i_hi

    lo, hi = 0.0, i_hi
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        p_mid = stack_power_w(
            mid,
            t_k,
            delta_m_m,
            params,
            p_cathode_bar=p_cathode_bar,
            p_anode_bar=p_anode_bar,
            delta_v_deg_v=delta_v_deg_v,
        )
        if abs(p_mid - target_power_w) <= 1.0e-3:
            return mid
        if p_mid < target_power_w:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
