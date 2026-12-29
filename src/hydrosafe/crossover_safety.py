"""Faraday gas generation, H2/O2 membrane crossover, and anode headspace holdup ODE.

Implements Section 2.2 of the project specification:
    n_H2_net = N_c*I/(2F) - n_H2_cross,   n_O2_net = N_c*I/(4F) - n_O2_cross
    J_H2_cross = D_H2(T) * delta_c_H2 / delta_m + K_p * (delta_P / (mu * delta_m)) * c_H2
    dy_H2_O2/dt = (n_H2_cross - y_H2_O2*(n_O2_net + n_H2_cross + n_purge)) / n_sep

Note on Darcy term: Schalenbach et al. showed convective Darcy crossover is negligible
in intact dense PFSA membranes (K_p_intact = 0). A non-zero effective K_p represents
localized micro-pinholes or membrane rupture faults scaled by ``pinhole_factor``.

References:
- Franz, Papakonstantinou, and Sundmacher (2023), J. Power Sources 559, 232582
  (doi:10.1016/j.jpowsour.2022.232582)
- Schalenbach et al., J. Electrochem. Soc. (wet Nafion H2 permeability 2-5e-9 mol/(m*s*bar), 80 C)
"""

from __future__ import annotations

import math

from hydrosafe.cell_electrochem import water_vapor_pressure_pa
from hydrosafe.params import FARADAY, R_GAS, StackParams


def water_dynamic_viscosity_pa_s(t_k: float) -> float:
    """Liquid water dynamic viscosity mu(T) [Pa*s] via Vogel correlation.

    Accurate to ~1% over 273-373 K (~0.355 mPa*s at 353.15 K).
    """
    return 2.414e-5 * 10.0 ** (247.8 / (t_k - 140.0))


def hydrogen_permeability_mol_m_s_pa(t_k: float, params: StackParams) -> float:
    """Solution-diffusion H2 permeability eps_H2(T) = D_H2(T)*S_H2(T) [mol/(m*s*Pa)]."""
    return params.eps_h2_ref_mol_m_s_pa * math.exp(
        -(params.e_perm_h2_j_mol / R_GAS) * (1.0 / t_k - 1.0 / params.t_kinetics_ref_k)
    )


def faraday_generation_mol_s(current_a: float, params: StackParams) -> tuple[float, float]:
    """Stoichiometric Faraday gas generation rates (n_H2_gen, n_O2_gen) [mol/s]."""
    if current_a < 0.0:
        raise ValueError(f"Current must be non-negative, got {current_a}")
    n_h2_gen = params.n_cells * current_a / (2.0 * FARADAY)
    n_o2_gen = params.n_cells * current_a / (4.0 * FARADAY)
    return n_h2_gen, n_o2_gen


def crossover_fluxes(
    current_a: float,
    t_k: float,
    delta_m_m: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    pinhole_factor: float = 0.0,
) -> dict[str, float]:
    """Compute diffusive and convective H2/O2 crossover fluxes and stack molar rates."""
    if delta_m_m <= 0.0:
        raise ValueError(f"Membrane thickness must be positive, got {delta_m_m}")
    if pinhole_factor < 0.0:
        raise ValueError(f"pinhole_factor must be non-negative, got {pinhole_factor}")

    p_c_bar = params.p_cathode_bar if p_cathode_bar is None else p_cathode_bar
    p_a_bar = params.p_anode_bar if p_anode_bar is None else p_anode_bar
    p_vap_pa = water_vapor_pressure_pa(t_k)

    p_h2_cat_pa = max(p_c_bar * 1.0e5 - p_vap_pa, 0.0)
    p_o2_an_pa = max(p_a_bar * 1.0e5 - p_vap_pa, 0.0)
    delta_p_pa = max((p_c_bar - p_a_bar) * 1.0e5, 0.0)

    # Cathode catalyst-layer supersaturation factor under active H2 evolution
    i_a_m2 = current_a / params.cell_area_m2
    i_nom_a_m2 = params.i_nom_a_cm2 * 1.0e4
    supersat = 1.0 + params.supersat_coeff * (i_a_m2 / i_nom_a_m2) if current_a > 0.0 else 1.0

    # Fickian solution-diffusion term: eps_H2 = D_H2 * S_H2
    eps_h2 = hydrogen_permeability_mol_m_s_pa(t_k, params)
    j_h2_diff = eps_h2 * (supersat * p_h2_cat_pa) / delta_m_m

    # Convective / Darcy pinhole term (zero for intact dense Nafion)
    k_p_eff = params.k_p_intact_m2 + pinhole_factor * params.k_p_pinhole_unit_m2
    mu_w = water_dynamic_viscosity_pa_s(t_k)
    c_h2_cat = params.s_h2_ref_mol_m3_pa * supersat * p_h2_cat_pa
    j_h2_conv = k_p_eff * (delta_p_pa / (mu_w * delta_m_m)) * c_h2_cat

    j_h2_total = j_h2_diff + j_h2_conv

    # O2 crossover from anode to cathode (same solution-diffusion scaling)
    eps_o2 = params.eps_o2_ratio * eps_h2
    j_o2_diff = eps_o2 * p_o2_an_pa / delta_m_m

    area_tot = params.total_area_m2
    return {
        "j_h2_diff_mol_m2_s": j_h2_diff,
        "j_h2_conv_mol_m2_s": j_h2_conv,
        "j_h2_total_mol_m2_s": j_h2_total,
        "j_o2_total_mol_m2_s": j_o2_diff,
        "n_h2_cross_mol_s": j_h2_total * area_tot,
        "n_o2_cross_mol_s": j_o2_diff * area_tot,
    }


def net_gas_production_mol_s(
    current_a: float,
    t_k: float,
    delta_m_m: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    pinhole_factor: float = 0.0,
) -> dict[str, float]:
    """Return Faraday generation, crossover loss, and net H2/O2 product molar rates [mol/s]."""
    n_h2_gen, n_o2_gen = faraday_generation_mol_s(current_a, params)
    cross = crossover_fluxes(
        current_a,
        t_k,
        delta_m_m,
        params,
        p_cathode_bar=p_cathode_bar,
        p_anode_bar=p_anode_bar,
        pinhole_factor=pinhole_factor,
    )
    n_h2_cross = cross["n_h2_cross_mol_s"]
    n_o2_cross = cross["n_o2_cross_mol_s"]
    return {
        "n_h2_gen_mol_s": n_h2_gen,
        "n_o2_gen_mol_s": n_o2_gen,
        "n_h2_cross_mol_s": n_h2_cross,
        "n_o2_cross_mol_s": n_o2_cross,
        "n_h2_net_mol_s": n_h2_gen - n_h2_cross,
        "n_o2_net_mol_s": n_o2_gen - n_o2_cross,
        "j_h2_total_mol_m2_s": cross["j_h2_total_mol_m2_s"],
    }


def h2_in_o2_steady_state(
    n_h2_cross_mol_s: float,
    n_o2_net_mol_s: float,
    n_purge_mol_s: float = 0.0,
) -> float:
    """Steady-state anode H2-in-O2 mole fraction [mol/mol] matching spec Section 2.2."""
    n_o2_pos = max(n_o2_net_mol_s, 0.0)
    n_purge_pos = max(n_purge_mol_s, 0.0)
    denom = n_o2_pos + n_h2_cross_mol_s + n_purge_pos
    if denom <= 0.0:
        return 0.0
    return n_h2_cross_mol_s / denom


def anode_holdup_moles(t_k: float, p_anode_bar: float, v_sep_m3: float) -> float:
    """Ideal-gas molar inventory in the anode O2 separator headspace [mol]."""
    return (p_anode_bar * 1.0e5 * v_sep_m3) / (R_GAS * t_k)


def y_h2_o2_derivative_s(
    y_h2_o2: float,
    current_a: float,
    t_k: float,
    delta_m_m: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    n_purge_mol_s: float = 0.0,
    pinhole_factor: float = 0.0,
) -> float:
    """Time derivative dy_H2_O2/dt [1/s] from well-mixed anode separator mass balance."""
    p_a_bar = params.p_anode_bar if p_anode_bar is None else p_anode_bar
    rates = net_gas_production_mol_s(
        current_a,
        t_k,
        delta_m_m,
        params,
        p_cathode_bar=p_cathode_bar,
        p_anode_bar=p_a_bar,
        pinhole_factor=pinhole_factor,
    )
    n_h2_cross = rates["n_h2_cross_mol_s"]
    n_o2_pos = max(rates["n_o2_net_mol_s"], 0.0)
    n_out = n_o2_pos + n_h2_cross + max(n_purge_mol_s, 0.0)
    n_sep = anode_holdup_moles(t_k, p_a_bar, params.v_sep_m3)
    y_clamped = min(max(y_h2_o2, 0.0), 1.0)
    return (n_h2_cross - y_clamped * n_out) / n_sep


def required_purge_for_target(
    n_h2_cross_mol_s: float,
    n_o2_net_mol_s: float,
    target_mol_frac: float,
    max_purge_mol_s: float,
) -> float:
    """Minimum N2 purge rate [mol/s] to hold steady-state y_H2_O2 <= target_mol_frac."""
    if target_mol_frac <= 0.0 or target_mol_frac >= 1.0:
        raise ValueError(f"target_mol_frac must be in (0, 1), got {target_mol_frac}")
    n_o2_pos = max(n_o2_net_mol_s, 0.0)
    needed = n_h2_cross_mol_s * (1.0 / target_mol_frac - 1.0) - n_o2_pos
    if needed <= 0.0:
        return 0.0
    return min(needed, max_purge_mol_s)
