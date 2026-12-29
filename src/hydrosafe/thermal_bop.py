"""Lumped dynamic stack and balance-of-plant (BoP) thermal energy balance.

Implements Section 2.3 of the project specification:
    C_th * dT/dt = N_c * I * (V_cell - V_tn(T))
                   - UA_cool * (T - T_cool)
                   - UA_amb * (T - T_amb)
"""

from __future__ import annotations

from hydrosafe.cell_electrochem import cell_voltage, thermoneutral_voltage
from hydrosafe.params import StackParams


def stack_heat_balance_w(
    current_a: float,
    t_k: float,
    delta_m_m: float,
    t_cool_k: float,
    t_amb_k: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    delta_v_deg_v: float = 0.0,
    ua_cool_multiplier: float = 1.0,
) -> dict[str, float]:
    """Compute electrical input, enthalpy sink, heat rejection, and net heat rate [W]."""
    if ua_cool_multiplier < 0.0:
        raise ValueError(f"ua_cool_multiplier must be non-negative, got {ua_cool_multiplier}")

    if current_a > 0.0:
        v_cell = cell_voltage(
            current_a,
            t_k,
            delta_m_m,
            params,
            p_cathode_bar=p_cathode_bar,
            p_anode_bar=p_anode_bar,
            delta_v_deg_v=delta_v_deg_v,
        )
        v_tn = thermoneutral_voltage(t_k)
        p_elec = params.n_cells * current_a * v_cell
        q_rxn = params.n_cells * current_a * v_tn
        q_gen = p_elec - q_rxn
    else:
        p_elec = 0.0
        q_rxn = 0.0
        q_gen = 0.0

    q_cool = params.ua_cool_w_k * ua_cool_multiplier * (t_k - t_cool_k)
    q_amb = params.ua_amb_w_k * (t_k - t_amb_k)
    q_net = q_gen - q_cool - q_amb
    return {
        "p_elec_w": p_elec,
        "q_rxn_w": q_rxn,
        "q_gen_w": q_gen,
        "q_cool_w": q_cool,
        "q_amb_w": q_amb,
        "q_net_w": q_net,
    }


def temperature_derivative_k_s(
    current_a: float,
    t_k: float,
    delta_m_m: float,
    t_cool_k: float,
    t_amb_k: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    delta_v_deg_v: float = 0.0,
    ua_cool_multiplier: float = 1.0,
) -> float:
    """Stack temperature time derivative dT/dt [K/s]."""
    terms = stack_heat_balance_w(
        current_a,
        t_k,
        delta_m_m,
        t_cool_k,
        t_amb_k,
        params,
        p_cathode_bar=p_cathode_bar,
        p_anode_bar=p_anode_bar,
        delta_v_deg_v=delta_v_deg_v,
        ua_cool_multiplier=ua_cool_multiplier,
    )
    return terms["q_net_w"] / params.c_th_j_k
