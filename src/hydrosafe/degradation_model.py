"""Membrane thinning and irreversible voltage-fade ODEs plus stack step integrators.

Implements Section 2.4 of the project specification:
    d(delta_m)/dt = -k_chem(T, J_H2_cross) - k_cyc * |dI/dt|
    d(delta_V_deg)/dt = r_base(i, T) + r_cyc * |dI/dt|

Chemical thinning accelerates nonlinearly with H2 crossover flux J_H2_cross,
creating a positive feedback loop (thinner membrane -> higher crossover -> faster
chemical attack) that the EKF observer monitors via cell voltage and H2-in-O2 readings.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp

from hydrosafe.crossover_safety import (
    anode_holdup_moles,
    net_gas_production_mol_s,
)
from hydrosafe.params import R_GAS, StackParams, StackState
from hydrosafe.thermal_bop import stack_heat_balance_w


def degradation_rates(
    current_a: float,
    di_dt_a_s: float,
    t_k: float,
    j_h2_cross_mol_m2_s: float,
    params: StackParams,
) -> tuple[float, float]:
    """Return ``(d_delta_m_dt [m/s], d_delta_v_dt [V/s])`` degradation rates."""
    inv_t_diff = 1.0 / t_k - 1.0 / params.t_kinetics_ref_k
    arrh_chem = math.exp(-(params.e_deg_j_mol / R_GAS) * inv_t_diff)
    arrh_vdeg = math.exp(-(params.e_vdeg_j_mol / R_GAS) * inv_t_diff)

    flux_ratio = max(j_h2_cross_mol_m2_s, 0.0) / params.j_h2_ref_mol_m2_s
    chem_rate_m_s = params.k_chem_ref_m_s * arrh_chem * (flux_ratio ** params.gamma_cross)
    cyc_thin_m_s = params.k_cyc_m_per_a * abs(di_dt_a_s)
    d_delta_m_dt = -(chem_rate_m_s + cyc_thin_m_s)

    i_ratio = max(current_a, 0.0) / params.i_nom_a
    d_delta_v_dt = (
        params.r_base_v_s * i_ratio * arrh_vdeg
        + params.r_cyc_v_per_a * abs(di_dt_a_s)
    )
    return d_delta_m_dt, d_delta_v_dt


def advance_stack_bdf(
    state: StackState,
    current_a: float,
    t_cool_k: float,
    t_amb_k: float,
    dt_s: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    n_purge_mol_s: float = 0.0,
    ua_cool_multiplier: float = 1.0,
) -> dict[str, float]:
    """Advance one stack over ``dt_s`` using SciPy stiff BDF integration.

    Treats inputs as piecewise constant across ``dt_s`` with ``di_dt`` computed
    from ``(current_a - state.prev_current_a) / dt_s``.
    Raises ``RuntimeError`` with diagnostics if the solver fails to converge.
    """
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    p_c = params.p_cathode_bar if p_cathode_bar is None else p_cathode_bar
    p_a = params.p_anode_bar if p_anode_bar is None else p_anode_bar
    di_dt_a_s = (current_a - state.prev_current_a) / dt_s
    dm_floor = 0.15 * params.delta_m0_m

    y0 = np.array(
        [state.t_k, state.y_h2_o2, state.delta_m_m, state.delta_v_deg_v],
        dtype=float,
    )

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        t_k = float(np.clip(y[0], 274.15, 372.15))
        y_h2 = float(np.clip(y[1], 0.0, 1.0))
        dm = max(float(y[2]), dm_floor)
        dv = max(float(y[3]), 0.0)

        heat = stack_heat_balance_w(
            current_a,
            t_k,
            dm,
            t_cool_k,
            t_amb_k,
            params,
            p_cathode_bar=p_c,
            p_anode_bar=p_a,
            delta_v_deg_v=dv,
            ua_cool_multiplier=ua_cool_multiplier,
        )
        dt_k = heat["q_net_w"] / params.c_th_j_k

        rates = net_gas_production_mol_s(
            current_a,
            t_k,
            dm,
            params,
            p_cathode_bar=p_c,
            p_anode_bar=p_a,
            pinhole_factor=state.pinhole_factor,
        )
        n_cross = rates["n_h2_cross_mol_s"]
        n_o2_pos = max(rates["n_o2_net_mol_s"], 0.0)
        n_out = n_o2_pos + n_cross + max(n_purge_mol_s, 0.0)
        n_sep = anode_holdup_moles(t_k, p_a, params.v_sep_m3)
        dy_h2 = (n_cross - y_h2 * n_out) / n_sep

        ddm, ddv = degradation_rates(
            current_a, di_dt_a_s, t_k, rates["j_h2_total_mol_m2_s"], params
        )
        if dm <= dm_floor and ddm < 0.0:
            ddm = 0.0
        return np.array([dt_k, dy_h2, ddm, ddv], dtype=float)

    sol = solve_ivp(
        rhs,
        (0.0, dt_s),
        y0,
        method="BDF",
        rtol=1.0e-7,
        atol=np.array([1.0e-5, 1.0e-7, 1.0e-11, 1.0e-8]),
    )
    if not sol.success or not np.all(np.isfinite(sol.y[:, -1])):
        raise RuntimeError(
            f"BDF solver failed (status={sol.status}, msg={sol.message}, "
            f"I={current_a:.1f} A, T={state.t_k:.2f} K, dm={state.delta_m_m:.3e} m)"
        )

    yf = sol.y[:, -1]
    state.t_k = float(np.clip(yf[0], 274.15, 372.15))
    state.y_h2_o2 = float(np.clip(yf[1], 0.0, 1.0))
    state.delta_m_m = max(float(yf[2]), dm_floor)
    state.delta_v_deg_v = max(float(yf[3]), 0.0)
    if current_a > 0.0:
        state.operating_hours += dt_s / 3600.0
    state.prev_current_a = current_a

    heat_end = stack_heat_balance_w(
        current_a,
        state.t_k,
        state.delta_m_m,
        t_cool_k,
        t_amb_k,
        params,
        p_cathode_bar=p_c,
        p_anode_bar=p_a,
        delta_v_deg_v=state.delta_v_deg_v,
        ua_cool_multiplier=ua_cool_multiplier,
    )
    gas_end = net_gas_production_mol_s(
        current_a,
        state.t_k,
        state.delta_m_m,
        params,
        p_cathode_bar=p_c,
        p_anode_bar=p_a,
        pinhole_factor=state.pinhole_factor,
    )
    return {
        "p_elec_w": heat_end["p_elec_w"],
        "q_cool_w": heat_end["q_cool_w"],
        "n_h2_net_mol_s": max(gas_end["n_h2_net_mol_s"], 0.0),
        "n_h2_cross_mol_s": gas_end["n_h2_cross_mol_s"],
        "n_o2_net_mol_s": max(gas_end["n_o2_net_mol_s"], 0.0),
        "j_h2_total_mol_m2_s": gas_end["j_h2_total_mol_m2_s"],
    }


def advance_stack_fast(
    state: StackState,
    current_a: float,
    t_cool_k: float,
    t_amb_k: float,
    dt_s: float,
    params: StackParams,
    *,
    p_cathode_bar: float | None = None,
    p_anode_bar: float | None = None,
    n_purge_mol_s: float = 0.0,
    ua_cool_multiplier: float = 1.0,
) -> dict[str, float]:
    """Fast exponential-Euler integrator for 8,760-hour annual plant simulations.

    Exploits the exact linear-relaxation solution for both thermal and anode gas
    headspace dynamics on piecewise-constant inputs (sub-stepped for thermal
    nonlinearity when ``dt_s > 300 s``).
    """
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    p_c = params.p_cathode_bar if p_cathode_bar is None else p_cathode_bar
    p_a = params.p_anode_bar if p_anode_bar is None else p_anode_bar
    dm_floor = 0.15 * params.delta_m0_m

    n_sub = max(1, int(math.ceil(dt_s / 300.0)))
    h = dt_s / n_sub
    ua_eff = params.ua_cool_w_k * ua_cool_multiplier + params.ua_amb_w_k

    ddm_chem_accum = 0.0
    ddv_base_accum = 0.0
    p_elec_accum = 0.0
    n_h2_net_accum = 0.0
    n_h2_cross_accum = 0.0
    n_o2_net_accum = 0.0

    t_k = state.t_k
    y_h2 = state.y_h2_o2
    dm = state.delta_m_m
    dv = state.delta_v_deg_v

    for _ in range(n_sub):
        heat = stack_heat_balance_w(
            current_a,
            t_k,
            dm,
            t_cool_k,
            t_amb_k,
            params,
            p_cathode_bar=p_c,
            p_anode_bar=p_a,
            delta_v_deg_v=dv,
            ua_cool_multiplier=ua_cool_multiplier,
        )
        if ua_eff > 0.0:
            t_eq = (
                heat["q_gen_w"]
                + params.ua_cool_w_k * ua_cool_multiplier * t_cool_k
                + params.ua_amb_w_k * t_amb_k
            ) / ua_eff
            tau_th = params.c_th_j_k / ua_eff
            t_k = t_eq + (t_k - t_eq) * math.exp(-h / tau_th)
        else:
            t_k = t_k + (heat["q_gen_w"] / params.c_th_j_k) * h
        t_k = min(max(t_k, 274.15), 372.15)

        gas = net_gas_production_mol_s(
            current_a,
            t_k,
            dm,
            params,
            p_cathode_bar=p_c,
            p_anode_bar=p_a,
            pinhole_factor=state.pinhole_factor,
        )
        n_cross = gas["n_h2_cross_mol_s"]
        n_o2_pos = max(gas["n_o2_net_mol_s"], 0.0)
        n_out = n_o2_pos + n_cross + max(n_purge_mol_s, 0.0)
        if n_out > 0.0:
            n_sep = anode_holdup_moles(t_k, p_a, params.v_sep_m3)
            y_ss = n_cross / n_out
            y_h2 = y_ss + (y_h2 - y_ss) * math.exp(-(n_out / n_sep) * h)
        y_h2 = min(max(y_h2, 0.0), 1.0)

        ddm_chem, ddv_base = degradation_rates(
            current_a, 0.0, t_k, gas["j_h2_total_mol_m2_s"], params
        )
        ddm_chem_accum += ddm_chem * h
        ddv_base_accum += ddv_base * h
        p_elec_accum += heat["p_elec_w"]
        n_h2_net_accum += max(gas["n_h2_net_mol_s"], 0.0)
        n_h2_cross_accum += n_cross
        n_o2_net_accum += n_o2_pos

    ddm_cyc = -params.k_cyc_m_per_a * abs(current_a - state.prev_current_a)
    ddv_cyc = params.r_cyc_v_per_a * abs(current_a - state.prev_current_a)

    # Note: chemical rate during the step already uses exact continuous integration
    state.t_k = t_k
    state.y_h2_o2 = y_h2
    state.delta_m_m = max(dm + ddm_chem_accum + ddm_cyc, dm_floor)
    state.delta_v_deg_v = max(dv + ddv_base_accum + ddv_cyc, 0.0)
    if current_a > 0.0:
        state.operating_hours += dt_s / 3600.0
    state.prev_current_a = current_a

    return {
        "p_elec_w": p_elec_accum / n_sub,
        "n_h2_net_mol_s": n_h2_net_accum / n_sub,
        "n_h2_cross_mol_s": n_h2_cross_accum / n_sub,
        "n_o2_net_mol_s": n_o2_net_accum / n_sub,
    }
