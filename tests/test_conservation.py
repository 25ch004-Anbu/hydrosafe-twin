"""Gate 1 tests: Faraday stoichiometry, mass/molar closure, energy balance, and BDF stability."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from hydrosafe.crossover_safety import (
    faraday_generation_mol_s,
    net_gas_production_mol_s,
    y_h2_o2_derivative_s,
)
from hydrosafe.degradation_model import advance_stack_bdf, advance_stack_fast
from hydrosafe.params import StackParams, StackState
from hydrosafe.thermal_bop import stack_heat_balance_w, temperature_derivative_k_s


def _dynamic_load_profile_a(t_s: float, i_nom_a: float, *, is_day: bool) -> float:
    """Smoothly varying 24-hour solar-like load profile with midday peaks and zero night."""
    if not is_day:
        return 0.0
    hour = t_s / 3600.0
    envelope = math.sin(math.pi * (hour - 6.0) / 12.0) ** 1.3
    cloud_ripple = 1.0 - 0.35 * math.exp(-((hour - 11.25) / 0.12) ** 2)
    return i_nom_a * max(0.05, min(1.0, 0.92 * envelope * cloud_ripple))


def test_faraday_stoichiometry_zero_crossover() -> None:
    params = StackParams(eps_h2_ref_mol_m_s_pa=0.0, k_p_intact_m2=0.0)
    for current_a in (50.0, 250.0, 750.0, 1000.0):
        rates = net_gas_production_mol_s(current_a, 353.15, params.delta_m0_m, params)
        ratio = rates["n_h2_net_mol_s"] / rates["n_o2_net_mol_s"]
        assert abs(ratio - 2.0) < 1.0e-12
        n_h2_g, n_o2_g = faraday_generation_mol_s(current_a, params)
        assert abs(rates["n_h2_net_mol_s"] - n_h2_g) < 1.0e-14
        assert abs(rates["n_o2_net_mol_s"] - n_o2_g) < 1.0e-14


def test_24h_mass_and_energy_conservation_closure() -> None:
    params = StackParams()
    t_cool_k = params.t_cool_nominal_k
    t_amb_k = 305.15
    t_end_s = 24.0 * 3600.0

    # State: [T, y_H2_O2, E_elec, E_rxn, E_cool, E_amb, n_H2_gen, n_H2_net, n_H2_cross]
    y0 = np.array([params.t_init_k, 0.004, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)

    # Integrate piecewise across sunrise (6 h) and sunset (18 h) without endpoint jumps
    segments = [
        (0.0, 6.0 * 3600.0, False),
        (6.0 * 3600.0, 18.0 * 3600.0, True),
        (18.0 * 3600.0, t_end_s, False),
    ]
    y_curr = y0.copy()
    for t0, t1, is_day in segments:

        def seg_rhs(t_s: float, y: np.ndarray, active: bool = is_day) -> np.ndarray:
            t_k = float(y[0])
            y_h2 = float(y[1])
            current_a = _dynamic_load_profile_a(t_s, params.i_nom_a, is_day=active)
            heat = stack_heat_balance_w(
                current_a, t_k, params.delta_m0_m, t_cool_k, t_amb_k, params
            )
            dt_k = heat["q_net_w"] / params.c_th_j_k
            dy_h2 = y_h2_o2_derivative_s(
                y_h2, current_a, t_k, params.delta_m0_m, params, n_purge_mol_s=0.005
            )
            gas = net_gas_production_mol_s(current_a, t_k, params.delta_m0_m, params)
            return np.array(
                [
                    dt_k,
                    dy_h2,
                    heat["p_elec_w"],
                    heat["q_rxn_w"],
                    heat["q_cool_w"],
                    heat["q_amb_w"],
                    gas["n_h2_gen_mol_s"],
                    gas["n_h2_net_mol_s"],
                    gas["n_h2_cross_mol_s"],
                ],
                dtype=float,
            )

        # Physical per-state absolute tolerances matching [K, mol/mol, J x 4, mol x 3]
        atol_vec = np.array(
            [1.0e-8, 1.0e-10, 1.0, 1.0, 1.0, 1.0, 1.0e-9, 1.0e-9, 1.0e-9], dtype=float
        )
        sol = solve_ivp(
            seg_rhs,
            (t0, t1),
            y_curr,
            method="BDF",
            rtol=1.0e-10,
            atol=atol_vec,
            max_step=60.0,
        )
        assert sol.success, f"BDF failed on [{t0}, {t1}]: {sol.message}"
        assert np.all(np.isfinite(sol.y))
        y_curr = sol.y[:, -1]
    yf = y_curr

    # Molar H2 conservation: generated == net product + crossover loss
    n_gen, n_net, n_cross = float(yf[6]), float(yf[7]), float(yf[8])
    mass_rel_err = abs(n_gen - (n_net + n_cross)) / max(n_gen, 1.0)
    assert mass_rel_err < 1.0e-8, f"H2 molar balance error {mass_rel_err:.3e}"

    # Thermal energy conservation: E_elec - E_rxn - E_cool - E_amb == C_th * (T_end - T_0)
    e_elec, e_rxn, e_cool, e_amb = float(yf[2]), float(yf[3]), float(yf[4]), float(yf[5])
    delta_u = params.c_th_j_k * (float(yf[0]) - float(y0[0]))
    residual = (e_elec - e_rxn - e_cool - e_amb) - delta_u
    energy_rel_err = abs(residual) / max(e_elec, 1.0)
    assert energy_rel_err < 1.0e-8, f"Thermal energy balance error {energy_rel_err:.3e}"


def test_stiff_bdf_cloud_ramp_and_step_on_off() -> None:
    params = StackParams()

    def piecewise_current(t_s: float) -> float:
        if t_s < 100.0:
            return 0.90 * params.i_nom_a
        if t_s < 145.0:
            # >60%/min cloud drop: 90% -> 10% in 45 s (107%/min)
            frac = 0.90 - (0.80 / 45.0) * (t_s - 100.0)
            return frac * params.i_nom_a
        if t_s < 300.0:
            return 0.10 * params.i_nom_a
        if t_s < 500.0:
            # Hard step OFF
            return 0.0
        # Hard step back ON
        return 0.85 * params.i_nom_a

    def rhs(t_s: float, y: np.ndarray) -> np.ndarray:
        cur = piecewise_current(t_s)
        dt_k = temperature_derivative_k_s(
            cur, float(y[0]), params.delta_m0_m, params.t_cool_nominal_k, 318.15, params
        )
        purge = 0.02 if cur < 0.25 * params.i_nom_a else 0.0
        dy = y_h2_o2_derivative_s(
            float(y[1]), cur, float(y[0]), params.delta_m0_m, params, n_purge_mol_s=purge
        )
        return np.array([dt_k, dy], dtype=float)

    # Integrate segment-by-segment across discontinuities to avoid BDF step distortion
    breakpoints = [0.0, 100.0, 145.0, 300.0, 500.0, 900.0]
    y_curr = np.array([348.15, 0.006], dtype=float)
    for t0, t1 in zip(breakpoints[:-1], breakpoints[1:], strict=True):
        sol = solve_ivp(rhs, (t0, t1), y_curr, method="BDF", rtol=1.0e-8, atol=1.0e-10)
        assert sol.success, f"BDF failed on [{t0}, {t1}]: {sol.message}"
        assert np.all(np.isfinite(sol.y))
        assert np.all(sol.y[0, :] > 273.15) and np.all(sol.y[0, :] < 373.15)
        assert np.all(sol.y[1, :] >= 0.0) and np.all(sol.y[1, :] <= 1.0)
        y_curr = sol.y[:, -1]


def test_fast_stepper_matches_bdf() -> None:
    params = StackParams()
    s_bdf = StackState(
        t_k=346.15, y_h2_o2=0.006, delta_m_m=params.delta_m0_m, prev_current_a=800.0
    )
    s_fast = StackState(
        t_k=346.15, y_h2_o2=0.006, delta_m_m=params.delta_m0_m, prev_current_a=800.0
    )
    for _ in range(150):
        advance_stack_bdf(s_bdf, 350.0, params.t_cool_nominal_k, 310.15, 2.0, params)
        advance_stack_fast(s_fast, 350.0, params.t_cool_nominal_k, 310.15, 2.0, params)
    assert abs(s_fast.t_k - s_bdf.t_k) / s_bdf.t_k < 5.0e-4
    assert abs(s_fast.y_h2_o2 - s_bdf.y_h2_o2) < 2.0e-4
    assert abs(s_fast.delta_m_m - s_bdf.delta_m_m) / s_bdf.delta_m_m < 1.0e-5


def test_negative_inputs_raise() -> None:
    params = StackParams()
    with pytest.raises(ValueError):
        faraday_generation_mol_s(-1.0, params)
    with pytest.raises(ValueError):
        net_gas_production_mol_s(100.0, 350.0, 0.0, params)
