"""Gate 2 tests: literature polarization parity, low-load crossover rise, and thinning feedback."""

from __future__ import annotations

import numpy as np

from hydrosafe.cell_electrochem import (
    cell_voltage,
    nernst_reversible_potential,
    ohmic_resistance,
    solve_current_for_power,
    stack_power_w,
    thermoneutral_voltage,
)
from hydrosafe.crossover_safety import (
    crossover_fluxes,
    h2_in_o2_steady_state,
    net_gas_production_mol_s,
    required_purge_for_target,
)
from hydrosafe.params import StackParams


def test_thermodynamic_reference_potentials() -> None:
    e_rev_std = nernst_reversible_potential(298.15, 1.0, 1.0)
    assert 1.22 < e_rev_std < 1.24
    v_tn_std = thermoneutral_voltage(298.15)
    assert 1.47 < v_tn_std < 1.49
    # Higher cathode pressure increases Nernst reversible potential
    assert nernst_reversible_potential(353.15, 30.0, 1.0) > nernst_reversible_potential(
        353.15, 1.0, 1.0
    )


def test_polarization_curve_range_and_monotonicity() -> None:
    params = StackParams()
    i_grid_a_cm2 = np.array([0.05, 0.25, 0.50, 1.00, 1.50, 2.00])
    for t_c in (60.0, 80.0):
        t_k = t_c + 273.15
        volts = [
            cell_voltage(i_val * 1.0e4 * params.cell_area_m2, t_k, params.delta_m0_m, params)
            for i_val in i_grid_a_cm2
        ]
        # Published PEMWE operating band across 0.05-2.0 A/cm^2 at 60-80 C
        assert volts[0] >= 1.45 and volts[-1] <= 2.15, f"Unexpected voltages at {t_c} C: {volts}"
        assert all(v2 > v1 for v1, v2 in zip(volts[:-1], volts[1:], strict=True))

    # Higher temperature reduces cell voltage at nominal load
    v_60 = cell_voltage(params.i_nom_a, 333.15, params.delta_m0_m, params)
    v_80 = cell_voltage(params.i_nom_a, 353.15, params.delta_m0_m, params)
    assert v_80 < v_60


def test_power_inversion_round_trip() -> None:
    params = StackParams()
    for target_w in (25_000.0, 120_000.0, 250_000.0):
        cur_a = solve_current_for_power(target_w, 353.15, params.delta_m0_m, params)
        recovered_w = stack_power_w(cur_a, 353.15, params.delta_m0_m, params)
        assert abs(recovered_w - target_w) / target_w < 1.0e-5


def test_low_load_crossover_rises_toward_lel() -> None:
    params = StackParams()
    t_k = 353.15
    y_by_load = {}
    for load_frac in (1.0, 0.5, 0.25, 0.15, 0.10):
        rates = net_gas_production_mol_s(
            load_frac * params.i_nom_a, t_k, params.delta_m0_m, params
        )
        y_by_load[load_frac] = h2_in_o2_steady_state(
            rates["n_h2_cross_mol_s"], rates["n_o2_net_mol_s"]
        )

    assert y_by_load[1.0] < 0.015  # Safe below 2% alarm at rated load
    assert y_by_load[0.25] > 0.020  # Exceeds 2% alarm at 25% load under 30 bar dP
    assert y_by_load[0.10] > 0.040  # Exceeds 4% LEL below 15% load
    assert y_by_load[0.10] > y_by_load[0.25] > y_by_load[0.5] > y_by_load[1.0]


def test_membrane_thinning_tradeoff_and_pinhole_surge() -> None:
    params = StackParams()
    t_k = 353.15
    d_thick = params.delta_m0_m
    d_thin = 0.5 * params.delta_m0_m

    # Halving thickness reduces ohmic resistance and doubles diffusive crossover flux
    assert ohmic_resistance(t_k, d_thin, params) < ohmic_resistance(t_k, d_thick, params)
    v_thick = cell_voltage(params.i_nom_a, t_k, d_thick, params)
    v_thin = cell_voltage(params.i_nom_a, t_k, d_thin, params)
    assert v_thin < v_thick

    c_thick = crossover_fluxes(0.5 * params.i_nom_a, t_k, d_thick, params)
    c_thin = crossover_fluxes(0.5 * params.i_nom_a, t_k, d_thin, params)
    ratio = c_thin["j_h2_diff_mol_m2_s"] / c_thick["j_h2_diff_mol_m2_s"]
    assert abs(ratio - 2.0) < 1.0e-12

    # Pinhole fault increases convective flux monotonically with differential pressure
    c_pinhole_30 = crossover_fluxes(
        0.5 * params.i_nom_a, t_k, d_thick, params, p_cathode_bar=30.0, pinhole_factor=5.0
    )
    c_pinhole_10 = crossover_fluxes(
        0.5 * params.i_nom_a, t_k, d_thick, params, p_cathode_bar=10.0, pinhole_factor=5.0
    )
    assert c_pinhole_30["j_h2_conv_mol_m2_s"] > c_pinhole_10["j_h2_conv_mol_m2_s"] > 0.0

    # Adaptive purge holds steady-state mole fraction at target when unpurged y exceeds 1.7%
    n_cross = c_pinhole_30["n_h2_cross_mol_s"]
    n_o2 = net_gas_production_mol_s(
        0.5 * params.i_nom_a, t_k, d_thick, params, p_cathode_bar=30.0, pinhole_factor=5.0
    )["n_o2_net_mol_s"]
    assert h2_in_o2_steady_state(n_cross, n_o2, 0.0) > 0.017
    purge = required_purge_for_target(n_cross, n_o2, 0.017, max_purge_mol_s=0.5)
    assert purge > 0.0
    assert abs(h2_in_o2_steady_state(n_cross, n_o2, purge) - 0.017) < 1.0e-10
