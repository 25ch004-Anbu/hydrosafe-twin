"""Gate 4 tests: zero LEL breaches across all 4 fault scenarios under HydroSafe-Twin."""

from __future__ import annotations

import pytest

from hydrosafe.lcoh_economics import simulate_fault_scenario
from hydrosafe.params import load_plant_config
from hydrosafe.re_profile_loader import (
    generate_fault_scenario,
    generate_synthetic_tuticorin_year,
    load_nsrdb_csv,
)

SCENARIOS = [
    "cloud_ramp_60pct_min",
    "chiller_trip",
    "summer_ambient_45c",
    "membrane_pinhole_fault",
]


@pytest.mark.parametrize("scenario_name", SCENARIOS)
def test_hydrosafe_twin_zero_lel_breaches(scenario_name: str) -> None:
    params, safety, _econ, n_stacks = load_plant_config("configs/tuticorin_pem_4stack.yaml")
    sc_df, sc_meta = generate_fault_scenario(scenario_name, "configs/fault_scenarios.yaml")
    trace = simulate_fault_scenario(
        sc_df, sc_meta, "hydrosafe_twin", params, safety, n_stacks=n_stacks
    )
    peak_y_pct = float(trace["y_h2_o2_max_pct"].max())
    lel_hits = int((trace["y_h2_o2_max_pct"] >= safety.h2_in_o2_lel_mol_frac * 100.0).sum())
    assert lel_hits == 0, f"{scenario_name}: LEL breached ({peak_y_pct:.2f} mol%)"
    assert float(trace["t_stack_max_c"].max()) < 90.0, (
        f"{scenario_name}: temperature exceeded 90 C ({trace['t_stack_max_c'].max():.1f} C)"
    )


def test_pinhole_fault_triggers_isolation() -> None:
    params, safety, _econ, n_stacks = load_plant_config("configs/tuticorin_pem_4stack.yaml")
    sc_df, sc_meta = generate_fault_scenario(
        "membrane_pinhole_fault", "configs/fault_scenarios.yaml"
    )
    trace = simulate_fault_scenario(
        sc_df, sc_meta, "hydrosafe_twin", params, safety, n_stacks=n_stacks
    )
    assert float(trace["stack0_isolated"].max()) == 1.0
    assert float(trace["pinhole_est_stack0"].max()) > 1.5


def test_nsrdb_csv_loader_parses_header(tmp_path) -> None:
    csv_file = tmp_path / "tuticorin_nsrdb_sample.csv"
    csv_file.write_text(
        "Source,Location ID,City,State,Country,Latitude,Longitude,Time Zone,Elevation\n"
        "NSRDB,12345,Thoothukudi,Tamil Nadu,India,8.76,78.13,5.5,4\n"
        "Year,Month,Day,Hour,Minute,GHI,Temperature,Wind Speed\n"
        "2025,4,15,6,0,120,28.5,3.2\n"
        "2025,4,15,12,0,940,36.2,4.1\n"
        "2025,4,15,22,0,0,27.0,2.5\n",
        encoding="utf-8",
    )
    df = load_nsrdb_csv(csv_file, nominal_pv_mw=1.05, site_label="Tuticorin")
    assert len(df) == 3
    assert df["provenance"].iloc[0] == "public-external-data"
    assert df["pv_power_mw"].iloc[2] == 0.0
    assert df["pv_power_mw"].iloc[1] > df["pv_power_mw"].iloc[0] > 0.0


def test_synthetic_year_climate_bounds() -> None:
    df = generate_synthetic_tuticorin_year(nominal_pv_mw=1.05, seed=42, site="tuticorin")
    assert len(df) == 8760
    assert df["provenance"].iloc[0] == "synthetic-disturbance"
    mean_daily_ghi_kwh_m2 = df["ghi_w_m2"].sum() / 1000.0 / 365.0
    assert 4.8 <= mean_daily_ghi_kwh_m2 <= 6.0, (
        f"Unexpected Tuticorin GHI: {mean_daily_ghi_kwh_m2:.2f}"
    )


def test_annual_simulation_compares_strategies() -> None:
    from hydrosafe.lcoh_economics import simulate_annual_plant

    params, safety, econ, n_stacks = load_plant_config("configs/tuticorin_pem_4stack.yaml")
    week_df = generate_synthetic_tuticorin_year(nominal_pv_mw=1.05, seed=42).iloc[: 24 * 14].copy()
    eq, _ = simulate_annual_plant(week_df, "equal_load", params, safety, econ, n_stacks=n_stacks)
    st, _ = simulate_annual_plant(
        week_df, "static_curtailment", params, safety, econ, n_stacks=n_stacks
    )
    hs, _ = simulate_annual_plant(
        week_df, "hydrosafe_twin", params, safety, econ, n_stacks=n_stacks
    )
    assert hs.lel_hours_4pct == 0
    assert hs.alarm_hours_2pct <= eq.alarm_hours_2pct
    assert st.curtailed_mwh >= 0.0
    assert hs.lcoh_inr_kg > 0.0 and hs.lcoh_usd_kg > 0.0


def test_cli_fault_json(monkeypatch, tmp_path) -> None:
    import json
    import sys

    from hydrosafe.cli import main as cli_main

    out_json = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["hydrosafe", "--scenario", "cloud_ramp_60pct_min", "--out", str(out_json)],
    )
    assert cli_main() == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["lel_samples_4pct"] == 0


def test_casadi_optimal_dispatch_respects_crossover_and_power() -> None:
    from hydrosafe.cell_electrochem import stack_power_w
    from hydrosafe.crossover_safety import h2_in_o2_steady_state, net_gas_production_mol_s
    from hydrosafe.params import StackState
    from hydrosafe.supervisory_controller import optimize_dispatch_casadi

    params, safety, _econ, _n_stacks = load_plant_config("configs/tuticorin_pem_4stack.yaml")
    # Stack 0 aged/thinned, Stack 1 fresh -> optimizer should load Stack 1 higher or lower P_c
    states = [
        StackState(t_k=351.15, delta_m_m=130.0e-6, delta_v_deg_v=0.025),
        StackState(t_k=351.15, delta_m_m=178.0e-6, delta_v_deg_v=0.0),
    ]
    target_w = 240_000.0
    cmd = optimize_dispatch_casadi(target_w, [0, 1], states, params, safety)
    used_w = sum(
        stack_power_w(
            cmd.currents_a[i],
            states[i].t_k,
            states[i].delta_m_m,
            params,
            p_cathode_bar=cmd.p_cathode_bar[i],
            delta_v_deg_v=states[i].delta_v_deg_v,
        )
        for i in (0, 1)
    )
    assert abs(used_w - target_w) / target_w < 1.0e-3
    for i in (0, 1):
        rates = net_gas_production_mol_s(
            cmd.currents_a[i],
            states[i].t_k,
            states[i].delta_m_m,
            params,
            p_cathode_bar=cmd.p_cathode_bar[i],
        )
        y_ss = h2_in_o2_steady_state(
            rates["n_h2_cross_mol_s"], rates["n_o2_net_mol_s"], cmd.n_purge_mol_s[i]
        )
        assert y_ss <= safety.h2_in_o2_target_mol_frac + 1.0e-4
    # Thicker stack absorbs more current or aged stack runs at lower cathode pressure
    assert (
        cmd.currents_a[1] >= cmd.currents_a[0]
        or cmd.p_cathode_bar[0] <= cmd.p_cathode_bar[1]
    )
