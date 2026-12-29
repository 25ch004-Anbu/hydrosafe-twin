"""Annual multi-stack simulation engine, fault runner, and India LCOH calculator.

Computes Levelized Cost of Hydrogen (INR/kg and USD/kg) from annualized CapEx,
degradation-weighted stack replacement reserve, fixed O&M, solar electricity,
DI water, and N2 anode purge gas consumption.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from hydrosafe.cell_electrochem import cell_voltage
from hydrosafe.degradation_model import advance_stack_bdf, advance_stack_fast
from hydrosafe.params import (
    M_H2,
    EconomicsParams,
    SafetyLimits,
    StackParams,
    StackState,
)
from hydrosafe.state_observer import StackEKF
from hydrosafe.supervisory_controller import compute_dispatch


@dataclass(frozen=True)
class AnnualSummary:
    """Reproducible annual KPI and LCOH summary for one dispatch strategy."""

    strategy: str
    provenance: str
    annual_h2_kg: float
    specific_energy_kwh_kg: float
    curtailed_mwh: float
    curtailed_pct: float
    purge_n2_mol: float
    purge_loss_pct: float
    mean_stack_hours: float
    std_stack_hours: float
    min_delta_m_um: float
    mean_delta_m_um: float
    max_delta_v_mv: float
    alarm_hours_2pct: int
    lel_hours_4pct: int
    peak_y_h2_o2_pct: float
    peak_temp_c: float
    capex_term_inr_kg: float
    replacement_term_inr_kg: float
    elec_term_inr_kg: float
    opex_purge_water_inr_kg: float
    lcoh_inr_kg: float
    lcoh_usd_kg: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_lcoh_breakdown(
    annual_h2_kg: float,
    total_elec_kwh: float,
    purge_n2_mol: float,
    rated_plant_kw: float,
    mean_thinning_fraction_yr: float,
    econ: EconomicsParams,
    *,
    bop_overhead_fraction: float = 0.08,
) -> dict[str, float]:
    """Return annualized LCOH breakdown in INR/kg and USD/kg."""
    if annual_h2_kg <= 0.0:
        raise ValueError("annual_h2_kg must be positive to compute LCOH")

    capex_inr = rated_plant_kw * econ.capex_inr_per_kw
    crf = econ.capital_recovery_factor()
    annual_capex = capex_inr * crf

    # Degradation-driven annual stack replacement reserve:
    # EOL corresponds to 40% thinning (delta_m hits 0.60 * delta_m0).
    # Fractional annual EOL consumption = thinning_frac_yr / 0.40 (capped >= 1/12 yr^-1 baseline).
    eol_fraction_consumed = max(mean_thinning_fraction_yr / 0.40, 1.0 / 12.0)
    annual_replacement = capex_inr * econ.stack_replacement_fraction * eol_fraction_consumed

    annual_fixed_om = capex_inr * econ.fixed_om_fraction
    annual_elec = total_elec_kwh * (1.0 + bop_overhead_fraction) * econ.solar_tariff_inr_per_kwh
    annual_water = annual_h2_kg * econ.water_inr_per_kg_h2
    annual_purge = purge_n2_mol * econ.n2_purge_inr_per_mol

    total_annual_inr = (
        annual_capex
        + annual_replacement
        + annual_fixed_om
        + annual_elec
        + annual_water
        + annual_purge
    )
    lcoh_inr = total_annual_inr / annual_h2_kg
    return {
        "capex_term_inr_kg": annual_capex / annual_h2_kg,
        "replacement_term_inr_kg": annual_replacement / annual_h2_kg,
        "elec_term_inr_kg": annual_elec / annual_h2_kg,
        "opex_purge_water_inr_kg": (annual_fixed_om + annual_water + annual_purge) / annual_h2_kg,
        "lcoh_inr_kg": lcoh_inr,
        "lcoh_usd_kg": lcoh_inr / econ.inr_per_usd,
    }


def simulate_annual_plant(
    profile_df: pd.DataFrame,
    strategy: str,
    params: StackParams,
    safety: SafetyLimits,
    econ: EconomicsParams,
    *,
    n_stacks: int = 4,
    seed: int = 7,
    initial_thinning_offsets_um: list[float] | None = None,
) -> tuple[AnnualSummary, pd.DataFrame]:
    """Run an 8,760-hour multi-stack simulation and return summary KPIs + hourly trace."""
    rng = np.random.default_rng(seed)
    n_steps = len(profile_df)
    dt_s = 3600.0
    provenance = str(profile_df["provenance"].iloc[0]) if "provenance" in profile_df else "unknown"

    offsets = (
        initial_thinning_offsets_um
        if initial_thinning_offsets_um is not None
        else [0.0, 4.0, 8.0, 2.0][:n_stacks]
    )
    if len(offsets) < n_stacks:
        offsets = offsets + [0.0] * (n_stacks - len(offsets))

    states = [
        StackState(
            t_k=params.t_init_k,
            y_h2_o2=0.004,
            delta_m_m=params.delta_m0_m - offsets[i] * 1.0e-6,
            delta_v_deg_v=offsets[i] * 1.5e-3,
        )
        for i in range(n_stacks)
    ]
    ekfs = (
        [
            StackEKF(
                params,
                initial_delta_m_m=params.delta_m0_m,  # starts unaware of exact initial spread
                initial_delta_v_deg_v=0.0,
                initial_y_h2_o2=0.004,
            )
            for _ in range(n_stacks)
        ]
        if strategy == "hydrosafe_twin"
        else None
    )

    pv_w_arr = profile_df["pv_power_mw"].to_numpy(dtype=float) * 1.0e6
    t_amb_k_arr = profile_df["t_amb_c"].to_numpy(dtype=float) + 273.15

    total_h2_mol = 0.0
    total_h2_cross_mol = 0.0
    total_o2_mol = 0.0
    total_elec_wh = 0.0
    total_avail_wh = float(np.sum(pv_w_arr))
    total_curtailed_wh = 0.0
    total_purge_mol = 0.0
    alarm_steps = 0
    lel_steps = 0
    peak_y = 0.0
    peak_t_k = params.t_init_k

    # Pre-allocate compact trace arrays for plotting/analysis
    trace_y_max = np.zeros(n_steps, dtype=float)
    trace_t_max_c = np.zeros(n_steps, dtype=float)
    trace_dm_min_um = np.zeros(n_steps, dtype=float)
    trace_curtail_kw = np.zeros(n_steps, dtype=float)
    trace_active = np.zeros(n_steps, dtype=int)

    for k in range(n_steps):
        p_avail_w = float(pv_w_arr[k])
        t_amb_k = float(t_amb_k_arr[k])
        # Summer ambient raises cooling water inlet slightly when ambient exceeds 38 C
        t_cool_k = params.t_cool_nominal_k + max(0.0, (t_amb_k - 311.15) * 0.65)

        cmd = compute_dispatch(
            strategy, p_avail_w, states, params, safety, dt_s, ekfs=ekfs
        )
        total_curtailed_wh += cmd.curtailed_w

        step_y_max = 0.0
        step_t_max = 0.0
        step_active = 0
        for i, st in enumerate(states):
            cur = cmd.currents_a[i]
            p_c = cmd.p_cathode_bar[i]
            p_a = cmd.p_anode_bar[i]
            purge = cmd.n_purge_mol_s[i]

            out = advance_stack_fast(
                st,
                cur,
                t_cool_k,
                t_amb_k,
                dt_s,
                params,
                p_cathode_bar=p_c,
                p_anode_bar=p_a,
                n_purge_mol_s=purge,
            )
            total_elec_wh += out["p_elec_w"]
            total_h2_mol += out["n_h2_net_mol_s"] * dt_s
            total_h2_cross_mol += out["n_h2_cross_mol_s"] * dt_s
            total_o2_mol += out["n_o2_net_mol_s"] * dt_s
            total_purge_mol += purge * dt_s

            if cur > 0.0:
                step_active += 1
                if st.y_h2_o2 > step_y_max:
                    step_y_max = st.y_h2_o2
            if st.t_k > step_t_max:
                step_t_max = st.t_k

            if ekfs is not None:
                v_true = cell_voltage(
                    cur,
                    st.t_k,
                    st.delta_m_m,
                    params,
                    p_cathode_bar=p_c,
                    p_anode_bar=p_a,
                    delta_v_deg_v=st.delta_v_deg_v,
                )
                z_noisy = (
                    v_true + float(rng.normal(0.0, 0.002)),
                    st.t_k + float(rng.normal(0.0, 0.2)),
                    float(np.clip(st.y_h2_o2 + rng.normal(0.0, 0.0005), 0.0, 1.0)),
                )
                ekfs[i].update(
                    z_noisy,
                    current_a=cur,
                    p_cathode_bar=p_c,
                    p_anode_bar=p_a,
                    n_purge_mol_s=purge,
                    dt_s=dt_s,
                )

        if step_y_max >= safety.h2_in_o2_alarm_mol_frac:
            alarm_steps += 1
        if step_y_max >= safety.h2_in_o2_lel_mol_frac:
            lel_steps += 1
        if step_y_max > peak_y:
            peak_y = step_y_max
        if step_t_max > peak_t_k:
            peak_t_k = step_t_max

        trace_y_max[k] = step_y_max * 100.0
        trace_t_max_c[k] = step_t_max - 273.15
        trace_dm_min_um[k] = min(s.delta_m_m for s in states) * 1.0e6
        trace_curtail_kw[k] = cmd.curtailed_w * 1.0e-3
        trace_active[k] = step_active

    annual_h2_kg = total_h2_mol * M_H2
    total_elec_kwh = total_elec_wh * 1.0e-3
    sec_kwh_kg = total_elec_kwh / max(annual_h2_kg, 1.0e-9)
    curtailed_mwh = total_curtailed_wh * 1.0e-6
    curtailed_pct = 100.0 * total_curtailed_wh / max(total_avail_wh, 1.0)
    purge_loss_pct = 100.0 * total_purge_mol / max(total_o2_mol + total_purge_mol, 1.0)

    hours = np.array([s.operating_hours for s in states], dtype=float)
    dms_um = np.array([s.delta_m_m * 1.0e6 for s in states], dtype=float)
    dvs_mv = np.array([s.delta_v_deg_v * 1.0e3 for s in states], dtype=float)
    initial_dms_um = np.array(
        [(params.delta_m0_m - offsets[i] * 1.0e-6) * 1.0e6 for i in range(n_stacks)]
    )
    mean_thinning_frac = float(
        np.mean((initial_dms_um - dms_um) / (params.delta_m0_m * 1.0e6))
    )

    rated_plant_kw = n_stacks * params.n_cells * params.i_nom_a * 1.93 / 1000.0
    lcoh = compute_lcoh_breakdown(
        annual_h2_kg,
        total_elec_kwh,
        total_purge_mol,
        rated_plant_kw,
        max(mean_thinning_frac, 0.0),
        econ,
    )

    summary = AnnualSummary(
        strategy=strategy,
        provenance=provenance,
        annual_h2_kg=round(annual_h2_kg, 1),
        specific_energy_kwh_kg=round(sec_kwh_kg, 2),
        curtailed_mwh=round(curtailed_mwh, 2),
        curtailed_pct=round(curtailed_pct, 2),
        purge_n2_mol=round(total_purge_mol, 1),
        purge_loss_pct=round(purge_loss_pct, 2),
        mean_stack_hours=round(float(np.mean(hours)), 1),
        std_stack_hours=round(float(np.std(hours)), 1),
        min_delta_m_um=round(float(np.min(dms_um)), 2),
        mean_delta_m_um=round(float(np.mean(dms_um)), 2),
        max_delta_v_mv=round(float(np.max(dvs_mv)), 2),
        alarm_hours_2pct=int(alarm_steps),
        lel_hours_4pct=int(lel_steps),
        peak_y_h2_o2_pct=round(peak_y * 100.0, 2),
        peak_temp_c=round(peak_t_k - 273.15, 2),
        capex_term_inr_kg=round(lcoh["capex_term_inr_kg"], 2),
        replacement_term_inr_kg=round(lcoh["replacement_term_inr_kg"], 2),
        elec_term_inr_kg=round(lcoh["elec_term_inr_kg"], 2),
        opex_purge_water_inr_kg=round(lcoh["opex_purge_water_inr_kg"], 2),
        lcoh_inr_kg=round(lcoh["lcoh_inr_kg"], 2),
        lcoh_usd_kg=round(lcoh["lcoh_usd_kg"], 3),
    )

    trace_df = pd.DataFrame(
        {
            "t_s": profile_df["t_s"].to_numpy(dtype=float),
            "pv_power_kw": pv_w_arr * 1.0e-3,
            "y_h2_o2_max_pct": trace_y_max,
            "t_stack_max_c": trace_t_max_c,
            "delta_m_min_um": trace_dm_min_um,
            "curtailed_kw": trace_curtail_kw,
            "active_stacks": trace_active,
        }
    )
    return summary, trace_df


def simulate_fault_scenario(
    scenario_df: pd.DataFrame,
    scenario_meta: dict[str, Any],
    strategy: str,
    params: StackParams,
    safety: SafetyLimits,
    *,
    n_stacks: int = 4,
    seed: int = 19,
    use_bdf: bool = False,
) -> pd.DataFrame:
    """Run a high-resolution fault scenario (exponential-Euler default, optional stiff BDF)."""
    rng = np.random.default_rng(seed)
    t_arr = scenario_df["t_s"].to_numpy(dtype=float)
    pv_w_arr = scenario_df["pv_power_mw"].to_numpy(dtype=float) * 1.0e6
    t_amb_k_arr = scenario_df["t_amb_c"].to_numpy(dtype=float) + 273.15
    t_cool_k_arr = scenario_df["t_cool_c"].to_numpy(dtype=float) + 273.15
    ua_mult_arr = scenario_df["ua_cool_multiplier"].to_numpy(dtype=float)
    ph_arr = scenario_df["pinhole_fault_level"].to_numpy(dtype=float)
    fault_idx = int(scenario_meta.get("fault_stack_index", 0))

    states = [
        StackState(
            t_k=params.t_init_k,
            y_h2_o2=0.006,
            delta_m_m=params.delta_m0_m,
            prev_current_a=0.75 * params.i_nom_a,
        )
        for _ in range(n_stacks)
    ]
    ekfs = (
        [
            StackEKF(
                params,
                initial_delta_m_m=params.delta_m0_m,
                initial_y_h2_o2=0.006,
            )
            for _ in range(n_stacks)
        ]
        if strategy == "hydrosafe_twin"
        else None
    )

    records: list[dict[str, float]] = []
    for k in range(len(t_arr)):
        dt_s = float(t_arr[k] - t_arr[k - 1]) if k > 0 else float(scenario_meta.get("dt_s", 2.0))
        states[fault_idx].pinhole_factor = float(ph_arr[k])

        cmd = compute_dispatch(
            strategy, float(pv_w_arr[k]), states, params, safety, dt_s, ekfs=ekfs
        )

        y_max = 0.0
        t_max_c = 0.0
        stepper = advance_stack_bdf if use_bdf else advance_stack_fast
        for i, st in enumerate(states):
            stepper(
                st,
                cmd.currents_a[i],
                float(t_cool_k_arr[k]),
                float(t_amb_k_arr[k]),
                dt_s,
                params,
                p_cathode_bar=cmd.p_cathode_bar[i],
                p_anode_bar=cmd.p_anode_bar[i],
                n_purge_mol_s=cmd.n_purge_mol_s[i],
                ua_cool_multiplier=float(ua_mult_arr[k]),
            )
            if cmd.currents_a[i] > 0.0 or i == fault_idx:
                y_max = max(y_max, st.y_h2_o2)
            t_max_c = max(t_max_c, st.t_k - 273.15)

            if ekfs is not None:
                v_true = cell_voltage(
                    cmd.currents_a[i],
                    st.t_k,
                    st.delta_m_m,
                    params,
                    p_cathode_bar=cmd.p_cathode_bar[i],
                    p_anode_bar=cmd.p_anode_bar[i],
                    delta_v_deg_v=st.delta_v_deg_v,
                )
                z_noisy = (
                    v_true + float(rng.normal(0.0, 0.002)),
                    st.t_k + float(rng.normal(0.0, 0.2)),
                    float(np.clip(st.y_h2_o2 + rng.normal(0.0, 0.0005), 0.0, 1.0)),
                )
                ekfs[i].update(
                    z_noisy,
                    current_a=cmd.currents_a[i],
                    p_cathode_bar=cmd.p_cathode_bar[i],
                    p_anode_bar=cmd.p_anode_bar[i],
                    n_purge_mol_s=cmd.n_purge_mol_s[i],
                    dt_s=dt_s,
                )

        records.append(
            {
                "t_s": float(t_arr[k]),
                "pv_power_kw": float(pv_w_arr[k]) * 1.0e-3,
                "y_h2_o2_max_pct": y_max * 100.0,
                "y_h2_o2_stack0_pct": states[0].y_h2_o2 * 100.0,
                "t_stack_max_c": t_max_c,
                "purge_total_mol_s": float(sum(cmd.n_purge_mol_s)),
                "p_cathode_min_bar": float(min(cmd.p_cathode_bar)),
                "pinhole_est_stack0": ekfs[0].pinhole_factor if ekfs is not None else 0.0,
                "stack0_isolated": float(cmd.isolated_mask[0]),
            }
        )
    return pd.DataFrame(records)
