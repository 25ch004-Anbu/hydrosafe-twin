#!/usr/bin/env python3
"""Reproducible annual ablation study and fault-scenario benchmark suite.

Compares three supervisory strategies on a 4-stack 1 MW-class PEM plant anchored
to Thoothukudi (Tuticorin), Tamil Nadu solar seasonality:
  1. equal_load          (equal split across all stacks, constant 30 bar, no purge)
  2. static_curtailment  (fixed order, 35% min floor, constant 30 bar, no purge)
  3. hydrosafe_twin      (EKF health rotation, pinhole isolation, P turndown, adaptive purge)

Outputs:
  - results/annual_ablation.csv
  - results/fault_scenarios_summary.csv
  - results/benchmark_report.json
  - results/figures/fig1_polarization_and_crossover.png (300 DPI)
  - results/figures/fig2_fault_response_safety.png (300 DPI)
  - results/figures/fig3_ekf_tracking.png (300 DPI)
  - results/figures/fig4_annual_ablation_lcoh.png (300 DPI)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrosafe.cell_electrochem import cell_voltage
from hydrosafe.crossover_safety import h2_in_o2_steady_state, net_gas_production_mol_s
from hydrosafe.degradation_model import advance_stack_bdf
from hydrosafe.lcoh_economics import simulate_annual_plant, simulate_fault_scenario
from hydrosafe.params import StackParams, StackState, load_plant_config
from hydrosafe.re_profile_loader import (
    generate_fault_scenario,
    generate_synthetic_tuticorin_year,
    load_nsrdb_csv,
)
from hydrosafe.state_observer import StackEKF

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
VERMILION = "#D55E00"
GREEN = "#009E73"
AMBER = "#E69F00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
SLATE = "#4D4D4D"

STRATEGIES = ("equal_load", "static_curtailment", "hydrosafe_twin")
STRATEGY_LABELS = {
    "equal_load": "Equal-Load Baseline",
    "static_curtailment": "Static Curtailment (35%)",
    "hydrosafe_twin": "HydroSafe-Twin",
}
STRATEGY_COLORS = {
    "equal_load": VERMILION,
    "static_curtailment": AMBER,
    "hydrosafe_twin": BLUE,
}
FAULTS = (
    "cloud_ramp_60pct_min",
    "chiller_trip",
    "summer_ambient_45c",
    "membrane_pinhole_fault",
)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def _plot_fig1_polarization_crossover(params: StackParams, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), dpi=300)

    i_cm2 = np.linspace(0.02, 2.2, 80)
    for t_c, color, ls in ((60.0, VERMILION, "--"), (70.0, AMBER, "-."), (80.0, BLUE, "-")):
        t_k = t_c + 273.15
        volts = [
            cell_voltage(iv * 1.0e4 * params.cell_area_m2, t_k, params.delta_m0_m, params)
            for iv in i_cm2
        ]
        ax1.plot(i_cm2, volts, color=color, linestyle=ls, linewidth=2.0, label=f"{t_c:.0f} °C")

    ax1.axhline(1.481, color=SLATE, linestyle=":", linewidth=1.2)
    ax1.text(0.45, 1.495, "V_tn (25 °C) = 1.48 V", fontsize=8.5, color=SLATE)
    ax1.set_xlabel("Current density i [A/cm²]")
    ax1.set_ylabel("Single-cell voltage V_cell [V]")
    ax1.set_title("(a) PEM Polarization Curve (Nafion 117, 30 bar H₂)")
    ax1.set_xlim(0.0, 2.2)
    ax1.set_ylim(1.42, 2.15)
    ax1.legend(loc="upper left")

    loads = np.linspace(0.06, 1.0, 80)
    for p_bar, color, ls in ((10.0, GREEN, ":"), (20.0, AMBER, "--"), (30.0, VERMILION, "-")):
        y_pct = []
        for lf in loads:
            rates = net_gas_production_mol_s(
                lf * params.i_nom_a, 353.15, params.delta_m0_m, params, p_cathode_bar=p_bar
            )
            y_pct.append(
                100.0 * h2_in_o2_steady_state(rates["n_h2_cross_mol_s"], rates["n_o2_net_mol_s"])
            )
        ax2.plot(
            loads * 100.0,
            y_pct,
            color=color,
            linestyle=ls,
            linewidth=2.0,
            label=f"{p_bar:.0f} bar",
        )

    ax2.axhline(2.0, color=AMBER, linestyle="--", linewidth=1.3)
    ax2.text(58, 2.18, "Alarm limit (2.0 mol%)", fontsize=8.5, color="#996300")
    ax2.axhline(4.0, color="#B00020", linestyle="--", linewidth=1.3)
    ax2.text(58, 4.18, "LEL threshold (4.0 mol%)", fontsize=8.5, color="#B00020")
    ax2.set_xlabel("Stack load [% of nominal 2.0 A/cm²]")
    ax2.set_ylabel("H₂ in O₂ mole fraction [mol%]")
    ax2.set_title("(b) Steady-State Crossover vs. Load (80 °C)")
    ax2.set_xlim(6, 100)
    ax2.set_ylim(0, 8.5)
    ax2.legend(title="P_cathode", loc="upper right")

    fig.suptitle(
        "HydroSafe-Twin Mechanistic Baseline (literature-parameter; dense Nafion 117, 178 µm)",
        fontsize=10,
        color=SLATE,
        y=0.01,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save_fig(fig, out_path)


def _plot_fig2_fault_scenarios(
    fault_traces: dict[str, dict[str, pd.DataFrame]], out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), dpi=300)
    panels = [
        (
            "cloud_ramp_60pct_min",
            "y_h2_o2_max_pct",
            "H₂ in O₂ [mol%]",
            "(a) Cloud Ramp (>60%/min Drop)",
            True,
        ),
        (
            "chiller_trip",
            "t_stack_max_c",
            "Max stack temperature [°C]",
            "(b) Chiller Trip (UA → 10%)",
            False,
        ),
        (
            "summer_ambient_45c",
            "y_h2_o2_max_pct",
            "H₂ in O₂ [mol%]",
            "(c) 45 °C Summer Ambient Peak",
            True,
        ),
        (
            "membrane_pinhole_fault",
            "y_h2_o2_stack0_pct",
            "Stack 0 H₂ in O₂ [mol%]",
            "(d) Membrane Pinhole Fault (t = 5 min)",
            True,
        ),
    ]

    for ax, (sc_name, col, ylabel, title, show_h2_limits) in zip(axes.flat, panels, strict=True):
        for strat in STRATEGIES:
            df = fault_traces[sc_name][strat]
            ls = (
                "-"
                if strat == "hydrosafe_twin"
                else ("--" if strat == "static_curtailment" else "-.")
            )
            ax.plot(
                df["t_s"] / 60.0,
                df[col],
                color=STRATEGY_COLORS[strat],
                linewidth=1.9,
                linestyle=ls,
                label=STRATEGY_LABELS[strat],
            )
        if show_h2_limits:
            ax.axhline(2.0, color=AMBER, linestyle=":", linewidth=1.2)
            ax.axhline(4.0, color="#B00020", linestyle="--", linewidth=1.2)
            ax.text(0.5, 2.08, "Alarm 2%", fontsize=8, color="#996300")
            ax.text(0.5, 4.10, "LEL 4%", fontsize=8, color="#B00020")
            if sc_name == "cloud_ramp_60pct_min":
                ax.set_ylim(0.0, 5.6)
                peak_sc = float(fault_traces[sc_name]["static_curtailment"][col].max())
                t_pk = float(
                    fault_traces[sc_name]["static_curtailment"].loc[
                        fault_traces[sc_name]["static_curtailment"][col].idxmax(), "t_s"
                    ]
                    / 60.0
                )
                if peak_sc > 5.6:
                    ax.annotate(
                        f"Off-scale spike:\n{peak_sc:.1f} mol% (unpurged)",
                        xy=(t_pk, 5.45),
                        xytext=(max(1.0, t_pk - 11.5), 4.65),
                        fontsize=7.6,
                        color="#996300",
                        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.1},
                    )
            else:
                y_top = max(5.2, float(ax.get_ylim()[1]))
                ax.set_ylim(0.0, y_top)
        else:
            ax.axhline(90.0, color="#B00020", linestyle="--", linewidth=1.2)
            ax.text(0.5, 90.4, "Thermal limit 90 °C", fontsize=8, color="#B00020")

        ax.set_xlabel("Time [min]")
        ax.set_ylabel(ylabel)
        ax.set_title(title)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "Provenance: synthetic-disturbance scenarios (BDF-verified exponential-Euler stepper)",
        fontsize=9.5,
        color=SLATE,
        y=0.01,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    _save_fig(fig, out_path)


def _plot_fig3_ekf_tracking(params: StackParams, out_path: Path) -> None:
    rng = np.random.default_rng(123)
    dt_s = 5.0
    n_steps = 160
    t_min = np.arange(n_steps) * dt_s / 60.0

    true_state = StackState(
        t_k=350.15,
        y_h2_o2=0.011,
        delta_m_m=162.0e-6,
        delta_v_deg_v=0.010,
        prev_current_a=650.0,
    )
    ekf = StackEKF(
        params,
        initial_delta_m_m=params.delta_m0_m,
        initial_delta_v_deg_v=0.0,
        initial_y_h2_o2=0.008,
    )

    dm_true, dm_est, dm_std = [], [], []
    ph_true, ph_est, ph_std = [], [], []

    for k in range(n_steps):
        true_state.pinhole_factor = 6.0 if k >= 75 else 0.0
        cur_a = 600.0 + 220.0 * np.sin(0.09 * k)
        advance_stack_bdf(true_state, cur_a, params.t_cool_nominal_k, 307.15, dt_s, params)
        v_true = cell_voltage(
            cur_a,
            true_state.t_k,
            true_state.delta_m_m,
            params,
            delta_v_deg_v=true_state.delta_v_deg_v,
        )
        z_noisy = (
            v_true + float(rng.normal(0.0, 0.002)),
            true_state.t_k + float(rng.normal(0.0, 0.2)),
            float(np.clip(true_state.y_h2_o2 + rng.normal(0.0, 0.0005), 0.0, 1.0)),
        )
        est = ekf.update(
            z_noisy,
            current_a=cur_a,
            p_cathode_bar=params.p_cathode_bar,
            p_anode_bar=params.p_anode_bar,
            n_purge_mol_s=0.0,
            dt_s=dt_s,
        )
        dm_true.append(true_state.delta_m_m * 1.0e6)
        dm_est.append(est["delta_m_m"] * 1.0e6)
        dm_std.append(est["std_delta_m_um"])
        ph_true.append(true_state.pinhole_factor)
        ph_est.append(est["pinhole_factor"])
        ph_std.append(est["std_pinhole"])

    dm_est_a, dm_std_a = np.asarray(dm_est), np.asarray(dm_std)
    ph_est_a, ph_std_a = np.asarray(ph_est), np.asarray(ph_std)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)
    ax1.plot(t_min, dm_true, color="black", linewidth=2.0, label="True δ_m(t)")
    ax1.plot(t_min, dm_est_a, color=BLUE, linewidth=1.8, linestyle="--", label="EKF estimate")
    ax1.fill_between(
        t_min,
        dm_est_a - 2.0 * dm_std_a,
        dm_est_a + 2.0 * dm_std_a,
        color=SKY,
        alpha=0.35,
        label="±2σ band",
    )
    ax1.axvline(75 * dt_s / 60.0, color=VERMILION, linestyle=":", linewidth=1.2)
    ax1.set_xlabel("Time [min]")
    ax1.set_ylabel("Membrane thickness δ_m [µm]")
    ax1.set_title("(a) Hidden Membrane Thickness Recovery")
    ax1.legend(loc="upper right")

    ax2.plot(t_min, ph_true, color="black", linewidth=2.0, label="Injected pinhole factor")
    ax2.plot(t_min, ph_est_a, color=VERMILION, linewidth=1.8, linestyle="--", label="EKF estimate")
    ax2.fill_between(
        t_min,
        np.maximum(0.0, ph_est_a - 2.0 * ph_std_a),
        ph_est_a + 2.0 * ph_std_a,
        color="#F4A582",
        alpha=0.35,
        label="±2σ band",
    )
    ax2.axhline(1.5, color=AMBER, linestyle="--", linewidth=1.2)
    ax2.text(0.4, 1.72, "Isolation threshold (1.5)", fontsize=8.5, color="#996300")
    ax2.set_xlabel("Time [min]")
    ax2.set_ylabel("Effective pinhole factor [-]")
    ax2.set_title("(b) Pinhole Step-Fault Detection")
    ax2.legend(loc="upper left")

    fig.suptitle(
        "Provenance: synthetic sensor noise (σ_V = 2 mV, σ_T = 0.2 K, σ_y = 0.05 mol%)",
        fontsize=9.5,
        color=SLATE,
        y=0.01,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save_fig(fig, out_path)


def _plot_fig4_annual_ablation(
    summaries: list[dict[str, object]], out_path: Path
) -> None:
    labels = [STRATEGY_LABELS[str(s["strategy"])] for s in summaries]
    x = np.arange(len(labels))

    capex = np.array([float(s["capex_term_inr_kg"]) for s in summaries])
    repl = np.array([float(s["replacement_term_inr_kg"]) for s in summaries])
    elec = np.array([float(s["elec_term_inr_kg"]) for s in summaries])
    opex = np.array([float(s["opex_purge_water_inr_kg"]) for s in summaries])
    lcoh_usd = np.array([float(s["lcoh_usd_kg"]) for s in summaries])
    alarms = np.array([int(s["alarm_hours_2pct"]) for s in summaries])
    lels = np.array([int(s["lel_hours_4pct"]) for s in summaries])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.7), dpi=300)
    w = 0.54
    ax1.bar(x, elec, width=w, color=BLUE, label="Solar electricity")
    ax1.bar(x, capex, width=w, bottom=elec, color=SKY, label="Annualized CapEx")
    ax1.bar(x, repl, width=w, bottom=elec + capex, color=AMBER, label="Stack replacement reserve")
    ax1.bar(
        x, opex, width=w, bottom=elec + capex + repl, color=GREEN, label="Fixed O&M + water + N₂"
    )

    totals = elec + capex + repl + opex
    for xi, tot, usd in zip(x, totals, lcoh_usd, strict=True):
        ax1.text(
            xi, tot + 6, f"₹{tot:.0f}/kg\n(${usd:.2f})", ha="center", va="bottom", fontsize=8.8
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=10, ha="right")
    ax1.set_ylabel("LCOH [₹/kg H₂]")
    ax1.set_title("(a) Annualized LCOH Breakdown (83.5 ₹/USD)")
    ax1.set_ylim(0, float(np.max(totals)) * 1.38)
    ax1.legend(loc="upper center", ncol=2, fontsize=8.0, bbox_to_anchor=(0.5, 0.99))

    bw = 0.34
    ax2.bar(x - bw / 2, alarms, width=bw, color=AMBER, label="Hours ≥ 2.0 mol% alarm")
    ax2.bar(x + bw / 2, lels, width=bw, color=VERMILION, label="Hours ≥ 4.0 mol% LEL")
    for xi, ah, lh in zip(x, alarms, lels, strict=True):
        ax2.text(xi - bw / 2, ah + max(10, alarms.max() * 0.02), f"{ah}", ha="center", fontsize=8.5)
        ax2.text(xi + bw / 2, lh + max(10, alarms.max() * 0.02), f"{lh}", ha="center", fontsize=8.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=10, ha="right")
    ax2.set_ylabel("Operating hours per year [h/yr]")
    ax2.set_title("(b) Annual H₂-in-O₂ Safety Exceedances")
    ax2.set_ylim(0, max(50, float(alarms.max()) * 1.28))
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Provenance: synthetic-disturbance Tuticorin 8,760 h solar + literature-parameter kinetics",
        fontsize=9.5,
        color=SLATE,
        y=0.01,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save_fig(fig, out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HydroSafe-Twin annual ablation and plots.")
    parser.add_argument("--config", default="configs/tuticorin_pem_4stack.yaml")
    parser.add_argument("--faults", default="configs/fault_scenarios.yaml")
    parser.add_argument("--nsrdb-csv", default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    _configure_matplotlib()
    results_dir = Path(args.results_dir)
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    params, safety, econ, n_stacks = load_plant_config(args.config)
    profile = (
        load_nsrdb_csv(args.nsrdb_csv)
        if args.nsrdb_csv
        else generate_synthetic_tuticorin_year(nominal_pv_mw=1.05, seed=42, site="tuticorin")
    )

    annual_rows: list[dict[str, object]] = []
    for strat in STRATEGIES:
        summary, _trace = simulate_annual_plant(
            profile, strat, params, safety, econ, n_stacks=n_stacks
        )
        annual_rows.append(summary.to_dict())

    annual_df = pd.DataFrame(annual_rows)
    annual_df.to_csv(results_dir / "annual_ablation.csv", index=False)

    fault_rows: list[dict[str, object]] = []
    fault_traces: dict[str, dict[str, pd.DataFrame]] = {}
    for sc_name in FAULTS:
        sc_df, sc_meta = generate_fault_scenario(sc_name, args.faults)
        fault_traces[sc_name] = {}
        for strat in STRATEGIES:
            trace = simulate_fault_scenario(
                sc_df, sc_meta, strat, params, safety, n_stacks=n_stacks
            )
            fault_traces[sc_name][strat] = trace
            fault_rows.append(
                {
                    "scenario": sc_name,
                    "strategy": strat,
                    "peak_y_h2_o2_pct": round(float(trace["y_h2_o2_max_pct"].max()), 3),
                    "peak_y_stack0_pct": round(float(trace["y_h2_o2_stack0_pct"].max()), 3),
                    "peak_temp_c": round(float(trace["t_stack_max_c"].max()), 2),
                    "alarm_samples_2pct": int((trace["y_h2_o2_max_pct"] >= 2.0).sum()),
                    "lel_samples_4pct": int((trace["y_h2_o2_max_pct"] >= 4.0).sum()),
                    "total_purge_mol": round(
                        float(np.trapezoid(trace["purge_total_mol_s"], trace["t_s"])), 2
                    ),
                }
            )

    fault_df = pd.DataFrame(fault_rows)
    fault_df.to_csv(results_dir / "fault_scenarios_summary.csv", index=False)

    _plot_fig1_polarization_crossover(params, fig_dir / "fig1_polarization_and_crossover.png")
    _plot_fig2_fault_scenarios(fault_traces, fig_dir / "fig2_fault_response_safety.png")
    _plot_fig3_ekf_tracking(params, fig_dir / "fig3_ekf_tracking.png")
    _plot_fig4_annual_ablation(annual_rows, fig_dir / "fig4_annual_ablation_lcoh.png")

    report = {
        "provenance": str(profile["provenance"].iloc[0]),
        "annual_mean_daily_ghi_kwh_m2": round(float(profile["ghi_w_m2"].sum() / 1000.0 / 365.0), 3),
        "annual_ablation": annual_rows,
        "fault_scenarios": fault_rows,
    }
    (results_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    cols = [
        "strategy",
        "annual_h2_kg",
        "specific_energy_kwh_kg",
        "curtailed_pct",
        "purge_loss_pct",
        "std_stack_hours",
        "min_delta_m_um",
        "alarm_hours_2pct",
        "lel_hours_4pct",
        "lcoh_inr_kg",
        "lcoh_usd_kg",
    ]
    print(annual_df[cols].to_string(index=False))
    print("\n--- Fault Scenarios ---")
    print(fault_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
