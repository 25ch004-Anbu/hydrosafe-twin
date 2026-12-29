#!/usr/bin/env python3
"""Sensitivity analysis for [PARAMETER_ASSUMPTION] aging and economic bounds.

Quantifies HydroSafe-Twin LCOH (INR/kg and USD/kg) and Year-1 minimum membrane
thickness sensitivity across:
  - Chemical thinning rate k_chem_ref (0.5x, 1.0x, 2.0x)
  - Cycling thinning rate k_cyc (0.5x, 1.0x, 2.0x)
  - Electrolyzer CapEx (60k, 75k, 90k INR/kW)
  - Standalone solar tariff (2.40, 2.60, 2.80 INR/kWh)
  - Hybrid / firm-RE capacity factor check (22% solar-only vs. 55% firm hybrid)

Outputs:
  - results/sensitivity_summary.csv
  - results/figures/fig5_sensitivity_tornado.png (300 DPI) + .svg
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hydrosafe.lcoh_economics import compute_lcoh_breakdown, simulate_annual_plant
from hydrosafe.params import load_plant_config
from hydrosafe.re_profile_loader import generate_synthetic_tuticorin_year

BLUE = "#0072B2"
VERMILION = "#D55E00"
SLATE = "#4D4D4D"


def main() -> int:
    params, safety, econ, n_stacks = load_plant_config("configs/tuticorin_pem_4stack.yaml")
    profile = generate_synthetic_tuticorin_year(nominal_pv_mw=1.05, seed=42, site="tuticorin")
    results_dir = Path("results")
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    base, _ = simulate_annual_plant(
        profile, "hydrosafe_twin", params, safety, econ, n_stacks=n_stacks
    )
    base_lcoh = base.lcoh_inr_kg
    rows: list[dict[str, object]] = [
        {
            "parameter": "baseline",
            "case": "nominal",
            "lcoh_inr_kg": base.lcoh_inr_kg,
            "lcoh_usd_kg": base.lcoh_usd_kg,
            "delta_lcoh_inr_kg": 0.0,
            "min_delta_m_um": base.min_delta_m_um,
        }
    ]

    # One-at-a-time physics degradation bounds
    phys_sweeps = [
        ("k_chem_ref_m_s", "0.5x", replace(params, k_chem_ref_m_s=0.5 * params.k_chem_ref_m_s)),
        ("k_chem_ref_m_s", "2.0x", replace(params, k_chem_ref_m_s=2.0 * params.k_chem_ref_m_s)),
        ("k_cyc_m_per_a", "0.5x", replace(params, k_cyc_m_per_a=0.5 * params.k_cyc_m_per_a)),
        ("k_cyc_m_per_a", "2.0x", replace(params, k_cyc_m_per_a=2.0 * params.k_cyc_m_per_a)),
    ]
    for pname, label, p_mod in phys_sweeps:
        s, _ = simulate_annual_plant(
            profile, "hydrosafe_twin", p_mod, safety, econ, n_stacks=n_stacks
        )
        rows.append(
            {
                "parameter": pname,
                "case": label,
                "lcoh_inr_kg": s.lcoh_inr_kg,
                "lcoh_usd_kg": s.lcoh_usd_kg,
                "delta_lcoh_inr_kg": round(s.lcoh_inr_kg - base_lcoh, 2),
                "min_delta_m_um": s.min_delta_m_um,
            }
        )

    # One-at-a-time economic sweeps (same annual H2, energy, purge, thinning)
    rated_kw = n_stacks * params.n_cells * params.i_nom_a * 1.93 / 1000.0
    total_elec_kwh = base.annual_h2_kg * base.specific_energy_kwh_kg
    mean_thin_frac = (params.delta_m0_m * 1.0e6 - base.mean_delta_m_um - 3.5) / (
        params.delta_m0_m * 1.0e6
    )
    mean_thin_frac = max(mean_thin_frac, 0.0)

    econ_sweeps = [
        ("capex_inr_per_kw", "60k INR/kW", replace(econ, capex_inr_per_kw=60000.0)),
        ("capex_inr_per_kw", "90k INR/kW", replace(econ, capex_inr_per_kw=90000.0)),
        ("solar_tariff_inr_per_kwh", "2.40 INR/kWh", replace(econ, solar_tariff_inr_per_kwh=2.40)),
        ("solar_tariff_inr_per_kwh", "2.80 INR/kWh", replace(econ, solar_tariff_inr_per_kwh=2.80)),
    ]
    for pname, label, e_mod in econ_sweeps:
        br = compute_lcoh_breakdown(
            base.annual_h2_kg, total_elec_kwh, base.purge_n2_mol, rated_kw, mean_thin_frac, e_mod
        )
        lcoh_val = round(br["lcoh_inr_kg"], 2)
        rows.append(
            {
                "parameter": pname,
                "case": label,
                "lcoh_inr_kg": lcoh_val,
                "lcoh_usd_kg": round(br["lcoh_usd_kg"], 3),
                "delta_lcoh_inr_kg": round(lcoh_val - base_lcoh, 2),
                "min_delta_m_um": base.min_delta_m_um,
            }
        )

    # Illustrative hybrid/RTC 55% CF check (at 4.20 INR/kWh blended RTC tariff)
    scale_cf = 0.55 / 0.215
    hybrid_br = compute_lcoh_breakdown(
        base.annual_h2_kg * scale_cf,
        total_elec_kwh * scale_cf,
        base.purge_n2_mol * 0.5,
        rated_kw,
        mean_thin_frac * 1.4,
        replace(econ, solar_tariff_inr_per_kwh=4.20),
    )
    rows.append(
        {
            "parameter": "rtc_hybrid_55pct_cf",
            "case": "55% CF @ 4.20 INR/kWh",
            "lcoh_inr_kg": round(hybrid_br["lcoh_inr_kg"], 2),
            "lcoh_usd_kg": round(hybrid_br["lcoh_usd_kg"], 3),
            "delta_lcoh_inr_kg": round(hybrid_br["lcoh_inr_kg"] - base_lcoh, 2),
            "min_delta_m_um": base.min_delta_m_um,
        }
    )

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / "sensitivity_summary.csv", index=False)

    # Tornado plot (low vs high relative to standalone solar baseline)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
        }
    )
    items = [
        (
            "Solar tariff (2.40–2.80 ₹/kWh)",
            "solar_tariff_inr_per_kwh",
            "2.40 INR/kWh",
            "2.80 INR/kWh",
        ),
        ("Chemical thinning k_chem (0.5–2×)", "k_chem_ref_m_s", "0.5x", "2.0x"),
        ("Electrolyzer CapEx (₹60k–90k/kW)", "capex_inr_per_kw", "60k INR/kW", "90k INR/kW"),
        ("Cycling thinning k_cyc (0.5–2×)", "k_cyc_m_per_a", "0.5x", "2.0x"),
    ]
    y = np.arange(len(items))
    lows, highs, ylabels = [], [], []
    for label, pkey, c_lo, c_hi in items:
        d_lo = float(
            df.loc[(df["parameter"] == pkey) & (df["case"] == c_lo), "delta_lcoh_inr_kg"].iloc[0]
        )
        d_hi = float(
            df.loc[(df["parameter"] == pkey) & (df["case"] == c_hi), "delta_lcoh_inr_kg"].iloc[0]
        )
        lows.append(d_lo)
        highs.append(d_hi)
        ylabels.append(label)

    fig, ax = plt.subplots(figsize=(8.6, 4.1), dpi=300)
    ax.barh(y, lows, height=0.52, color=BLUE, label="Lower bound")
    ax.barh(y, highs, height=0.52, color=VERMILION, label="Upper bound")
    ax.axvline(0.0, color="black", linewidth=1.0)
    for yi, lo, hi in zip(y, lows, highs, strict=True):
        ax.text(lo - 2.0, yi, f"{lo:+.1f}", va="center", ha="right", fontsize=8.8)
        ax.text(hi + 2.0, yi, f"{hi:+.1f}", va="center", ha="left", fontsize=8.8)
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels)
    ax.set_xlabel(f"ΔLCOH vs. baseline (₹{base_lcoh:.2f}/kg) [₹/kg H₂]")
    ax.set_title("HydroSafe-Twin One-at-a-Time Parameter Sensitivity (Tuticorin Solar-Only)")
    span = max(abs(min(lows)), abs(max(highs))) * 1.32
    ax.set_xlim(-span, span)
    ax.legend(loc="lower right", frameon=True)
    fig.suptitle(
        "Provenance: synthetic-disturbance solar input + [PARAMETER_ASSUMPTION] sensitivity bounds",
        fontsize=8.8,
        color=SLATE,
        y=0.01,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fig_dir / "fig5_sensitivity_tornado.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_sensitivity_tornado.svg", bbox_inches="tight")
    plt.close(fig)

    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
