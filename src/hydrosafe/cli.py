"""Headless CLI runner for HydroSafe-Twin simulations and benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hydrosafe.lcoh_economics import simulate_annual_plant, simulate_fault_scenario
from hydrosafe.params import load_plant_config
from hydrosafe.re_profile_loader import (
    generate_fault_scenario,
    generate_synthetic_tuticorin_year,
    load_nsrdb_csv,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="hydrosafe",
        description="HydroSafe-Twin PEM electrolyzer safety, degradation, and LCOH simulator.",
    )
    parser.add_argument(
        "--config",
        default="configs/tuticorin_pem_4stack.yaml",
        help="Path to plant YAML configuration.",
    )
    parser.add_argument(
        "--nsrdb-csv",
        default=None,
        help="Optional path to an NREL NSRDB SUNY India hourly CSV file.",
    )
    parser.add_argument(
        "--strategy",
        choices=("equal_load", "static_curtailment", "hydrosafe_twin"),
        default="hydrosafe_twin",
        help="Supervisory dispatch strategy.",
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="Optional fault scenario name from configs/fault_scenarios.yaml.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional JSON output path for summary metrics.",
    )
    args = parser.parse_args()

    params, safety, econ, n_stacks = load_plant_config(args.config)

    if args.scenario is not None:
        sc_df, sc_meta = generate_fault_scenario(args.scenario, "configs/fault_scenarios.yaml")
        trace = simulate_fault_scenario(
            sc_df, sc_meta, args.strategy, params, safety, n_stacks=n_stacks
        )
        report = {
            "mode": "fault_scenario",
            "scenario": args.scenario,
            "strategy": args.strategy,
            "peak_y_h2_o2_pct": round(float(trace["y_h2_o2_max_pct"].max()), 3),
            "peak_temp_c": round(float(trace["t_stack_max_c"].max()), 2),
            "alarm_samples_2pct": int((trace["y_h2_o2_max_pct"] >= 2.0).sum()),
            "lel_samples_4pct": int((trace["y_h2_o2_max_pct"] >= 4.0).sum()),
        }
    else:
        profile = (
            load_nsrdb_csv(args.nsrdb_csv)
            if args.nsrdb_csv
            else generate_synthetic_tuticorin_year()
        )
        summary, _trace = simulate_annual_plant(
            profile, args.strategy, params, safety, econ, n_stacks=n_stacks
        )
        report = summary.to_dict()

    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
