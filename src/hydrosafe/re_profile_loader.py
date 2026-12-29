"""Solar irradiance / PV power loader and fault-scenario generator.

Supports:
1. Real NREL NSRDB SUNY India 10 km hourly CSVs (2-line metadata header) tagged
   with provenance ``public-external-data``.
2. Offline physics-constrained Tuticorin/Chennai annual hourly solar profile
   anchored to ~5.3 kWh/m^2/day GHI and 24-36 C coastal ambient temperatures,
   tagged strictly as ``synthetic-disturbance``.
3. High-resolution (2-5 s) disturbance profiles from ``configs/fault_scenarios.yaml``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


def _ghi_to_pv_mw(
    ghi_w_m2: np.ndarray,
    t_amb_c: np.ndarray,
    nominal_pv_mw: float,
    *,
    noct_c: float = 45.0,
    gamma_p_per_c: float = -0.004,
    inverter_eff: float = 0.96,
) -> np.ndarray:
    """Convert GHI [W/m^2] and ambient T [C] into net DC-coupled PV power [MW]."""
    ghi_pos = np.maximum(ghi_w_m2, 0.0)
    t_cell_c = t_amb_c + ((noct_c - 20.0) / 800.0) * ghi_pos
    temp_factor = np.clip(1.0 + gamma_p_per_c * (t_cell_c - 25.0), 0.70, 1.12)
    p_mw = nominal_pv_mw * (ghi_pos / 1000.0) * temp_factor * inverter_eff
    return np.clip(p_mw, 0.0, nominal_pv_mw)


def load_nsrdb_csv(
    csv_path: str | Path,
    nominal_pv_mw: float = 1.05,
    *,
    site_label: str = "NSRDB_India",
) -> pd.DataFrame:
    """Load an NREL NSRDB SUNY India hourly CSV file.

    NSRDB downloads contain 2 metadata header lines followed by column headers
    including ``Year, Month, Day, Hour, Minute, GHI, Temperature``.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"NSRDB CSV not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        first_line = fh.readline().lower()
    skiprows = 2 if first_line.startswith("source") or "latitude" in first_line else 0
    df = pd.read_csv(path, skiprows=skiprows)

    required = {"Year", "Month", "Day", "Hour", "GHI", "Temperature"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"NSRDB CSV missing columns: {sorted(missing)}")

    minute = df["Minute"] if "Minute" in df.columns else 0
    ts = pd.to_datetime(
        {
            "year": df["Year"],
            "month": df["Month"],
            "day": df["Day"],
            "hour": df["Hour"],
            "minute": minute,
        }
    )
    ghi = df["GHI"].to_numpy(dtype=float)
    t_amb_c = df["Temperature"].to_numpy(dtype=float)
    pv_mw = _ghi_to_pv_mw(ghi, t_amb_c, nominal_pv_mw)
    t_s = np.arange(len(df), dtype=float) * 3600.0

    return pd.DataFrame(
        {
            "timestamp": ts,
            "t_s": t_s,
            "ghi_w_m2": ghi,
            "t_amb_c": t_amb_c,
            "pv_power_mw": pv_mw,
            "site": site_label,
            "provenance": "public-external-data",
        }
    )


def generate_synthetic_tuticorin_year(
    nominal_pv_mw: float = 1.05,
    *,
    year: int = 2025,
    seed: int = 42,
    site: str = "tuticorin",
) -> pd.DataFrame:
    """Generate an hourly 8,760-step solar/ambient profile anchored to Tamil Nadu climate.

    Monthly clear-sky scaling reflects Thoothukudi (Tuticorin) seasonality:
    dry peak Mar-May (~6.1-6.4 kWh/m^2/day) and NE monsoon dip Oct-Dec (~4.0-4.6 kWh/m^2/day),
    averaging ~5.2-5.5 kWh/m^2/day overall. Coastal ambient sits mainly in 24-36 C
    with occasional summer afternoon peaks up to ~40 C.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(f"{year}-01-01 00:00", periods=8760, freq="h")

    # Monthly clearness and mean ambient baselines (1=Jan ... 12=Dec)
    # Site anchor: Tuticorin (~5.3 kWh/m^2/day, 8.76 N) vs Chennai (~4.9 kWh/m^2/day, 13.08 N)
    if site.lower() == "chennai":
        monthly_peak_w = np.array(
            [860, 935, 990, 1010, 1000, 905, 840, 860, 880, 750, 700, 765], dtype=float
        )
        monthly_t_mean = np.array(
            [25.2, 26.8, 29.0, 31.4, 32.8, 31.8, 30.6, 30.2, 29.6, 28.0, 26.4, 25.4]
        )
    else:
        monthly_peak_w = np.array(
            [895, 970, 1035, 1045, 1025, 940, 915, 940, 960, 795, 720, 785], dtype=float
        )
        monthly_t_mean = np.array(
            [26.2, 27.6, 29.6, 31.4, 32.4, 31.2, 30.6, 30.5, 30.2, 28.8, 27.2, 26.2]
        )

    month_idx = ts.month.to_numpy() - 1
    hour = ts.hour.to_numpy(dtype=float) + 0.5
    doy = ts.dayofyear.to_numpy(dtype=float)

    # Solar declination & elevation approximation for latitude ~8.76 N (Tuticorin)
    lat_rad = math.radians(13.08 if site.lower() == "chennai" else 8.76)
    decl_rad = np.radians(23.44 * np.sin(2.0 * math.pi * (doy - 81.0) / 365.0))
    hour_angle = np.radians(15.0 * (hour - 12.0))
    sin_elev = (
        np.sin(lat_rad) * np.sin(decl_rad)
        + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(hour_angle)
    )
    day_shape = np.maximum(sin_elev, 0.0) ** 1.15

    # Correlated AR(1) cloud-transmittance factor; stronger intermittency in monsoon months
    monsoon_prob = np.where((month_idx >= 9) | (month_idx <= 0), 0.28, 0.16)
    cloud_state = np.ones(8760, dtype=float)
    phi = 0.65
    for k in range(1, 8760):
        shock = rng.normal(0.0, 0.12)
        cloud_state[k] = np.clip(phi * cloud_state[k - 1] + (1.0 - phi) * 0.90 + shock, 0.12, 1.0)
        if rng.random() < monsoon_prob[k] * 0.15:
            # Passing convective cloud bank causing sharp low-load drop
            cloud_state[k] = rng.uniform(0.10, 0.35)

    ghi = monthly_peak_w[month_idx] * day_shape * cloud_state
    ghi = np.where(sin_elev > 0.0, np.clip(ghi, 0.0, 1050.0), 0.0)

    # Diurnal ambient temperature peaking near 14:30 local solar time
    diurnal = 4.6 * np.sin(2.0 * math.pi * (hour - 8.5) / 24.0)
    t_amb_c = monthly_t_mean[month_idx] + diurnal + rng.normal(0.0, 0.6, size=8760)
    # Sparse coastal heat-wave peaks in April-May
    heatwave = ((month_idx == 3) | (month_idx == 4)) & (rng.random(8760) < 0.04)
    t_amb_c = np.where(heatwave & (hour >= 11) & (hour <= 16), t_amb_c + 6.5, t_amb_c)

    pv_mw = _ghi_to_pv_mw(ghi, t_amb_c, nominal_pv_mw)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "t_s": np.arange(8760, dtype=float) * 3600.0,
            "ghi_w_m2": ghi,
            "t_amb_c": t_amb_c,
            "pv_power_mw": pv_mw,
            "site": site.lower(),
            "provenance": "synthetic-disturbance",
        }
    )


def generate_fault_scenario(
    scenario_name: str,
    config_path: str | Path,
    nominal_pv_mw: float = 1.05,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build high-resolution fault scenario time series from ``fault_scenarios.yaml``."""
    cfg_path = Path(config_path)
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    scenarios = raw.get("scenarios", {})
    if scenario_name not in scenarios:
        raise KeyError(
            f"Unknown scenario '{scenario_name}'. Available: {sorted(scenarios)}"
        )
    sc = dict(scenarios[scenario_name])
    duration_s = float(sc["duration_s"])
    dt_s = float(sc["dt_s"])
    n_steps = int(round(duration_s / dt_s)) + 1
    t_s = np.linspace(0.0, duration_s, n_steps)

    t_amb_c = np.full(n_steps, float(sc["t_amb_c"]), dtype=float)
    t_cool_c = np.full(n_steps, float(sc["t_cool_c"]), dtype=float)
    ua_mult = np.ones(n_steps, dtype=float)
    pinhole_add = np.zeros(n_steps, dtype=float)
    p_frac = np.full(n_steps, float(sc["p_frac_initial"]), dtype=float)

    if scenario_name == "cloud_ramp_60pct_min":
        r0 = float(sc["ramp_start_s"])
        r_dur = float(sc["ramp_duration_s"])
        p_lo = float(sc["p_frac_low"])
        p_hi = float(sc["p_frac_initial"])
        rec0 = float(sc["recovery_start_s"])
        rec_dur = float(sc["recovery_duration_s"])
        for i, t in enumerate(t_s):
            if t < r0:
                p_frac[i] = p_hi
            elif t < r0 + r_dur:
                p_frac[i] = p_hi - (p_hi - p_lo) * ((t - r0) / r_dur)
            elif t < rec0:
                p_frac[i] = p_lo
            elif t < rec0 + rec_dur:
                p_frac[i] = p_lo + (p_hi - p_lo) * ((t - rec0) / rec_dur)
            else:
                p_frac[i] = p_hi
    elif scenario_name == "chiller_trip":
        f0 = float(sc["fault_start_s"])
        f1 = float(sc["fault_end_s"])
        mult = float(sc["ua_cool_multiplier"])
        ua_mult[(t_s >= f0) & (t_s < f1)] = mult
    elif scenario_name == "summer_ambient_45c":
        m0 = float(sc["mid_start_s"])
        p_frac[t_s >= m0] = float(sc["p_frac_mid"])
    elif scenario_name == "membrane_pinhole_fault":
        f0 = float(sc["fault_start_s"])
        pinhole_add[t_s >= f0] = float(sc["pinhole_factor"])

    df = pd.DataFrame(
        {
            "t_s": t_s,
            "pv_power_mw": p_frac * nominal_pv_mw,
            "t_amb_c": t_amb_c,
            "t_cool_c": t_cool_c,
            "ua_cool_multiplier": ua_mult,
            "pinhole_fault_level": pinhole_add,
            "provenance": "synthetic-disturbance",
        }
    )
    return df, sc
