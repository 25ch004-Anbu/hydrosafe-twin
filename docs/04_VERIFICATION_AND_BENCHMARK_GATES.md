# Automated Verification & Benchmark Gates

No phase is complete until every gate below passes with live command output recorded in `planning/progress.md`.

## Gate 1 — Conservation Laws & Numerical Hygiene (`tests/test_conservation.py`)
- **Faraday stoichiometry:** At zero crossover, $\dot{n}_{\text{H}_2} / \dot{n}_{\text{O}_2} = 2.00000000$ within `< 1e-10`.
- **Mass & molar conservation:** Total hydrogen produced = net product + crossover loss within `< 1e-8` relative error across a 24-hour dynamic load profile.
- **Thermal energy conservation:** Cumulative electrical input minus thermoneutral enthalpy minus cooling/ambient heat removal equals $C_{\text{th}}(T_{\text{end}} - T_0)$ within `< 1e-8` relative error.
- **Stiff solver stability:** `solve_ivp(method="BDF")` completes a 60%/min cloud ramp and step ON/OFF event with zero NaN/Inf states and bounded residuals.

## Gate 2 — Literature Physics Parity (`tests/test_polarization_crossover.py`)
- **Polarization curve monotonicity & range:** Single-cell voltage lies within published PEM operating bounds (~1.48–2.10 V across 0.05–2.0 A/cm² at 60–80 °C) and increases monotonically with current density and membrane thickness.
- **Low-load crossover rise:** Decreasing current density below 20% nominal load at elevated cathode pressure causes $y_{\text{H}_2,\text{O}_2}$ to rise sharply toward the 2–4 mol% regime, reproducing the physical behavior documented in *J. Power Sources* (2023) and *RSER* (2025).
- **Thinning feedback:** Reducing $\delta_m$ increases crossover flux $J_{\text{H}_2}^{\text{cross}}$ inversely with $\delta_m$ while lowering ohmic resistance, matching physical trade-offs.

## Gate 3 — EKF State Observer Accuracy (`tests/test_ekf_observer.py`)
- Under realistic Gaussian sensor noise ($\sigma_V = 2$ mV, $\sigma_T = 0.2$ K, $\sigma_y = 0.05$ mol%), EKF tracks hidden membrane thinning $\delta_m(t)$ and pinhole fault step-changes within `< 5%` relative RMSE without covariance divergence.

## Gate 4 — Supervisory Safety & Economic Ablation (`benchmarks/run_annual_ablation.py`)
- **Safety:** Zero breaches of the 4.0 mol% LEL threshold and minimized 2.0 mol% alarm trips across all 4 fault scenarios (60%/min cloud drop, chiller trip, 45 °C ambient, pinhole fault).
- **Ablation Table:** Produce reproducible comparison metrics (annual H2 kg, specific energy kWh/kg, purge loss %, stack hours, end-of-year $\delta_m$, LCOH in ₹/kg and $/kg) across:
  1. Equal-Load Sharing (baseline)
  2. Static Low-Load Curtailment
  3. HydroSafe-Twin Safety-Aware Stack Rotation + Adaptive Purge

## Gate 5 — Code Quality & Anti-AI Gate
- `ruff check src tests benchmarks` exits with code `0`.
- `pytest -v --cov=hydrosafe` exits with `100%` passing tests.
- Banned-word grep check from `docs/03_HUMAN_CRAFT_ANTI_AI_CHECKLIST.md` returns `0` matches.
