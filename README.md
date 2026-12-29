# HydroSafe-Twin

Coupled dynamic degradation, transient H₂-crossover safety, and supervisory control simulator for multi-stack PEM green-hydrogen electrolyzers powered by intermittent solar generation.

`hydrosafe-twin` models a 4-stack, 1 MW-class PEM plant (140 cells/stack, 500 cm² active area, Nafion 117 at 178 µm) anchored to Thoothukudi (Tuticorin), Tamil Nadu solar seasonality (`8.7642 N, 78.1348 E`). It links single-cell electrochemistry, Fickian and fault-driven Darcy hydrogen crossover, lumped thermal balance-of-plant (BoP) dynamics, chemical plus cycling membrane thinning, an Extended Kalman Filter (EKF) state observer, multi-stack dispatch control, and annualized LCOH economics (INR/kg and USD/kg).

## Quickstart

Python 3.11+ is required. Inside an isolated virtual environment (telemetry off):

```powershell
# Windows PowerShell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe "numpy>=1.26,<3" "scipy>=1.12,<2" "pandas>=2.1,<3" "matplotlib>=3.8,<4" "pyyaml>=6.0,<7" "casadi>=3.6,<4" "pytest>=8.0,<10" "pytest-cov>=5.0,<8" "ruff>=0.4"
uv pip install --python .venv\Scripts\python.exe --no-deps -e .

# Run verification tests and linter
.venv\Scripts\python.exe -m pytest -v --cov=hydrosafe
.venv\Scripts\ruff.exe check src tests benchmarks scripts

# Regenerate annual ablation tables, fault summaries, and 300 DPI figures
.venv\Scripts\python.exe benchmarks\run_annual_ablation.py

# Single-strategy headless CLI runs (optional --nsrdb-csv path/to/file.csv)
.venv\Scripts\hydrosafe.exe --strategy hydrosafe_twin --out results/cli_annual.json
.venv\Scripts\hydrosafe.exe --scenario membrane_pinhole_fault --strategy hydrosafe_twin

# Parameter and hybrid-CF sensitivity analysis
.venv\Scripts\python.exe benchmarks\run_sensitivity.py
```

## Governing Equations

1. **Electrochemical polarization** (`src/hydrosafe/cell_electrochem.py`):
   $$V_{\text{cell}}(t) = E_{\text{rev}}(T, P) + \eta_{\text{act,a}}(i, T) + \eta_{\text{act,c}}(i, T) + i R_{\text{ohm}}(T, \delta_m(t)) + \eta_{\text{conc}}(i, T) + \Delta V_{\text{deg}}(t)$$
   Reversible potential uses LeRoy et al. (1980) with Magnus water-vapor pressure correction; Nafion proton conductivity uses Springer, Zawodzinski, and Gottesfeld (1991) at liquid-water hydration $\lambda = 22$.

2. **Faraday generation and transient H₂-in-O₂ crossover** (`src/hydrosafe/crossover_safety.py`):
   $$J_{\text{H}_2}^{\text{cross}} = \frac{\varepsilon_{\text{H}_2}(T)\,\Delta P_{\text{H}_2,\text{eff}}}{\delta_m(t)} + K_{p,\text{eff}}\frac{\Delta P}{\mu(T)\,\delta_m(t)}c_{\text{H}_2,\text{cat}}$$
   $$\frac{dy_{\text{H}_2,\text{O}_2}}{dt} = \frac{\dot{n}_{\text{H}_2,\text{cross}} - y_{\text{H}_2,\text{O}_2}\left(\dot{n}_{\text{O}_2,\text{net}} + \dot{n}_{\text{H}_2,\text{cross}} + \dot{n}_{\text{purge}}\right)}{n_{\text{sep}}(T, P_{\text{an}})}$$
   Intact dense Nafion sets $K_{p,\text{intact}} = 0$ per Schalenbach et al.; nonzero $K_{p,\text{eff}}$ activates strictly for micro-pinhole faults. Safety limits enforce a 2.0 mol% alarm threshold and a 4.0 mol% lower explosion limit (LEL).

3. **Lumped stack thermal balance** (`src/hydrosafe/thermal_bop.py`):
   $$C_{\text{th}}\frac{dT}{dt} = N_c I\left(V_{\text{cell}} - V_{\text{tn}}(T)\right) - UA_{\text{cool}}(T - T_{\text{cool}}) - UA_{\text{amb}}(T - T_{\text{amb}})$$

4. **Membrane thinning and voltage fade** (`src/hydrosafe/degradation_model.py`):
   $$\frac{d\delta_m}{dt} = -k_{\text{chem}}(T, J_{\text{H}_2}^{\text{cross}}) - k_{\text{cyc}}\left|\frac{dI}{dt}\right|, \qquad \frac{d(\Delta V_{\text{deg}})}{dt} = r_{\text{base}}(i, T) + r_{\text{cyc}}\left|\frac{dI}{dt}\right|$$

5. **Hidden-state estimation** (`src/hydrosafe/state_observer.py`):
   A scaled 3-state EKF estimates $[\delta_m\ (\mu\text{m}),\ \Delta V_{\text{deg}}\ (\text{mV}),\ \text{pinhole\_factor}]$ from noisy measurements $[V_{\text{cell}}, T, y_{\text{H}_2,\text{O}_2}]$ ($\sigma_V = 2\text{ mV}$, $\sigma_T = 0.2\text{ K}$, $\sigma_y = 0.05\text{ mol\%}$) using central-difference Jacobians and Joseph-form covariance updates. Fusing $y_{\text{H}_2,\text{O}_2}$ separates ohmic thinning drop from irreversible voltage fade and pinhole leaks.

6. **Supervisory control and CasADi NLP dispatch** (`src/hydrosafe/supervisory_controller.py`):
   Compares `equal_load`, `static_curtailment` (fixed stack order, 35% floor, constant 30 bar, unpurged), and `hydrosafe_twin` (EKF health-weighted rotation, pinhole isolation, partial-load cathode pressure turndown, overnight standby equalization to 1 bar, thermal derating above 85 °C, ramp-rate limiting, and adaptive N₂ purge targeting 1.7 mol%). Also provides `optimize_dispatch_casadi(...)`, a CasADi + IPOPT nonlinear constrained allocator optimizing per-stack current, cathode pressure, and purge rate against power balance and H₂-in-O₂ safety constraints.

## Benchmark Results

### Verification Residuals (Automated Gates)

- Faraday stoichiometry error (zero crossover): `0.000e+00` (`< 1e-10`)
- 24-hour H₂ molar mass balance relative error: `1.716e-14` (`< 1e-8`)
- 24-hour thermal energy balance relative error: `5.089e-16` (`< 1e-8`)
- EKF hidden membrane thickness relative RMSE: `0.451%` (`< 5.0%`) under `σ_V = 2 mV`, `σ_T = 0.2 K`, `σ_y = 0.05 mol%`
- Test suite and linter: `22 passed` (`96%` coverage, including CasADi IPOPT dispatch), `ruff check` exit `0`, banned-word audit `0` hits

### Annual 8,760-Hour Ablation (Tuticorin Solar Profile, 5.271 kWh/m²/day Mean GHI)

All figures below are simulation outputs generated by `benchmarks/run_annual_ablation.py` from `synthetic-disturbance` hourly solar/ambient inputs and `literature-parameter` kinetics (not laboratory measurements). Economics use 83.5 ₹/USD, ₹75,000/kW PEM CapEx, 8% WACC over 20 years, 40% stack replacement reserve scaled by annual thinning fraction, ₹2.60/kWh standalone solar electricity, and 8% BoP auxiliary overhead.

| Strategy | Annual H₂ [kg] | SEC [kWh/kg] | Curtailed [%] | Purge Loss [%] | Stack-Hour Std [h] | Min δ_m [µm] | Alarms ≥2% [h] | LEL ≥4% [h] | LCOH [₹/kg] | LCOH [$/kg] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal-Load Baseline | 35,479.8 | 48.85 | 0.00 | 0.00 | 0.0 | 153.66 | 1,239 | 624 | 643.97 | 7.71 |
| Static Curtailment (35%) | 34,392.1 | 49.38 | 1.91 | 0.00 | 562.5 | 153.40 | 0* | 0* | 674.53 | 8.08 |
| HydroSafe-Twin | 34,930.6 | 49.23 | 0.71 | 4.03 | 136.9 | 158.71 | 0 | 0 | 604.22 | 7.24 |

*\*`alarm_hours_2pct` and `lel_hours_4pct` count energized operating hours. In dynamic shutdown without standby depressurization or purge, `static_curtailment` spiked to 51.6 mol% H₂-in-O₂ during the cloud-ramp fault test below.*

Standalone solar-only operation yields ~21–22% capacity factor, so annualized CapEx (~₹236/kg) and thinning-weighted stack replacement reserve (~₹154–225/kg) dominate LCOH compared to firm round-the-clock hybrid targets (₹260–310/kg). Equalizing inactive stacks to 1 bar overnight kept HydroSafe-Twin annual purge loss at 4.03% while cutting LCOH by ₹39.75/kg (-6.2%) relative to `equal_load` and ₹70.31/kg (-10.4%) relative to `static_curtailment`.

### Fault Scenarios (2–5 s Resolution, BDF-Verified Stepper)

| Scenario | Equal-Load Peak | Static Curtailment Peak | HydroSafe-Twin Peak | Notes |
|---|---|---|---|---|
| `cloud_ramp_60pct_min` | 3.715 mol% (336 alarms) | 51.551 mol% (15 LEL) | 1.509 mol% (0 alarms) | 4.60 mol N₂ purge; idle 30 bar shutdown caused unpurged spike |
| `chiller_trip` (UA → 10%) | 99.00 °C | 99.00 °C | 88.01 °C | Thermal derating held stack below 90 °C limit |
| `summer_ambient_45c` | 2.392 mol% (55 alarms) | 1.397 mol% (0 alarms) | 1.059 mol% (0 alarms) | 11.45 mol N₂ purge |
| `membrane_pinhole_fault` | 2.643 mol% (750 alarms) | 2.643 mol% (750 alarms) | 1.682 mol% (0 alarms) | EKF detected leak and isolated stack 0 |

### Parameter & Capacity-Factor Sensitivity (`benchmarks/run_sensitivity.py`)

One-at-a-time bounds around the standalone solar HydroSafe-Twin baseline (`₹604.22/kg`, `$7.24/kg`, `min δ_m = 158.71 µm`):

| Parameter | Case | LCOH [₹/kg] | LCOH [$/kg] | ΔLCOH [₹/kg] | Min δ_m [µm] |
|---|---|---:|---:|---:|---:|
| `k_chem_ref_m_s` | `0.5x` / `2.0x` | 582.12 / 649.35 | 6.97 / 7.78 | -22.10 / +45.13 | 160.21 / 155.36 |
| `k_cyc_m_per_a` | `0.5x` / `2.0x` | 549.09 / 714.68 | 6.58 / 8.56 | -55.13 / +110.46 | 162.83 / 150.46 |
| `capex_inr_per_kw` | `₹60k` / `₹90k/kW` | 512.34 / 696.21 | 6.14 / 8.34 | -91.88 / +91.99 | 158.71 / 158.71 |
| `solar_tariff_inr_per_kwh` | `₹2.40` / `₹2.80/kWh` | 593.64 / 614.91 | 7.11 / 7.36 | -10.58 / +10.69 | 158.71 / 158.71 |
| `rtc_hybrid_55pct_cf` | 55% CF @ `₹4.20/kWh` | 428.76 | 5.14 | -175.46 | 158.71 |

## Figures

All figures are exported in both 300 DPI `.png` and vector `.svg` under `results/figures/`.

![Polarization and Crossover](results/figures/fig1_polarization_and_crossover.png)
![Fault Response Safety](results/figures/fig2_fault_response_safety.png)
![EKF Tracking](results/figures/fig3_ekf_tracking.png)
![Annual Ablation LCOH](results/figures/fig4_annual_ablation_lcoh.png)
![Parameter Sensitivity Tornado](results/figures/fig5_sensitivity_tornado.png)

## Data Provenance

| Data / Parameter Class | Label | Source |
|---|---|---|
| Cell thermodynamics, Nafion conductivity, H₂ permeability | `literature-parameter` | LeRoy et al. (1980); Springer et al. (1991); Schalenbach et al.; Franz et al. (2023) |
| Degradation, thermal, contact resistance, and N₂ cost midpoints | `[PARAMETER_ASSUMPTION]` | Bounded in `src/hydrosafe/params.py` against Maoulida et al. (2025/2026) ranges |
| Optional live solar API inputs (`scripts/download_nsrdb_india.py`) | `public-external-data` | NREL NSRDB SUNY India 10 km hourly API (requires user `.env` key) |
| Offline Tuticorin 8,760 h profile, fault traces, EKF sensor noise | `synthetic-disturbance` | Generated deterministically with fixed NumPy RNG seeds |
| Optional benchtop telemetry proxy (no pressurized H₂) | `benchtop-hil` | Not attached in this simulation release (ESP32 + BMP280 + DS18B20 planned proxy) |

## Relation to Earlier Work

Within the same repository portfolio, [`pem-electrolyzer-lcoh-india`](https://github.com/25ch004-Anbu/pem-electrolyzer-lcoh-india) models single-stack PEM polarization and stylized three-city LCOH screening (Jodhpur, Bhuj, Chennai). `hydrosafe-twin` extends that baseline to a 4-stack Tuticorin plant with transient H₂-in-O₂ crossover holdup, Darcy pinhole faults, chemical-plus-cycling membrane thinning feedback, an EKF hidden-state observer, standby pressure equalization, CasADi IPOPT optimal dispatch, and four stress-fault scenarios.

## Repository Layout

- `src/hydrosafe/`: physics, EKF, supervisory controller, LCOH calculator, and CLI modules.
- `configs/`: YAML plant (`tuticorin_pem_4stack.yaml`) and stress-scenario (`fault_scenarios.yaml`) definitions.
- `tests/`: conservation closure, polarization/crossover parity, EKF tracking, CasADi NLP feasibility, and supervisory safety tests (22 tests, 96% coverage).
- `benchmarks/`: reproducible ablation (`run_annual_ablation.py`) and parameter sensitivity (`run_sensitivity.py`) runners generating PNG + SVG figures.
- `.github/workflows/ci.yml`: offline CI workflow (`ruff check` + `pytest --cov=hydrosafe`, pinned actions, read-only permissions).
- `scripts/`: Phase 0 environment audit (`verify_env_and_audit.py`) and optional NREL NSRDB fetcher (`download_nsrdb_india.py`).
- `results/`: generated CSV/JSON summaries and Matplotlib PNG figures.

## Model Scope and Limitations

This simulator is a lumped 0D/1D systems model and omits several phenomena relevant to industrial hardware design:

- **Spatial effects:** No 2D/3D current maldistribution, channel flow maldistribution, or local hot spots across the 500 cm² active area.
- **Multiphase transport:** No two-phase bubble blockage model inside titanium porous transport layers (PTLs) or electro-osmotic water-drag transients during rapid dry-out.
- **Catalyst and mechanical aging:** Voltage fade and membrane thinning use lumped Arrhenius and `|dI/dt|` terms rather than coupled fluoride-release chemistry, radical-scavenger depletion, or Pt/Ir dissolution-redeposition models.
- **BoP hardware dynamics:** Pressurization/vent valve slew lags, DI-water polishing loop inertia, rectifier harmonics, H₂ drying/compression stages, and battery/wind hybrid firming are excluded.
- **Experimental validation:** No pressurized electrolyzer stack measurements are included. Literature correlations and `[PARAMETER_ASSUMPTION]` entries require site-specific recalibration before plant control deployment.

## References

- Franz, T., Papakonstantinou, G., & Sundmacher, K. (2023). Transient hydrogen crossover in dynamically operated PEM water electrolysis cells — A model-based analysis. *Journal of Power Sources*, 559, 232582. `doi:10.1016/j.jpowsour.2022.232582`
- Maoulida, F., Guilbert, D., Camara, M.-B., & Dakyo, B. (2026, online Aug 2025). Dynamic electrical degradation of PEM electrolyzers under renewable energy intermittency. *Renewable and Sustainable Energy Reviews*, 225, 116170. `doi:10.1016/j.rser.2025.116170`
- Multiscale dynamic modeling of PEM electrolyzers (2026). *Fuel*. `doi:10.1016/j.fuel.2026.142362`
- Springer, T. E., Zawodzinski, T. A., & Gottesfeld, S. (1991). Polymer electrolyte fuel cell model. *Journal of the Electrochemical Society*, 138(8), 2334–2342.
- LeRoy, R. L., Bowen, C. T., & LeRoy, D. J. (1980). The thermodynamics of aqueous water electrolysis. *Journal of the Electrochemical Society*, 127(9), 1954–1962.
- NREL NSRDB SUNY India 10 km Hourly Solar API: https://developer.nlr.gov/docs/solar/nsrdb/suny-india-data-download/

## License

MIT.
