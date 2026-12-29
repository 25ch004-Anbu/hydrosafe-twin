# Project Specification — P09: HydroSafe-Twin

## 1. Title & Engineering Objective
**HydroSafe-Twin: Coupled Dynamic Degradation, Transient H2-Crossover Safety, and BoP Supervisory Control Simulator for Multi-Stack Green-Hydrogen Electrolyzers Under Intermittent Renewables**

**Problem Solved:** Green-hydrogen PEM and alkaline electrolyzers coupled directly to intermittent solar/wind (including India's National Green Hydrogen Mission and the Sept 2025 V.O. Chidambaranar Port pilot in Tuticorin, Tamil Nadu) experience accelerated voltage fade (20–50 mV/kh) and dangerous H2-in-O2 crossover approaching the ~4 mol% lower explosion limit (LEL) during low partial-load transients (<40% load in alkaline stacks). Existing open-source tools (`NREL/electrolyzer`) track empirical voltage degradation without coupling transient H2 crossover physics, membrane thinning, thermal BoP dynamics, and safety-constrained multi-stack dispatch.

## 2. Governing Mathematical Equations (Must Be Implemented Explicitly)

### 2.1 Electrochemical Polarization Model (`cell_electrochem.py`)
$$V_{\text{cell}}(t) = E_{\text{rev}}(T, P) + \eta_{\text{act,a}}(i, T) + \eta_{\text{act,c}}(i, T) + i R_{\text{ohm}}(T, \delta_m(t)) + \eta_{\text{conc}}(i, T) + \Delta V_{\text{deg}}(t)$$
- Reversible potential $E_{\text{rev}}(T, P)$ via temperature-dependent standard potential + Nernst pressure correction for $P_{\text{H}_2}, P_{\text{O}_2}$.
- Anode and cathode activation overpotentials via Butler–Volmer / hyperbolic-sine inversion with Arrhenius exchange current densities $i_{0,a}(T), i_{0,c}(T)$.
- Ohmic resistance $R_{\text{ohm}}(T, \delta_m) = \delta_m(t) / \sigma_m(T, \lambda) + R_{\text{contact}}$, coupling real-time membrane thinning $\delta_m(t)$ directly into cell voltage.

### 2.2 Faraday Production & Transient H2-in-O2 Crossover (`crossover_safety.py`)
$$\dot{n}_{\text{H}_2,\text{net}} = \frac{N_c I}{2F} - \dot{n}_{\text{H}_2,\text{cross}}, \quad \dot{n}_{\text{O}_2,\text{net}} = \frac{N_c I}{4F} - \dot{n}_{\text{O}_2,\text{cross}}$$
$$J_{\text{H}_2}^{\text{cross}} = D_{\text{H}_2}(T)\frac{\Delta c_{\text{H}_2}}{\delta_m(t)} + K_p\frac{\Delta P}{\mu \delta_m(t)}c_{\text{H}_2}$$
$$y_{\text{H}_2,\text{O}_2}(t) = \frac{\dot{n}_{\text{H}_2,\text{cross}}}{\dot{n}_{\text{O}_2,\text{net}} + \dot{n}_{\text{H}_2,\text{cross}} + \dot{n}_{\text{purge}}}$$
- Hard safety thresholds: **Alarm at 2.0 mol% H2 in O2**, **Emergency trip / purge interlock below 4.0 mol% LEL** (target supervisory limit strictly `< 2.0 mol%`).

### 2.3 Dynamic Stack & BoP Thermal Balance (`thermal_bop.py`)
$$C_{\text{th}}\frac{dT}{dt} = N_c I\left(V_{\text{cell}} - V_{\text{tn}}(T)\right) - UA_{\text{cool}}(T - T_{\text{cool}}) - \dot{Q}_{\text{amb}}(T - T_{\text{amb}}(t))$$
- Driven by real hourly ambient temperature $T_{\text{amb}}(t)$ (including 45 C Indian summer peaks) and cooling-loop faults.

### 2.4 Membrane Thinning & Voltage Degradation (`degradation_model.py`)
$$\frac{d\delta_m}{dt} = -k_{\text{chem}}(T, J_{\text{H}_2}^{\text{cross}}) - k_{\text{cyc}}\left|\frac{dI}{dt}\right|, \quad \frac{d(\Delta V_{\text{deg}})}{dt} = r_{\text{base}}(i, T) + r_{\text{cyc}}\left|\frac{dI}{dt}\right|$$
- Chemical thinning accelerates as crossover increases, creating a physically realistic positive feedback loop that the EKF observer must detect early.

## 3. Repository Architecture
```text
hydrosafe-twin/
├── src/hydrosafe/
│   ├── __init__.py
│   ├── params.py                  # Typed dataclasses with explicit SI units & citations
│   ├── cell_electrochem.py        # Nernst, Butler-Volmer, ohmic & concentration overpotentials
│   ├── crossover_safety.py        # Fickian + convective H2 crossover & LEL gas-phase holdup ODE
│   ├── thermal_bop.py             # Lumped thermal mass, heat exchanger & ambient loss ODE
│   ├── degradation_model.py       # Chemical + load-cycling membrane thinning & voltage drift
│   ├── re_profile_loader.py       # NREL NSRDB India CSV loader + offline synthetic cloud-ramp generator
│   ├── state_observer.py          # Extended Kalman Filter estimating hidden delta_m(t) & aging
│   ├── supervisory_controller.py  # Multi-stack rotation, pressure & purge safety controller
│   ├── lcoh_economics.py          # Levelized Cost of Hydrogen (INR/kg & USD/kg) + curtailment loss
│   └── cli.py                     # Clean headless CLI runner for benchmarks and scenarios
├── configs/
│   ├── tuticorin_pem_4stack.yaml  # Baseline 4-stack PEM plant driven by Tamil Nadu solar profile
│   └── fault_scenarios.yaml       # Cloud drop >60%/min, chiller trip, 45 C summer, pinhole fault
├── tests/
│   ├── test_conservation.py       # Faraday, mass, energy closure (< 1e-8)
│   ├── test_polarization_crossover.py  # Literature curve parity & low-load LEL rise
│   ├── test_ekf_observer.py       # Hidden thinning tracking under sensor noise
│   └── test_supervisory_safety.py # Zero LEL breaches across all fault scenarios
├── benchmarks/
│   └── run_annual_ablation.py     # Equal-Load vs. Static Curtailment vs. HydroSafe-Twin
└── results/figures/               # 300 DPI publication-grade Matplotlib plots
```

## 4. Verified Primary Literature, Patents & Data Sources
- **Papers:**
  - Maoulida et al. (2025), *Renewable and Sustainable Energy Reviews*, 225, 116170, DOI: `10.1016/j.rser.2025.116170`
  - *Fuel* (2026), Multiscale dynamic modeling of PEM electrolyzers, DOI: `10.1016/j.fuel.2026.142362`
  - *Journal of Power Sources* (2023), 559, 232582 — Transient H2 crossover in dynamically operated PEM cells
- **Public Data:**
  - NREL NSRDB SUNY India 10 km Hourly Solar API (`https://developer.nlr.gov/docs/solar/nsrdb/suny-india-data-download/`)
  - Zenodo Historical Hydrogen Dataset (`https://zenodo.org/records/20308782`)
- **Prior-Art Repos & Patents:**
  - `NREL/electrolyzer` (multi-stack LCOH/degradation baseline without transient crossover physics)
  - Patents `US11682783B2` and `US11408081B2` (Hystar crossover <0.5% H2)

## 5. Optional Benchtop HIL Extension (10–20%, Strictly Non-Hazardous)
- The software runs 100% in simulation without hardware.
- Optional hardware-in-the-loop (HIL) telemetry proxy (no pressurized H2): ESP32-DevKitC-32E (₹1,129) + DFRobot Fermion BMP280 pressure sensor (₹649) + DS18B20 temperature probe (₹61) = ₹1,839 INR core, streaming live noisy telemetry over USB-Serial into `state_observer.py`.
