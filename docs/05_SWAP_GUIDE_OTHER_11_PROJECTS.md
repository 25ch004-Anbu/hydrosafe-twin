# Reuse Guide — Running Any of the Other 11 Projects in This Exact Antigravity Harness

This workspace structure is intentionally modular. After completing **P09 (`HydroSafe-Twin`)**, copy this folder, replace `docs/02_PROJECT_SPEC_*.md` and `pyproject.toml` dependencies, and run the exact same Phase 0–5 discipline for your next flagship project:

| Priority | Project ID | Repo Name | Key Stack Swap in `pyproject.toml` | Primary Validation Benchmark |
|---|---|---|---|---|
| **#2** | **P01** | `semibatch-runaway-twin` | `numpy`, `scipy`, `casadi`, `torch` (optional PI-RNN) | Literature RC1 kinetics + 0.5 s continuous $T_r \le T_{\text{safe}}$ fault suite |
| **#3** | **P12** | `biotwin-adm1x` | `numpy`, `scipy`, `pandas`, `scikit-learn`, `lightgbm`, `PyADM1` | 3 Zenodo experimental datasets (3461520, 22994554, 22690240) w/ rolling-origin CV |
| **#4** | **P06** | `pfas-bed-regen-sim` | `numpy`, `scipy`, `numba`, `pymoo` | `USEPA/Water_Treatment_Models` PSDM parity (<2% RMSE) + UCMR 5 mixtures |
| **#5** | **P04** | `pbr-deactivation-uq` | `numpy`, `scipy`, `SALib`, `cantera` (optional) | April 2026 Mendeley experimental rWGS dataset v3 + 95% UQ coverage |
| **Alt** | **P05** | `zld-scaling-twin` | `watertap`, `reaktoro`, `pyomo`, `pymoo` | `pitzer.dat` solubility (<1%) + Hegde (2025/2026) Tiruppur ZLD SEC (~16.6 kWh/m³) |
| **Alt** | **P02** | `hen-fouling-optimizer` | `numpy`, `scipy`, `ht`, `pyomo` (HiGHS/CBC) | Kaggle 5-HEX fouling hidden $R_f$ recovery + MILP vs. calendar savings |
| **Alt** | **P08** | `pharma-solvent-hybrid-opt` | `numpy`, `scipy`, `thermo`, `pyomo`, `pymoo` | NIST ThermoML VLE fits + Khan et al. (2025) IPA 99.5 wt% parity |

Always keep `AGENTS.md`, `.antigravity/rules.md`, and `docs/03_HUMAN_CRAFT_ANTI_AI_CHECKLIST.md` unchanged so every repository in your portfolio shares identical engineering rigor and human-craft quality.
