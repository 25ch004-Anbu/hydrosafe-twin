# Task Plan — HydroSafe-Twin (P09)

## Phase 0: Environment, Plugins, Skills & Connectors Audit
- [x] Run `py -3.11 scripts/verify_env_and_audit.py` (bare `python`/`python3` hit Windows Store stubs; `py -3` defaults to 3.14.10)
- [x] Review installed vs. missing packages and MCP connectors
- [x] Obtain human approval before creating `.venv` or installing packages
- [ ] Configure `.env` (git-ignored) if pulling live NREL NSRDB CSVs via `scripts/download_nsrdb_india.py`

## Phase 1: Core Physics Engine (TDD)
- [x] Implement `src/hydrosafe/params.py` with SI units and citations
- [x] Implement `cell_electrochem.py`, `crossover_safety.py`, `thermal_bop.py`
- [x] Pass `tests/test_conservation.py` (< 1e-8 error) and `tests/test_polarization_crossover.py`

## Phase 2: Indian Solar Profiles & Multi-Stack Degradation
- [x] Implement `re_profile_loader.py` (NSRDB CSV loader + offline cloud-ramp generator)
- [x] Implement `degradation_model.py` (chemical + cycling thinning)
- [x] Verify multi-stack dynamic simulation over 14-day test and 365-day benchmark profiles

## Phase 3: EKF Observer & Safety-Constrained Supervisory Control
- [x] Implement `state_observer.py` (EKF tracking hidden `delta_m` and pinhole fault)
- [x] Implement `supervisory_controller.py` (stack rotation + standby equalization + purge interlocks < 2 mol% H2)
- [x] Pass `tests/test_ekf_observer.py` and `tests/test_supervisory_safety.py`

## Phase 4: LCOH Economics & Ablation Benchmarks
- [x] Implement `lcoh_economics.py` (INR/kg and USD/kg)
- [x] Run `benchmarks/run_annual_ablation.py` across 3 control strategies + 4 fault scenarios
- [x] Generate 300 DPI publication-grade figures in `results/figures/`

## Phase 5: Human-Craft Audit & Final Release
- [x] Run `ruff check` (0 errors) and `pytest --cov=hydrosafe` (22/22 passed, 96% coverage)
- [x] Run full `docs/03_HUMAN_CRAFT_ANTI_AI_CHECKLIST.md` audit (0 banned AI words)
- [x] Add `LICENSE`, `.github/workflows/ci.yml`, `hydrosafe` CLI script, CasADi IPOPT dispatch, SVG exports, and sensitivity sweep
- [x] Write concise, technical `README.md` with explicit limitations and data provenance
