# Antigravity Workspace Rules

## Behavioral Constraints
1. **Plan before editing:** Update `planning/task_plan.md` before writing code in a new phase.
2. **Test-first physics:** Write unit tests for conservation laws, dimensional consistency, and boundary limits before or alongside each solver module.
3. **Zero fabricated citations or benchmarks:** Only cite papers, DOIs, patents, and datasets verified in `docs/02_PROJECT_SPEC_P09_HYDROSAFE_TWIN.md` or `planning/findings.md`. If a physical parameter is unavailable in primary literature, mark it `[PARAMETER_ASSUMPTION]` with a documented sensitivity range.
4. **Clean scientific visuals:** All Matplotlib figures must use readable font sizes (>=10 pt), explicit physical units on every axis, restrained colorblind-safe palettes (no neon dark-mode dashboards), and high-DPI PNG/SVG export.
5. **No scope creep:** Do not build a web dashboard or UI until Phases 1–4 (core physics, NSRDB data, degradation, EKF/control, and validation tests) pass 100% headlessly via CLI and `pytest`.
6. **Human tone in documentation:** Write README, docstrings, and technical notes like a working chemical engineer explaining their code to another engineer—direct, quantitative, and honest about model limitations.
