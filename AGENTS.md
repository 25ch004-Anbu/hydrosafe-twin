# AGENTS.md — Antigravity Engineering Operating Contract

This repository is built as a research-grade Chemical Engineering scientific software system (`HydroSafe-Twin`, Project P09), engineered to look, read, test, and behave like work authored by a disciplined chemical engineering researcher—never like an auto-generated AI template.

## 1. Core Engineering Philosophy
- **Physics first, software second.** Every module must map directly to a governing equation in `docs/02_PROJECT_SPEC_P09_HYDROSAFE_TWIN.md`.
- **Smallest clean architecture.** Follow `karpathy-guidelines` and `ponytail`: avoid speculative abstractions, factory patterns, or unused frameworks. Every file and dependency must justify its existence.
- **Evidence before completion.** Follow `verification-before-completion` and `tdd`: never claim a module works until `pytest` passes conservation laws (mass, Faraday, energy `< 1e-8` relative error) and reproduces published polarization and crossover benchmarks.
- **Strict data provenance.** Never present synthetic or literature-derived numbers as new laboratory measurements. Label every dataset, table, and figure caption with its exact provenance class: `theoretical`, `mechanistic`, `synthetic-disturbance`, `public-external-data`, `literature-parameter`, or `benchtop-hil`.

## 2. Human-Craft & Anti-AI Rules (Mandatory)
- Read and enforce `docs/03_HUMAN_CRAFT_ANTI_AI_CHECKLIST.md` before every commit and before finalizing any README, docstring, or report.
- **No AI prose tells:** Ban words such as *delve, robust, pivotal, landscape, seamless, comprehensive, leverage, utilize, tapestry, holistic, cutting-edge*. No emoji headers in READMEs or comments. No "Not X, but Y" rhetorical filler.
- **No AI code tells:** No dead boilerplate, no fake `TODO` stubs in "completed" phases, no silent `except Exception: pass`, no hardcoded magic numbers without inline physical units and literature citations.
- **Human Git discipline:** Commit in small, logical engineering increments (one milestone per commit) with concise imperative messages (e.g., `Add Butler-Volmer and Nernst single-cell polarization model`).

## 3. Safety & Least-Privilege Rules
- Never run unverified remote install scripts (`curl | sh`, `wget | bash`).
- Inspect any external plugin, MCP server, or skill before enabling.
- Keep local services bound to `127.0.0.1`, disable telemetry, and store API keys (e.g., NREL NSRDB key) exclusively in `.env` (git-ignored), never hardcoded in source files.
- Pause and ask for explicit human approval before any destructive file deletion, external network publish (`git push --force`, PyPI upload), or system-level package change.

## 4. Required Execution Order
1. Read `planning/task_plan.md` and `docs/01_PLUGINS_SKILLS_CONNECTORS_MANIFEST.md`.
2. Run `python3 scripts/verify_env_and_audit.py` to audit the local environment before installing anything.
3. Wait for human approval on any missing package/MCP installations.
4. Execute Phases 1 to 5 strictly in order, updating `planning/task_plan.md` and `planning/progress.md` at each milestone.
5. Pass every gate in `docs/04_VERIFICATION_AND_BENCHMARK_GATES.md` and `docs/03_HUMAN_CRAFT_ANTI_AI_CHECKLIST.md` before marking the project complete.
