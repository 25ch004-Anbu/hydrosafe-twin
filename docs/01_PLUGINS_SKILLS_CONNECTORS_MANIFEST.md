# Plugins, Skills, Connectors & Environment Manifest

This manifest defines the minimal, audited toolchain required in Antigravity before building **HydroSafe-Twin (P09)**. Every item follows least-privilege security and zero-bloat rules (deduplicated against your 46 active audited skills).

## 1. Active Skills to Enable for This Project (11 Focused Skills — Zero Bloat)

| Workflow Stage | Skill Name | Exact Purpose in This Project |
|---|---|---|
| Architecture & Spec | `spec-driven-development` | Lock equations, interfaces, and acceptance criteria before coding |
| Task & Memory Continuity | `planning-with-files` | Maintain `planning/task_plan.md`, `findings.md`, and `progress.md` |
| Code Restraint | `karpathy-guidelines` | Surgical edits, zero speculative abstractions, verifiable criteria |
| Anti-Bloat Discipline | `ponytail` | Smallest clean scientific implementation that solves the physics |
| Physics Verification | `tdd` | Write conservation-law and boundary unit tests before solvers |
| Solver Debugging | `systematic-debugging` | Diagnose stiff BDF solver convergence or EKF covariance drift |
| Final Gate | `verification-before-completion` | Require live `pytest` + `ruff` output before any completion claim |
| Dependency Safety | `security-audit` | Audit third-party packages, `.env` handling, and MCP scopes |
| Human Prose & README | `human-writing` + `kanizer` | Strip AI prose tells from README, docs, and technical reports |
| Manuscript Framing | `anti-defensive-writing` | Frame paper results/limitations directly without defensive hedging |
| Technical Diagrams | `diagram-design` | Generate clean SVG/HTML architecture and digital-twin loop diagrams |

*(Do not enable unrelated frontend/marketing/finance skills during Phases 1–4.)*

## 2. Antigravity IDE Plugins / Extensions (Recommended Minimal Set)
- **Python (`ms-python.python`)** + **Pylance** — type checking and `.venv` selection.
- **Ruff (`charliermarsh.ruff`)** — fast Python linting and formatting (replaces flake8/black/isort).
- **Jupyter (`ms-toolsai.jupyter`)** — strictly for final benchmark notebooks in `notebooks/`, never for core library code.
- **YAML (`redhat.vscode-yaml`)** — validates scenario and plant configuration files.
- **GitLens (optional, telemetry off)** — inspect atomic human-style commit history.

## 3. MCP Connectors (Configured via `.antigravity/mcp_config.template.json`)
1. **`filesystem`** (`@modelcontextprotocol/server-filesystem`): Strictly scoped to `${PROJECT_ROOT}` only.
2. **`github`** (`@modelcontextprotocol/server-github`): Fine-grained PAT limited to this single repo (`Contents: Read/Write`, `Issues/PRs: Read/Write`).
3. **`fetch`** (`mcp-server-fetch`): Read-only access to public NREL NSRDB documentation and literature pages.
4. **`context7`** (`@upstash/context7-mcp`): Live version-matched docs for SciPy, NumPy, CasADi, and Pytest.

**Security Rules for All Connectors:**
- Bind any local server strictly to `127.0.0.1`.
- Set `DO_NOT_TRACK=1`.
- Never store API keys (`NREL_API_KEY`, `GITHUB_PAT_SCOPED`) in tracked files; keep them in `.env` (listed in `.gitignore`).

## 4. Python Scientific Stack (100% Free & Open-Source)
Install inside an isolated project virtual environment (`.venv`) only after Phase 0 audit approval:
- Core numerics: `numpy`, `scipy`, `pandas`, `pyyaml` (BSD/MIT)
- Optimization / NMPC: `casadi` (`LGPL-3.0`)
- Visualization: `matplotlib` (PSF)
- Quality & Testing: `pytest`, `pytest-cov`, `ruff` (MIT)
- Optional Phase 5 UI (only after core CLI passes): `plotly` (MIT) or `streamlit` (Apache-2.0)

## 5. Safe Setup Commands (Run Only After Human Approval in Phase 0)
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev]"
pytest -q
```
