#!/usr/bin/env python3
"""Read-only Phase 0 pre-flight audit for Antigravity workspace.

Inspects Python version, virtual environment isolation, required scientific packages,
git status, and .gitignore hygiene without installing or modifying anything.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

REQUIRED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "matplotlib",
    "yaml",
    "casadi",
    "pytest",
]


def main() -> int:
    print("=== HydroSafe-Twin Phase 0 Environment Audit (Read-Only) ===")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    print(f"Inside virtualenv : {'YES' if in_venv else 'NO (create .venv before installing)'}")
    print(f"Git available     : {'YES' if shutil.which('git') else 'NO'}")
    print(f"Ruff CLI available: {'YES' if shutil.which('ruff') else 'NO'}")
    print(f"Node/npx (MCP)    : {'YES' if shutil.which('npx') else 'NO'}")
    print(f"uvx (fetch MCP)   : {'YES' if shutil.which('uvx') else 'NO'}")

    print("\n--- Python Scientific Packages ---")
    missing: list[str] = []
    for pkg in REQUIRED_PACKAGES:
        found = importlib.util.find_spec(pkg) is not None
        status = "OK" if found else "MISSING"
        print(f"  {pkg:<14} : {status}")
        if not found:
            missing.append(pkg)

    root = Path(__file__).resolve().parent.parent
    gitignore = root / ".gitignore"
    print("\n--- Workspace Safety Checks ---")
    print(f"  AGENTS.md present : {(root / 'AGENTS.md').exists()}")
    env_status = (
        "OK (.env absent)"
        if not (root / ".env").exists()
        else "WARN (.env exists - verify git-ignored)"
    )
    print(f"  .env tracked check: {env_status}")
    print(f"  .gitignore present: {gitignore.exists()}")

    if missing:
        print(f"\nMissing packages ({len(missing)}): {', '.join(missing)}")
        print("Next step: Ask human approval, then run:")
        print("  python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[dev]'")
        return 1

    print("\nAll core Python dependencies are available. Ready for Phase 1.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
