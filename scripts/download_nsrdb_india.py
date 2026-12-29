#!/usr/bin/env python3
"""Optional helper to download NREL NSRDB SUNY India 10 km hourly solar CSVs.

Reads ``NREL_API_KEY`` and ``NREL_EMAIL`` from environment variables (or ``.env``)
and never hardcodes credentials. Files save under ``results/raw_downloads/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

NSRDB_ENDPOINT = "https://developer.nlr.gov/api/nsrdb/v2/solar/suny-india-download.csv"


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch NREL NSRDB SUNY India CSV.")
    parser.add_argument(
        "--lat", type=float, default=8.7642, help="Latitude [deg] (default: Tuticorin)"
    )
    parser.add_argument(
        "--lon", type=float, default=78.1348, help="Longitude [deg] (default: Tuticorin)"
    )
    parser.add_argument("--year", type=int, default=2014, help="NSRDB SUNY India year (2000-2014)")
    parser.add_argument(
        "--out",
        default="results/raw_downloads/tuticorin_nsrdb.csv",
        help="Destination CSV path.",
    )
    args = parser.parse_args()

    _load_dotenv_if_present(Path(".env"))
    api_key = os.environ.get("NREL_API_KEY")
    email = os.environ.get("NREL_EMAIL")
    if not api_key or not email:
        print("Set NREL_API_KEY and NREL_EMAIL in your environment or .env before downloading.")
        return 1

    query = urlencode(
        {
            "api_key": api_key,
            "wkt": f"POINT({args.lon} {args.lat})",
            "names": str(args.year),
            "interval": "60",
            "utc": "false",
            "attributes": "ghi,dni,dhi,air_temperature,wind_speed",
            "email": email,
            "full_name": "HydroSafe-Twin Research User",
            "affiliation": "Academic Research",
            "reason": "Green hydrogen electrolyzer simulation",
        }
    )
    url = f"{NSRDB_ENDPOINT}?{query}"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed HTTPS NREL endpoint
        out_path.write_bytes(resp.read())
    print(f"Saved NSRDB CSV to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
