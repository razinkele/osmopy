#!/usr/bin/env python3
"""Pull older ICES assessments that give SSB in TONNES for stocks the current snapshot holds as
a relative index, for the publication's biomass skill panel.

The pinned snapshot (data/baltic_spatial/reference/ices_snapshots/) keeps the latest assessment of each
stock, and for eastern cod (cod.27.24-32) and central Baltic herring (her.27.25-2932) that now
reports SSB as an index. The last assessments in tonnes, checked by Blim magnitude as the
snapshot puller does (Blim >= 100 -> tonnes): cod.27.24-32 in 2023 (Blim 108,942 t) and
her.27.25-2932 in 2022 (Blim 330,000 t). Checked against ICES SAG 2026-12-07.

Writes ices_snapshots/tonnes_vintages/<stock>.<year>.assessment.json and .reference_points.json
plus vintages.json; index.json and the pinned files are not touched (the validator reads them).
Private data: without the snapshot folder the script says so and exits 0.

    PYTHONPATH=. python scripts/_pull_ices_tonnes_vintages.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from _pull_ices_snapshots import (
    SAG_BASE,
    _flatten_assessment,
    _flatten_ref_points,
    _resolve_key,
    _unit_for,
)

SNAPSHOT_DIR = REPO / "data" / "baltic_spatial" / "reference" / "ices_snapshots"
OUT_DIR = SNAPSHOT_DIR / "tonnes_vintages"
VINTAGES = {"cod.27.24-32": 2023, "her.27.25-2932": 2022}


def main() -> int:
    if not SNAPSHOT_DIR.is_dir():
        print(f"{SNAPSHOT_DIR} not found (private data); nothing to do.")
        return 0
    OUT_DIR.mkdir(exist_ok=True)
    manifest = {}
    with httpx.Client(timeout=60) as client:
        for stock, year in VINTAGES.items():
            ak = _resolve_key(client, stock, year)
            r_a = client.get(f"{SAG_BASE}/StockDownload", params={"assessmentKey": str(ak)})
            r_a.raise_for_status()
            raw = r_a.json()
            r_rp = client.get(
                f"{SAG_BASE}/FishStockReferencePoints", params={"assessmentKey": str(ak)}
            )
            r_rp.raise_for_status()
            rp = r_rp.json()
            rp = rp[0] if isinstance(rp, list) and rp else rp
            flat_a, flat_rp = _flatten_assessment(raw), _flatten_ref_points(rp)
            unit = _unit_for(raw, flat_rp.get("blim"))
            if unit != "tonnes":
                raise RuntimeError(f"{stock} @ {year}: SSB unit is {unit!r}, not tonnes")
            (OUT_DIR / f"{stock}.{year}.assessment.json").write_text(
                json.dumps(flat_a, indent=2) + "\n"
            )
            (OUT_DIR / f"{stock}.{year}.reference_points.json").write_text(
                json.dumps(flat_rp, indent=2) + "\n"
            )
            manifest[stock] = {
                "assessment_year": year,
                "assessment_key": ak,
                "unit": unit,
                "blim": flat_rp.get("blim"),
            }
            print(f"{stock} @ {year} (key {ak}): {len(flat_a)} rows, Blim {flat_rp.get('blim')}")
    (OUT_DIR / "vintages.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
