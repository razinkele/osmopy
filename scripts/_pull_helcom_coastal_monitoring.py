#!/usr/bin/env python3
"""One-shot helper: pull HELCOM coastal fish monitoring data (CPUE per site and year) into the
private Baltic reference folder.

Source: HELCOM MADS, Biodiversity MapServer, layer 189 "Coastal fish indicator data": gillnet /
fyke-net monitoring catch per unit effort per site and year, for key species (perch 1980-2024,
flounder 1989-2024, pike-perch 1998-2024, pike, whitefish, eelpout) and functional groups
(piscivores, cyprinids, mesopredators). Checked against the live service 2026-12-07.

These are RELATIVE abundance indices (CPUE, gear- and site-specific), not tonnes: they support
spatial (which sub-basins hold more) and trend comparisons with the model, never a
model/observed ratio. Values from different gears or seasons are not comparable with each
other; keep METHOD / GEARTYPE / SEASON with every record.

Writes data/baltic_spatial/reference/helcom_snapshots/coastal_fish_monitoring.json (private data).
Run once; re-run to refresh:
    PYTHONPATH=. python scripts/_pull_helcom_coastal_monitoring.py
"""

from __future__ import annotations

import json
import pathlib
from datetime import UTC, datetime

import httpx

URL = "https://maps.helcom.fi/arcgis/rest/services/MADS/Biodiversity/MapServer/189/query"
FIELDS = [
    "COUNTRY",
    "AREANAME",
    "LATITUDE",
    "LONGITUDE",
    "ASSESSMENT",
    "YEAR",
    "INDICATOR_",
    "INDICATORV",
    "SPECIES",
    "FUNCTIONAL",
    "METHOD",
    "GEARTYPE",
    "SEASON",
]
PAGE = 1000
OUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "data"
    / "baltic_spatial"
    / "reference"
    / "helcom_snapshots"
    / "coastal_fish_monitoring.json"
)


def fetch_all(client: httpx.Client) -> list[dict]:
    records: list[dict] = []
    offset = 0
    while True:
        params = {
            "where": "1=1",
            "outFields": ",".join(FIELDS),
            "returnGeometry": "false",
            "orderByFields": "OBJECTID",
            "resultOffset": str(offset),
            "resultRecordCount": str(PAGE),
            "f": "json",
        }
        r = client.get(URL, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        if "error" in data:
            raise RuntimeError(f"HELCOM service error: {data['error']}")
        feats = data.get("features", [])
        records += [f["attributes"] for f in feats]
        if len(feats) < PAGE and not data.get("exceededTransferLimit"):
            return records
        offset += len(feats)


def tidy(rec: dict) -> dict:
    """Lower-case keys, strip the service's blank-as-space strings, rename the cryptic ones."""
    out = {}
    for k, v in rec.items():
        if isinstance(v, str):
            v = v.strip() or None
        out[{"INDICATOR_": "indicator", "INDICATORV": "value"}.get(k, k.lower())] = v
    return out


def main() -> int:
    if not OUT.parent.is_dir():
        print(f"{OUT.parent} not found (private data); nothing to do.")
        return 0
    with httpx.Client(headers={"User-Agent": "osmose-python data puller"}) as client:
        records = [tidy(r) for r in fetch_all(client)]
    snapshot = {
        "source": URL.rsplit("/query", 1)[0],
        "layer": "Coastal fish indicator data (HELCOM MADS Biodiversity, layer 189)",
        "created": datetime.now(UTC).date().isoformat(),
        "units": "CPUE index per site, gear and season; relative, not tonnes",
        "n_records": len(records),
        "records": records,
    }
    OUT.write_text(json.dumps(snapshot, indent=1) + "\n")
    print(f"wrote {len(records)} records to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
