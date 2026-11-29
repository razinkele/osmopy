#!/usr/bin/env python
"""Write the Baltic 3-gear-fleet fishing config (mixed-fleets spec).

Rewrites, inside a Baltic config directory, `baltic_param-fishing.csv`,
`fishery-catchability.csv` and `fishery-discards.csv` for three gear fleets. Base rates are 1:
each species' F lives in its catchability row.

- ``build_noop(dir)``: step 1 of the spec. Each species sits in exactly one fleet with q = its
  v1.25.0 base rate, on the old uniform map (fishing/fishing-distrib.csv) with flat seasonality.
  Catches must reproduce v1.25.0 except smelt (its selectivity age moves 3 -> 2).
- ``build_mapped(dir, q)``: real HELCOM maps (fishing/<fleet>_q<n>.csv, one per quarter) and the
  per-fleet seasonality weights (fishing/fleet_seasonality.json), with catchability matrix ``q``.

    PYTHONPATH=. python scripts/build_baltic_mixed_fleets.py --noop [--dir data/baltic_spatial]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

#: fleet -> knife-edge age at 50% selectivity
FLEETS: dict[str, dict[str, float]] = {
    "pelagictrawl": {"a50": 1.0},
    "demersaltrawl": {"a50": 2.0},
    "coastalnets": {"a50": 2.0},
}
SPECIES = [
    "cod_west", "herring", "sprat", "flounder", "perch", "pikeperch", "smelt", "stickleback",
    "cod_east",
]  # fmt: skip
#: step-1 (no-op) assignment: each species in exactly one fleet
NOOP_ASSIGNMENT = {
    "cod_west": "demersaltrawl", "cod_east": "demersaltrawl", "flounder": "demersaltrawl",
    "herring": "pelagictrawl", "sprat": "pelagictrawl", "stickleback": "pelagictrawl",
    "perch": "coastalnets", "pikeperch": "coastalnets", "smelt": "coastalnets",
}  # fmt: skip
#: v1.25.0 per-species fleet base rates (data/baltic/baltic_param-fishing.csv on master 2026-11-29)
V125_RATES = {
    "cod_west": 0.85, "herring": 0.120955, "sprat": 0.369, "flounder": 0.15, "perch": 0.40,
    "pikeperch": 0.50, "smelt": 0.5131935063759179, "stickleback": 0.043006750318723266,
    "cod_east": 0.0314855,
}  # fmt: skip
QUARTER_STEPS = {q: list(range(6 * (q - 1), 6 * q)) for q in (1, 2, 3, 4)}


def write_catchability(path: Path, q: pd.DataFrame) -> None:
    q = q.reindex(index=SPECIES, columns=list(FLEETS)).fillna(0.0)
    q.to_csv(path, float_format="%.10g")


def write_fishing_block(
    path: Path, maps: dict[str, dict[int, str]] | None, season: dict[str, list[float]] | None,
    note: str,
) -> None:  # fmt: skip
    """The fishing parameter file for FLEETS. ``maps``: fleet -> {quarter: file}, or None for the
    uniform map on every step. ``season``: fleet -> 24 weights, or None for flat."""
    names = list(FLEETS)
    L = [
        "# Baltic Sea fishing parameters: three gear fleets (mixed fleets)",
        f"# {note}",
        "# Base rates are 1; each species' fishing mortality lives in fishery-catchability.csv.",
        "",
        "module.multispecies.fisheries.enabled;true",
        f"simulation.nfisheries;{len(names)}",
        "",
    ]
    for f, n in enumerate(names):
        L += [
            f"fisheries.name.fsh{f};{n}",
            f"fisheries.selectivity.type.fsh{f};0",
            f"fisheries.selectivity.a50.fsh{f};{FLEETS[n]['a50']}",
            f"fisheries.rate.base.fsh{f};1.0",
            f"fisheries.period.number.fsh{f};1",
            f"fisheries.rate.byperiod.fsh{f};1",
            f"fisheries.period.start.fsh{f};0",
        ]
        w = season[n] if season else [round(1 / 24, 8)] * 24
        L.append(f"fisheries.seasonality.fsh{f};" + ";".join(f"{x:.8g}" for x in w))
        L.append("")
    L += [
        "fisheries.catchability.file;fishery-catchability.csv",
        "fisheries.discards.file;fishery-discards.csv",
        "",
    ]
    k = 0
    for n in names:
        if maps is None:
            L += [f"fisheries.movement.fishery.map{k};{n}",
                  f"fisheries.movement.file.map{k};fishing/fishing-distrib.csv"]  # fmt: skip
            k += 1
            continue
        for q, file in sorted(maps[n].items()):
            L += [
                f"fisheries.movement.fishery.map{k};{n}",
                f"fisheries.movement.file.map{k};{file}",
                f"fisheries.movement.steps.map{k};" + ";".join(map(str, QUARTER_STEPS[q])),
            ]
            k += 1
    Path(path).write_text("\n".join(L) + "\n")


def _zero_discards(path: Path) -> None:
    write_catchability(path, pd.DataFrame(0.0, index=SPECIES, columns=list(FLEETS)))


def build_noop(d: Path) -> pd.DataFrame:
    q = pd.DataFrame(0.0, index=SPECIES, columns=list(FLEETS))
    for sp, fleet in NOOP_ASSIGNMENT.items():
        q.loc[sp, fleet] = V125_RATES[sp]
    write_catchability(d / "fishery-catchability.csv", q)
    _zero_discards(d / "fishery-discards.csv")
    write_fishing_block(d / "baltic_param-fishing.csv", None, None,
                        "Step-1 no-op: one fleet per species at its v1.25.0 rate, uniform map.")  # fmt: skip
    return q


def build_mapped(d: Path, q: pd.DataFrame, note: str) -> None:
    maps = {n: {qq: f"fishing/{n}_q{qq}.csv" for qq in (1, 2, 3, 4)} for n in FLEETS}
    season = json.loads((d / "fishing" / "fleet_seasonality.json").read_text())
    write_catchability(d / "fishery-catchability.csv", q)
    _zero_discards(d / "fishery-discards.csv")
    write_fishing_block(d / "baltic_param-fishing.csv", maps, season, note)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "data" / "baltic_spatial"))
    ap.add_argument("--noop", action="store_true")
    a = ap.parse_args()
    if not a.noop:
        ap.error("only --noop here; mapped configs are written by calibrate_mixed_fleets.py")
    print(build_noop(Path(a.dir)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
