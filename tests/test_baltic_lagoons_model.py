"""The baltic_lagoons model (experimental): listed with its details, self-contained, and carrying the
lagoon maps it was built with (data/baltic_lagoons, private data).

The checks take the model folder as an argument, so each can be shown to fail on a broken copy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parents[1] / "data" / "baltic_lagoons"
MASTER = "baltic_all-parameters.csv"
LAGOON_STOCKS = ("lagoon_pikeperch", "lagoon_perch", "bream")
#: (line, column) in the map files, whose lines run from south to north.
LAGOON = (3, 27)
COAST = ((5, 26), (5, 27), (6, 26), (6, 27))
SUMMER = list(range(8, 18))  # May-September, 24 steps a year


def read(folder: Path) -> dict[str, str]:
    from osmose.config.reader import OsmoseConfigReader

    return dict(OsmoseConfigReader().read(folder / MASTER))


def inputs_outside(folder: Path) -> list[str]:
    """Every value naming a .nc or .csv file that is absolute, missing, or resolves outside
    ``folder`` (a relative path such as ``../x.csv``)."""
    root = folder.resolve()
    bad = []
    for k, v in read(folder).items():
        if k.startswith("_"):
            continue
        for part in str(v).split(";"):
            part = part.strip()
            if part.endswith((".nc", ".csv")):
                p = Path(part)
                target = (folder / p).resolve()
                if p.is_absolute() or not target.is_file() or not target.is_relative_to(root):
                    bad.append(f"{k} = {part}")
    return bad


def map_cells(folder: Path, name: str) -> dict[tuple[int, int], float]:
    a = np.loadtxt(folder / "maps" / f"{name}.csv", delimiter=";")
    return {(int(r), int(c)): float(a[r, c]) for r, c in np.argwhere(a > 0)}


def lagoon_moves(folder: Path) -> dict[str, list[tuple[str, float, float, list[int]]]]:
    """Each lagoon stock's maps as (file, first age, last age, steps)."""
    cfg = read(folder)
    out: dict[str, list] = {s: [] for s in LAGOON_STOCKS}
    for k, sp in cfg.items():
        if k.startswith("movement.species.map") and sp in out:
            n = k.rsplit(".", 1)[1]
            steps = [int(x) for x in cfg[f"movement.steps.{n}"].split(";") if x.strip()]
            out[sp].append((Path(cfg[f"movement.file.{n}"]).stem,
                            float(cfg[f"movement.initialage.{n}"]),
                            float(cfg[f"movement.lastage.{n}"]), steps))  # fmt: skip
    return out


def test_listed_with_details():
    from osmose.demo import DEMO_INFO, demo_details, list_demos

    assert "baltic_lagoons" in list_demos()
    assert "Curonian Lagoon" in DEMO_INFO["baltic_lagoons"]["title"]
    assert DEMO_INFO["baltic_lagoons"]["engine"] == "Python"
    md = demo_details("baltic_lagoons")
    for h in ("### Overview", "### The lagoon on the grid", "### Status",
              "### Data and parameter provenance"):  # fmt: skip
        assert h in md


def test_every_input_is_inside_the_folder():
    """The research copy read four inputs from a home directory; production has none of them."""
    assert inputs_outside(D) == []
    assert not [f.name for f in D.rglob("*.csv") if "/home/" in f.read_text()]


def test_lagoon_cell_is_sea_and_alone_on_the_lagoon_map():
    import xarray as xr

    with xr.open_dataset(D / "baltic_grid.nc") as g:
        mask = g["mask"].values
    assert mask[mask.shape[0] - 1 - LAGOON[0], LAGOON[1]] > 0  # the grid file runs north to south
    assert map_cells(D, "lagoon_only") == {LAGOON: 1.0}


def test_summer_map_places_a_fifth_at_sea():
    """Values below 1 are weights (a map reaching 1 is presence/absence): 0.8 + 4 x 0.05."""
    cells = map_cells(D, "lagoon_summer")
    assert cells == {LAGOON: 0.8, **{c: 0.05 for c in COAST}}
    assert max(cells.values()) < 1
    assert sum(cells[c] for c in COAST) / sum(cells.values()) == pytest.approx(0.2)


def test_older_lagoon_fish_summer_at_sea_and_young_stay():
    winter = [s for s in range(24) if s not in SUMMER]
    for sp, maps in lagoon_moves(D).items():
        assert ("lagoon_only", 0.0, 4.0, list(range(24))) in maps, sp
        old = {m[0]: m[3] for m in maps if m[1] == 4.0}
        assert old == {"lagoon_only": winter, "lagoon_summer": SUMMER}, sp


def test_engine_reads_twelve_species_with_the_lagoon_stocks():
    from osmose.engine.config import EngineConfig

    ec = EngineConfig.from_dict(read(D))
    assert ec.n_species == 12
    assert tuple(ec.species_names[9:12]) == LAGOON_STOCKS
