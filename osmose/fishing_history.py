"""A species' fishing history on a fleet model: one catchability matrix per period.

When fleets catch several species, a species' fishing mortality lives in its row of the
species x fishery catchability matrix (the fleets' base rates stay fixed), and the engines can
change that matrix over the run: ``fisheries.catchability.file.cat<i>`` with
``.initialyear/.lastyear.cat<i>`` (Java's ``AccessibilityManager``;
:func:`osmose.engine.fisheries.catchability_schedule`). This module writes those matrices and
their keys:

* :func:`write_catchability_history` takes the base matrix and a table of FACTORS by model year
  and species. Each year's matrix is the base matrix with each named species' whole row
  multiplied by its factor, so the species' split between fleets is kept and only its level
  moves. Years with the same factors share one matrix.
* :func:`factors_from_rates` makes that table from rates by calendar year (assessed fishing
  mortality): a species' factor is its rate over its mean rate in a reference window, the years
  the base matrix was tuned to. What happens before and after each series is the caller's
  explicit choice.

A period in which no factor differs from 1 is the base file copied byte for byte, and in every
other matrix the rows of the species that do not change are copied verbatim. The engine then
parses the same text as in the unscheduled run, so nothing can differ where nothing was asked
to. A scaled cell is the ENGINE's reading of the base cell (pandas, as ``fisheries._matrix``
reads it) times the factor, written with ``repr``, the shortest text that reads back as the
same number. Every matrix is read back and compared before the output folder is touched, so a
failed check costs nothing that was there.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

_Q = "fisheries.catchability"
_PATTERN = "catchability_y*-*.csv"
_SIDECARS = (
    "catchability_schedule.csv",
    "catchability_overrides.json",
    "catchability_manifest.json",
)


@dataclass(frozen=True)
class Period:
    """Model years ``first_year..last_year`` (from 0, inclusive) fished with one matrix."""

    first_year: int
    last_year: int
    factors: dict[str, float]  # species, as the factor table names them -> factor


@dataclass(frozen=True)
class CatchabilityHistory:
    periods: list[Period]
    files: list[Path]  # the matrix of each period
    keys: dict[str, str]  # the config keys that put the history in force
    base_row_sum: dict[str, float]  # each species of the table -> its row sum in the base matrix


@dataclass(frozen=True)
class _Base:
    text: str
    header: str
    rows: list[tuple[str, list[str], str]]  # (label as written, cell texts, the whole line)

    def row_sums(self) -> dict[str, float]:
        return {label.strip(): sum(float(c) for c in cells) for label, cells, _ in self.rows}


def _read_base(path: Path) -> _Base:
    text = Path(path).read_bytes().decode()
    lines = text.splitlines(keepends=True)
    if not lines or "," not in lines[0]:
        raise ValueError(
            f"{path}: expected a comma-separated species x fishery matrix with a header line "
            "(the engines read the catchability matrix that way)"
        )
    width = len(lines[0].rstrip("\r\n").split(","))
    rows = []
    for line in lines[1:]:
        if not line.strip():
            continue
        cells = line.rstrip("\r\n").split(",")
        if len(cells) != width:
            raise ValueError(
                f"{path}: row {cells[0]!r} has {len(cells) - 1} values for {width - 1} fisheries"
            )
        try:
            [float(c) for c in cells[1:]]
        except ValueError as exc:
            raise ValueError(
                f"{path}: row {cells[0]!r} holds a value that is not a number"
            ) from exc
        rows.append((cells[0], cells[1:], line))
    if not rows:
        raise ValueError(f"{path}: the matrix has no species rows")
    return _Base(text, lines[0], rows)


def _key(name: object) -> str:
    return str(name).strip().lower()  # as the engine matches a matrix row to a species name


def _checked(factors: pd.DataFrame, n_year: int, base: _Base) -> pd.DataFrame:
    """The table sorted by year, after every refusal: nothing is written if any applies."""
    try:
        years = [int(y) for y in factors.index]
    except (TypeError, ValueError) as exc:
        raise ValueError("the factor table must be indexed by model year (0, 1, 2, ...)") from exc
    if any(float(y) != int(y) for y in factors.index):
        raise ValueError("the factor table must be indexed by whole model years")
    wanted = range(n_year)
    extra = sorted(y for y in set(years) if y not in wanted)
    if extra:
        raise ValueError(
            f"the factor table has model year(s) {extra} the run does not have "
            f"(a run of {n_year} years has model years 0 to {n_year - 1})"
        )
    missing = sorted(set(wanted) - set(years))
    if missing:
        raise ValueError(
            f"the factor table has no row for model year(s) {missing}: it must give every year "
            f"of the run (0 to {n_year - 1}); use 1 for a year fished with the base matrix"
        )
    if len(set(years)) != len(years):
        raise ValueError("the factor table gives a model year more than once")
    rows = {_key(label): cells for label, cells, _ in base.rows}
    out = factors.copy()
    out.index = pd.Index(years, name="year")
    out = out.sort_index()
    for species in out.columns:
        if _key(species) not in rows:
            raise ValueError(
                f"{species!r} is not a row of the catchability matrix "
                f"(rows: {[label.strip() for label, _, _ in base.rows]})"
            )
        try:
            values = out[species].to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{species}: every factor must be a number") from exc
        bad = [
            (int(y), v)
            for y, v in zip(out.index, values, strict=True)
            if not (math.isfinite(v) and v >= 0)
        ]
        if bad:
            raise ValueError(
                f"{species}: a factor must be a finite number not below 0, got {bad[0][1]} in "
                f"model year {bad[0][0]}"
            )
        if any(v != 1.0 for v in values) and all(float(c) == 0.0 for c in rows[_key(species)]):
            raise ValueError(
                f"{species}: no fishery catches it in the base matrix (its row is all zeros), so "
                "a factor would change nothing. Give it a catchability in the base matrix first."
            )
    if len({_key(s) for s in out.columns}) != len(out.columns):
        raise ValueError("the factor table names a species more than once")
    return out.astype(np.float64)


def _engine_reading(base_file: Path, base: _Base) -> pd.DataFrame:
    """The base matrix as the engine reads it (pandas), checked to list the rows of ``base``."""
    parsed = pd.read_csv(base_file, index_col=0)
    labels = [str(label).strip() for label in parsed.index]
    if labels != [label.strip() for label, _, _ in base.rows] or parsed.shape[1] != len(
        base.rows[0][1]
    ):
        raise ValueError(
            f"{base_file}: pandas reads other rows or columns than the plain text holds "
            "(quoted labels or cells?); the matrix must be a plain comma-separated table"
        )
    return parsed


def _scaled_text(base: _Base, parsed: pd.DataFrame, factors: Mapping[str, float]) -> str:
    """The base file's text with each named species' row multiplied; every other line verbatim.

    A scaled cell is the engine's reading of the base cell times the factor."""
    by_key = {_key(s): float(f) for s, f in factors.items()}
    if all(f == 1.0 for f in by_key.values()):
        return base.text
    out = [base.header]
    for i, (label, _, line) in enumerate(base.rows):
        factor = by_key.get(_key(label), 1.0)
        if factor == 1.0:
            out.append(line if line.endswith(("\n", "\r")) else line + "\n")
        else:
            eol = line[len(line.rstrip("\r\n")) :] or "\n"
            cells = parsed.iloc[i].to_numpy(dtype=np.float64)
            out.append(",".join([label, *(repr(float(c) * factor) for c in cells)]) + eol)
    return "".join(out)


def _read_back(
    expected: pd.DataFrame, texts: list[str], names: list[str], periods: list[Period]
) -> None:
    """Read every matrix text as the engine would and compare it with base x factors."""
    for text, file, period in zip(texts, names, periods, strict=True):
        got = pd.read_csv(io.StringIO(text), index_col=0)
        if list(got.index) != list(expected.index) or list(got.columns) != list(expected.columns):
            raise RuntimeError(f"{file}: labels differ from the base matrix")
        by_key = {_key(s): f for s, f in period.factors.items()}
        for i, label in enumerate(expected.index):
            factor = by_key.get(_key(label), 1.0)
            want = expected.iloc[i].to_numpy(dtype=np.float64)
            have = got.iloc[i].to_numpy(dtype=np.float64)
            same = (
                np.array_equal(have, want)
                if factor == 1.0
                else np.allclose(have, want * factor, rtol=1e-12, atol=0.0)
            )
            if not same:
                raise RuntimeError(f"{file}: row {label!r} did not read back as base x {factor}")


def write_catchability_history(
    base_file: Path,
    factors: pd.DataFrame,
    out_dir: Path,
    *,
    n_year: int,
    relative_to: Path | None = None,
    overwrite: bool = False,
    provenance: Mapping[str, object] | None = None,
) -> CatchabilityHistory:
    """Write one catchability matrix per period and the keys that put them in force.

    ``factors``: one row per MODEL year ``0..n_year-1`` (the index), one column per species to
    change; the value multiplies that species' whole row of ``base_file`` in that year (1 = as
    in the base matrix, 0 = not fished). A species the table does not name is never changed.
    Consecutive years with the same factors share a matrix.

    Refused, before anything is written: a species that is not a row of the matrix; a factor
    other than 1 on a species no fishery catches; a factor that is negative or not finite; a
    table that does not give exactly the run's years.

    The keys name the matrices by absolute path, or relative to ``relative_to`` (the config
    folder; ``out_dir`` must be inside it), which a config that is copied or staged for Java
    needs. ``out_dir`` also receives ``catchability_schedule.csv`` (the keys as config lines),
    ``catchability_overrides.json`` (the keys, for a script) and ``catchability_manifest.json``
    (inputs, periods, factor ranges and row sums, plus ``provenance``: whatever the caller
    passes, and how :func:`factors_from_rates` made the table when it did). An earlier history
    in ``out_dir`` is refused unless ``overwrite`` is set, which removes its matrices first.
    """
    base_file, out_dir = Path(base_file), Path(out_dir)
    base = _read_base(base_file)
    table = _checked(factors, n_year, base)

    periods: list[Period] = []
    for year, row in zip(table.index, table.to_numpy(), strict=True):
        current = dict(zip(map(str, table.columns), map(float, row), strict=True))
        if periods and periods[-1].factors == current:
            periods[-1] = Period(periods[-1].first_year, int(year), current)
        else:
            periods.append(Period(int(year), int(year), current))

    width = max(3, len(str(n_year - 1)))
    names = [f"catchability_y{p.first_year:0{width}d}-{p.last_year:0{width}d}.csv" for p in periods]
    files = [(out_dir / name).resolve() for name in names]
    if relative_to is not None:
        root = Path(relative_to).resolve()
        if not all(f.is_relative_to(root) for f in files):
            raise ValueError(
                f"the output folder {out_dir} must be inside {relative_to} for its matrices to "
                "be named relative to it"
            )
        values = [f.relative_to(root).as_posix() for f in files]
    else:
        values = [str(f) for f in files]
    old = sorted(out_dir.glob(_PATTERN)) if out_dir.is_dir() else []
    if old and not overwrite:
        raise ValueError(
            f"{out_dir} already holds a history ({len(old)} matrices, e.g. {old[0].name}); "
            "choose another folder or ask to overwrite it"
        )

    keys = {f"{_Q}.file": "null"}
    for i, (period, value) in enumerate(zip(periods, values, strict=True)):
        keys[f"{_Q}.file.cat{i}"] = value
        keys[f"{_Q}.initialyear.cat{i}"] = str(period.first_year)
        keys[f"{_Q}.lastyear.cat{i}"] = str(period.last_year)

    # Everything is checked on the texts, before the folder is touched: a failure here leaves
    # an earlier history as it was.
    parsed = _engine_reading(base_file, base)
    texts = [_scaled_text(base, parsed, period.factors) for period in periods]
    _read_back(parsed, texts, names, periods)

    # the engine's own resolver must put each year on its period's matrix
    from osmose.engine.fisheries import catchability_schedule

    resolved = catchability_schedule(keys, 1, n_year)
    assert resolved is not None
    by_year = [resolved.files[int(i)] for i in resolved.index]
    wanted = [
        values[i] for i, p in enumerate(periods) for _ in range(p.first_year, p.last_year + 1)
    ]
    if by_year != wanted:
        raise RuntimeError("the keys do not resolve to the periods of the table")

    base_sums = base.row_sums()
    sums = {_key(k): v for k, v in base_sums.items()}
    manifest = {
        "base_file": str(base_file),
        "base_sha256": hashlib.sha256(base.text.encode()).hexdigest(),
        "n_year": n_year,
        "factor_range": {
            str(s): [float(v.min()), float(v.max())]
            for s, v in ((s, table[s].to_numpy(dtype=np.float64)) for s in table.columns)
        },
        "base_row_sum": base_sums,
        "provenance": {
            **dict(provenance or {}),
            **(
                {"from_rates": factors.attrs["from_rates"]} if "from_rates" in factors.attrs else {}
            ),
        },
        "periods": [
            {
                "years": [p.first_year, p.last_year],
                "file": name,
                "factors": {s: f for s, f in p.factors.items() if f != 1.0},
                "row_sum": {s: sums[_key(s)] * f for s, f in p.factors.items()},
            }
            for p, name in zip(periods, names, strict=True)
        ],
    }
    lines = [
        "# Catchability by period (osmose.fishing_history). These lines REPLACE the config's",
        f"# {_Q}.file line: Java keeps the first definition of a key it meets twice.",
        "# Years are model years from 0.",
        *(f"{k};{v}" for k, v in keys.items()),
    ]
    # Every text is made before the folder is touched: what cannot be written (a provenance
    # value JSON has no form for, beyond the paths ``default=str`` turns into text) fails here,
    # with the earlier history still whole.
    sidecars = {
        _SIDECARS[0]: "\n".join(lines) + "\n",
        _SIDECARS[1]: json.dumps(keys, indent=2) + "\n",
        _SIDECARS[2]: json.dumps(manifest, indent=2, default=str) + "\n",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in old:
        stale.unlink()
    for file, text in zip(files, texts, strict=True):
        file.write_bytes(text.encode())
    # UTF-8 whatever the locale: the config reader reads UTF-8, and a path may hold any letter
    for name, text in sidecars.items():
        (out_dir / name).write_text(text, encoding="utf-8")
    return CatchabilityHistory(periods, files, keys, {str(s): sums[_key(s)] for s in table.columns})


Outside = Literal["hold", "one"]


def whole_years(index: pd.Index, what: str) -> list[int]:
    """The years of a table's index as integers. A year that is not whole is refused: 1990.5
    must not quietly become 1990."""
    try:
        values = [float(y) for y in index]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} must be indexed by whole calendar years") from exc
    if any(not math.isfinite(v) or v != int(v) for v in values):
        raise ValueError(f"{what} must be indexed by whole calendar years, got {values[:4]}")
    return [int(v) for v in values]


def factors_from_rates(
    rates: pd.DataFrame,
    *,
    reference: tuple[int, int],
    start_year: int,
    n_year: int,
    before: Outside,
    after: Outside,
) -> pd.DataFrame:
    """Factors by model year from rates by CALENDAR year (assessed fishing mortality).

    ``rates``: index calendar year, one column per species, NaN where a series has no value. A
    species' factor in a year is its rate over its mean rate in ``reference`` (calendar years,
    inclusive): the years whose fishing the base matrix stands for, so the base matrix is the
    history's level there. Only ratios are used, so a series in relative units works.

    Model year 0 is calendar year ``start_year``. For the years of the run outside a species'
    own series, ``before`` and ``after`` say what to do, and neither has a default: ``"hold"``
    keeps the series' first (or last) factor, ``"one"`` uses the base matrix. A gap inside a
    series is refused, and so is a species with no rate in the reference years. So are a year
    that is not whole or is given twice, and a rate that is negative or infinite (NaN is the
    only way to say "no value").

    A series that covers only part of the reference window takes its level from the years it
    has, with a warning naming them. The returned table carries how it was made in
    ``.attrs["from_rates"]`` (the reference years each species really used, each series' first
    and last year, and the arguments), which :func:`write_catchability_history` keeps in the
    history's manifest.
    """
    for name, rule in (("before", before), ("after", after)):
        if rule not in ("hold", "one"):
            raise ValueError(f"{name} must be 'hold' or 'one', got {rule!r}")
    first_ref, last_ref = reference
    calendar = [start_year + m for m in range(n_year)]
    years = whole_years(rates.index, "the rates table")
    twice = sorted({y for y in years if years.count(y) > 1})
    if twice:
        raise ValueError(f"the rates table gives calendar year(s) {twice} more than once")
    out: dict[str, list[float]] = {}
    used: dict[str, list[int]] = {}
    span: dict[str, list[int]] = {}
    for species in rates.columns:
        values = rates[species].to_numpy(dtype=np.float64)
        bad = [
            (y, float(v))
            for y, v in zip(years, values, strict=True)
            if not math.isnan(v) and not (math.isfinite(v) and v >= 0)
        ]
        if bad:
            raise ValueError(
                f"{species}: a rate must be a finite number not below 0 (leave a year without a "
                f"value empty), got {bad[0][1]} in {bad[0][0]}"
            )
        series = {y: float(v) for y, v in zip(years, values, strict=True) if not math.isnan(v)}
        if not series:
            raise ValueError(f"{species}: the series has no rate at all")
        first, last = min(series), max(series)
        gaps = [y for y in range(first, last + 1) if y not in series]
        if gaps:
            raise ValueError(
                f"{species}: no rate for {gaps} inside its series ({first}-{last}); fill the "
                "gap in the input rather than have it guessed"
            )
        ref_years = sorted(y for y in series if first_ref <= y <= last_ref)
        ref = [series[y] for y in ref_years]
        level = sum(ref) / len(ref) if ref else 0.0
        if not (math.isfinite(level) and level > 0):
            raise ValueError(
                f"{species}: no positive rate in the reference years {first_ref}-{last_ref} "
                f"(its series runs {first}-{last})"
            )
        column = []
        for year in calendar:
            if year < first:
                column.append(series[first] / level if before == "hold" else 1.0)
            elif year > last:
                column.append(series[last] / level if after == "hold" else 1.0)
            else:
                column.append(series[year] / level)
        out[str(species)] = column
        used[str(species)], span[str(species)] = ref_years, [first, last]
        if len(ref_years) < last_ref - first_ref + 1:
            warnings.warn(
                f"{species}: of the reference years {first_ref}-{last_ref} its series has only "
                f"{ref_years}; its reference level is the mean over those",
                stacklevel=2,
            )
    table = pd.DataFrame(out, index=pd.Index(range(n_year), name="year"))
    table.attrs["from_rates"] = {
        "reference": [first_ref, last_ref],
        "reference_years_used": used,
        "series_years": span,
        "start_year": start_year,
        "before": before,
        "after": after,
    }
    return table
