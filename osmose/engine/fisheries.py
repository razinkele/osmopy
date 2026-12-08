"""Per-fishery fishing (OSMOSE v4 ``fisheries.*``), Java's model (spec 2026-11-24).

Java (``FishingGear``/``FisheryMapSet``) fishes each school with the SUM over fisheries ``f`` of
``q[sp, f] * rate_f * sel_f(school) * map_f(cell, step)``. ``config._parse_fisheries`` instead
reduces fisheries to one set of per-species arrays -- exact only when a config is
*species-reducible* (each species in at most one fishery, catchability 1, one shared map with no
schedule gap). :func:`build_fishery_model` returns a :class:`FisheryModel` ONLY for configs that are
not reducible; everything else keeps the per-species path (and its bit-identical results).

Each fishery's term reuses the per-species formula of ``mortality._precompute_effective_rates``
with that fishery's own rate, selectivity, map and seasonality, so a reducible config forced
through this path gives the same rates (tests/test_fisheries_per_fishery.py).

Maps (``FisheryMapSet``): ``fisheries.movement.fishery.mapK`` names the fishery map ``K`` belongs
to, ``fisheries.movement.file.mapK`` its CSV, and it applies on ``.steps.mapK`` (default all steps
of the year) of ``.years.mapK`` or ``.initialyear/.lastyear.mapK`` (default all years); a later
map overrides an earlier one on a shared step. A step no map covers, a map without a file, and a
negative/NaN cell all fish nothing, as in Java. Deliberate divergence: a fishery with NO map keys
at all fishes everywhere (factor 1, the per-species path's behaviour) instead of Java's
"never scheduled -> never fishes". Maps are used raw; Java's mean-1 normalisation (G5) is a
separate, owner-approved follow-up.

Catchability over time (Java ``AccessibilityManager("fisheries.catchability", "cat")``, read by
``MortalityProcess`` at the start of every step): ``fisheries.catchability.file`` is one matrix
for the whole run. When that key is unset (missing, empty or ``null``), the matrices are
``fisheries.catchability.file.cat<i>``, each in force on ``.steps.cat<i>`` (default every step of
the year) of ``.years.cat<i>`` or ``.initialyear/.lastyear.cat<i>`` (default every year); see
:func:`catchability_schedule`. This is how a species' fishing history is given when a fleet
catches several species: one matrix per period, with that species' row scaled. Two deliberate
differences from Java, both errors instead of an undefined result: two different matrices on one
step are refused (Java keeps the one its HashMap happens to read last), and the single file set
together with ``.cat`` keys warns (Java ignores the schedule without a word). Discards have the
same mechanism in Java (``fisheries.discards.file.dis<i>``); it is NOT implemented here.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

NO_MAP = -2  # fishery defines no maps at all: factor 1 (see module docstring)
OFF = -1  # step covered by no map of this fishery: no fishing


@dataclass(frozen=True)
class FisheryModel:
    names: list[str]
    rate: NDArray[np.float64]  # (F,) base rate per year
    sel_type: NDArray[np.int32]  # (F,) 0 age knife-edge, 1 logistic, else length knife-edge
    sel_a50: NDArray[np.float64]  # (F,)
    sel_l50: NDArray[np.float64]  # (F,)
    sel_slope: NDArray[np.float64]  # (F,)
    catchability: NDArray[np.float64]  # (n_species, F); with a schedule, the matrix of step 0
    discard: NDArray[np.float64]  # (n_species, F)
    season: NDArray[np.float64] | None  # (F, ndt) weights summing to 1, or None (uniform)
    maps: list[NDArray[np.float64] | None]  # raw maps (row-flipped like every spatial CSV)
    map_files: list[str | None]  # config value of each map's file (None = no file)
    map_index: NDArray[np.int32]  # (F, n_steps): index into maps, OFF, or NO_MAP
    # Catchability by step (fisheries.catchability.file.cat*): the matrices in force over the run
    # and, per step, which one. None = ``catchability`` at every step. Read it through
    # ``catchability_at``; ``catchability`` alone is only the first step's matrix.
    catchability_set: tuple[NDArray[np.float64], ...] | None = None
    catchability_index: NDArray[np.int32] | None = None  # (n_steps,) index into the set

    @property
    def n_fisheries(self) -> int:
        return len(self.names)

    def catchability_at(self, step: int) -> NDArray[np.float64]:
        """The (n_species, F) matrix in force at ``step`` (past the run: the last step's)."""
        if self.catchability_set is None or self.catchability_index is None:
            return self.catchability
        t = min(max(step, 0), len(self.catchability_index) - 1)
        return self.catchability_set[int(self.catchability_index[t])]

    @property
    def catchability_varies(self) -> bool:
        """True when the matrices in force over the run do not all hold the same numbers."""
        if self.catchability_set is None or self.catchability_index is None:
            return False
        first = self.catchability_set[0]
        return any(not np.array_equal(first, m) for m in self.catchability_set[1:])


def _clean_name(name: str) -> str:
    # Java FishingGear.init: name.replaceAll("_", "").replaceAll("-", "")
    return name.strip().replace("_", "").replace("-", "").lower()


def _matrix(path: Path, species_names: list[str], n_fisheries: int) -> NDArray[np.float64]:
    """Species x fishery matrix (rows by species name, columns in fishery order)."""
    df = pd.read_csv(path, index_col=0)
    out = np.zeros((len(species_names), n_fisheries), dtype=np.float64)
    rows = {str(r).strip().lower(): i for i, r in enumerate(df.index)}
    for sp, name in enumerate(species_names):
        r = rows.get(name.strip().lower())
        if r is None:
            continue
        vals = df.iloc[r].to_numpy(dtype=np.float64)[:n_fisheries]
        out[sp, : len(vals)] = vals
    return out


def _same_fishery_columns(paths: list[Path], keys: list[str]) -> None:
    """Scheduled matrices must list the same fisheries in the same order. ``_matrix`` takes the
    columns by position and Java by name, so a file with another column order would fish
    differently here than in Java, and nothing would say so."""
    headers = [
        [str(c).strip() for c in pd.read_csv(path, index_col=0, nrows=0).columns] for path in paths
    ]
    for key, header in zip(keys[1:], headers[1:], strict=True):
        if header != headers[0]:
            raise ValueError(
                f"{key}: its fishery columns {header} are not those of {keys[0]} "
                f"({headers[0]}). Scheduled catchability matrices must name the same fisheries "
                "in the same order."
            )


def _ints(raw: str) -> list[int]:
    return [int(float(v)) for v in str(raw).replace(",", ";").split(";") if v.strip()]


_Q = "fisheries.catchability"


def _is_null(cfg: dict[str, str], key: str) -> bool:
    """Java ``Configuration.isNull``: the key is missing, empty, or the word ``null``."""
    value = cfg.get(key)
    return value is None or str(value).strip().lower() in ("", "null")


def _q_keys(cfg: dict[str, str]) -> dict[str, str]:
    """The ``fisheries.catchability.*`` entries, keys lowercased. Java lowercases every key it
    reads and so does the config reader, but an override put straight into the dict (a script's
    ``--set``) keeps the case it was typed in: ``lastYear.cat0`` must not be a dead key."""
    return {k.lower(): v for k, v in cfg.items() if k.lower().startswith(f"{_Q}.")}


def catchability_files(cfg: dict[str, str]) -> dict[str, str]:
    """Config key -> file of every catchability matrix a config names, in Java's precedence:
    ``fisheries.catchability.file`` alone when it is set, else the ``.file.cat<i>`` matrices in
    index order. Empty when the config names none. Keys are matched whatever their case."""
    cfg = _q_keys(cfg)
    if not _is_null(cfg, f"{_Q}.file"):
        return {f"{_Q}.file": str(cfg[f"{_Q}.file"]).strip()}
    prefix = f"{_Q}.file.cat"
    found: dict[int, str] = {}
    for key, value in cfg.items():
        if not key.startswith(prefix) or _is_null(cfg, key):
            continue
        suffix = key[len(prefix) :]
        if not suffix.isdigit():
            raise ValueError(f"{key}: the matrix index after 'cat' must be a whole number")
        found[int(suffix)] = str(value).strip()
    return {f"{prefix}{i}": found[i] for i in sorted(found)}


@dataclass(frozen=True)
class CatchabilitySchedule:
    """Which catchability matrix is in force at each step of the run."""

    keys: list[str]  # the config key naming each file
    files: list[str]  # the distinct matrix files in force, as the config gives them
    index: NDArray[np.int32]  # (n_steps,) index into ``files``


def catchability_schedule(
    cfg: dict[str, str], n_dt_per_year: int, n_steps: int
) -> CatchabilitySchedule | None:
    """Java ``AccessibilityManager("fisheries.catchability", "cat")``; None without any matrix.

    ``fisheries.catchability.file`` set: that matrix at every step, and any ``.cat`` key is
    ignored (Java never reads them then) with a warning. Otherwise matrix ``i`` is in force on
    ``.steps.cat<i>`` (default all steps of the year) of ``.years.cat<i>``, or of
    ``.initialyear.cat<i>`` (default 0) to ``.lastyear.cat<i>`` (default the last year); years
    and steps past the run are dropped, as in ``YearParameters``/``StepParameters``. Years are
    model years from 0. A step no matrix covers is an error (Java: "Missing accessibility
    indexation"). So is a step two matrices with DIFFERENT files claim: Java keeps whichever its
    HashMap iterates last, which is not a result to reproduce. The same file under two indices is
    one matrix (``eliminateTwinAccess``).
    """
    cfg = _q_keys(cfg)
    named = catchability_files(cfg)
    if not named:
        return None
    if list(named) == [f"{_Q}.file"]:
        ignored = sorted(k for k in cfg if k.startswith(f"{_Q}.file.cat") and not _is_null(cfg, k))
        if ignored:
            warnings.warn(
                f"{_Q}.file is set, so the scheduled matrices ({', '.join(ignored)}) are ignored, "
                f"as in Java. To use them, unset {_Q}.file (remove it or set it to null).",
                stacklevel=2,
            )
        return CatchabilitySchedule(
            list(named), list(named.values()), np.zeros(n_steps, dtype=np.int32)
        )
    n_year = max(1, int(np.ceil(n_steps / n_dt_per_year)))
    keys = list(named)
    owner = np.full((n_year, n_dt_per_year), -1, dtype=np.int64)  # position in ``keys``
    for pos, key in enumerate(keys):
        cat = key[len(f"{_Q}.file.") :]
        if not _is_null(cfg, f"{_Q}.years.{cat}"):
            years = _ints(cfg[f"{_Q}.years.{cat}"])
        else:
            first = (
                0
                if _is_null(cfg, f"{_Q}.initialyear.{cat}")
                else int(float(cfg[f"{_Q}.initialyear.{cat}"]))
            )
            last = (
                n_year - 1
                if _is_null(cfg, f"{_Q}.lastyear.{cat}")
                else int(float(cfg[f"{_Q}.lastyear.{cat}"]))
            )
            years = list(range(first, last + 1))
        steps = (
            list(range(n_dt_per_year))
            if _is_null(cfg, f"{_Q}.steps.{cat}")
            else _ints(cfg[f"{_Q}.steps.{cat}"])
        )
        negative = [v for v in (*years, *steps) if v < 0]
        if negative:
            raise ValueError(f"{_Q}.*.{cat}: years and steps count from 0, got {negative[0]}")
        for y in years:
            if y >= n_year:
                continue
            for s in steps:
                if s >= n_dt_per_year:
                    continue
                prev = int(owner[y, s])
                if prev >= 0 and named[keys[prev]] != named[key]:
                    raise ValueError(
                        f"{keys[prev]} and {key} are both in force in year {y} at step {s} of the "
                        "year, with different files. Java would keep one of them in no defined "
                        "order; give each step of each year one matrix."
                    )
                owner[y, s] = pos
    missing = np.argwhere(owner < 0)
    if len(missing):
        y, s = (int(v) for v in missing[0])
        raise ValueError(
            f"{_Q}: no matrix is in force in year {y} at step {s} of the year (Java: 'Missing "
            f"accessibility indexation'). The {_Q}.file.cat* matrices must cover every step of "
            "every year."
        )
    files: list[str] = []
    file_keys: list[str] = []
    index = np.zeros(n_steps, dtype=np.int32)
    for t in range(n_steps):
        key = keys[int(owner[t // n_dt_per_year, t % n_dt_per_year])]
        if named[key] not in files:
            files.append(named[key])
            file_keys.append(key)
        index[t] = files.index(named[key])
    return CatchabilitySchedule(file_keys, files, index)


def _season_row(cfg: dict[str, str], f: int, ndt: int, require_file) -> NDArray[np.float64] | None:
    vals: NDArray[np.float64] | None = None
    file_key = cfg.get(f"fisheries.seasonality.file.fsh{f}", "")
    if file_key:
        path = require_file(file_key, f"fisheries.seasonality.file.fsh{f}")
        vals = pd.read_csv(path, sep=";").iloc[:, 1].to_numpy(dtype=np.float64)
    else:
        inline = cfg.get(f"fisheries.seasonality.fsh{f}", "")
        if inline:
            try:
                vals = np.array(
                    [float(v) for v in inline.split(";") if v.strip()], dtype=np.float64
                )
            except ValueError as exc:
                warnings.warn(
                    f"Invalid fisheries.seasonality.fsh{f}: {inline!r} ({exc})", stacklevel=3
                )
    if vals is None or len(vals) < ndt or vals[:ndt].sum() <= 0:
        return None
    return vals[:ndt] / vals[:ndt].sum()


def build_fishery_model(
    cfg: dict[str, str],
    species_names: list[str],
    n_dt_per_year: int,
    n_steps: int,
    require_file,
    load_spatial_csv,
    reduce: bool = True,
) -> FisheryModel | None:
    """Per-fishery tables for a v4 fisheries config, or None if it is species-reducible.

    ``require_file(value, key) -> Path`` and ``load_spatial_csv(path) -> array`` are injected from
    ``engine.config`` so this module shares its path resolution and CSV orientation.
    ``reduce=False`` returns the model even for a reducible config (the equivalence test forces a
    reducible config through the per-fishery path this way).
    """
    n_f = int(cfg.get("simulation.nfisheries", "0") or 0)
    schedule = catchability_schedule(cfg, n_dt_per_year, n_steps) if n_f > 0 else None
    if schedule is None:
        return None
    n_sp = len(species_names)
    names = [cfg.get(f"fisheries.name.fsh{f}", f"fishery{f}") for f in range(n_f)]
    q_paths = [
        require_file(file, key) for key, file in zip(schedule.keys, schedule.files, strict=True)
    ]
    _same_fishery_columns(q_paths, schedule.keys)
    q_set = tuple(_matrix(path, species_names, n_f) for path in q_paths)
    q = q_set[int(schedule.index[0])] if n_steps > 0 else q_set[0]
    discard = (
        _matrix(
            require_file(cfg["fisheries.discards.file"], "fisheries.discards.file"),
            species_names,
            n_f,
        )
        if cfg.get("fisheries.discards.file")
        else np.zeros((n_sp, n_f))
    )
    rate = np.array([float(cfg.get(f"fisheries.rate.base.fsh{f}", "0") or 0) for f in range(n_f)])
    sel_type = np.array(
        [int(float(cfg.get(f"fisheries.selectivity.type.fsh{f}", "0") or 0)) for f in range(n_f)],
        dtype=np.int32,
    )
    a50 = np.array(
        [float(cfg.get(f"fisheries.selectivity.a50.fsh{f}", "0") or 0) for f in range(n_f)]
    )
    l50 = np.array(
        [float(cfg.get(f"fisheries.selectivity.l50.fsh{f}", "0") or 0) for f in range(n_f)]
    )
    slope = np.array(
        [float(cfg.get(f"fisheries.selectivity.slope.fsh{f}", "1") or 1) for f in range(n_f)]
    )
    rows = [_season_row(cfg, f, n_dt_per_year, require_file) for f in range(n_f)]
    season = None
    if any(r is not None for r in rows):
        season = np.vstack(
            [r if r is not None else np.full(n_dt_per_year, 1.0 / n_dt_per_year) for r in rows]
        )

    # ---- maps and their schedule (FisheryMapSet.loadMaps) ----
    by_name = {_clean_name(n): f for f, n in enumerate(names)}
    map_ids = sorted(
        int(k[len("fisheries.movement.fishery.map") :])
        for k in cfg
        if k.startswith("fisheries.movement.fishery.map")
        and k[len("fisheries.movement.fishery.map") :].isdigit()
    )
    n_year = max(1, int(np.ceil(n_steps / n_dt_per_year)))
    map_index = np.full((n_f, n_steps), NO_MAP, dtype=np.int32)
    maps: list[NDArray[np.float64] | None] = []
    files: list[str | None] = []
    for k in map_ids:
        fname = _clean_name(cfg[f"fisheries.movement.fishery.map{k}"])
        if fname not in by_name:
            raise ValueError(
                f"fisheries.movement.fishery.map{k} = {cfg[f'fisheries.movement.fishery.map{k}']!r} "
                f"names no fishery (fisheries.name.fsh*: {names})"
            )
        f = by_name[fname]
        if (map_index[f] == NO_MAP).all():
            map_index[f] = OFF  # the fishery has maps: unscheduled steps fish nothing
        steps_raw = cfg.get(f"fisheries.movement.steps.map{k}", "")
        steps = _ints(steps_raw) if steps_raw else list(range(n_dt_per_year))
        if cfg.get(f"fisheries.movement.years.map{k}", ""):
            years = _ints(cfg[f"fisheries.movement.years.map{k}"])
        else:
            y0 = int(float(cfg.get(f"fisheries.movement.initialyear.map{k}", "0") or 0))
            y1 = int(float(cfg.get(f"fisheries.movement.lastyear.map{k}", str(n_year - 1))))
            years = list(range(y0, y1 + 1))
        file_val = cfg.get(f"fisheries.movement.file.map{k}", "")
        if file_val in files:
            idx = files.index(file_val)  # Java eliminateTwinMap: same file, one map
        else:
            idx = len(maps)
            files.append(file_val or None)
            maps.append(
                load_spatial_csv(require_file(file_val, f"fisheries.movement.file.map{k}"))
                if file_val
                else None
            )
        for y in years:
            if not 0 <= y < n_year:
                continue
            for s in steps:
                if 0 <= s < n_dt_per_year and y * n_dt_per_year + s < n_steps:
                    map_index[f, y * n_dt_per_year + s] = idx

    model = FisheryModel(
        names=names,
        rate=rate,
        sel_type=sel_type,
        sel_a50=a50,
        sel_l50=l50,
        sel_slope=slope,
        catchability=q,
        discard=discard,
        season=season,
        maps=maps,
        map_files=files,
        map_index=map_index,
        catchability_set=q_set if len(q_set) > 1 else None,
        catchability_index=schedule.index if len(q_set) > 1 else None,
    )
    return None if reduce and is_species_reducible(model, cfg) else model


def is_mixed_fleet(cfg: dict[str, str]) -> bool:
    """True when a v4 fisheries config is not one-fleet-per-species: some species is caught by
    more than one fishery, some catchability is neither 0 nor 1, or the catchability matrix
    changes over the run (fisheries.catchability.file.cat*). Tools that read a fleet's base rate
    as one species' F must refuse such configs."""
    n_f = int(float(cfg.get("simulation.nfisheries", "0") or 0))
    q_files = list(catchability_files(cfg).values())
    if n_f <= 0 or not q_files:
        return False
    frames = []
    for q_file in q_files:
        path = Path(q_file)
        if not path.is_absolute():
            path = Path(cfg.get("_osmose.config.dir", "")) / path
        frames.append(pd.read_csv(path, index_col=0))

    def named(frame: pd.DataFrame) -> tuple[list[str], dict[str, NDArray[np.float64]]]:
        # as the engine reads a matrix: rows by species name, fishery columns in file order
        values = frame.to_numpy(dtype=np.float64)[:, :n_f]
        return (
            [str(c).strip() for c in frame.columns[:n_f]],
            {str(label).strip().lower(): values[i] for i, label in enumerate(frame.index)},
        )

    header, rows = named(frames[0])
    for other in frames[1:]:
        o_header, o_rows = named(other)
        if (
            o_header != header
            or o_rows.keys() != rows.keys()
            or any(not np.array_equal(o_rows[name], rows[name]) for name in rows)
        ):
            return True  # catchability changes over the run: no fleet's rate is one species' F
    q = frames[0].to_numpy(dtype=np.float64)[:, :n_f]
    caught = q > 0
    return bool((caught.sum(axis=1) > 1).any() or not np.all(q[caught] == 1.0))


def is_species_reducible(model: FisheryModel, cfg: dict[str, str]) -> bool:
    """True when the per-species path (config._parse_fisheries & co.) is exactly this model.

    That path gives each species the FIRST fishery with q > 0, treats q as a flag, gives a
    fishery's seasonality to one species, and applies ``fisheries.movement.file.map0`` to every
    species at every step. So the model reduces iff, over the fisheries actually used:
    """
    if model.catchability_varies:
        return False  # the per-species path has one fishery and one rate per species, for good
    caught = model.catchability > 0
    if (caught.sum(axis=1) > 1).any():
        return False  # G1: a species in more than one fishery
    if not np.all(model.catchability[caught] == 1.0):
        return False  # G2: catchability other than 1
    used = sorted(set(np.nonzero(caught)[1].tolist()))
    for f in used:
        has_season = cfg.get(f"fisheries.seasonality.file.fsh{f}") or cfg.get(
            f"fisheries.seasonality.fsh{f}"
        )
        if has_season and caught[:, f].sum() > 1:
            return False  # the per-species loader would give this seasonality to one species
    if any(k.startswith("mortality.fishing.spatial.distrib.file.sp") for k in cfg):
        return True  # legacy per-species maps take precedence (unchanged behaviour)
    shared = cfg.get("fisheries.movement.file.map0", "") or None
    for f in used:
        row = model.map_index[f]
        if (row == NO_MAP).all():
            if shared is not None:
                return False  # per-species path would apply map0 to a fishery with no maps
            continue
        if (row == OFF).any():
            return False  # G4: a scheduled gap (the fishery is off on some steps)
        if len(set(row.tolist())) != 1:
            return False  # G3: the fishery changes map over time
        if model.map_files[int(row[0])] != shared:
            return False  # G3: its map is not the shared map0 the per-species path applies
    return True


def per_fishery_terms(
    model: FisheryModel,
    species_id: NDArray[np.int32],
    age_dt: NDArray[np.int32],
    length: NDArray[np.float64],
    cell_y: NDArray[np.int32],
    cell_x: NDArray[np.int32],
    step: int,
    n_dt_per_year: int,
    n_subdt: int,
    lookup,
) -> NDArray[np.float64]:
    """Each fishery's fishing-rate term per school per sub-step, ``(n_schools, F)``: the
    per-species formula with the fishery's parameters times its catchability (0 where the
    fishery does not fish the school). ``per_fishery_rates`` sums these columns in order."""
    n = len(species_id)
    n_sp = model.catchability.shape[0]
    focal = species_id < n_sp
    sp = np.where(focal, species_id, 0)
    terms = np.zeros((n, model.n_fisheries), dtype=np.float64)
    denom = n_dt_per_year * n_subdt
    step_in_year = step % n_dt_per_year
    t = min(step, model.map_index.shape[1] - 1)
    every = np.ones(n, dtype=bool)
    catchability = model.catchability_at(step)
    for f in range(model.n_fisheries):
        q = np.where(focal, catchability[sp, f], 0.0)
        if not (q > 0).any() or model.rate[f] <= 0:
            continue
        mi = int(model.map_index[f, t])
        if mi == OFF:
            continue
        if model.sel_type[f] == 0:
            sel = np.where(age_dt / n_dt_per_year < model.sel_a50[f], 0.0, 1.0)
        elif model.sel_type[f] == 1:
            sel = 1.0 / (1.0 + np.exp(-model.sel_slope[f] * (length - model.sel_l50[f])))
        else:
            l50 = model.sel_l50[f]
            sel = np.where((l50 > 0) & (length < l50), 0.0, 1.0)
        if mi == NO_MAP:
            spatial = np.ones(n, dtype=np.float64)
        elif model.maps[mi] is None:
            continue  # a map without a file: Java fishes nothing
        else:
            spatial = lookup(model.maps[mi], cell_y, cell_x, every)
        base = q * model.rate[f] * sel * spatial
        if model.season is not None:
            terms[:, f] = base * model.season[f, step_in_year] / n_subdt
        else:
            terms[:, f] = base / denom
    return terms


def per_fishery_rates(
    model: FisheryModel,
    species_id: NDArray[np.int32],
    age_dt: NDArray[np.int32],
    length: NDArray[np.float64],
    cell_y: NDArray[np.int32],
    cell_x: NDArray[np.int32],
    step: int,
    n_dt_per_year: int,
    n_subdt: int,
    lookup,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """(fishing rate per school per sub-step, discard fraction per school) before MPA/fleet/exempt.

    The sum of ``per_fishery_terms`` in fishery order; the discard fraction is the rate-weighted
    mean of the fisheries' discard rates (deaths split across fisheries in proportion to their
    rates).
    """
    terms = per_fishery_terms(
        model, species_id, age_dt, length, cell_y, cell_x, step, n_dt_per_year, n_subdt, lookup
    )
    n_sp = model.catchability.shape[0]
    sp = np.where(species_id < n_sp, species_id, 0)
    total = np.zeros(len(species_id), dtype=np.float64)
    disc = np.zeros(len(species_id), dtype=np.float64)
    for f in range(model.n_fisheries):
        total += terms[:, f]
        disc += terms[:, f] * model.discard[sp, f]
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(total > 0, disc / total, 0.0)
    return total, frac


def catch_shares(
    model: FisheryModel, species_id: NDArray[np.int32], terms: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Each fishery's share of a school's LANDED and of its DISCARDED deaths, ``(n, F)`` each.

    The engines book a school's fishing deaths as ``D * (1 - frac)`` landed and ``D * frac``
    discarded, ``frac`` the rate-weighted discard rate, with fishery f contributing ``term_f``
    of the rate. So f's landings are ``term_f * (1 - d_f) / sum_g term_g * (1 - d_g)`` of the
    landed deaths, and its discards ``term_f * d_f / sum_g term_g * d_g`` of the discarded ones.
    Rows sum to 1 where the school has such deaths, else 0.
    """
    n_sp = model.catchability.shape[0]
    sp = np.where(species_id < n_sp, species_id, 0)
    d = model.discard[sp, :]
    land = terms * (1.0 - d)
    disc = terms * d

    def norm(m):
        tot = m.sum(axis=1, keepdims=True)
        return np.divide(m, tot, out=np.zeros_like(m), where=tot > 0)

    return norm(land), norm(disc)


def normalize_fishing_map(
    m: NDArray[np.float64] | None, ocean: NDArray[np.bool_]
) -> NDArray[np.float64] | None:
    """Java ``FisheryMapSet.normalize_map``: rescale so the mean over valid ocean cells is 1.

    Valid = not land and ``value > 0`` and not NaN (``isValueOk``): zero cells are EXCLUDED from
    the mean, so a 0/1 mask has mean 1 and is unchanged (every shipped config). Only valid cells
    are rescaled; zeros, negatives and NaN keep their meaning (no fishing). A map whose shape
    does not match the grid, or with no valid cell, is returned unchanged. Java accumulates in
    float32; this uses float64 (same result for the shipped maps, whose mean is exactly 1).
    """
    if m is None:
        return None
    arr = np.asarray(m, dtype=np.float64)
    if arr.shape != ocean.shape:
        return arr
    valid = ocean & np.isfinite(arr) & (arr > 0)
    if not valid.any():
        return arr
    k = float(arr[valid].mean())
    if k == 0.0 or not np.isfinite(k) or k == 1.0:
        return arr  # nothing to do (k == 1 keeps the array bit-identical)
    out = arr.copy()
    out[valid] = arr[valid] / k
    return out


def fishing_map(config, m: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
    """The map the engine fishes with: ``m`` normalised on ``config.fishing_ocean_mask``.

    Always computed from the RAW map (cached per map object), so repeated runs on one config
    never drift. Without an ocean mask (a config used before any grid was attached) the raw map
    is returned. The C# bundle build normalises the same raw maps from the grid, so both engines
    fish with identical arrays.
    """
    ocean = getattr(config, "fishing_ocean_mask", None)
    if m is None or ocean is None:
        return m
    cache = config.__dict__.setdefault("_fishing_map_cache", {})
    key = (id(m), id(ocean))
    hit = cache.get(key)
    if hit is not None and hit[0] is m and hit[1] is ocean:
        return hit[2]
    out = normalize_fishing_map(m, np.asarray(ocean, dtype=bool))
    cache[key] = (m, ocean, out)
    return out


def attach_ocean_mask(config, grid) -> None:
    """Record the grid's ocean mask on ``config`` for :func:`fishing_map` (idempotent)."""
    ocean = getattr(grid, "ocean_mask", None)
    if ocean is not None and getattr(config, "fishing_ocean_mask", None) is not ocean:
        config.fishing_ocean_mask = ocean
        config.__dict__.pop("_fishing_map_cache", None)
