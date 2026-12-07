#!/usr/bin/env python3
"""Model skill over a window of years: model / observed for biomass and catch, per species.

The figure follows the "RESULTS · MODEL SKILL · 2001–2014" slide of Akoglu's WGIAB 2026
Black Sea talk (docs/refs/, not committed): one lollipop per species on a log axis, model mean
divided by observed mean over the window, a shaded band for "within a factor of 2", coloured by
guild. Model = median over the replicate runs given. Three panels: ICES SSB, catch, and the
literature biomass estimates for the species ICES does not assess. Points tuning saw
(biomass_targets.csv) are hollow.

Like with like (CLAUDE.md, Gotchas):
- Observed biomass is ICES SSB, so the model side is the SSB output, not `biomass()` (which
  drops fish under `output.cutoff.age`). A species gets a biomass point only when every one of
  its ICES stocks has SSB in tonnes. The pinned snapshot has eastern cod, central herring and
  the four flounder stocks as relative indices; the first two are filled from their last
  tonnes assessments (ices_snapshots/tonnes_vintages/, superseded views), flounder has none.
- Observed catch is ICES catches (landings + discards where catches are unreported), read with
  `derive_ices_targets._stock_catch`, which applies the snapshot's documented SAG corrections;
  for perch, pike-perch and smelt, HELCOM's 2007 commercial coastal catch (a lower bound). The
  model side is the `yield` output (biomass fished per year).
- Literature biomass is a total-biomass estimate, so the model side there is `biomass()`.
- Model year 0 is read from the runs' manifest.json (1974 in the hindcast design, where the
  reproductive-volume series starts); runs from different start years are refused.

The observation snapshots and the Baltic configs are private (data/private): without them the
script says so and exits 0. Nothing it produces is committed.

Run:
    python scripts/pub_baltic_skill.py --runs out/run_seed* --years 2001 2014 \
        --out docs/publication/baltic_osmose/figures/skill_2001_2014.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from derive_ices_targets import _stock_catch

SNAPSHOT_DIR = REPO / "data" / "baltic_spatial" / "reference" / "ices_snapshots"
START_YEAR = 1974
TARGETS_CSV = REPO / "data" / "baltic_spatial" / "reference" / "biomass_targets.csv"
XLIM = (0.1, 20.0)  # ratios beyond are drawn at the edge with their value
IMPUTE_MAX = 0.10  # a missing stock-year is filled only if it is under this share of the total

# What tuning saw. Every row of biomass_targets.csv (catch, SSB, biomass) was a calibration target
# or a certification envelope checked during tuning, against 2020-2024 data; and the four
# unassessed species' catches were tuned to the previous model's catches (MODEL_INFO.md,
# "Calibration"). A point in a window overlapping 2020-2024 for one of these is a fit, not skill,
# and is drawn hollow. A literature-biomass point IS the target value, so it is hollow in any
# window. Tuned is not the same as matched: pike-perch misses its target by far.
TUNED_CATCH_WITHOUT_DATA = {"perch", "pikeperch", "smelt", "stickleback"}


def tuned_points(targets_csv: Path) -> set[tuple[str, str]]:
    """(species, quantity) pairs the tuning saw, from biomass_targets.csv (plus the coastal
    catches tuned to the previous model). Empty when the file is missing."""
    import csv

    out = {(sp, "catch") for sp in TUNED_CATCH_WITHOUT_DATA}
    if not targets_csv.exists():
        return out
    with open(targets_csv) as fh:
        for r in csv.DictReader(line for line in fh if not line.startswith("#")):
            kind = r["reference_point_type"]
            if kind == "catch":
                out.add((r["species"], "catch"))
            elif kind in ("ssb", "biomass"):
                out |= {(r["species"], "biomass"), (r["species"], "biomass_lit")}
    return out


FIT_WINDOW = (2020, 2024)

# Panels: ICES SSB, ICES catch, and, for species ICES does not assess, the literature estimate of
# TOTAL biomass in biomass_targets.csv, compared with the model's biomass() (fish >= 0.5 yr).
PANELS = {
    "biomass": "Biomass (ICES SSB)",
    "catch": "Catch (ICES; ■ HELCOM 2007 coastal)",
    "biomass_lit": "Biomass (literature estimate)",
}

# Guild colouring for the figure. The coastal species have no ICES assessment: they appear
# through HELCOM's 2007 coastal catch and the literature biomass estimates.
GUILD = {
    "herring": "pelagic",
    "sprat": "pelagic",
    "stickleback": "pelagic",
    "smelt": "pelagic",
    "cod_west": "demersal",
    "cod_east": "demersal",
    "flounder": "demersal",
    "perch": "coastal",
    "pikeperch": "coastal",
}
LABEL = {
    "cod_west": "Western cod",
    "cod_east": "Eastern cod",
    "herring": "Herring",
    "sprat": "Sprat",
    "flounder": "Flounder",
    "perch": "Perch",
    "pikeperch": "Pike-perch",
    "smelt": "Smelt",
    "stickleback": "Stickleback",
}


@dataclass
class Observed:
    species: str
    quantity: str  # "biomass" | "catch"
    tonnes: float  # window mean; NaN when not comparable
    note: str  # stocks used, or why there is no value
    lower: float = math.nan  # plausible range, where the source gives one (literature estimates)
    upper: float = math.nan


# HELCOM 2007 commercial gillnet + trap catch by species, tonnes (MADS layers 146/149 as quoted
# in baltic_spatial/MODEL_INFO.md, "Caveats"; the saved layer files hold rectangle totals only).
# Commercial only, no recreational catch: a LOWER bound on removals, for one year.
COASTAL_CATCH_2007 = {"perch": 6100.0, "pikeperch": 2600.0, "smelt": 1200.0}


def observed_coastal_catch(species: set[str]) -> list[Observed]:
    return [
        Observed(sp, "catch", t, "HELCOM 2007 commercial gillnet + trap catch (lower bound)")
        for sp, t in COASTAL_CATCH_2007.items()
        if sp in species
    ]


def observed_literature(targets_csv: Path, species: set[str]) -> list[Observed]:
    """Literature total-biomass estimates (no window: they are not time series) for `species`."""
    import csv

    out = []
    with open(targets_csv) as fh:
        rows = csv.DictReader(line for line in fh if not line.startswith("#"))
        for r in rows:
            if r["species"] in species and r["reference_point_type"] == "biomass":
                note = (
                    f"literature estimate {float(r['lower_tonnes']):,.0f}-"
                    f"{float(r['upper_tonnes']):,.0f} t"
                )
                out.append(
                    Observed(
                        r["species"],
                        "biomass_lit",
                        float(r["target_tonnes"]),
                        note,
                        float(r["lower_tonnes"]),
                        float(r["upper_tonnes"]),
                    )
                )
    return out


def _window(years: tuple[int, int]) -> range:
    return range(years[0], years[1] + 1)


def _tonnes_vintages(snapshot_dir: Path) -> dict[str, int]:
    """stock -> assessment year of an older assessment with SSB in tonnes, where one was pulled
    (scripts/_pull_ices_tonnes_vintages.py) for a stock the pinned snapshot holds as an index."""
    path = snapshot_dir / "tonnes_vintages" / "vintages.json"
    if not path.exists():
        return {}
    return {s: int(v["assessment_year"]) for s, v in json.loads(path.read_text()).items()}


def _ssb_tonnes(snapshot_dir: Path, stock: str, vintage: int | None = None) -> dict[int, float]:
    name = f"{stock}.assessment.json" if vintage is None else f"{stock}.{vintage}.assessment.json"
    folder = snapshot_dir if vintage is None else snapshot_dir / "tonnes_vintages"
    recs = json.loads((folder / name).read_text())
    out: dict[int, float] = {}
    for r in recs:
        v = r.get("ssb")
        if r.get("year") and v not in (None, ""):
            out[int(r["year"])] = float(v)
    return out


def observed_window(snapshot_dir: Path, years: tuple[int, int]) -> list[Observed]:
    """ICES window means per model species: SSB (tonnes stocks only) and catch.

    A per-year total sums the species' stocks; how a stock missing in a year is handled is in
    `_summed`.
    """
    index = json.loads((snapshot_dir / "index.json").read_text())
    mapping: dict[str, list[str]] = index["model_species_to_ices_stocks"]
    units: dict[str, str] = index.get("units_by_stock", {})
    swapped = set(index.get("catch_landings_swapped_stocks", []))
    supplements = index.get("catch_supplements", {})
    vintages = _tonnes_vintages(snapshot_dir)
    win = _window(years)
    out: list[Observed] = []
    for sp, stocks in mapping.items():
        if not stocks:
            out.append(Observed(sp, "biomass", math.nan, "no ICES assessment"))
            out.append(Observed(sp, "catch", math.nan, "no ICES assessment"))
            continue
        index_stocks = [s for s in stocks if units.get(s) != "tonnes"]
        missing = [s for s in index_stocks if s not in vintages]
        if missing:
            out.append(
                Observed(sp, "biomass", math.nan, f"SSB is an index for {', '.join(missing)}")
            )
        else:
            series = [_ssb_tonnes(snapshot_dir, s, vintages.get(s)) for s in stocks]
            o = _summed(sp, "biomass", series, win, stocks)
            if index_stocks:
                # Not a rescale of the current index: the tonnes/index ratio drifts by year
                # (2026-12-07: cod CV 0.27, herring CV 0.19), so the later assessment revised the
                # stock's history and these tonnes are a superseded view of it.
                o.note += (
                    "; SSB in tonnes from the superseded "
                    + ", ".join(f"{s} {vintages[s]}" for s in index_stocks)
                    + " assessment"
                )
            out.append(o)
        catches = [
            _stock_catch(
                snapshot_dir,
                s,
                swapped=s in swapped,
                supplements={k: v for k, v in supplements.get(s, {}).items() if k != "note"},
            )
            for s in stocks
        ]
        out.append(_summed(sp, "catch", catches, win, stocks))
    return out


def _summed(
    sp: str, quantity: str, series: list[dict[int, float]], win: range, stocks: list[str]
) -> Observed:
    """Window mean of the species total (sum over its stocks).

    A stock missing in a year is filled with its own window mean when that fill is under
    IMPUTE_MAX of the year's total; otherwise the year is dropped. Dropping on any gap would
    bias the mean: flounder's smallest stock (fle.27.2223, ~3% of catch) lacks 2024, the lowest
    year, and dropping 2024 lifted the 2020-24 mean from ~9.6 to 10.5 kt. Summing only the
    stocks present would bias it the other way, by the missing stock's share.
    """
    means = [
        float(np.mean([s[y] for y in win if y in s])) if any(y in s for y in win) else None
        for s in series
    ]
    totals, n_filled = [], 0
    for y in win:
        missing = [i for i, s in enumerate(series) if y not in s]
        if any(means[i] is None for i in missing):
            continue  # a stock with no value anywhere in the window: nothing to fill from
        fill = sum(means[i] or 0.0 for i in missing)
        total = sum(s[y] for s in series if y in s) + fill
        if missing and (total <= 0 or fill / total >= IMPUTE_MAX):
            continue
        n_filled += bool(missing)
        totals.append(total)
    if not totals:
        return Observed(sp, quantity, math.nan, f"no year in {win.start}-{win.stop - 1}")
    note = f"{'+'.join(stocks)}; {len(totals)}/{len(win)} yr"
    if n_filled:
        note += f" ({n_filled} with a small stock filled)"
    return Observed(sp, quantity, float(np.mean(totals)), note)


def _species_window_mean(frame: pd.DataFrame, species: str, t0: int, t1: int) -> float:
    """Mean of one species' column over model time [t0, t1) from a wide OSMOSE output frame.

    The window must hold exactly one row per year (annual saving); anything else means the run
    is too short or saves at another frequency, and a mean over it would not be an annual mean.
    """
    if frame is None or species not in frame.columns or "Time" not in frame.columns:
        return math.nan
    sel = frame.loc[(frame["Time"] >= t0) & (frame["Time"] < t1), species]
    if len(sel) != t1 - t0:
        raise ValueError(
            f"{species}: {len(sel)} rows in model years [{t0}, {t1}), expected {t1 - t0} "
            "(run too short, or output not annual)"
        )
    return float(sel.to_numpy().mean())


def model_runs(
    run_dirs: list[Path], species: list[str], years: tuple[int, int], start_year: int
) -> pd.DataFrame:
    """Per run and species: window-mean SSB and yield (tonnes). Raises on a run without them."""
    from osmose.results import OsmoseResults

    t0, t1 = years[0] - start_year, years[1] - start_year + 1
    rows = []
    for d in run_dirs:
        res = OsmoseResults(Path(d), strict=False)
        ssb, yld, bio = res.ssb(), res.yield_biomass(), res.biomass()
        if any(f is None or len(f) == 0 for f in (ssb, yld, bio)):
            raise SystemExit(f"{d}: no SSB, yield or biomass output; rerun it or leave it out")
        for sp in species:
            rows.append(
                {
                    "run": str(d),
                    "species": sp,
                    "biomass": _species_window_mean(ssb, sp, t0, t1),
                    "catch": _species_window_mean(yld, sp, t0, t1),
                    "biomass_lit": _species_window_mean(bio, sp, t0, t1),
                }
            )
    return pd.DataFrame(rows)


def model_window(per_run: pd.DataFrame) -> pd.DataFrame:
    """Median over runs, with the run count and the seed spread (min, max) per quantity."""
    g = per_run.groupby("species")
    quantities = [q for q in PANELS if q in per_run.columns]
    out = pd.DataFrame(g[quantities].median())
    for q in quantities:
        out[f"{q}_min"] = g[q].min()
        out[f"{q}_max"] = g[q].max()
    out["n_runs"] = g["run"].nunique()
    return out


def skill_table(
    observed: list[Observed],
    model: pd.DataFrame,
    years: tuple[int, int] = (2001, 2014),
    tuned: set[tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """One row per species and quantity: observed, model, ratio (NaN where not comparable), and
    whether tuning saw the point in this window (`fitted`; `tuned` from `tuned_points`)."""
    overlaps_fit = years[0] <= FIT_WINDOW[1] and years[1] >= FIT_WINDOW[0]
    tuned = tuned or set()
    rows = []
    for o in observed:
        have = o.species in model.index and o.quantity in model.columns
        m = float(model.loc[o.species, o.quantity]) if have else math.nan
        ratio = m / o.tonnes if o.tonnes and not math.isnan(o.tonnes) else math.nan
        rows.append(
            {
                "species": o.species,
                "guild": GUILD.get(o.species, "other"),
                "quantity": o.quantity,
                "observed_t": o.tonnes,
                "model_t": m,
                "model_min_t": float(model.loc[o.species, f"{o.quantity}_min"])
                if have
                else math.nan,
                "model_max_t": float(model.loc[o.species, f"{o.quantity}_max"])
                if have
                else math.nan,
                "n_runs": int(model.loc[o.species, "n_runs"]) if have else 0,
                "ratio": ratio,
                # model / upper .. model / lower: where the ratio falls if the truth is anywhere
                # in the source's range (literature estimates only; NaN otherwise)
                "ratio_lo": m / o.upper if o.upper > 0 else math.nan,
                "ratio_hi": m / o.lower if o.lower > 0 else math.nan,
                "fitted": (o.species, o.quantity) in tuned
                and (overlaps_fit or o.quantity == "biomass_lit"),
                "note": o.note,
            }
        )
    return pd.DataFrame(rows)


def plot_skill(table: pd.DataFrame, years: tuple[int, int], path: Path) -> None:
    """Lollipop panels (one per observed quantity): model/observed on a log axis, factor-of-2
    band, guild colours; calibration-fitted points hollow."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colours = {"pelagic": "#1f7a8c", "demersal": "#e09f1f", "coastal": "#7a5195"}
    # A species with no observation in any panel stays in the CSV but not on the figure; every
    # row drawn says what it is, so no row is silently empty.
    observed_any = set(table.loc[table["observed_t"].notna(), "species"])
    order = [s for s in LABEL if s in observed_any]
    quantities = [
        q for q in PANELS if table.loc[table["quantity"] == q, "observed_t"].notna().any()
    ]
    lo, hi = XLIM
    fig, axes = plt.subplots(
        1,
        len(quantities),
        figsize=(5 * len(quantities), 0.45 * len(order) + 1.9),
        sharey=True,
        squeeze=False,
    )
    axes = axes[0]
    for ax, quantity in zip(axes, quantities, strict=True):
        sub = table[table["quantity"] == quantity].set_index("species")
        ax.axvspan(0.5, 2.0, color="#dfe8e4", zorder=0)
        ax.axvline(1.0, color="#44606b", lw=1, zorder=1)
        for i, sp in enumerate(order):
            r = sub["ratio"].get(sp, math.nan)
            c = colours.get(GUILD.get(sp, ""), "#888888")
            if r is None or math.isnan(r):
                why = str(sub["note"].get(sp, ""))
                note = (
                    "SSB index only"
                    if "index" in why
                    else "not assessed by ICES"
                    if "no ICES assessment" in why
                    else "—"
                )
                ax.text(1.0, i, f"  {note}", va="center", fontsize=8, color="#888888")
                continue
            if r <= 0:
                ax.text(lo, i, "  model 0", va="center", fontsize=8, color=c)
                continue
            shown = min(max(r, lo), hi)
            off_scale = shown != r
            fitted = bool(sub["fitted"].get(sp, False)) if "fitted" in sub else False
            ax.hlines(i, 1.0, shown, color=c, lw=1.6, zorder=2)
            r_lo = float(sub["ratio_lo"].get(sp, math.nan) or math.nan)
            r_hi = float(sub["ratio_hi"].get(sp, math.nan) or math.nan)
            if not (math.isnan(r_lo) or math.isnan(r_hi)):
                # the source's range, as a ratio: a broad translucent bar behind the point
                ax.hlines(i, max(r_lo, lo), min(r_hi, hi), color=c, lw=7, alpha=0.25, zorder=1.5)
            ax.plot(
                shown,
                i,
                (">" if r > hi else "<")
                if off_scale
                else "s"
                if "HELCOM 2007" in str(sub["note"].get(sp, ""))
                else "o",
                color=c,
                mfc="white" if fitted else c,
                mew=1.6,
                ms=7,
                zorder=3,
            )
            # The label sits beyond the point (right of a ratio > 1, left of one < 1), except at
            # an axis edge, where there is no room beyond it and it goes inside instead.
            right = (r >= 1) != off_scale
            ax.annotate(
                f"×{r:.2g}",
                (shown, i),
                xytext=(8 if right else -8, 0),
                textcoords="offset points",
                ha="left" if right else "right",
                va="center",
                fontsize=9,
            )
        ax.set_xscale("log")
        ax.set_xlim(lo, hi)
        ax.set_xticks([0.2, 0.5, 1, 2, 5, 10])
        ax.set_xticklabels(["0.2", "0.5", "1", "2", "5", "10"])
        ax.set_title(PANELS[quantity], loc="left")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([LABEL[s] for s in order])
    axes[0].set_ylim(len(order) - 0.4, -0.6)  # first species on top, half a row of margin
    caption = (
        f"Model / observed, {years[0]}–{years[1]} model mean (log scale; shaded: within a "
        "factor of 2). Literature estimates are single values, not window means."
    )
    if not (years[0] <= FIT_WINDOW[1] and years[1] >= FIT_WINDOW[0]):
        # Outside the tuning window the model side is still close to its tuned state: the only
        # year-to-year input is the eastern-cod recruitment-failure index (the series named
        # "reproductive volume" in the config; its README asks not to call it that in papers).
        caption += (
            "\nThe model has no year-to-year forcing except an eastern-cod recruitment-failure "
            f"index, so its {years[0]}–{years[1]} state is close to the state tuned to 2020–24: "
            "for species other than eastern cod and sprat the ratios mostly show how the "
            "observations changed."
        )
    fig.supxlabel(caption)
    handles = [
        Line2D([], [], marker="o", ls="", color=c, label=g.capitalize())
        for g, c in colours.items()
        if g in {GUILD.get(s) for s in order}
    ]
    if "fitted" in table.columns and bool(table["fitted"].to_numpy().any()):
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#555555",
                mfc="white",
                mew=1.6,
                label="seen by tuning (fit, not skill)",
            )
        )
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def manifest_start_year(run_dir: Path) -> int | None:
    """``start_year`` from the manifest.json beside a run folder (written by pub_baltic_runs.py),
    the latest entry that has one; None when there is no manifest or no such entry."""
    path = Path(run_dir).parent / "manifest.json"
    if not path.exists():
        return None
    for entry in reversed(json.loads(path.read_text())):
        if "start_year" in entry:
            return int(entry["start_year"])
    return None


def resolve_start_year(run_dirs: list[Path], flag: int | None) -> int:
    """Calendar year of model year 0 for these runs. A wrong value shifts every calendar label
    while the one-row-per-year check still passes (a 71-yr run covers both readings), so: all
    runs must agree, and an explicit flag must match their manifests."""
    found = {manifest_start_year(d) for d in run_dirs}
    known = {y for y in found if y is not None}
    if len(known) > 1:
        raise ValueError(f"runs come from ensembles with different start years: {sorted(known)}")
    if known and flag is not None and flag not in known:
        raise ValueError(f"--start-year {flag} contradicts the runs' manifest ({known.pop()})")
    if known:
        return known.pop()
    return START_YEAR if flag is None else flag


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--runs", nargs="+", type=Path, required=True, help="replicate output dirs")
    ap.add_argument("--years", nargs=2, type=int, default=(2001, 2014))
    ap.add_argument(
        "--start-year",
        type=int,
        default=None,
        help="calendar year of model year 0; default: the runs' manifest.json (1974 if none)",
    )
    ap.add_argument("--snapshot", type=Path, default=SNAPSHOT_DIR)
    ap.add_argument(
        "--targets",
        type=Path,
        default=TARGETS_CSV,
        help="literature biomass estimates for the species ICES does not assess",
    )
    ap.add_argument("--out", type=Path, required=True, help="figure path (.png/.pdf)")
    ap.add_argument(
        "--also-years",
        nargs=2,
        type=int,
        help="print the model's means for a second window beside the first (does the window "
        "change the model side, or only the observed one?)",
    )
    args = ap.parse_args(argv)
    if not (args.snapshot / "index.json").exists():
        print(f"ICES snapshot not found at {args.snapshot} (private data); nothing to do.")
        return 0
    try:
        args.start_year = resolve_start_year(args.runs, args.start_year)
    except ValueError as e:
        ap.error(str(e))
    years = (args.years[0], args.years[1])
    observed = observed_window(args.snapshot, years)
    unassessed = {o.species for o in observed if o.note == "no ICES assessment"}
    if args.targets.exists():
        observed += observed_literature(args.targets, unassessed)
    coastal = observed_coastal_catch(unassessed)
    have_catch = {o.species for o in coastal}
    observed = [
        o for o in observed if not (o.quantity == "catch" and o.species in have_catch)
    ] + coastal
    species = sorted({o.species for o in observed})
    model = model_window(model_runs(args.runs, species, years, args.start_year))
    short = model[model["n_runs"] < len(args.runs)]
    if len(short):
        raise SystemExit(
            f"runs missing for {list(short.index)}: {dict(zip(short.index, short['n_runs'].tolist(), strict=True))}"
        )
    if args.also_years:
        other = (args.also_years[0], args.also_years[1])
        model2 = model_window(model_runs(args.runs, species, other, args.start_year))
        cols = ["biomass", "biomass_min", "biomass_max", "catch", "catch_min", "catch_max"]
        both = model[cols].add_suffix(f"_{years[0]}").join(model2[cols].add_suffix(f"_{other[0]}"))
        print(f"Model window means (median, seed min-max), {years} vs {other}, tonnes:")
        print(both.round(0).to_string())
    table = skill_table(observed, model, years, tuned_points(args.targets))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out.with_suffix(".csv"), index=False)
    plot_skill(table, years, args.out)
    print(table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
