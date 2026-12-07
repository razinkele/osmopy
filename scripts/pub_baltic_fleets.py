#!/usr/bin/env python3
"""Catch by fleet and quarter for the Baltic gear-fleet model (publication Figure 4).

Reads `<prefix>_yieldByFishery_Simu0.nc` (landings by record, species and fishery; written when
`output.fisheries.yield.biomass.enabled` is true) from replicate runs recorded QUARTERLY
(`output.recordfrequency.ndt` = ndtperyear / 4, i.e. 6 for Baltic's 24 steps): each record holds
the quarter's total (the engine sums per-fishery yield over the recording window).

Panel A: each fleet's catch per quarter, stacked by species (median over runs of the window's
mean), with the fleet's input effort share per quarter (`fisheries.seasonality.fsh*`, the HELCOM
VMS effort the maps were built from) as markers on the right axis: catch seasonality partly
echoes this input; the rest comes from the seasonal distribution maps and abundance.
Panel B: each species' catch split between fleets, with the 2007 coastal-net share of catch
(HELCOM gillnet + trap catch against ICES catch, the split the fleets were calibrated to) as
hollow markers: a calibration target, not a test.

Model year 0 is read from the runs' manifest.json. The configs are private: without the runs
or config the script says so and exits 0. Its outputs are private-derived; do not commit them.

    PYTHONPATH=. python scripts/pub_baltic_fleets.py --runs ~/osmopy_pub_runs/baltic_spatial_1954_fleets/seed* \
        --config data/baltic_spatial --years 2019 2023 --out fleets.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from pub_baltic_skill import LABEL, resolve_start_year

# 2007 coastal-net (gillnet + traps/pots) share of each stock's catch, from HELCOM MADS layers
# 146/149 against ICES 2007 catch (scripts/calibrate_mixed_fleets.py derives and fits these).
NET_SHARE_2007 = {"cod_west": 0.74, "cod_east": 0.18, "herring": 0.18, "flounder": 0.80}
NET_FLEET = "coastalnets"
# Species whose catch is a known model overshoot (x73 and x29 of HELCOM 2007 coastal catch;
# issue #427): drawn pale and hatched, and left out of a second catch-share series.
OVERSHOOT = {"pikeperch", "smelt"}


def fleet_seasonality(config_dir: Path) -> dict[str, np.ndarray]:
    """Fleet name -> REALISED effort share per quarter (sums to 1).

    The engine rescales each quarterly fishing map to mean 1 over its fished cells, and the
    seasonality vector was built to compensate (scripts/build_baltic_fleet_maps.py: w_q is
    proportional to effort_q / N_q). Realised effort in quarter q is therefore the quarter's
    summed weight times N_q, the number of fished cells in `fishing/<fleet>_q<q>.csv`; that
    reproduces MODEL_INFO's quarter table. Without the maps, the vector alone is returned.
    """
    names, season = {}, {}
    for line in (config_dir / "baltic_param-fishing.csv").read_text().splitlines():
        key, _, val = line.partition(";")
        if key.startswith("fisheries.name.fsh"):
            names[key.rsplit("fsh", 1)[1]] = val.strip()
        elif key.startswith("fisheries.seasonality.fsh"):
            season[key.rsplit("fsh", 1)[1]] = np.array([float(v) for v in val.split(";") if v])
    out = {}
    for i, name in names.items():
        s = season.get(i)
        if s is None or len(s) % 4:
            continue
        q = s.reshape(4, -1).sum(axis=1)
        maps = [config_dir / "fishing" / f"{name}_q{k}.csv" for k in (1, 2, 3, 4)]
        if all(m.exists() for m in maps):
            n_cells = [
                int(
                    (
                        np.nan_to_num(
                            pd.read_csv(m, sep=None, engine="python", header=None).to_numpy(float)
                        )
                        > 0
                    ).sum()
                )
                for m in maps
            ]
            q = q * np.array(n_cells)
        out[name] = q / q.sum()
    return out


def quarterly_catch(run_dirs: list[Path], years: tuple[int, int], start_year: int) -> pd.DataFrame:
    """Long frame: run, fleet, species, quarter (1-4), tonnes per year (window mean)."""
    import xarray as xr

    rows = []
    for d in run_dirs:
        files = sorted(Path(d).glob("*_yieldByFishery_Simu*.nc"))
        if not files:
            raise SystemExit(
                f"{d}: no yieldByFishery output (run with "
                "output.fisheries.yield.biomass.enabled=true)"
            )
        ds = xr.open_dataset(files[0], decode_times=False)
        days = ds["time"].to_numpy()
        # a record's time is its step / ndt * 360 days; the quarter is the step's position in the
        # year. Records are written at the window's last step, so step 5 -> Q1 ... 23 -> Q4.
        year = (days // 360).astype(int) + start_year
        quarter = ((days % 360) // 90).astype(int) + 1
        land = ds["landings"].to_numpy()  # time x species x fishery
        sel = (year >= years[0]) & (year <= years[1])
        n_years = len(set(year[sel]))
        if n_years != years[1] - years[0] + 1 or (quarter[sel] == 1).sum() != n_years:
            raise SystemExit(
                f"{d}: window {years} holds {n_years} years of records (start year {start_year}); "
                "expected every year, four quarterly records each"
            )
        for s_i, sp in enumerate(ds["species"].to_numpy()):
            for f_i, fl in enumerate(ds["fishery"].to_numpy()):
                for q in (1, 2, 3, 4):
                    m = sel & (quarter == q)
                    rows.append(
                        {
                            "run": str(d),
                            "fleet": str(fl),
                            "species": str(sp),
                            "quarter": q,
                            "tonnes": float(land[m, s_i, f_i].sum()) / n_years,
                        }
                    )
    return pd.DataFrame(rows)


def plot(catch: pd.DataFrame, season: dict[str, np.ndarray], years, path: Path) -> pd.DataFrame:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    med = catch.groupby(["fleet", "species", "quarter"])["tonnes"].median().reset_index()
    fleets = sorted(med["fleet"].unique())
    species = [
        s for s in LABEL if s in set(med["species"]) and med[med.species == s].tonnes.sum() > 0
    ]
    cmap = plt.get_cmap("tab10")
    colour = {sp: cmap(i % 10) for i, sp in enumerate(species)}

    fig = plt.figure(figsize=(13, 4.8 + 0.25 * len(species)))
    gs = fig.add_gridspec(1, len(fleets) + 1, width_ratios=[1] * len(fleets) + [1.6])
    marker_handles = None
    for k, fl in enumerate(fleets):
        ax = fig.add_subplot(gs[0, k])
        sub = (
            med[med.fleet == fl]
            .pivot(index="quarter", columns="species", values="tonnes")
            .fillna(0)
        )
        bottom = np.zeros(4)
        trusted = np.zeros(4)  # catch without the known-overshoot species
        for sp in species:
            v = sub[sp].to_numpy() / 1e3 if sp in sub else np.zeros(4)
            known = sp in OVERSHOOT
            ax.bar(
                [1, 2, 3, 4],
                v,
                bottom=bottom,
                color=colour[sp],
                label=LABEL[sp],
                width=0.7,
                alpha=0.45 if known else 1.0,
                hatch="///" if known else None,
            )
            bottom += v
            if not known:
                trusted += v
        ax.set_xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
        ax.set_ylim(0, float(bottom.max()) * 1.12 if bottom.max() > 0 else 1.0)
        # the panels' y-axes differ ~50x: the annual total goes in the title
        ax.set_title(f"{fl}: {bottom.sum():,.0f} kt/yr", loc="left", fontsize=10)
        if k == 0:
            ax.set_ylabel(f"Catch, kt per quarter ({years[0]}–{years[1]} mean)")
        if fl in season:
            ax2 = ax.twinx()
            share = bottom / bottom.sum() if bottom.sum() else bottom
            ax2.plot(
                [1, 2, 3, 4], season[fl], "k_", ms=18, mew=2, label="realised effort share (input)"
            )
            ax2.plot([1, 2, 3, 4], share, "ko", mfc="white", ms=5, label="catch share (model)")
            if not np.allclose(trusted, bottom) and trusted.sum():
                ax2.plot(
                    [1, 2, 3, 4],
                    trusted / trusted.sum(),
                    "kx",
                    ms=5,
                    label="catch share without pike-perch, smelt",
                )
            if k == 0:
                marker_handles = ax2.get_legend_handles_labels()
            ax2.set_ylim(0, max(0.5, float(np.max(season[fl])) * 1.2))
            ax2.set_ylabel("share of annual effort / catch" if k == len(fleets) - 1 else "")
        for s in ("top",):
            ax.spines[s].set_visible(False)

    axb = fig.add_subplot(gs[0, len(fleets)])
    tot = med.groupby(["species", "fleet"])["tonnes"].sum().unstack(fill_value=0)
    tot = tot.loc[[s for s in species if s in tot.index]]
    shares = tot.div(tot.sum(axis=1), axis=0)
    left = np.zeros(len(shares))
    fcol = {fl: plt.get_cmap("Set2")(i) for i, fl in enumerate(fleets)}
    y = np.arange(len(shares))
    # the net fleet first, so its segment runs from 0 and its share is where the segment ends
    order = [NET_FLEET] + [f for f in fleets if f != NET_FLEET] if NET_FLEET in fleets else fleets
    for fl in order:
        v = shares[fl].to_numpy() if fl in shares else np.zeros(len(shares))
        axb.barh(y, v, left=left, color=fcol[fl], label=fl, height=0.6)
        left += v
    if NET_FLEET in fleets:
        for i, sp in enumerate(shares.index):
            if sp in NET_SHARE_2007:
                axb.plot(NET_SHARE_2007[sp], i, "kd", mfc="white", ms=7)
    axb.set_yticks(y, [LABEL[s] for s in shares.index])
    axb.invert_yaxis()
    axb.set_xlim(0, 1)
    axb.set_xlabel("Share of each species' catch by fleet")
    axb.set_title("Catch split", loc="left")
    axb.plot([], [], "kd", mfc="white", label="2007 net share (calibration target)")
    axb.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=1)
    handles = [Rectangle((0, 0), 1, 1, color=colour[s]) for s in species]
    fig.legend(
        handles,
        [LABEL[s] for s in species],
        loc="upper center",
        ncol=len(species),
        frameon=False,
        fontsize=8,
    )
    if marker_handles is not None:
        # the quarterly-panel markers get their own legend below the panels, off the data
        fig.legend(
            *marker_handles,
            loc="lower left",
            ncol=3,
            frameon=False,
            fontsize=8,
            bbox_to_anchor=(0.02, 0.0),
        )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return shares


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=REPO / "data" / "baltic_spatial")
    ap.add_argument(
        "--years",
        nargs=2,
        type=int,
        default=(2019, 2023),
        help="window (default: the years tuning scored catch over)",
    )
    ap.add_argument("--start-year", type=int, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if not (args.config / "baltic_param-fishing.csv").exists():
        print(f"no fishing config in {args.config} (private data); nothing to do.")
        return 0
    start = resolve_start_year(args.runs, args.start_year)
    years = (args.years[0], args.years[1])
    catch = quarterly_catch(args.runs, years, start)
    season = fleet_seasonality(args.config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    catch.to_csv(args.out.with_suffix(".csv"), index=False)
    shares = plot(catch, season, years, args.out)
    print(f"{catch['run'].nunique()} runs, model year 0 = {start}, window {years}")
    print("Catch share by fleet:\n" + shares.round(3).to_string())
    # Is panel A more than its input? Catch share / realised effort share per fleet and quarter,
    # per run (median and range), with and without the known-overshoot species.
    print("Catch share / realised effort share (median over runs, min-max):")
    for label, frame in (
        ("all species", catch),
        ("without " + "+".join(sorted(OVERSHOOT)), catch[~catch.species.isin(OVERSHOOT)]),
    ):
        print(f"  {label}:")
        per = frame.groupby(["run", "fleet", "quarter"])["tonnes"].sum().unstack("quarter")
        for fl in sorted(season):
            if fl not in per.index.get_level_values("fleet"):
                continue
            sub = per.xs(fl, level="fleet")
            ratio = sub.div(sub.sum(axis=1), axis=0) / season[fl]
            cells = [
                f"Q{q} {ratio[q].median():.2f} ({ratio[q].min():.2f}-{ratio[q].max():.2f})"
                for q in (1, 2, 3, 4)
            ]
            print(f"    {fl:14s} " + "  ".join(cells))
    if NET_FLEET in shares:
        for sp, target in NET_SHARE_2007.items():
            if sp in shares.index:
                print(f"  {sp}: net share {shares.loc[sp, NET_FLEET]:.2f} vs 2007 {target:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
