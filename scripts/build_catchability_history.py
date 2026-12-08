#!/usr/bin/env python3
"""Write a species' fishing history as one catchability matrix per period.

On a model whose fleets catch several species, a species' fishing mortality is its row of the
catchability matrix, and the engines can change that matrix over the run
(fisheries.catchability.file.cat<i>). This script writes the matrices and their config keys
from the base matrix and either

  --factors F.csv   a table of factors: first column the year, one column per species; a
                    species' whole row is multiplied by its factor in that year. The years are
                    model years (0, 1, ...), or calendar years when --start-year is given.
  --rates R.csv     rates by calendar year (assessed fishing mortality), same layout. A factor
                    is the rate over the species' mean rate in the --reference years. This needs
                    --start-year, and --before / --after for the years outside each series:
                    "hold" keeps the series' first (last) factor, "one" uses the base matrix.

The output folder receives the matrices, catchability_schedule.csv (config lines),
catchability_overrides.json (the same keys, for a script) and catchability_manifest.json.

Run:
    PYTHONPATH=. python scripts/build_catchability_history.py \\
        --catchability data/eec_full/fishery-catchability.csv --rates f_by_year.csv \\
        --reference 2019 2023 --start-year 1954 --years 71 --before hold --after hold \\
        --out data/eec_full/history --relative-to data/eec_full
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import warnings
from pathlib import Path

import pandas as pd


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, float_precision="round_trip")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n", 1)[0],
        epilog="See the module docstring for the two kinds of input.",
    )
    ap.add_argument("--catchability", type=Path, required=True, help="the base matrix (CSV)")
    ap.add_argument("--out", type=Path, required=True, help="folder for the matrices and keys")
    ap.add_argument("--years", type=int, required=True, help="length of the run in years")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--factors", type=Path, help="factors by year and species (CSV)")
    src.add_argument("--rates", type=Path, help="rates by calendar year and species (CSV)")
    ap.add_argument("--start-year", type=int, help="calendar year of model year 0")
    ap.add_argument("--reference", type=int, nargs=2, metavar=("FIRST", "LAST"))
    ap.add_argument("--before", choices=("hold", "one"))
    ap.add_argument("--after", choices=("hold", "one"))
    ap.add_argument(
        "--relative-to", type=Path, help="name the matrices relative to this config folder"
    )
    ap.add_argument("--overwrite", action="store_true", help="replace a history already in --out")
    args = ap.parse_args(argv)

    from osmose.fishing_history import (
        factors_from_rates,
        whole_years,
        write_catchability_history,
    )

    try:
        if args.rates is not None:
            needed = {"--reference": args.reference, "--start-year": args.start_year,
                      "--before": args.before, "--after": args.after}  # fmt: skip
            absent = [name for name, value in needed.items() if value is None]
            if absent:
                ap.error(f"--rates needs {', '.join(absent)}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # partly covered windows are printed below
                factors = factors_from_rates(
                    _table(args.rates),
                    reference=(args.reference[0], args.reference[1]),
                    start_year=args.start_year,
                    n_year=args.years,
                    before=args.before,
                    after=args.after,
                )
            source = {"rates_file": str(args.rates), "rates_sha256": _sha256(args.rates)}
        else:
            factors = _table(args.factors)
            if args.start_year is not None:
                years = whole_years(factors.index, "the factor table")
                factors.index = pd.Index([y - args.start_year for y in years])
            source = {
                "factors_file": str(args.factors),
                "factors_sha256": _sha256(args.factors),
                "start_year": args.start_year,
            }
        history = write_catchability_history(
            args.catchability,
            factors,
            args.out,
            n_year=args.years,
            relative_to=args.relative_to,
            overwrite=args.overwrite,
            provenance=source,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    first = args.start_year
    made = factors.attrs.get("from_rates")
    if made:
        a, b = made["reference"]
        print(f"reference years {a}-{b}; the years of them each series has:")
        for species, years in made["reference_years_used"].items():
            partial = "" if len(years) == b - a + 1 else "   <- NOT the whole window"
            print(f"  {species}: {years}{partial}")
    print(f"{len(history.periods)} matrices in {args.out} for a run of {args.years} years")
    print("species: factor range; row sum (all fleets) in the base matrix -> range in the history")
    for species in factors.columns:
        column = factors[species].to_numpy(dtype=float)
        lo, hi = float(column.min()), float(column.max())
        total = history.base_row_sum[str(species)]
        print(
            f"  {species}: x{lo:.4g} to x{hi:.4g}; {total:.4g} -> {total * lo:.4g} to {total * hi:.4g}"
        )
    print("periods (model years" + (", calendar years" if first is not None else "") + "):")
    for period, file in zip(history.periods, history.files, strict=True):
        years = f"{period.first_year}-{period.last_year}"
        if first is not None:
            years += f", {first + period.first_year}-{first + period.last_year}"
        changed = {s: round(f, 6) for s, f in period.factors.items() if f != 1.0}
        print(f"  {years}: {file.name}  {changed or 'base matrix'}")
    print(f"keys: {args.out / 'catchability_schedule.csv'} (config lines), "
          f"{args.out / 'catchability_overrides.json'} (for a script)")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
