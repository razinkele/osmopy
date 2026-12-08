# Catchability by year and season: a fishing history on a fleet model

Date: 2026-12-08. Status: implemented on `feat/fishery-catchability-schedule`.

## Why

On a model whose fleets catch several species (the Baltic gear fleets), the Python engine had
no way to change one species' fishing over the years:

- `mortality.fishing.rate.byyear.file.sp<i>` is a per-species rate. The engine refuses it when
  several fleets catch a species, and Java does not combine the two either.
- A fleet's rate by period (`fisheries.rate.byperiod.fsh<i>`) moves every species the fleet
  catches, and the Python engine does not read it.

So a hindcast with assessed fishing mortality was not possible on that model.

## What Java does

Java reads the species x fishery catchability through
`AccessibilityManager("fisheries.catchability", "cat")` (`MortalityProcess`), the same class
that serves the predation accessibility:

- `fisheries.catchability.file` set: one matrix for the whole run.
- That key unset (missing, empty or `null`): matrices `fisheries.catchability.file.cat<i>`, each
  in force on `.steps.cat<i>` (default every step of the year) of `.years.cat<i>`, or of
  `.initialYear.cat<i>` (default 0) to `.lastYear.cat<i>` (default the last year). Years are
  model years from 0. Years and steps past the run are dropped.
- A step no matrix covers stops the run ("Missing accessibility indexation").
- The gears receive the matrix of the current step at the start of every step.

A species' fishing history is then one matrix per period, with that species' row scaled.

## Approaches

1. **Port Java's scheduled catchability (chosen).** Same keys, same rules. A config with the
   single file is untouched; the same config runs on Java, so the engines can be compared.
2. A Python-only per-species multiplier by year on the fleet path. Simpler to feed, but it has
   no Java counterpart: every such run would be outside parity.
3. Fleet rates by period. Not a per-species history, and still unimplemented in Python.

## Design

- `osmose.engine.fisheries.catchability_schedule(cfg, n_dt_per_year, n_steps)` resolves which
  matrix is in force at each step. `catchability_files(cfg)` lists the matrix files a config
  names, in Java's precedence.
- `FisheryModel` gains `catchability_set` and `catchability_index`; the rates read
  `catchability_at(step)`. `catchability` stays, as the matrix of step 0, for existing readers.
- A catchability that varies is never species-reducible, so it always takes the per-fishery
  path. A schedule whose matrices all hold the same numbers is the single-file config: same
  `EngineConfig`, same path, same results bit for bit.
- The per-species arrays (unused for fishing on this path, read by capability checks and
  warnings) come from the cell-wise maximum over the matrices: a species counts as fished if any
  matrix fishes it.

Deliberate differences from Java, each an error or warning in place of an undefined result:

| Case | Java | Python |
|---|---|---|
| Two different matrices on one step | the one its `HashMap` reads last | `ValueError` |
| `.file` set together with `.cat` keys | schedule ignored, silently | schedule ignored, with a warning |
| Negative year or step | array index error | `ValueError` naming the key |

Unchanged, and still different from Java: the Python reader matches a matrix's fishery columns
by position, Java by name. Scheduled matrices must therefore list the same fisheries in the same
order; a file that does not is refused. Keys are read whatever their case, as in Java, so an
override typed as `lastYear.cat0` in a script works like the lowercase key the reader produces.

## Other engines and tools

- **C# engine:** refuses a catchability that varies (catalogue feature 48,
  `catchability_schedule`, not implemented; the bundle carries one matrix). A schedule of one
  matrix runs.
- **Java through the app:** `reconcile_config_for_java` now rewrites every scheduled matrix as it
  rewrites the single file. Configs with background species are refused for Java as before
  (`is_mixed_fleet` is true for a catchability that varies).
- **Tools that read `fisheries.catchability.file` directly:** the catchability-scaling
  calibration (`species_scale.make_species_evaluator`) refuses a scheduled config, because it
  would overwrite the schedule. `fmsy_sweep` already raises when the single file is unset.

## Building a history: `osmose.fishing_history`

Nobody writes seventy matrices by hand, so the matrices and their keys are generated
(`scripts/build_catchability_history.py` is the command line).

- `write_catchability_history(base_file, factors, out_dir, n_year=...)`: `factors` has one row
  per model year and one column per species to change. Each year's matrix is the base matrix
  with each named species' whole row multiplied by its factor, so a species' split between fleets
  is kept and only its level moves. Years with the same factors share one matrix.
- `factors_from_rates(rates, reference=..., start_year=..., n_year=..., before=..., after=...)`:
  factors from rates by calendar year (assessed F). A factor is the rate over the species' mean
  rate in the reference years, the years the base matrix stands for; only ratios are used, so a
  series in relative units works. `before` and `after` say what to do in the years outside each
  series (`hold` the first or last factor, or `one` for the base matrix). Neither has a default.

What keeps a history honest:

- A period in which nothing changes is the base file copied byte for byte, and the rows of
  unchanged species are copied verbatim in every other matrix. The engine parses the same text as
  in the unscheduled run, so nothing differs where nothing was asked to. (Writing numbers back
  out would not guarantee that: pandas' default number parser is not exactly reversible.)
- Refused before anything is written: a species that is not in the matrix; a factor on a species
  no fleet catches (it would change nothing and look applied); negative or non-finite factors; a
  table that does not give exactly the run's years; an earlier history in the output folder.
- After writing, every matrix is read back the way the engine reads it and compared with base
  times factor, and the keys are passed through the engine's own resolver.
- The folder also gets `catchability_schedule.csv` (config lines that REPLACE the single-file
  line: Java keeps the first definition of a duplicated key), `catchability_overrides.json` (the
  keys, for a script) and `catchability_manifest.json` (input hash, periods, factor ranges and
  row sums, so a tenfold factor is seen).

- A series that covers only part of the reference window takes its level from the years it
  has. That is warned about, printed by the script, and kept in the manifest with the rest of
  how the factors were made (reference window, start year, both outside-series rules, the hash of
  the rates file).
- An engine without this change does not fall back to the base matrix on a generated history:
  the keys unset the single file, and the old loader stops on `null` (checked on master,
  2026-12-08).

Matrices can be named by absolute path or relative to the config folder. A config that is copied,
or staged for Java, needs the relative form.

The generator knows nothing about any stock. Which assessment stands for which model species,
the reference years, and the years before a series starts are decisions of the study that uses
it, and they are not made here.

## Not included

- Scheduled discards (`fisheries.discards.file.dis<i>`): Java has them, Python does not.
- Porting the schedule to the C# engine.

## Evidence

`tests/test_fishing_history.py` covers the generator (39 tests; 18 deliberate mutations of it
are each caught), including a history that changes nothing giving the plain EEC run bit for bit.

`tests/test_fisheries_catchability_schedule.py`:

- schedule resolution, including every error case;
- rates switch at the exact step (unit) and the catch stops or starts at the first step of the
  year (2-year EEC runs);
- a switch between two files with the same numbers is bit-identical to the single-file run;
- a schedule of one matrix gives an identical `EngineConfig`;
- with `OSMOSE_JAR` set to the 4.4.1 jar: Java closes the fishery in the same year, closes the
  same steps of the year under `.steps`, and ignores the schedule when the single file is set.

Old code against new code, 3-year runs with the same seed, one record per step
(2026-12-08): `eec_full` and the Baltic gear-fleet model give identical biomass, abundance,
catch and SSB on master and on this branch. On the gear-fleet model a switch between two files
with the same numbers is also identical to master's run, and halving one species' row from model
year 1 leaves every output equal before that year and gives 0.504 of that species' catch on its
first steps with catch.

Years in the schedule are model years: with a run that starts in calendar year Y0, calendar year
Y is model year Y - Y0. Unlike the recruitment gate series, the schedule has no offset key.

The Java source read for the rules is the local `~/osmose-reference/osmose-master`, which
predates 4.4.0. The 4.4.1 jar was checked to carry the same class and key strings, and the three
jar runs above are the test of its behaviour. Not checked on the jar: the `.years` list form and
which matrix Java keeps on an overlap.
