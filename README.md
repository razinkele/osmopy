# OSMOSE Python

Python orchestration layer, simulation engine, and Shiny web interface for the [OSMOSE](https://osmose-model.org/) marine ecosystem simulator. Ships with a pure-Python engine (within an order of magnitude of Java on 14/14 Eastern English Channel and 7/8 Bay of Biscay species) and a subprocess driver for the original Java engine.

<sub>**Python 3.12** · **NumPy + Numba** · **Shiny for Python** · **3250+ tests** · **ruff clean** · **MIT**</sub>

> 🚀 **New here?** Run and perturb a calibrated Baltic ecosystem in 30 minutes: [Tutorial](docs/tutorials/30-minute-ecosystem.md). Then keep the [Usage Guide](docs/usage-guide.md) handy for scripting runs, reading outputs, comparing, and calibrating.

## Status

As of v1.21 (November 2026). Production runs the app with all three engines.

| Surface | State |
|---|---|
| Engines | Three, one click apart in the UI: **Python** (NumPy + Numba), **C#** (.NET 10 via pythonnet, optional) and **Java** (OSMOSE 4.4.1 JAR by default, 4.3.3 selectable). Same config files, same output files. |
| Python engine | Within 1 order of magnitude of Java 4.4.1 on Eastern English Channel (14/14 species) and Bay of Biscay (7/8; Hake is a pre-existing gap). Covers bioenergetics, genetics, per-fishery fishing, depletable resources, bottom-oxygen coupling and restart files. 2.2× Java's speed on one thread, 4.3× on 14 (EEC, 70 years). |
| C# engine | Runs every shipped config except the bioenergetic and genetic ones (the UI says why when it refuses). Equivalent to the Python engine on Baltic ensembles, including the full output families; 6.4× Java's speed on one thread, 16× on 14. Usable for calibration (`calibrate_baltic.py --engine csharp`). |
| Java engine | Async subprocess runner, the reference implementation. Background-species configs (e.g. Baltic) are staged for the 4.4.1 jar automatically; configs using features Java lacks (Baltic's oxygen coupling) are refused with the reason. |
| Outputs | Java's file layout and names: biomass, abundance, yield and catch (by species, fishery, age, size), mortality by cause, diet (also by stage), trophic level, size and age distributions, spatial maps, restart snapshots; `output.file.prefix` and `output.start.year` honoured. |
| Shiny UI | Domain · Species · Forcing · Fishing · Movement · Genetics · Economic · Run · Results · Fisheries · Spatial Results · Diagnostics · Calibration · Sensitivity · Scenarios · Advanced · Map Viewer · Map Builder. Live movement map during Python runs, edit lock while a run is busy, in-app README and changelog, per-version "what's new", feedback form. |
| Calibration | Differential evolution, CMA-ES and surrogate-DE drivers; pymoo NSGA-II; GP surrogate; SALib Morris/Sobol sensitivity; uncertainty quantification layer. |
| Examples | **Eastern English Channel (14 species), the reference example**: an imported research configuration (GhassenH/OSMOSE_EEC) in which 12 of 14 species hold steady over 70 years. **Baltic Sea** (9 focal species incl. western and eastern cod, 2 background predators, 6 plankton/benthos groups) with ICES cross-validation. Benguela, a bioenergetic variant, and Bay of Biscay for short runs only (it isn't self-sustaining). |
| Tests | About 6,500 (`pytest`), plus 168 C# unit tests and 22 browser-test files in CI. Pyright clean. |
| Config validation | Every key checked at load; unknown keys get `difflib` suggestions under `validation.strict.enabled=warn` and raise under `=error`. Keys the engines know but don't use are reported per run. |

## Contents

- [Quick start](#quick-start)
- [Simulation engines](#simulation-engines)
- [Performance](#performance)
- [Engine parity validation](#engine-parity-validation)
- [Examples](#examples)
  - [Baltic Sea](#baltic-sea)
- [Project layout](#project-layout)
- [Testing and linting](#testing-and-linting)
- [API sketch](#api-sketch)
- [MCP servers and credentials](#mcp-servers-and-credentials)
- [Docker](#docker)
- [Documentation index](#documentation-index)
- [License](#license)

## Quick start

```bash
git clone https://github.com/razinkele/osmopy.git
cd osmopy
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

.venv/bin/shiny run app.py --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. The UI runs without Java — it defaults to the Python engine.

Requirements: **Python 3.12+**. Java 17+ only if you want to use the Java engine backend; the Python engine has no Java dependency.

## Simulation engines

All three engines implement the same `Engine` protocol and produce identical output shapes (biomass, abundance, mortality-by-cause, diet, trophic level, size/age distributions). The UI flips between them with one click.

|  | Python engine | Java engine |
|---|---|---|
| Implementation | Pure Python (NumPy + Numba JIT) | Java subprocess (OSMOSE 4.4.1 JAR default; 4.3.3 selectable) |
| Dependencies | Python packages only | Java 17+ and an OSMOSE JAR |
| Parity | EEC 14/14, Bay of Biscay 7/8 within 1 OoM | Reference implementation |
| Speed | 2.2× faster than Java on one thread, 4.3× on 14 (EEC, 70 years; below) | Production-ready |
| Use case | Production runs, calibration, development | Legacy compatibility, reference |

### Restart files

Since v1.21.0 the Python and C# engines read and write restart files in Java 4.4.1's format, so a file written by any of the three engines (or by R's `initialize_osmose()`) loads in the others.

| Key | Effect |
|---|---|
| `simulation.restart.enabled` | Write snapshots to `restart/<prefix>_snapshot_step<i>.nc.0`. **Absent means true**, as in Java: every run writes one after its last step. Set `false` to turn it off (the Baltic config does). |
| `simulation.restart.recordfrequency.ndt`, `simulation.restart.spinup.nstep` (or `.spinup.nyear`) | Also write a snapshot every N steps once the spin-up is over. |
| `simulation.restart.file` | Start from a snapshot and continue at the step after the one it was taken at. |
| `population.initialization.file` | Start from a given population at step 0. |

A restart re-initialises the run from the school table, as Java does; it is not a bit-exact continuation (the random stream, lagged starvation rates and resource biomass are not saved). Files are validated on loading: paths may not contain `..`, cells must lie inside the grid, and abundances, sizes and ages must be finite and plausible. Genetic configs cannot restart yet.

## Performance

The same model run by each engine: the Eastern English Channel reference config (`data/eec_full`, 14 species, 24 steps per year). Every run is one fresh process that reads the config, simulates and writes the outputs. The third engine in the table is the **C# engine** (`csharp/`, .NET 10): the Python engine's model reimplemented, optional, and offered in the UI wherever it is built.

| Engine | Threads | 5-year run | 70-year run | Speed vs Java (70 years) | Peak memory (70 years) |
|---|---|---|---|---|---|
| Java 4.4.1 | no setting | 7.8 s | 209 s | 1.0× | 588 MB |
| Python | 1 | 5.6 s | 95 s | 2.2× | 571 MB |
| Python | 14 | **3.7 s** | 49 s | 4.3× | 578 MB |
| C# | 1 | 4.8 s | 33 s | 6.4× | 485 MB |
| C# | 14 | 4.3 s | **13 s** | **16×** | 493 MB |

Median of five runs, measured on 2026-11-26 (v1.20.1) on an Intel Core i9-10940X (14 cores) in the production environment: Python 3.13, NumPy 2.4, Numba 0.65, .NET 10.0 and OpenJDK 21. The ranges, the CPU use, the method and its limits are in [`docs/perf/2026-11-26-three-engines-eec_full.md`](https://github.com/razinkele/osmopy/blob/master/docs/perf/2026-11-26-three-engines-eec_full.md) (a full link, so that it also works from the app's About page). Since 2026-11-25 the Python engine is 26% faster on one thread: Numba is pinned below 0.66, whose releases run its compiled kernels about 50% slower (the cause, measured, is in [`docs/perf/2026-11-26-environment-and-collection.md`](https://github.com/razinkele/osmopy/blob/master/docs/perf/2026-11-26-environment-and-collection.md)). Three things to read the table with:

- **A short run is mostly start-up.** Over 5 years the engines are within a factor of about 2 of each other, and on 14 threads the Python engine finishes before the C# engine, which has the .NET runtime to start. The C# engine's advantage is in long runs.
- **The Python engine's first run compiles.** With an empty Numba cache the 5-year run took 92 s instead of 5 s. The compiled code is cached on disk afterwards, and the table is with the cache filled.
- **The outputs are not file-for-file the same.** Python and C# write the identical set of files; the Java engine lays its distributions out differently and writes about twice the bytes. The engines also use different random number generators, so they agree as ensembles, not run by run (next section).

**On the Baltic Sea model** (`data/baltic`, the production config, run as shipped for 15 years), only Python and C# can be compared: the Java engine refuses this config, because its bottom-oxygen coupling of the benthos has no Java counterpart.

| Engine | Threads | 15-year run | Speed vs Python, 1 thread | Peak memory |
|---|---|---|---|---|
| Python | 1 | 64 s | 1.0× | 326 MB |
| Python | 14 | 30 s | 2.2× | 325 MB |
| C# | 1 | 26 s | 2.5× | 256 MB |
| C# | 14 | **7.4 s** | **8.6×** | 258 MB |

Same method and machine, median of five runs on 2026-11-22. Both engines wrote the same 47 files, and each engine's 1-thread and 14-thread runs gave byte-identical files. Record: [`docs/perf/2026-11-22-python-csharp-baltic.md`](https://github.com/razinkele/osmopy/blob/master/docs/perf/2026-11-22-python-csharp-baltic.md).

What makes the Python engine fast:

- Numba JIT mortality loop — full interleaved predation/starvation/fishing compiled to native code
- `prange` parallel cell processing with per-cell deterministic seeding
- Vectorised rate computation and diet aggregation (`np.add.at` per prey-species rollup)
- Pre-allocated diet buffers with capacity-based reuse
- Precomputed species masks; compiled movement (map rejection sampling + random walk)
- Results caching across repeated reads (CSV + NetCDF)

Repeat the comparison (the Java arm needs `java` and the 4.4.1 jar in `osmose-java/`; the C# arm needs `bash scripts/build_csharp_engine.sh` once):

```bash
.venv/bin/python scripts/benchmark_three_engines.py --years 70 --repeats 5
```

`scripts/benchmark_engine.py` times the in-process core of the Python or the C# engine alone, for before-and-after work on one engine. Its numbers are not comparable with the table above.

## Engine parity validation

EEC 1-year biomass parity (Python vs Java, tonnes):

| Species | Python | Java | Ratio |
|---|---|---|---|
| lesserSpottedDogfish | 93 | 78 | 1.18 |
| redMullet | 95 | 121 | 0.79 |
| pouting | 336 738 | 314 956 | 1.07 |
| whiting | 101 094 | 86 767 | 1.17 |
| poorCod | 114 268 | 109 860 | 1.04 |
| cod | 1 441 | 1 466 | 0.98 |
| dragonet | 104 756 | 107 661 | 0.97 |
| sole | 43 117 | 53 184 | 0.81 |
| plaice | 15 040 | 18 483 | 0.81 |
| horseMackerel | 157 119 | 163 585 | 0.96 |
| mackerel | 13 982 | 17 326 | 0.81 |
| herring | 32 752 826 | 30 541 764 | 1.07 |
| sardine | 14 968 | 14 126 | 1.06 |
| squids | 131 280 | 119 896 | 1.09 |

All 14 species within 1 order of magnitude of Java.

Bay of Biscay is now a fully-native OSMOSE 4.4.1 config. The rigorous N=16 cross-engine parity gate finds 6 of 8 species equivalent — Anchovy and Hake show a pre-existing Python-port-vs-Java divergence, present against both the 4.3.3 and 4.4.1 jars. Read those figures with care: the demo is not self-sustaining, and in its accessibility matrix (authored with predators as rows, the transpose of what both engines read) hake can eat nothing at all. Re-run it:

```bash
.venv/bin/python scripts/cross_engine_parity_440.py --config data/examples/osm_all-parameters.csv --engines python,4.4.1
```

See `docs/parity-roadmap.md` for the 7-phase closure history of the final parity gaps.

## Examples

Three ready-to-run configurations ship in-tree.

| Location | Species | Ocean cells (grid) | Notes |
|---|---|---|---|
| `data/eec_full/` | 14 | 460 (45 × 22) | Eastern English Channel. **Reference example** and cross-engine parity benchmark. Over 70 years, 12 of 14 species hold steady; cod and whiting decline toward zero. |
| `data/baltic/` | 8 + 6 LTL | 616 (50 × 40) | Baltic Sea. Calibration sandbox + ICES cross-validation |
| `data/examples/` | 8 | 250 (20 × 20) | Bay of Biscay. Short runs and engine smoke tests only. Not self-sustaining: no fish ever matures, so all species die out once the initial seeding ends (by year 40). |

### Baltic Sea

The Baltic example is the newest and most documented. It covers cod, herring, sprat, flounder, perch, pikeperch, smelt, stickleback plus six CMEMS-forced LTL groups, 50 × 40 cells over 10–30° E × 54–66° N, 24 dt/yr.

**Live movement during a run.** The Run page streams every timestep of a Python-engine simulation onto the map — toggle between an aggregated density **heatmap** and individual **dots** coloured by species. Below is the Baltic ecosystem (8 fish species over the 50 × 40-cell domain) at the end of a 1-year run:

<table>
  <tr>
    <td width="50%" align="center"><img src="screenshots/live-movement-heatmap-baltic.png" alt="Live movement heatmap mode — Baltic Sea" width="100%"><br><sub><b>Heatmap</b> — school density</sub></td>
    <td width="50%" align="center"><img src="screenshots/live-movement-dots-baltic.png" alt="Live movement dots mode — Baltic Sea" width="100%"><br><sub><b>Dots</b> — individual schools by species</sub></td>
  </tr>
</table>

- **Full provenance** — every parameter family, every value source, every DOI: [`docs/baltic_example.md`](docs/baltic_example.md).
- **Validation vs ICES** — F rates and biomass envelopes cross-checked against the 2026 advice cycle: [`docs/baltic_ices_validation_2026-11-06.md`](docs/baltic_ices_validation_2026-11-06.md). Unit-aware (the ICES API mislabels some stocks' SSB units; the validator detects this via Blim magnitude).
- **Refresh workflow** — [`data/baltic/reference/ices_snapshots/README.md`](data/baltic/reference/ices_snapshots/README.md).
- **Calibration driver** — `scripts/calibrate_baltic.py` (phases: larval mortality, adult mortality + F) runs the Python engine directly, no Java needed (`--engine csharp` runs the evaluations on the optional C# engine instead, with `--optimizer de`).
- **Forcing** — `scripts/rebuild_baltic_mask.py` and `mcp_servers/copernicus/server.py` regenerate the mask + LTL NetCDF from CMEMS data.

```bash
.venv/bin/python scripts/validate_baltic_vs_ices_sag.py --report
.venv/bin/python -m pytest tests/test_baltic_ices_validation.py -v
```

## Project layout

```
osmose/                     Core library (usable without Shiny)
  engine/                   Python simulation engine (44 files, ~11.5k LOC)
    simulate.py             Main simulation loop; SimulationContext, frozen StepOutput
    processes/              Growth, predation, mortality, reproduction, movement, fishing
    config.py               Typed parameter extraction
    grid.py                 Spatial grid with NetCDF loading
    resources.py            LTL plankton/resource forcing
    output.py               CSV + NetCDF output writer
    path_resolution.py      Consolidated resolver with traversal protection
  schema/                   Parameter definitions + registry (153 params)
  config/                   Config reader/writer (auto-detected separators; recursive includes)
  calibration/              pymoo NSGA-II + GP surrogate + SALib sensitivity + preflight
  runner.py                 Async Java subprocess manager
  results.py                CSV/NetCDF output reader (xarray)
  scenarios.py              Save/load/compare/fork
ui/                         Shiny web interface
  pages/                    One module per tab
  components/               Reusable widgets (param form)
  theme.py                  shinyswatch superhero theme
mcp_servers/                MCP servers
  copernicus/               CMEMS forcing downloader (env-based credentials)
data/
  eec_full/                 Eastern English Channel reference config (14 species)
  examples/                 Bay of Biscay config (8 species; short runs only, not self-sustaining)
  baltic/                   Baltic Sea calibration sandbox (8 sp + 6 LTL); see docs/baltic_example.md
    reference/              Biomass targets + frozen ICES SAG snapshots
scripts/                    One-shot tools: benchmarks, validators, calibration, mask rebuild
tests/                      2510 tests (schema, config, engine processes, parity, calibration,
                            UI state, MCP hygiene, Baltic ICES cross-validation)
docs/
  baltic_example.md                           Baltic example full provenance
  baltic_ices_validation_2026-11-06.md        ICES cross-validation report (2026 advice)
  parity-roadmap.md                           Engine parity roadmap (7 phases)
  osmose-master-java-fixes.patch              Portable patch for upstream osmose-master
  plans/                                      Historical and active implementation plans
  superpowers/plans/                          Superpowers-skill-generated plans
```

## Testing and linting

```bash
.venv/bin/python -m pytest                   # run all tests (~50 s)
.venv/bin/python -m pytest --cov=osmose      # with coverage
.venv/bin/python -m pytest -v -k test_name   # specific test
.venv/bin/ruff check osmose/ ui/ tests/      # lint
.venv/bin/ruff format osmose/ ui/ tests/     # format
```

2510 tests across schema, config I/O, config-key validation, every engine process, parity regressions, numerical edge cases, type invariants, thread safety, UI state, calibration, scenario management, MCP credential hygiene, and integration scenarios. Pyright passes with zero errors on the `osmose/` and `ui/` trees.

## API sketch

### Engine protocol

```python
from pathlib import Path
from osmose.engine import PythonEngine

# Python engine — no Java needed
engine = PythonEngine()
result = engine.run(config=config_dict, output_dir=Path("output"), seed=42)  # writes CSV/NetCDF
results = engine.run_in_memory(config=config_dict, seed=42)                  # OsmoseResults, no disk

# Java engine — requires an OSMOSE JAR; run() is a coroutine
import asyncio
from osmose.runner import OsmoseRunner
runner = OsmoseRunner(jar_path=Path("osmose-java/osmose.jar"))
result = asyncio.run(runner.run(config_path=Path("config.csv"), output_dir=Path("output")))
```

### Config I/O

```python
from osmose.config.reader import OsmoseConfigReader
from osmose.config.writer import OsmoseConfigWriter

reader = OsmoseConfigReader()
config = reader.read(Path("path/to/osm_all-parameters.csv"))   # -> dict[str, str]

writer = OsmoseConfigWriter()
writer.write(config, Path("path/to/output_dir/"))              # writes the config tree into a directory
```

### Config-key validation

`EngineConfig.from_dict()` checks every key against an allowlist built from the `ParameterRegistry` plus an AST walk of `osmose/engine/config.py`. The allowlist knows all ~390 keys the engine or reader touches, including `{idx}`-patterned families (`species.linf.sp{idx}`, `movement.file.map{idx}`, …). Default is silent; opt in with `validation.strict.enabled`:

| Mode | Behavior on unknowns |
|---|---|
| `off` (default) | Single INFO-level nudge (`"Config has N unknown keys; set validation.strict.enabled=warn for details."`) — zero output on clean configs. |
| `warn` | One WARNING per unknown, with a `difflib` suggestion when the ratio passes 0.85. E.g. `species.liinf.sp0` → `"did you mean 'species.linf.sp{idx}'?"` |
| `error` | Collect **all** unknowns, then raise a single `ValueError` listing them (not fail-fast). |

```python
cfg = reader.read("path/to/osm_all-parameters.csv")
cfg["validation.strict.enabled"] = "warn"  # or "error"
EngineConfig.from_dict(cfg)  # emits per-key warnings
```

### Results reader

```python
from osmose.results import OsmoseResults

# strict=True (default): FileNotFoundError if outputs are missing
results = OsmoseResults(Path("path/to/output/"), prefix="osm")
biomass = results.biomass()             # wide DataFrame: Time + per-species columns
mortality = results.mortality()         # per-species mortality by cause
diet = results.diet_matrix()            # diet composition matrix

# strict=False for partial/speculative loads (calibration, UI)
with OsmoseResults(Path("path/to/output/"), strict=False) as results:
    biomass = results.biomass()
```

Selecting one species is column selection (`biomass()[["Time", "Anchovy"]]`); the
`species=` argument filters the row-label column and returns empty on the standard wide
files. See [`docs/usage-guide.md`](docs/usage-guide.md#2-read-outputs).

### Thread safety and parallel calibration

The Python engine is re-entrant. Per-simulation state is encapsulated in a `SimulationContext` dataclass passed through the call chain — no module-level globals. Safe for `ProcessPoolExecutor`-based calibration runs.

```python
from concurrent.futures import ProcessPoolExecutor

engine = PythonEngine()
with ProcessPoolExecutor(max_workers=8) as pool:
    futures = [pool.submit(engine.run_in_memory, config=cfg, seed=i) for i, cfg in enumerate(configs)]
```

### Calibration

```python
# Drive a calibration (DE / CMA-ES / surrogate-DE) — long-running, writes to data/calibration_history:
#   python scripts/calibrate_baltic.py --optimizer de --phase 12 --maxiter 100

from pathlib import Path
from osmose.calibration import list_runs, load_run, OsmoseCalibrationProblem

runs = list_runs()                                   # list[dict] of finished runs
data = load_run(Path(runs[-1]["path"])) if runs else None
# OsmoseCalibrationProblem(...) is the programmatic entry for a custom problem
# (use_java_engine=True for bit-exact Java). See docs/usage-guide.md §4.
```

## MCP servers and credentials

MCP integrations ship under `mcp_servers/`. The Copernicus Marine server reads credentials from environment variables only — **no hardcoded fallbacks**. Populate `.env` (gitignored) at the repo root:

```bash
cp .env.example .env
$EDITOR .env   # fill in CMEMS_USERNAME / CMEMS_PASSWORD
```

`server.py` auto-loads `.env` via `python-dotenv`. Two enforcement tests guard against regressions:

- `tests/test_copernicus_mcp_env.py` — server source must not contain a hardcoded credential default; `_require_creds()` must raise `RuntimeError` on missing env.
- `tests/test_mcp_config_hygiene.py` — `.mcp.json` must not ship a CMEMS password literal under any server's `env` block.

The ICES data-access MCP server lives out-of-tree at `/home/razinka/ices-mcp-server/` (stdio-based, `uv` runner). Wire it via `.mcp.json` — see the Baltic ICES snapshots README for the refresh workflow.

## Docker

```bash
docker build -t osmose-python .
docker run -p 8000:8000 osmose-python
```

Place `osmose.jar` in `osmose-java/` before building if you need Java-engine support. The Python engine works without it.

## Documentation index

Start here depending on what you want:

| Goal | Doc |
|---|---|
| Rendered docs site (API reference + guides) | [razinkele.github.io/osmopy](https://razinkele.github.io/osmopy/) |
| Learn OSMOSE by running and perturbing a real Baltic ecosystem in 30 min | [`docs/tutorials/30-minute-ecosystem.md`](docs/tutorials/30-minute-ecosystem.md) |
| Script runs, read outputs, compare, and calibrate (Python + CLI) | [`docs/usage-guide.md`](docs/usage-guide.md) |
| Run an existing example | [Quick start](#quick-start) above |
| Understand the Baltic example, its parameters, and their sources | [`docs/baltic_example.md`](docs/baltic_example.md) |
| See where model F and biomass sit vs ICES 2026 advice | [`docs/baltic_ices_validation_2026-11-06.md`](docs/baltic_ices_validation_2026-11-06.md) |
| Refresh ICES snapshots when a new advice year lands | [`data/baltic/reference/ices_snapshots/README.md`](data/baltic/reference/ices_snapshots/README.md) |
| Port progress vs Java (what was fixed, what's next) | [`docs/parity-roadmap.md`](docs/parity-roadmap.md) |
| Per-release change history | [`CHANGELOG.md`](CHANGELOG.md) |
| Build a Java-side fix patch | [`docs/osmose-master-java-fixes.patch`](docs/osmose-master-java-fixes.patch) |
| Implementation plans (historical and active) | [`docs/plans/`](docs/plans/) and [`docs/superpowers/plans/`](docs/superpowers/plans/) |
| Project conventions for contributors (tooling rules, gotchas) | [`CLAUDE.md`](CLAUDE.md) |

## License

[MIT](LICENSE) 
