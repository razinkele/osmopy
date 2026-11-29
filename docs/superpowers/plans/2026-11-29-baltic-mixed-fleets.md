# Baltic Mixed Fleets Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Baltic model's nine uniform single-species fleets with three gear fleets (pelagic trawl, demersal trawl, coastal nets) on HELCOM quarterly effort maps, and re-calibrate so ICES catches and certification 5/5 hold.

**Architecture:** A data script caches the HELCOM layers and grids them into 12 quarterly maps plus per-fleet seasonality weights. A config builder writes the 3-fleet fishing block and the catchability matrix. A species-scale solver (scaling one species' catchability row, through a temporary catchability CSV) reuses `fleet_rates.solve_rate`. The validator moves to realised F; tools that assume one fleet per species refuse mixed configs.

**Tech Stack:** Python 3.13 (`/opt/micromamba/envs/shiny/bin/python`), httpx, NumPy/pandas/xarray, the Python and C# engines, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-baltic-mixed-fleets-design.md` (incl. "Builder-check resolutions")

## Global Constraints

- Fleets (names exactly): `pelagictrawl` (a50 1), `demersaltrawl` (a50 2), `coastalnets` (a50 2). Java-style names have no `_`/`-` (`fisheries._clean_name`).
- Maps: 3 fleets × 4 quarters = 12; quarter q → steps `6(q-1)…6q-1`; `fisheries.movement.fishery.mapK/.file.mapK/.steps.mapK`.
- Seasonality weight per step in quarter q: `w_q ∝ E_q / N_q`, normalised so 24 weights sum to 1.
- Catchability split frozen after one calibration step; never refitted.
- Targets: herring, cod_east, flounder, sprat → ICES 2020–24 catch ±10% jointly; cod_west → SSB 5.3–9.1 kt (8 Python seeds); perch, pike-perch, smelt, stickleback → their step-1 5-seed catch.
- Cert seeds `42 123 7 999 2024`; certification ≥5/5 assessed, persists 9/9.
- HELCOM base URL `https://maps.helcom.fi/arcgis/rest/services/MADS/Human_Activities/MapServer/<id>/query`; layers 161 (effort 2016–2021), 146 (gillnet 2007), traps/pots (find id by name "Commercial fisheries with traps and pots"). No user details in requests.
- Lands only in `data/baltic/`; `data/baltic_2026_11/` stays frozen.
- One engine job at a time; never fork after loading the CLR.

## Review Focus

1. **A map that fishes land** after the engine's row flip → Task 3 `test_maps_never_fish_land` (read through `_load_spatial_csv`).
2. **A species with no fleet overlapping its habitat** → Task 3 `test_every_species_reachable`.
3. **Seasonality erased by normalisation** → Task 3 `test_season_weights_restore_quarter_effort` (two-quarter toy maps).
4. **A tool reading `fisheries.rate.base` as a species F on a mixed config** → Task 1 `test_validator_uses_realised_f`, Task 2 refusals.
5. **Catchability > 1 rejected somewhere** (reader, validator, C# bundle) → Task 4 `test_catchability_above_one_runs`.

---

### Task 1: Validator on realised F

**Files:** Modify `scripts/validate_baltic_vs_ices_sag.py`; Test `tests/test_baltic_ices_validation.py`
**Interfaces:** Produces `realised_f(yield_df, biomass_df, species) -> float` (trailing-5-yr mean yield ÷ mean biomass).

- [ ] Test `test_validator_uses_realised_f`: synthetic frames (yield 10, biomass 100) → 0.1; and the report's `model_f` for a species is no longer read from `fisheries.rate.base`.
- [ ] Run → FAIL. Implement: the F comparison takes model F from a results directory (new `--results-dir`, or skip the F section with a note when absent). Remove `MODEL_SPECIES_TO_FSH`.
- [ ] Run the file → PASS; commit `refactor(validate): model F is realised (yield/biomass), not a base rate`.

### Task 2: Refuse mixed fleets where unsupported

**Files:** `scripts/calibrate_baltic.py`, `scripts/recalibrate_fleet_rates.py`, `osmose/java_background_staging.py`, `scripts/baltic_stability_certify.py` (`--java`); Test `tests/test_mixed_fleet_refusals.py`
**Interfaces:** Produces `is_mixed_fleet(cfg: Mapping[str,str]) -> bool` in `osmose/engine/fisheries.py` (any species with q>0 in more than one fishery, or any q not in {0,1}).

- [ ] Tests: `is_mixed_fleet` true/false on toy configs; each tool raises `ValueError` naming "mixed fleets" on a mixed config.
- [ ] Implement, run, commit `feat: refuse mixed-fleet configs in single-fleet tools`.
- [ ] Check the Fishing/Fisheries UI pages render a 3-fleet config (headless screenshot as in the Nov-2026 model task); fix only if broken, and record what was seen.

### Task 3: HELCOM maps + seasonality

**Files:** Create `scripts/build_baltic_fleet_maps.py`, `data/baltic/reference/helcom_snapshots/fishing_effort_161.csv.gz`, `…/gillnet_146.csv`, `…/traps_pots.csv`, `data/baltic/fishing/{pelagictrawl,demersaltrawl,coastalnets}_q{1..4}.csv`, `data/baltic/fishing/fleet_seasonality.json`; Test `tests/test_baltic_fleet_maps.py`
**Interfaces:** Produces `grid_effort(points: DataFrame[lat,lon,value], grid) -> NDArray` (centroid-in-cell sum, land = NaN); `season_weights(maps: list[NDArray]) -> NDArray[24]`.

- [ ] Tests (no network): `test_season_weights_restore_quarter_effort`: two toy maps, E1=3E2 with N1≠N2 → realised effort ratio after `normalize_fishing_map` × weights = 3. `test_grid_effort_centroid_assignment`. `test_maps_never_fish_land` and `test_every_species_reachable` on the committed maps via the engine loader.
- [ ] Run → FAIL. Implement fetch (paged, cached; `--offline` uses the cache), gridding, the coastal-nets rule (VMS Nets+Traps, else rescaled 2007 tonnes), mean 2016–2021, weights.
- [ ] Run the script; print per-map max/mean skew into `docs/diagnostics/fleet_map_skew.json`; tests → PASS; commit `data(baltic): HELCOM gear effort maps + seasonality`.

### Task 4: 3-fleet config builder + no-op

**Files:** Create `scripts/build_baltic_mixed_fleets.py`; Modify `data/baltic/baltic_param-fishing.csv`, `data/baltic/fishery-catchability.csv`, `data/baltic/fishery-discards.csv`; Test `tests/test_baltic_mixed_fleets_config.py`
**Interfaces:** Produces `write_fishing_block(path, fleets, maps: dict|None, season: dict|None)`, `write_catchability(path, q: DataFrame[species×fleet])`.

- [ ] Tests: `test_config_is_mixed_and_per_fishery` (built model is not species-reducible); `test_catchability_above_one_runs` (1-yr Python and C# child run with a q of 2.0 succeeds).
- [ ] Step-1 no-op: uniform maps, each species in one fleet, q = its v1.25.0 base rate, rates = 1. Run 5 cert seeds 50 yr Python: every species' catch within ±3% of v1.25.0 except smelt; record all nine as the unassessed targets in `docs/diagnostics/mixed_noop.json`.
- [ ] Commit `feat(baltic): 3 gear fleets (no-op restructure)`.

### Task 5: Species-scale solver

**Files:** Create `osmose/calibration/species_scale.py`; Test `tests/test_species_scale.py`
**Interfaces:** Produces `scaled_catchability(q: DataFrame, species: str, scale: float) -> DataFrame`; `make_species_evaluator(base_cfg, q, species, metric: Callable[[Results], float], engine, seeds, years) -> Callable[[float], float]` (writes a temp catchability CSV, sets `fisheries.catchability.file` to its absolute path).

- [ ] Tests with a fake engine: only that species' row scales; other rows byte-identical; temp file cleaned up.
- [ ] Implement, run, commit.

### Task 6: Calibrate with real maps

**Files:** Modify `data/baltic/baltic_param-fishing.csv`, `data/baltic/fishery-catchability.csv`; Create `scripts/calibrate_mixed_fleets.py`, `docs/diagnostics/mixed_*.json`

- [ ] Apply maps + seasonality (Task 3) to the Task-4 config.
- [ ] Split step: set each species' q split so the realised `yieldByFishery` split on one evaluation matches the data share (spec resolutions); freeze it.
- [ ] Joint solve (C#, 2 seeds): herring, cod_east, flounder, sprat to ICES catch; perch, pike-perch, smelt, stickleback to Task-4 catches; repeat passes until all are within ±10% at once.
- [ ] cod_west: SSB sweep (scale grid), choose as in v1.25.0; Python check on 8 seeds with years 41–50 trends.
- [ ] Python confirm of all catches (5 seeds); commit `feat(baltic): mixed fleets calibrated to ICES 2020-24`.

### Task 7: Certify, SP1b, checks, report

- [ ] `baltic_stability_certify.py` → ≥5/5, persists 9/9; else rule per the spec and record it.
- [ ] `scripts/recalibrate_sp1b.py` → paste `RECAL_RATES`.
- [ ] Full suite + C# suites; re-derive any absolute-biomass fixture with an isolated A/B.
- [ ] Stock-area yield vs ICES per-stock catch (herring 4 stocks, flounder 4 stocks), before vs after.
- [ ] Report `docs/baltic_mixed_fleets_2026-11-29.md`; whole-branch review; PR.
