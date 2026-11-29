# Baltic real fleet geography + mixed fleets — design

**Date:** 2026-11-29 · **Owner decisions:** approach A (gear-based mixed fleets), "if ICES and HELCOM
data allow" · supersedes the uniform-effort, one-fleet-per-species fishing of v1.25.0

## Intent

Make the Baltic model's fishing look like the real Baltic fishery, in two respects:

- **Geography:** each fleet fishes where its gear actually works, by quarter.
- **Mixed catches:** a fleet catches the species its gear really catches together.

This replaces nine single-species fleets with uniform effort, a structure in which a fleet's
area could not matter (`docs/baltic_ices_check_2026-11-28.md` follow-up). The calibration
achieved in November (catch vs ICES 2020–24, certification 5/5) must survive the change.

## Data (checked 2026-11-29)

| source | content | use |
|---|---|---|
| HELCOM MADS `Human_Activities/161` (ICES WGSFD VMS + logbook) | kW·fishing-hours per c-square (0.05°), quarterly 2016–2021, gear groups Bottom_trawls, Pelagic_trawls, Nets, Longlines, Traps, Demersal_seines, Dredges | trawl effort maps per quarter |
| HELCOM MADS `Human_Activities/146` (commercial gillnet fisheries; metadata 84595281-…) | gillnet **catch in tonnes per ICES rectangle, 2007** (Lithuania 2008), by species (COD, HER, SPR, FLE, FPE perch, FPP pike-perch, SME smelt, …), 393 rectangles | coastal-net map and percid/smelt catch mix (covers <12 m boats VMS misses) |
| HELCOM "Commercial fisheries with traps and pots" (metadata 153a73ec-…) | traps/pots catch in tonnes per ICES rectangle, 2007, by species | coastal-net map (fyke nets/traps) |
| ICES SAG snapshots (in repo) | catch per stock 2020–24 | calibration targets, unchanged |

Known gaps: VMS covers vessels ≥12 m only; no Russian data in VMS; the gillnet and trap layers
are 2007. That is fine for coastal geography and the percid/smelt mix, but dated for cod, whose
gillnet fishery has shrunk since.

## Goals

1. **Three gear fleets** replace the nine. Each has one knife-edge age selectivity, a quarterly
   map and a catchability per species:

   | fleet | species (catchability > 0) | a50 | map |
   |---|---|---:|---|
   | `pelagic_trawl` | herring, sprat, stickleback (bycatch) | 1 | HELCOM 161 `Pelagic_trawls`, per quarter |
   | `demersal_trawl` | cod_west, cod_east, flounder | 2 | HELCOM 161 `Bottom_trawls` + `Demersal_seines` + `Longlines`, per quarter |
   | `coastal_nets` | perch, pike-perch, smelt, flounder, cod_west, cod_east, herring | 2 | HELCOM 146 gillnet catch (annual) ∪ HELCOM 161 `Nets` + `Traps` |

   Stickleback's own fishery is negligible in reality; it becomes pelagic-trawl bycatch (owner
   delegated). Smelt's a50 moves 3 → 2 (one curve per fleet).

2. **What is fixed is the catchability SPLIT** of each species across fleets (the ratio of its
   q's), not its catch split. Once maps differ, the realised catch split follows from the
   ecosystem and is reported from the `yieldByFishery` output. Splits, set once from data and
   documented:
   - percids and smelt 100% nets; sprat and stickleback 100% pelagic trawl;
   - herring: pelagic trawl and nets in the ratio of the 2007 gillnet herring catch (layer 146)
     to ICES herring catch 2007;
   - flounder and the two cod stocks: trawl/nets from the same 2007 ratio, flagged as dated.
   The splits are not fitted.
3. **Calibration:** fleet base rates = 1. Each species' catchability row is scaled by one factor
   per species, keeping its split. That keeps a 1-D solve per stock, reusing
   `osmose/calibration/fleet_rates.py`:
   - herring, cod_east, flounder → catch target (ICES 2020–24), as before;
   - sprat → **owner decision pending** (its ICES-F anchor was a base rate under uniform effort;
     under real maps a base rate is no longer the stock's F);
   - **cod_west → SSB in band (5.3–9.1 kt)** by sweep, as in v1.25.0 (high-F side);
   - perch, pike-perch, smelt, stickleback → their v1.25.0 **catch** (smelt's selectivity age
     changes, so a fixed F would not reproduce it).
4. **Certification ≥ 5/5 assessed** and persists 9/9; SP1b re-solved; full + C# suites green;
   ICES re-check; report.

## Non-goals

- Seasonal closures and MPAs (data identified: HELCOM 57/58; a later scenario feature).
- Fleet economics; effort dynamics. Effort maps are fixed climatologies (2016–2021 mean per
  quarter).
- The frozen `baltic_2026_11` model: unchanged. This lands in the development `baltic` config.

## Anti-goals

- Fitting the catch shares, which would make the "mixed" structure a free parameter.
- Shipping with western cod's SSB outside its band, or any assessed stock losing certification.
- A map that fishes land, or that zeroes a species' whole range by accident. Every species must
  keep ≥1 fleet whose map overlaps its habitat (validated per species).

## Approach details

- **Processing script** `scripts/build_baltic_fleet_maps.py`:
  - pages the HELCOM REST layers and caches raw attributes to
    `data/baltic/reference/helcom_snapshots/` (CSV, attributes only, with retrieval date);
  - assigns c-square centroids to grid cells (`latitude`/`longitude` from `baltic_grid.nc`);
  - sums effort per cell, quarter and gear, means over 2016–2021, masks land, writes
    `data/baltic/fishing/<fleet>_q<1-4>.csv`. Maps are stored in the engine's file orientation:
    the engine flips rows on load (`_load_spatial_csv` → `np.flipud`). A test reads them back
    through the engine loader and checks land is never fished.
- **Config:** `fisheries.movement.fishery.mapK` / `.file.mapK` / `.steps.mapK` give 12 maps
  (3 fleets × 4 quarters; steps 0–5, 6–11, 12–17, 18–23). There is a catchability matrix
  `fishery-catchability.csv` (9 species × 3 fleets) and a zero discards matrix.
- **Seasonality is NOT carried by the maps.** Each map is rescaled to mean 1 over its own fished
  cells (`normalize_fishing_map`), so a quarter's total effort is erased and its weight becomes its
  number of fished cells. The quarterly amount goes into `fisheries.seasonality.fshN` instead,
  with a weight that undoes the normalisation: for quarter q, each of its 6 steps gets
  `w_q ∝ E_q / N_q`, where E_q is the quarter's total gridded effort and N_q its count of fished
  cells, renormalised so the 24 weights sum to 1. This is pinned by a two-quarter toy-map test:
  realised effort per quarter ∝ E_q.
- **Engines:** the config is no longer species-reducible, so both engines take the per-fishery
  path (`osmose/engine/fisheries.py`, C# contract 3). Maps are mean-1 normalised over positive
  cells (#385).
- **Solver:** a species-scale wrapper around `solve_rate`. Evaluation = scale the species'
  catchability row; same lower-root rules; cod_west by SSB sweep, not the solver.

## Order

0. **Inventory** of everything that assumes one fleet per species or reads F from
   `fisheries.rate.base.fshN`, each updated or explicitly retired:
   - `scripts/validate_baltic_vs_ices_sag.py` (species → fsh map, base rate as F; its fence
     `test_no_severe_f_rate_drift`): model F becomes Σ_f rate_f · q_sf;
   - `scripts/recalibrate_fleet_rates.py` (FLEETS), `scripts/fleet_rate_sweep.py`;
   - `scripts/calibrate_baltic.py` (per-fsh keys; refuse mixed-fleet configs with a clear message
     until ported);
   - `data/baltic/reference/stability_sweep.json`;
   - Java background staging `_augment_catchability_discards`;
   - the Fishing and Fisheries UI pages.
   Check that catchability > 1 is accepted by the reader, the validator and the C# bundle.
1. **No-op restructure.** 3 fleets, uniform maps, catchabilities equal to the v1.25.0 per-species
   rates, rates = 1. Catches must reproduce v1.25.0 for every species except smelt (selectivity age
   3 → 2). This proves the per-fishery path is taken on both engines, and it separates structure
   from geography.
2. **Maps** from HELCOM, plus the seasonality weights above. Check the skew of the gridded effort
   (max/mean per map) **before** solving: a heavy tail gives local rates many times the
   catchability and moves western cod's cliff.
3. **Solve** per species, as in goal 3; cod_west last, on SSB, with an 8-seed Python check.
4. Certify, SP1b, suites, ICES re-check, report.

## Risks

- **Western cod.** Its F now comes from two fleets whose effort maps and catchabilities also
  drive flounder and eastern cod; the cliff above F ≈ 1.05 is close. Mitigation: solve cod_west
  last on SSB, then a Python check on 8 seeds as in v1.25.0.
- **Coastal under-coverage.** VMS misses small boats; the gillnet layer fills only gillnets.
- **Maps that miss habitat:** e.g. perch's lagoon cells, if HELCOM nets data are absent there.
  Mitigation: the per-species overlap check, plus a floor (a small effort in each species' habitat
  cells for coastal_nets) only if the check fails, documented.

## Success criteria (non-circular check, reported not gated)

ICES gives catch per herring stock (SD 20–24, 25–29+32, 28 Gulf of Riga, 30–31 Bothnian) and per
flounder stock, while the model has one species for each. Compare the model's spatial yield by
stock area with those catches, before (uniform effort) and after. Unlike everything below, this
tests the geography itself.

## Success criteria

- 3 fleets, 12 quarterly maps, catchability matrix; land never fished; every species reachable.
- Catch within ±10% of ICES target for herring, cod_east, flounder; sprat at its F anchor;
  cod_west SSB in band on 8 Python seeds.
- Certification 5/5 assessed, persists 9/9; full + C# suites green.

## Left to the builder

Paging and caching details, the c-square → cell assignment rule (centroid-in-cell), the
quarter → step mapping (above), and report layout.

## Builder-check resolutions (2026-11-29; implementer's calls unless marked)

- **Sprat target:** owner decision (see Goals §3). Recommended: ICES 2020–24 catch, like herring.
- **coastal_nets map:** use HELCOM 161 `Nets`+`Traps` effort where VMS has data; elsewhere use
  2007 gillnet + traps tonnes (layer 146 + the traps/pots layer), after rescaling each source to
  its own mean over its non-zero cells so the units combine. Seasonality comes from VMS `Nets`
  quarterly totals only; the annual 2007 layers carry none.
- **Catchability splits:** the denominators are ICES 2007 catches from the in-repo SAG snapshots
  (herring: sum of 4 stocks; flounder: sum of 4 stocks; cod: each stock). Traps/pots count as
  nets. The split is calibrated **once**, so that the realised catch split
  (`yieldByFishery`) on the first evaluation with real maps matches the data share. It is then
  frozen and never refitted. This fixes the problem that a catchability split only equals a catch
  split when fleets have equal effort and overlap.
- **Step-1 no-op:** each species sits in exactly one fleet (herring and sprat in pelagic_trawl;
  cod and flounder in demersal_trawl; percids, smelt and stickleback in coastal_nets, stickleback
  keeping a50 1 by sitting in pelagic_trawl). Allowed exceptions: smelt (a50 3 → 2). Mixed splits
  arrive in step 2.
- **Joint convergence:** herring, cod_east and flounder must all be within ±10% of target at the
  same time on the final config (repeat passes until so), then the cod_west SSB sweep. The
  unassessed species' targets are their v1.25.0 catches: 5-seed (cert seeds) trailing-5-yr means
  measured in step 1.
- **F fence** (`test_no_severe_f_rate_drift`): model F becomes **realised** F = yield ÷ biomass
  (≥ cutoff age) per species; western cod's cliff is re-read on that scale.
- **VMS gaps** (no Russian data, vessels <12 m): accepted and documented bias; no infilling. The
  stock-area yield comparison reports it.
- **Java:** the Baltic config already cannot run on Java (oxygen–benthos coupling). The
  certifier's `--java` arm and the background staging refuse mixed-fleet configs with a clear
  message; they are not ported.
