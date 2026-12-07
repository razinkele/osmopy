# Baltic Sea OSMOSE model — publication scaffold

Working folder for a paper on the Baltic Sea OSMOSE configuration with HELCOM-derived gear
fleets (`baltic_spatial`, the "Spatial mixed fleets" model; its `MODEL_INFO.md` is the model
description). Started 2026-12-07.

Nothing in here is final text. Citations are placeholders (`[REF: …]`) until each one has been
checked with the scientific-validation skill; numbers are placeholders until a figure script
produces them.

**Private data.** The model configuration and the ICES/HELCOM snapshots live in the private
submodule (`data/private`). The scripts skip cleanly without it, and **no model output, figure or
table derived from it is committed** until the authors decide what to publish. Figures are
written under `figures/` locally and kept out of git (see `.gitignore`).

## Working outline

1. **Introduction** — Baltic pressures (fishing, eutrophication/hypoxia, warming); why an
   end-to-end, size-based model with real fleet geography. `[REF: …]`
2. **Model**
   - OSMOSE engine (Python and C#, cross-checked; `docs/baltic_csharp_crosscheck_2026-11-19.md`).
   - Domain: ICES SD 22–32, 616 sea cells; 9 focal species (two cod stocks), background seal and
     cormorant, LTL from CMEMS ERGOM.
   - **Fleets:** three gear fleets from HELCOM/ICES VMS effort 2016–2021, quarterly maps,
     catch split from 2007 HELCOM coastal catch (`MODEL_INFO.md`, "The fleets").
   - Hindcast 1974–2024 after a 20-year spin-up (runs start in 1954, see "Run design"); the
     only year-to-year driver is the eastern-cod reproductive-volume index (plankton and oxygen
     repeat 2024; temperature and salinity are climatologies).
3. **Calibration and certification** — catchabilities fitted to ICES 2020–24 catch; 50-yr,
   multi-seed certification (`scripts/baltic_stability_certify.py`).
4. **Skill against observations** (Figures 1–3, below).
5. **Fleet results** — catch by fleet and quarter, spatial footprint vs effort maps.
6. **Discussion** — what a model without interannual forcing can and cannot claim; next steps
   (bioenergetics, year-resolved forcing).

## Figures

| # | Figure | Script | Status |
|---|---|---|---|
| 1 | **Model skill 2001–2014**: model / observed, period mean, per species: ICES SSB, catch (HELCOM 2007 coastal catch for the unassessed species), literature biomass; log axis, factor-of-2 band (after Akoglu, WGIAB 2026, "Results · Model skill" slide) | `scripts/pub_baltic_skill.py` | drawn (private) |
| 2 | Same for 2020–2024: every point was seen by tuning, so a fit, not skill | `pub_baltic_skill.py --years 2020 2024` | drawn (private) |
| 3 | Eastern cod SSB, model vs the current and the superseded ICES assessments, each relative to its 1994–2003 mean | private `analysis/codeast_traj.py` | drawn (private) |
| 4 | Catch by fleet × quarter, against each fleet's realised effort share (an input), and each species' catch split between fleets against the 2007 net shares (a calibration target) | `scripts/pub_baltic_fleets.py` on runs with `--set output.fisheries.yield.biomass.enabled=true --set output.recordfrequency.ndt=6` | drawn (private) |
| — | Fleet footprint vs HELCOM effort maps; catch share by ICES stock area vs ICES (the one fleet result with observations: `docs/diagnostics/spatial_vs_november.json`, generator not in the repo) | needs spatially resolved catch output | not started |

HELCOM coastal monitoring enters as a presence check of the distribution maps (private
`analysis/helcom_presence.py`), not as a figure: CPUE indices cannot sit on a ratio axis.
Captions are drafted in the private `figures/CAPTIONS.md`.

## Run design

Every figure uses the 1954-start design: 20 seeds × 71 years, model year 0 = 1954, with the
reproductive-volume series extended back to 1954 at a gate-open value (private
`inputs/rv_1954_2020.csv`, built by `inputs/make_rv_1954.py`). Starting 20 years early is meant to put
1974–2024 after the build-up from an empty stock; whether it does, and whether the 2020–24
calibration depends on the start year, is checked against a 1974-start ensemble (private
`analysis/control_1954.py`; results in the private findings).

```
PYTHONPATH=. python scripts/pub_baltic_runs.py --model baltic_spatial --seeds $(seq 1 20) \
    --years 71 --start-year 1954 \
    --set reproduction.rv.gate.series.file=<absolute path to rv_1954_2020.csv> \
    --out ~/osmopy_pub_runs/baltic_spatial_1954
PYTHONPATH=. python scripts/pub_baltic_skill.py --runs ~/osmopy_pub_runs/baltic_spatial_1954/seed* \
    --years 2001 2014 --out docs/publication/baltic_osmose/figures/skill_2001_2014.png
```

## Observations: what each source can support

| Source | What it holds | In repo | Usable for |
|---|---|---|---|
| ICES SAG, 2025–26 assessments (`data/baltic_spatial/reference/ices_snapshots/`; identical to `data/baltic/reference/`) | Per stock: SSB, F, recruitment, catches/landings | yes (private) | **Catch** in tonnes for cod W/E, herring (4 stocks), sprat, flounder (4 stocks). **SSB in tonnes only for western cod, sprat and three minor herring stocks**: eastern cod, central herring and all flounder stocks report SSB as a relative **index** in these vintages. Eastern cod and central herring are filled from their last tonnes assessments (2023, 2022; `tonnes_vintages/`); flounder gets no biomass point. |
| ICES WGSAM SMS 2025 | Cod predation mortality (M2) on herring and sprat | yes (private) | Predation check (already in the output validator) |
| HELCOM HOLAS-3 integrated fish status (layers 434, 417) | 0–1 status ratios (BQR/EQR) per SD or sub-basin, DEM/PEL buckets | yes (private) | Status only; the whole domain is sub-GES, so it does not discriminate (`docs/baltic_holas3_diagnostic_2026-06-04.md`) |
| HELCOM coastal fish monitoring (MADS Biodiversity layer 189) | Gillnet/fyke CPUE per site and year: perch 1980–2024, flounder 1989–2024, pike-perch 1998–2024, pike, whitefish, eelpout; functional groups (piscivores, cyprinids, mesopredators) | yes (private; `helcom_snapshots/coastal_fish_monitoring.json`, `scripts/_pull_helcom_coastal_monitoring.py`) | **Relative** abundance of the coastal species ICES does not assess; spatial pattern by sub-basin and trend. Not tonnes. |
| HELCOM key coastal species HOLAS-3 (layer 418) | Same indicator, 2016–2020 only, perch and flounder | no | Subset of layer 189 |
| Faithfull et al. 2026, ICES JMS, doi:10.1093/icesjms/fsag112 (`docs/`, untracked) | Trophic-guild trends in seven sub-basins, 26–46 years | — | Possible guild-level comparison; purpose to confirm with the authors |

### ICES stocks against the model domain (SD 22–32)

| Model species | ICES stock | Area | Inside the domain? | SSB unit (2025–26 snapshot) |
|---|---|---|---|---|
| Western cod | cod.27.22-24 | SD 22–24 | yes | tonnes |
| Eastern cod | cod.27.24-32 | SD 24–32 | yes | index |
| Herring | her.27.25-2932 | SD 25–29 and 32, not the Gulf of Riga | yes | index |
| | her.27.28 | Gulf of Riga (SD 28.1) | yes | tonnes |
| | her.27.3031 | Bothnian Sea and Bay (SD 30–31) | yes | tonnes |
| | her.27.20-24 | SD 20–24 (western Baltic spring spawners) | **partly**: SD 20–21 (Skagerrak, Kattegat) are outside, and the stock feeds in the North Sea | tonnes |
| Sprat | spr.27.22-32 | SD 22–32 | yes | tonnes |
| Flounder | fle.27.2223, bzq.27.2425, bzq.27.2628, bwp.27.2729-32 | SD 22–32 | yes | index |

The herring catch therefore includes catches of western Baltic spring spawners taken outside
the model domain; quote the herring catch ratio with that caveat, or drop `her.27.20-24`.

## Like-with-like rules (CLAUDE.md, Gotchas)

- ICES SSB ↔ model **SSB output**, never `biomass()` (which drops fish under 0.5 yr).
- ICES catches ↔ model **yield** output (annual biomass fished).
- Mortality-rate outputs are per-step sums: never `exp(-rate)` as survival.
- Calendar years come from the run manifest's `start_year` (1954 in the run design), never from
  a fixed offset. Seeding has no `population.seeding.year.max`, so it is *allowed* for the
  longest lifespan of any species (20 yr), but it acts only while a species has no spawners
  (SSB exactly 0). The real transient is the build-up from an empty stock, which differs by
  species; which years each species can be compared from is measured per species (private
  findings), not assumed.

## Findings

Model results come from the private configuration, so they live in the private data repository
(`data/private`, `publication/baltic_spatial/`: `findings.md`, `figures/`, `analysis/`) until the
authors decide what to publish. Figures drawn here locally go to `figures/`, which git ignores.

## Decisions needed

1. **Window** — *default (2026-12-07):* 2001–2014 as in the Black Sea talk, plus 2020–2024 as a
   fit check. With no year-to-year forcing except the cod reproductive-volume index, a year-by-
   year skill plot would claim tracking the model cannot do, so Figure 1 compares period means.
2. **Biomass for index-only stocks** — *resolved (default, 2026-12-07):* the last ICES
   assessments with SSB in tonnes are used: eastern cod from 2023 (Blim 108,942 t), central
   herring from 2022 (Blim 330,000 t), pulled by `scripts/_pull_ices_tonnes_vintages.py` into
   `ices_snapshots/tonnes_vintages/`. These are **superseded** views, not rescales of the current
   index: the tonnes/index ratio drifts from year to year (cod CV 0.27, herring CV 0.19), so the
   later assessments revised each stock's history. The figure note says so. Flounder stays
   catch-only (no tonnes assessment found).
3. **HELCOM coastal fish** — *a ratio is impossible and a spatial ranking is weak:*
   - CPUE indices are gear- and season-specific. The largest comparable set (Nordic survey net,
     summer) covers 13 assessment units for perch, 8 for flounder and 5 for pike-perch, mostly
     Swedish and Finnish waters.
   - Fish move within prescribed, hand-drawn distribution maps (`movement.distribution.method`
     = maps), so a sub-basin ranking would largely test those input maps, not the model
     (measured in the private findings).
   - So HELCOM monitoring can support a **presence check of the input maps**, and a
     **descriptive** comparison, not a skill score. Data: `scripts/_pull_helcom_coastal_monitoring.py`.
4. **Eastern cod** is the one species with a year-to-year driver, so it is the one place a
   normalised trajectory against the ICES SSB series means something. The reproductive-volume
   index was built to represent the recruitment failure, so agreement there is partly prescribed.
5. **Coastal species catch** — the only observed values are HELCOM's 2007 commercial gillnet and
   trap catches (perch 6.1 kt, pike-perch 2.6 kt, smelt 1.2 kt; commercial only, so a lower
   bound), drawn as squares in the catch panel. The pike-perch and smelt overshoot is already
   tracked (issue #427; `docs/baltic_percid_target_rederivation_2026-08-06.md`).
