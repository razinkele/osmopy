### Overview

A frozen snapshot of the OSMOSE Baltic Sea configuration as calibrated against ICES assessments in
November 2026 (osmopy v1.25.0 + #421/#422). Unlike the development **Baltic Sea** entry, this model
will not change: its numbers are the ones certified and reported below.

| | |
|---|---|
| **Domain** | Baltic Sea, ICES subdivisions 22–32, 10–30 °E × 54–66 °N, 50 × 40 grid (616 sea cells) |
| **Time step** | 24 per year; default run 50 years = a **1974–2024 hindcast** |
| **Focal species (9)** | western cod (SD 22–24), eastern cod (SD 24–32), herring, sprat, flounder, perch, pike-perch, smelt, three-spined stickleback |
| **Background predators** | grey seal, great cormorant (prescribed biomass) |
| **Plankton / benthos** | 6 lower-trophic groups (forcing); benthos carrying capacity scaled by bottom oxygen |
| **Fisheries** | 9 fleets, one per species; uniform effort over each species' range |
| **Engines** | Python (reference) and C# (faster; no map outputs). Not Java: its oxygen–benthos coupling has no Java equivalent |

### What makes it a hindcast

Eastern cod recruitment is gated by the observed **reproductive volume** of its deep-basin spawning
grounds, 1974–2020 (`reference/baltic_cod_reproductive_volume.csv`). Model year 0 is 1974; after
2020 the gate holds the 2020 value (no major Baltic inflows since). So model years 46–50 correspond
to **2020–2024**, the window the ICES comparison uses. Eastern cod declines over the run as its
spawning habitat shrank in reality.

### November 2026 calibration

All targets were moved to the **2020–2024** ICES window. Then:

| Change | From → to | Basis |
|---|---|---|
| Western cod fishing rate | 0.039 → **0.85** /yr | ICES F ≈ 0.9; the stock's ICES state lies on the high-F side |
| Eastern cod fishing rate | 0.010 → **0.0315** /yr | solved to ICES 2020–24 catch |
| Herring fishing rate | 0.380 → **0.121** /yr | solved to ICES 2020–24 catch (4 stocks summed) |
| Flounder fishing rate | 1.37 → **0.15** /yr | ICES has flounder lightly fished (F/Fmsy 0.1–0.45, B/Bmsy 1.0–1.7) |
| Flounder natural mortality | 0.006 → **0.3** /yr | lets the stock sit at that lightly-fished state inside its biomass range |
| Sprat fishing rate | 0.369 (kept) | anchored to ICES F |
| Cod larval mortality (SP1b overlay) | re-solved | keeps the larval-pathway overlay mean-neutral |

### Against ICES (2020–2024)

Spawning-stock biomass (validator; 3 seeds, last 5 of 50 years):

| Stock | Model | ICES | |
|---|---:|---:|---|
| Western cod (cod.27.22-24) | 6.7–7.2 kt | 5.3–9.1 kt (mean 6.7) | ✓ 0.97–1.04× |
| Sprat (spr.27.22-32) | ~0.80 Mt | 0.63–1.12 Mt | ✓ 0.95× |
| Eastern cod (cod.27.24-32) | 60–63 kt | ~70 kt anchor* | ✓ in envelope 60–85 kt |
| Herring (4 stocks) | ~1.9 Mt | partial** | — |

Catch (5 seeds):

| Fleet | Model | ICES 2020–24 target [band] |
|---|---:|---:|
| Western cod | 2.9 kt | 1.43 kt [0.12–3.26] |
| Eastern cod | 1.52 kt | 1.57 kt [0.92–2.65] |
| Herring | 212 kt | 229 kt [167–298] |
| Sprat | 294 kt | 273 kt [243–304] |
| Flounder | 9.8 kt | 9.5 kt [5.6–13.4] |

**Certification** (5 seeds, 50 years): all five ICES-assessed stocks persist and sit inside their
biomass envelopes, **5/5**. All 9 focal species persist.

\* ICES now publishes eastern cod SSB only as a relative index. The 70 kt anchor is the
2018–22 absolute estimate; the index has been flat since 2018 (2018–22 mean 15.2, 2020–24 15.4),
so it still applies. \*\* The central Baltic herring stock is index-only, so the ICES total is only
partly known.

### Caveats

- **Western cod is fragile.** A rise of 0.1 in its fishing rate takes its SSB below the ICES range,
  and collapse begins near 1.05. Scenarios that add cod mortality (more seals or cormorants) can
  collapse it. Its catch is about 2× the ICES mean (inside the band).
- **Flounder natural mortality (0.3 /yr) has no Baltic source.** Total adult natural mortality comes
  to about 0.48 /yr (additional + predation + starvation), above the ~0.2 /yr usual for flatfish. It
  reconciles the ICES catch with a rough 20–100 kt biomass range.
- **Eastern cod beyond 2024.** Holding 2020 conditions, the stock keeps falling for ~25 years to an
  equilibrium near 33 kt, about half the ICES level. The real stock has been flat since 2018.
  Treat runs longer than 50 years as projections, not as the calibrated state.
- **Coastal species** (perch, pike-perch, smelt, stickleback) are not ICES-assessed. Their targets
  are literature estimates, and the coarse grid under-resolves lagoons and estuaries.
- **Fishing is not spatially resolved.** Each fleet fishes its species' whole range with flat
  seasonality. Catch locations follow the fish, not real fleet grounds.
- Absolute biomass outputs count fish older than 6 months (`output.cutoff.age` 0.5 yr).

### References

- Calibration reports: [ICES check (28 Nov)](https://github.com/razinkele/osmopy/blob/master/docs/baltic_ices_check_2026-11-28.md),
  [fleet-rate recalibration (28 Nov)](https://github.com/razinkele/osmopy/blob/master/docs/baltic_fleet_rate_recal_2026-11-28.md),
  [western cod and flounder (29 Nov)](https://github.com/razinkele/osmopy/blob/master/docs/baltic_cod_west_flounder_2026-11-29.md)
- ICES stock assessments (SAG): cod.27.22-24, cod.27.24-32, her.27.20-24, her.27.25-2932,
  her.27.28, her.27.3031, spr.27.22-32, fle.27.2223, bzq.27.2425, bzq.27.2628, bwp.27.2729-32 —
  [ICES Stock Assessment Graphs](https://standardgraphs.ices.dk/)
- WGSAM SMS 2025 (cod predation mortality on herring and sprat)
- Source code and history: [razinkele/osmopy](https://github.com/razinkele/osmopy)
