### Overview

A small, quick-running demonstration configuration for the English Channel, written by hand in this
repo (2026-03-12). It is **not** derived from the full Eastern English Channel model: its species,
values, grid and movement are all independent, so results from the two are not comparable.

| | |
|---|---|
| **Domain** | 49.0–51.5 °N × 2.0 °W–2.5 °E, 15 × 12 regular grid |
| **Time step** | 24 per year; default run 30 years; 20 schools per species |
| **Species (6)** | herring, sprat, whiting, sole, plaice, cod (3 pelagic + 3 demersal) |
| **Plankton** | none: the food web is fish eating fish only |
| **Fisheries** | constant fishing rate per species |
| **Engines** | Python, Java, C# |

### Data and parameter provenance

| Component | Source | Notes |
|---|---|---|
| Grid and mask | `grid/eec_grid.nc`, `grid/eec_mask.csv`: hand-specified bounding box | Mask origin not documented |
| Growth and biology | `osm_param-species.csv`: round illustrative values (e.g. L∞ herring 30, cod 120 cm) | No source documented; differs from the full EEC (herring 29.2, cod 103.9 cm) |
| Reproduction | `reproduction/reprod_*.csv` | No source documented |
| Predation | `osm_param-predation.csv`, simple 6 × 6 accessibility matrix | No source documented |
| Mortality | additional 0.15–1.0 /yr, starvation max 0.2–0.6, no larval mortality | No source documented |
| Fishing | constant rates 0.20–0.40 /yr | No source documented |
| Movement | random walk, range 1–3 cells; no habitat maps | |

### Caveats

- **The grid has no sea cells.** The mask stores sea as 0 and land as −99, but the engines (like
  Java) count only cells with mask > 0 as sea, so all 180 cells load as land. No cell-level process
  (predation, starvation, fishing, adult additional mortality) ever runs; only larval mortality and
  ageing do (spatial-dynamics review 2026-11-07, finding S2).
- Illustrative only: not calibrated, not published, and no parameter has a documented source.
- Use the full Eastern English Channel model for any ecological question.

### References

None: the configuration was written for this app.
