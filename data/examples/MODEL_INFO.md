### Overview

A **synthetic** 8-species demonstration set in the Bay of Biscay, created for this app (2026-02-21).
It is not an OSMOSE distribution model or a published study: its plankton file describes itself as
"synthetic ROMS-N2P2Z2D2 LTL forcing … generated for OSMOSE example configuration". Use it for short
runs and engine smoke tests.

| | |
|---|---|
| **Domain** | 43–48 °N × 6–1 °W, 20 × 20 regular grid (~0.25°) |
| **Time step** | 24 per year; default run 50 years; 20 schools per species |
| **Focal species (8)** | anchovy, sardine, sprat, horse mackerel, mackerel, hake, sole, blue whiting |
| **Plankton** | 6 forced groups: small/large phytoplankton, small/large zooplankton, small/large detritus |
| **Fisheries** | constant fishing rate per species (0.25–0.50 /yr) |
| **Engines** | Python, Java, C# |

### Data and parameter provenance

| Component | Source | Notes |
|---|---|---|
| Grid and mask | generated for the demo (`grid/`) | How it was made is not documented |
| Growth, maturity, lifespan | `osm_param-species.csv` | No source cited; comments give only Latin names |
| Reproduction | `reproduction/reprod_*.csv` | No source documented |
| Predation | `osm_param-predation.csv`, `predation/accessibility_matrix.csv` | No source; matrix written transposed (see Caveats) |
| Mortality | additional 0.15–1.2 /yr, starvation max 0.2–0.6 | No source documented |
| Fishing | constant per-species rates | No source documented |
| Plankton forcing | synthetic seasonal climatology, t/km²; daily file averaged to 24 steps and regridded 20×30 → 20×20 in July 2026 | Synthetic by its own metadata |
| Initial population | seeding biomass per species (e.g. anchovy 110 kt, sardine 500 kt) | Seeding lasts 15 years (Java's rule) |
| Movement | random walk, range 1–3 cells; no maps | |
| ICES reference | `reference/ices_snapshots/`: anchovy, sardine, hake, sole (advice 2024) | For checks only, not calibration |

### Caveats

- **Not self-sustaining.** No fish ever reaches maturity (sizes stall at 2–7 cm against maturity at
  9–40 cm), so every egg comes from seeding; total biomass is 0 from year 31.
- The cause is food supply: predation success ~0–0.01 against the 0.57 needed.
- Three authoring defects, none the cause: the accessibility matrix is transposed (fish eat no
  plankton, hake eats nothing), narrow predator–prey size windows, and plankton in t/km² read as
  tonnes per cell (~600 km²).
- Against Java 4.4.1, 7 of 8 species agree; hake biomass runs ~129× Java's.

### References

None: no peer-reviewed OSMOSE model of the Bay of Biscay exists. ICES stock codes for the reference
data: ane.27.8, pil.27.8abd, hke.27.8c9a, sol.27.8ab.
