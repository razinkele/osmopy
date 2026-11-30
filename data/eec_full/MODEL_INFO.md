### Overview

The reference example of this app and its cross-engine benchmark: a full 14-species OSMOSE
configuration of the Eastern English Channel. It was imported on 2026-03-12 from the research
configuration published at [GhassenH/OSMOSE_EEC](https://github.com/GhassenH/OSMOSE_EEC). Comments
in its files trace it back to an OSMOSE v3 EEC configuration (the "Osmose 3 Update 2, 2015" key
migration), updated through versions 4.3.1–4.3.3.

| | |
|---|---|
| **Domain** | Eastern English Channel, 49.05–51.15 °N × 1.95 °W–2.45 °E (cell centres), 45 × 22 grid (~0.1°), 460 sea cells |
| **Time step** | 24 per year; default run 70 years |
| **Focal species (14)** | lesser spotted dogfish, red mullet, pouting, whiting, poor cod, cod, dragonet, sole, plaice, horse mackerel, mackerel, herring, sardine, squids |
| **Plankton / benthos** | 10 forced groups: dinoflagellates, diatoms, micro-, meso- and macrozooplankton, 5 benthos size classes |
| **Background species** | one is defined (`eec_param-background.csv`) but its include line is commented out, so it is not used |
| **Fisheries** | 14 fleets with age selectivity and seasonal catch |
| **Engines** | Python, Java 4.4.1, C# |

Over the 70-year run 12 of the 14 species hold steady; cod and whiting decline toward zero.

### Data and parameter provenance

| Component | Source | Notes |
|---|---|---|
| Grid and mask | `eec_grid-mask.nc`, from the imported configuration | How the mask was made is not documented in the repo |
| Growth, length–weight, lifespan, egg size | `eec_param-species.csv`, imported values | Original data sources not documented in the repo |
| Reproduction seasonality | `reproduction/reproduction-seasonality-sp*.csv`, imported | Empirical source not documented in the repo |
| Predation size ratios, ingestion | `eec_param-predation.csv`, imported | Source not documented in the repo |
| Accessibility | `predation-accessibility.csv`, stage-structured (e.g. "cod < 0.4") | Described at import as the calibrated matrix; the calibration itself is not documented here |
| Natural, starvation, larval mortality | `eec_param-additional-mortality.csv`, `-starvation.csv`, `-out-mortality.csv`, imported | Source or calibration not documented in the repo |
| Fishing | `eec_param-fishing.csv`, `fishing/`, `fishery-catchability.csv`, `fishery-discards.csv`: 14 fleets | Data behind the rates not documented in the repo |
| Plankton forcing | `eec_ltlbiomassTons.nc`: one climatological year (24 frames) of biomass for the 10 groups | The model or data that produced it is not documented in the repo |
| Background species | `eec_backgroundspecies_biomass.nc` | Its NetCDF history shows it is a renamed copy of the diatom field, not independent data; inactive |
| Initial population | `eec_param-init-pop.csv` seeding biomasses (e.g. herring 290 kt, cod 9 kt) | Carried over from the v3-era configuration; source not documented |
| Distribution maps | `maps/` (42 maps per species and stage) | Survey sources not documented in the repo |
| ICES reference data | `reference/ices_snapshots/` (advice year 2024; sole and plaice only) | Used for checks only, not as model input |

### Local changes

- 2026-03-12: Java `-update` migration 4.3.0 → 4.3.3 (fishery count, fishing-period key rename).
- 2026-06-30: converted to native OSMOSE 4.4.x keys; checked bit-exact against the 4.3.3 baseline.
- 2026-07-06: ICES reference snapshots added.

### Caveats

- No publication is recorded for this exact configuration; treat its parameters as those of the
  imported research configuration.
- Cod and whiting decline toward zero over 70 years.
- Forcing repeats a single year: no interannual variability.
- Against Java 4.4.1 (16 replicates, 10 years): all 14 species within an order of magnitude, worst
  ratio 1.6×; 66 of 70 cells statistically equivalent.

### References

- Source configuration: [GhassenH/OSMOSE_EEC](https://github.com/GhassenH/OSMOSE_EEC)
- OSMOSE-EEC in general (the repo does not tie this configuration to them): Travers-Trolet et al.
  2019, 2020; Huang et al. 2025 (ICES J. Mar. Sci. 82(9) fsaf153);
  [osmose-model/osmose-eec](https://github.com/osmose-model/osmose-eec)
- Cross-engine check: [java_cross_check_2026-11-11](https://github.com/razinkele/osmopy/blob/master/docs/java_cross_check_2026-11-11.md)
