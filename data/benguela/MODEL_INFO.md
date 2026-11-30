### Overview

The Southern Benguela upwelling ecosystem, built (July 2026) from the OSMOSE v4.3 Benguela
configuration `osmose-ben_v4.3_Florance` of the public
[osmose-model/osmose-ben](https://github.com/osmose-model/osmose-ben) repository. It is run
**unfished** and is an **uncalibrated example**: it was built to give a stable, bounded run, not to
match observations.

| | |
|---|---|
| **Domain** | 37.4–28.3 °S × 16.1–24.3 °E (cell centres), 62 × 56 grid (0.15°) |
| **Time step** | 24 per year; default run 15 years |
| **Focal species (10)** | euphausiids, anchovy, sardine, redeye, horse mackerel, mesopelagic fish, silver kob, snoek, shallow-water hake, deep-water hake |
| **Plankton** | 4 groups from a ROMS climatology: small/large phytoplankton, small/large zooplankton |
| **Fisheries** | off |
| **Engines** | Python, C# (Java deliberately blocked) |

### Data and parameter provenance

| Component | Source | Notes |
|---|---|---|
| Grid and mask | upstream `grid-mask.nc`, copied | |
| Growth and biology | upstream v4.3 parameters, carried over by `scripts/build_benguela_config.py` | No literature source cited in the repo |
| Reproduction | upstream seasonality files, copied | |
| Accessibility | upstream `predation-accessibility-25mars2015.csv`, copied | |
| Mortality | upstream additional mortality, 0.10–0.40 /yr | |
| Fishing | upstream defines 9 fisheries; switched off here | Restoring the fleets is a follow-up |
| Plankton forcing | upstream ROMS climatology (4 files, tonnes per cell), merged into one file without interpolation | The ROMS run itself is not documented in the repo |
| Initial population | upstream seeds from a restart file this app cannot read; replaced by analytic seeding from upstream's `osmose-ben_seeding.R` | Seeding window 5 years here, 30 upstream |
| Distribution maps | upstream NetCDF maps (3 stages × 24 steps), converted to CSV presence grids | Orientation checked against the mask |

### Caveats

- Uncalibrated; the mesopelagic group declines over the 15-year horizon.
- Unfished: fishing scenarios need the upstream fleets restored.
- Incoming flux is switched on in the file but no species has a flux file, so it does nothing.

### References

- Upstream configuration: [osmose-model/osmose-ben](https://github.com/osmose-model/osmose-ben)
- Southern Benguela OSMOSE in general (the repo does not say which publication these parameters
  come from): Shin & Cury 2004; Travers-Trolet et al. 2014; Smith et al. 2015; Briton et al. 2019
