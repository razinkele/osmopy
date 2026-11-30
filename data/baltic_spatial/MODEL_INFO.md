### Overview

The November 2026 Baltic model with **real fleet geography and mixed catches**. Nine single-species
fleets fishing every species evenly over its whole range are replaced by three **gear fleets**.
Each fishes where HELCOM/ICES vessel data and coastal catch records show that gear works, quarter by
quarter, and lands the species its gear catches together. Everything else (species, food web,
forcing, the 1974–2024 hindcast design) is the **Baltic Sea — November 2026** model; compare the
two.

| | November 2026 | Spatial mixed fleets (this model) |
|---|---|---|
| **Fleets** | 9, one per species | 3 gears: pelagic trawl, demersal trawl, coastal nets |
| **Where fishing happens** | evenly over each species' whole range | HELCOM effort maps, 4 per fleet (one per quarter) |
| **Seasonality** | flat | from the data: pelagic trawl busiest in Q1, quietest in Q3; coastal nets peak in Q2 |
| **Catch mix** | one species per fleet | e.g. herring caught by trawls *and* nets; cod and flounder by trawls *and* nets |
| **Where F is set** | each fleet's base rate | each species' catchability per fleet (base rates are 1.0, so the Fishing page shows 1.0) |
| **Engines** | Python, C# | Python, C# (not Java: oxygen–benthos coupling, and mixed fleets are not staged) |

### The fleets

| Fleet | Species (catchability > 0) | Selectivity (knife-edge age) | Map source |
|---|---|---:|---|
| Pelagic trawl | herring, sprat, stickleback (bycatch) | 1 | HELCOM VMS `Pelagic_trawls` effort 2016–2021, per quarter |
| Demersal trawl | western cod, eastern cod, flounder | 2 | HELCOM VMS `Bottom_trawls` + `Demersal_seines` + `Longlines`, per quarter |
| Coastal nets | perch, pike-perch, smelt, flounder, both cods, herring | 2 | HELCOM VMS `Nets` + `Traps`; elsewhere 2007 gillnet + trap catch spread over each ICES rectangle's sea cells |

**Effort data.** ICES WGSFD VMS/logbook effort (kW·fishing-hours per 0.05° c-square, quarterly),
averaged over 2016–2021 and gridded to the model's cells. HELCOM gives an exact value only for some
records; the rest carry an effort class, and those use the class midpoint scaled by that class's
observed exact/midpoint ratio (exact records average ~0.6–0.75 of their class midpoint). Seasonality per fleet:

| Quarter effort / mean | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| Pelagic trawl | 1.50 | 1.00 | 0.47 | 1.03 |
| Demersal trawl | 1.16 | 1.08 | 0.82 | 0.95 |
| Coastal nets (VMS nets + traps) | 0.63 | 1.61 | 0.82 | 0.94 |

Each species' **split between fleets** is fixed from the 2007 HELCOM gillnet + trap catch against
ICES 2007 catch, calibrated once so the realised split matches:

| Net share of catch | western cod | eastern cod | herring | flounder |
|---|---:|---:|---:|---:|
| data (2007) | 0.74 | 0.18 | 0.18 | 0.80 |
| model | 0.74 | 0.18 | 0.16 | 0.80 |

**Reach** (share of each species' habitat its fleets fish in some quarter): coastal nets 91–100%
for every species they catch; demersal trawl western cod 82%, eastern cod 60%, flounder 46%;
pelagic trawl herring 79%, sprat 85%, stickleback 78%.

### Calibration

Each species' catchability row was scaled (its split kept) so its catch matches its target: ICES
2020–24 for herring, sprat, flounder and eastern cod; the November model's catch for the four
unassessed coastal species (the v1.25.0 November catches). Western cod was set by its spawning stock, as in November.

| | Target | Model (Python, 5 seeds) | |
|---|---:|---:|---:|
| Herring | 229 kt | 211 kt | 0.92× |
| Sprat | 273 kt | 255 kt | 0.93× |
| Flounder | 9.5 kt | 8.9 kt | 0.93× |
| Eastern cod | 1.57 kt | 1.60 kt | 1.02× |
| Perch | 11.0 kt | 10.5 kt | 0.95× |
| Pike-perch | 208 kt | 192 kt | 0.93× |
| Smelt | 34.0 kt | 35.8 kt | 1.05× |
| Stickleback | 2.1 kt | 2.0 kt | 0.95× |
| **Western cod SSB** | 5.3–9.1 kt (ICES) | **7.89 kt** (8 seeds, 7.44–8.10) | in band |

Western cod's catch is 3.23 kt, inside its ICES band (≤ 3.26 kt). Its collapse threshold is **sharp**: in a
C# sweep (2 seeds), SSB was 6.7 kt at a total catchability of ~0.68, 2.1 kt at ~0.85 and gone by
~1.06. Coastal nets and trawls together reach almost all of its habitat, leaving no refuge. The
chosen setting (~0.60) keeps one step of margin: one step up (~0.68), SSB is still 6.4–7.3 kt on
all 8 Python seeds.

### Against ICES, and against November

**Certification** (5 seeds, 50 yr): **3/5** assessed stocks in their biomass envelopes, all 9
species persist. Herring, sprat and flounder pass. The two misses sit within a few percent of an
edge:
- **Western cod:** biomass 9.1–10.1 kt against a 9.1 kt ceiling. The certifier compares biomass
  (fish ≥ 0.5 yr, immature included) with an SSB range; its spawning stock, 7.9 kt, is inside the
  ICES band.
- **Eastern cod:** 59.5–60.8 kt against a 60 kt floor.

November certifies 5/5. Among the indicative species, perch and stickleback are inside their
envelopes; pike-perch and smelt sit far above theirs (issue #427).

**Where the catch is taken**, by ICES stock area. This tests the geography itself, which uniform
fishing could not pass:

| Share of catch | Spatial (this model) | November | ICES 2020–24 |
|---|---|---|---|
| Flounder: SD 22–23 / 24–25 / 26+28 / 27,29–32 | 22 / **42** / 22 / **14** % | 17 / 20 / 24 / 39 % | 6 / 75 / 18 / 1 % |
| Herring: SD 20–24 / central / Gulf of Riga / Bothnian | 12 / 60 / **10** / 18 % | 22 / 50 / 7 / 20 % | 5 / 49 / 16 / 30 % |

Total distance from the ICES shares: flounder **110 → 66** points, herring **37 → 36**. Stock areas
are approximate (cells assigned to subdivisions by lat/lon boxes, not the official polygons).

### Caveats

- **Coastal coverage is partly a data artefact.** In the 2007 HELCOM layers, Lithuanian coastal and
  all Russian catches were reported per subdivision and divided equally among its rectangles. That
  is why coastal nets reach nearly every rectangle.
- **Coastal catches vs data:** HELCOM's 2007 commercial gillnet + trap catches were perch 6.1 kt,
  pike-perch 2.6 kt and smelt 1.2 kt (commercial only, no recreational). The model catches 10, 192
  and 36 kt. These targets are the November model's, not data; the biomass of pike-perch and smelt
  is far above literature (issue #427).
- **Dated splits:** the trawl/net splits use 2007 catches; the cod gillnet fishery has shrunk since.
- **Data gaps:** vessel tracking covers vessels ≥ 12 m and has no Russian data.
- **SP1 larval overlay** is not re-solved for this model; its rates are frozen to the November
  baseline.
- Absolute biomass counts fish older than 6 months.

### References

- Design: [mixed-fleets spec](https://github.com/razinkele/osmopy/blob/master/docs/superpowers/specs/2026-11-29-baltic-mixed-fleets-design.md)
- HELCOM MADS layers 161 (effort 2016–2021), 146 (gillnet 2007), 149 (traps and pots 2007): data can
  be used freely given the source is cited — [HELCOM Map and Data Service](https://maps.helcom.fi/website/mapservice/)
- ICES WGSFD VMS/logbook data call (effort); ICES SAG assessments for catch targets
- Source code and history: [razinkele/osmopy](https://github.com/razinkele/osmopy)
