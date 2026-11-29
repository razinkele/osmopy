### Overview

The November 2026 Baltic model with **real fleet geography and mixed catches**. Nine single-species
fleets fishing every species evenly over its whole range are replaced by three **gear fleets**.
Each fishes where HELCOM/ICES vessel data show that gear works, quarter by quarter, and lands the
species its gear catches together. Everything else (species, food web, forcing, the 1974–2024
hindcast design) is the **Baltic Sea — November 2026** model; compare the two.

| | November 2026 | Spatial mixed fleets (this model) |
|---|---|---|
| **Fleets** | 9, one per species | 3 gears: pelagic trawl, demersal trawl, coastal nets |
| **Where fishing happens** | evenly over each species' whole range | HELCOM effort maps, 4 per fleet (one per quarter) |
| **Seasonality** | flat | trawls from the data (pelagic trawl busiest in Q1, quietest in Q3); coastal nets flat (see Caveats) |
| **Catch mix** | one species per fleet | e.g. herring caught by trawls *and* nets; cod and flounder by trawls *and* nets |
| **Where F is set** | each fleet's base rate | each species' catchability per fleet (base rates are 1.0, so the Fishing page shows 1.0) |
| **Engines** | Python, C# | Python, C# (not Java: oxygen–benthos coupling, and mixed fleets are not staged) |

### The fleets

| Fleet | Species (catchability > 0) | Selectivity (knife-edge age) | Map source |
|---|---|---:|---|
| Pelagic trawl | herring, sprat, stickleback (bycatch) | 1 | HELCOM `Pelagic_trawls` effort, 2016–2021, per quarter |
| Demersal trawl | western cod, eastern cod, flounder | 2 | HELCOM `Bottom_trawls` + `Demersal_seines` + `Longlines`, per quarter |
| Coastal nets | perch, pike-perch, smelt, flounder, both cods, herring | 2 | HELCOM `Nets` + `Traps` effort; where vessel tracking has none, 2007 gillnet + trap catches |

Effort is ICES WGSFD VMS/logbook data (kW·fishing-hours per 0.05° c-square, quarterly), averaged
over 2016–2021 and gridded to the model's cells. Each species' **split between fleets** is fixed
from the 2007 HELCOM gillnet + trap catches against ICES 2007 catch. Realised net share:

| | western cod | eastern cod | herring | flounder |
|---|---:|---:|---:|---:|
| data (2007) | 0.74 | 0.18 | 0.18 | 0.80 |
| model | 0.67 | 0.18 | 0.17 | 0.79 |

How much of each species' habitat its fleets reach: western cod 71% (trawl) / 27% (nets), eastern
cod 32% / 32%, herring 63% / 27%, sprat 71%, flounder 27% / 27%, perch 26%, pike-perch 19%,
smelt 26%, stickleback 62%. The unfished part of each range acts as a refuge.

### Calibration

Each species' catchability row was scaled (its split kept) so that its catch matches its target:
ICES 2020–24 for herring, sprat, flounder and eastern cod; the November model's catch for the
four unassessed coastal species. Western cod was set by its spawning stock, as in November.

| | Target | Model (Python, 5 seeds) | |
|---|---:|---:|---:|
| Herring | 229 kt | 216 kt | 0.95× |
| Sprat | 273 kt | 285 kt | 1.04× |
| Flounder | 9.5 kt | 10.1 kt | 1.06× |
| Eastern cod | 1.57 kt | 1.56 kt | 1.00× |
| Perch | 11.0 kt | 10.9 kt | 0.99× |
| Pike-perch | 208 kt | 200 kt | 0.97× |
| Smelt | 34.0 kt | 34.0 kt | 1.00× |
| Stickleback | 2.1 kt | 2.3 kt | 1.11× |
| **Western cod SSB** | 5.3–9.1 kt (ICES) | **6.9 kt** | in band |

Western cod's catch is 3.3 kt, just above its ICES band (≤ 3.26 kt); its spawning stock was given
priority. Under real maps it collapses only near a total catchability of ~3.4–4.3, against a rate of
~1.05–1.2 under even fishing, because about 29% of its habitat is unfished and acts as a refuge.

### Against ICES, and against November

**Certification** (5 seeds, 50 yr): **4/5** assessed stocks in their biomass envelopes, all 9
species persist. The miss is eastern cod, whose lowest seed reads 59.2 kt against a 60 kt floor
(the other seeds up to 62.4 kt). It is fished slightly harder here to keep its catch on the ICES
target. November certifies 5/5.

**Where the catch is taken**, by ICES stock area. This is the test of the geography itself, which
uniform fishing could not pass:

| Share of catch | Spatial (this model) | November | ICES 2020–24 |
|---|---|---|---|
| Flounder: SD 22–23 / 24–25 / 26+28 / 27,29–32 | 23 / **46** / 17 / **14** % | 17 / 20 / 24 / 39 % | 6 / 75 / 18 / 1 % |
| Herring: SD 20–24 / central / Gulf of Riga / Bothnian | 13 / 62 / 4 / 21 % | 22 / 50 / 7 / 20 % | 5 / 49 / 16 / 30 % |

Flounder's catch moves much closer to where ICES records it (total distance from the ICES shares
110 → 61 points). Herring is about even (37 → 43): better in the western Baltic, worse in the
Gulf of Riga, whose herring trap-net fishery the 2007 data barely covers. Stock areas are
approximate (cells assigned to subdivisions by lat/lon boxes, not the official polygons).

### Caveats

- **Perch** needed a catchability of 6.2: coastal nets reach only 26% of its habitat, and the
  busiest net cells get ~28× the average effort. Its catch is right, but taken intensely from a
  small part of the stock.
- **Coastal catches vs data:** HELCOM's 2007 commercial gillnet + trap catches were perch 6.1 kt,
  pike-perch 2.6 kt and smelt 1.2 kt. The model (like the November model) catches 11, 200 and
  34 kt. These targets are the November model's, not data; the coastal species are not
  ICES-assessed.
- **Coastal nets have no seasonality.** Their map mixes vessel tracking (boats ≥ 12 m) with the
  annual 2007 small-boat catch, which has none. Vessel-tracked net and trap effort alone is strongly
  seasonal (Q1 0.03, Q2 2.61, Q3 0.59, Q4 0.77 of the mean, 2016–2021), but it covers only the
  larger boats. Applying it to every coastal cell is a possible follow-up; it would mean re-solving
  the coastal species and western cod.
- **Dated splits:** the trawl/net splits use 2007 catches; the cod gillnet fishery has shrunk since.
- **Data gaps:** vessel tracking covers vessels ≥ 12 m and has no Russian data. Small coastal boats
  are covered only through the 2007 gillnet layer.
- **SP1 larval overlay** is not re-solved for this model; its rates are frozen to the November
  baseline.
- Absolute biomass counts fish older than 6 months.

### References

- Design: [mixed-fleets spec](https://github.com/razinkele/osmopy/blob/master/docs/superpowers/specs/2026-11-29-baltic-mixed-fleets-design.md)
- HELCOM MADS layers 161 (effort 2016–2021), 146 (gillnet 2007), 149 (traps and pots 2007): data can
  be used freely given the source is cited — [HELCOM Map and Data Service](https://maps.helcom.fi/website/mapservice/)
- ICES WGSFD VMS/logbook data call (effort); ICES SAG assessments for catch targets
- Source code and history: [razinkele/osmopy](https://github.com/razinkele/osmopy)
