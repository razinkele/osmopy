### Overview

A two-species toy configuration written for this app's tests and tutorials (2026-03-12).

| | |
|---|---|
| **Domain** | abstract 10 × 10 grid, 44–45 °N × 3–2 °W |
| **Time step** | 12 per year; default run 10 years; 10 schools per species |
| **Species (2)** | anchovy (prey), hake (predator) |
| **Plankton** | none |
| **Fisheries** | off |
| **Engines** | Python, Java, C# |

### Data and parameter provenance

| Component | Source | Notes |
|---|---|---|
| Grid | hand-made abstract grid | |
| Growth, maturity, seeding | same values as anchovy and hake in the Bay of Biscay demo | That demo's values have no documented source |
| Predation | one non-zero accessibility: 0.8 with hake as prey and anchovy as predator (the matrix's rows are prey), all else 0; size ratios anchovy 1.0–3.5, hake 1.5–3.5 | Set for the toy; the 0.8 entry looks inverted from the intended hake-eats-anchovy |
| Mortality | additional 0.80 / 0.25 /yr, starvation max 0.5 / 0.3 | Set for the toy |
| Movement | random walk, range 1–2 cells | |

### Caveats

- **The grid has no sea cells.** The mask stores sea as 0 and land as −99, but the engines (like
  Java) count only cells with mask > 0 as sea, so all 100 cells load as land. No cell-level process
  (predation, starvation, fishing, adult additional mortality) ever runs; only larval mortality and
  ageing do (spatial-dynamics review 2026-11-07, finding S2).
- So **no predation happens**: over a full 5-year run (measured 2026-10-02) eaten biomass and
  predation deaths are zero at every step. Do not use it for anything that depends on feeding.

### References

None: a test fixture.
