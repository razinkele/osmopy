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

- **No predation happens in practice**: over a full 5-year run (measured 2026-10-02) eaten biomass
  and predation deaths are zero at every step, so all deaths are natural or ageing. There is no
  plankton, and the only accessible pair (anchovy eating hake) never meets in a usable size window.
  Do not use it for anything that depends on feeding.

### References

None: a test fixture.
