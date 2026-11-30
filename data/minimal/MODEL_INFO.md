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
| Predation | hake → anchovy accessibility 0.8, all else 0; size ratios 1.0–3.5 | Set for the toy |
| Mortality | additional 0.80 / 0.25 /yr, starvation max 0.5 / 0.3 | Set for the toy |
| Movement | random walk, range 1–2 cells | |

### Caveats

- **No predation ever happens**: without plankton, and with the two species never overlapping in
  the predator–prey size window, all deaths are natural or ageing. Do not use it for anything that
  depends on feeding.

### References

None: a test fixture.
