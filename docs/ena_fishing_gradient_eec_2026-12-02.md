# ENA indicators along a fishing gradient on eec_full (2026-12-02)

**Question.** Do the network indicators in `osmose/network_indicators.py` respond to fishing the
way Ito et al. (2023, *Ecol. Indic.* 147, 110011, Sect. 3.2, Tables 3–4, OSMOSE EEC column)
report for OSMOSE in the Eastern English Channel?

**Answer.** On the two strategies that could be tested, **11 of 13 pre-registered directions agree**
(per-year indicators, the paper's procedure); 10 of 13 with flows averaged first. This is
*direction agreement* on a scaled-down design, not a replication: the configuration, the F_MSY
derivation and the size of the gradient all differ from the paper (see Limits).

## Design

- Configuration: `data/eec_full` (from GhassenH/OSMOSE_EEC; not documented as the exact
  Travers-Trolet 2019 set-up the paper used). Python engine, 80-year runs, indicators from the
  `predatorPressure` output over model years 51–80.
- **Step 1, F_MSY.** `run_yield_f_sweep` per fished species (12), others at calibrated F;
  F grid 0–1.6 (13 points), 80 years, 3 replicates, 30-year window.
- **Step 2, gradient.** F = λ · F_MSY for the targeted species, λ = 0, 0.2, …, 2.0; 8 seeds per λ,
  the **same seeds at every λ** (paired, so seeds are not independent across λ). Untargeted species
  stay at calibrated F. Strategies as in the paper: HTL (dogfish, whiting, cod), LTL (sardine,
  herring), ALL (every fished species).
- **Pre-registered** before any gradient run (scratch `EXPECTATIONS.md`, reproduced below): the
  expected direction per indicator × strategy, and the rule that a species whose F_MSY is missing
  or comes from a multi-peak yield curve stays at calibrated F.
- **Agreement criterion:** sign of Spearman ρ(λ, indicator) on the replicate means matches the
  paper, AND the same sign holds in at least 2/3 of the individual seeds. Cells the paper calls
  "no clear response", "n.s." or "negligible" are reported but not scored.

### Expected directions (Ito et al. 2023, OSMOSE EEC), λ 0 → 2

| indicator | ALL | HTL | LTL |
|---|---|---|---|
| TSTp | down | down | down |
| AMI | up | up | up |
| H | down | down | not scored |
| OH | down | down | down |
| A/DC | up | up | not scored |
| R/DC | not scored | not scored | down |
| APL | down | not scored | not scored |
| C | down | down | down |

## Step 1: F_MSY

| species | F_MSY | calibrated F | used? |
|---|---|---|---|
| whiting | 0.079 | 0.122 | yes |
| cod | 0.100 | 0.219 | yes |
| plaice | 0.280 | 0.440 | yes |
| horse mackerel | 0.184 | 0.052 | yes |
| red mullet | 0.500 | 0.194 | yes |
| pouting | ≥ 1.02 (grid edge) | 0.106 | yes, underestimated |
| sole | ≥ 0.87 (grid edge) | 0.187 | yes, underestimated |
| dogfish, mackerel, herring, sardine, squids | multi-peak | — | no, calibrated F |

So HTL varies only whiting and cod; **LTL varies nothing**; ALL varies seven species. Cod's and
whiting's F_MSY lie below their calibrated F, consistent with the paper's note that both are
fished beyond F_MSY in OSMOSE EEC.

## Results

| strategy | per year, then mean | flows first |
|---|---|---|
| ALL | **7/7** | 6/7 |
| HTL | **4/6** | 4/6 |
| LTL | not testable | not testable |
| **total** | **11/13** | **10/13** |

Per-year values at λ = 0 → λ = 2 (replicate means) and Spearman ρ:

| indicator | ALL | ρ | HTL | ρ |
|---|---|---|---|---|
| TSTp | 139 400 → 135 300 | −0.84 ✓ | 134 000 → 146 700 | +0.86 ✗ |
| AMI | 1.812 → 1.819 | +0.62 ✓ | 1.809 → 1.807 | +0.05 ✗ |
| H | 4.916 → 4.664 | −0.90 ✓ | 4.923 → 4.640 | −0.99 ✓ |
| OH | 432 100 → 384 300 | −0.99 ✓ | 416 600 → 414 900 | −0.33 ✓ |
| A/DC | 0.369 → 0.391 | +0.90 ✓ | 0.368 → 0.390 | +0.99 ✓ |
| R/DC | 0.347 → 0.310 | −0.90 (n.s.) | 0.355 → 0.304 | −1.00 (n.s.) |
| APL | 2.528 → 2.379 | −0.87 ✓ | 2.574 → 2.307 | −1.00 (n.s.) |
| C | 0.4756 → 0.4753 | −0.56 ✓ | 0.4761 → 0.4747 | −0.95 ✓ |

In every agreeing cell all 8 seeds share the sign, except HTL OH and ALL C (7 of 8).

**The two HTL misses.** TSTp *rises* with fishing in every seed: cutting cod releases dogfish
(8 → 23 kt) and the prey it held down, so more material moves through the web. AMI does not
respond. The paper's headline indicators (A/DC, H) agree strongly in both strategies.

**Biomass.** Cod falls from ~70–75 kt to 12–20 kt at λ = 2, whiting from ~37–41 to 22–28 kt.
Neither collapses, unlike the paper; they decline but persist. Realised F tracks λ · F_MSY
(e.g. cod 0.200 at λ = 2), so the forcing reached the fish.

**LTL.** With no usable F_MSY, LTL runs are identical at every λ (paired seeds, unchanged
parameters): they are bit-identical repeats, so they show the engine is deterministic but say
nothing about noise or about forage-fish fishing.

## Limits

- Effects are small: A/DC moves 0.368 → 0.390 across the whole gradient.
- 5 of 12 F_MSY values unusable (multi-peak); dogfish missing from HTL; pouting and sole F_MSY at
  the grid edge, so they were fished lighter than intended. Testing LTL needs hand-chosen F_MSY for
  herring and sardine, or a finer and longer yield sweep.
- 8 paired seeds, 80-year runs, 30-year window (the paper: 120 years, last 20).
- Flows are eaten biomass from `predatorPressure`, not reconstructed from mortality rates as in
  the paper (the module docstring explains why that reconstruction is invalid here).
- No detritus compartment, so no cycling indicators, as in the paper.

## Reproduce

Scripts in `scripts/ena_gradient/` (outputs go to `$ENA_GRADIENT_DIR`, default
`./ena_gradient_out`; the pre-registration is `EXPECTATIONS.md` there):

```
python scripts/ena_gradient/fmsy.py      # fmsy.json, ~75 min on 20 workers
python scripts/ena_gradient/gradient.py  # gradient.pkl, 264 runs, ~40 min
python scripts/ena_gradient/analyse.py   # scorecard.csv + biomass / realised F tables
```

`analyse.py` scores LTL cells too and prints "x/18"; the LTL cells are artefacts here (nothing
varies), so the reported totals are the 13 ALL + HTL cells.
