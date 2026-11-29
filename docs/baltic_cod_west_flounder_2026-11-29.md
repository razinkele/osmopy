# Baltic western cod + flounder to their ICES states — 2026-11-29

Spec: `docs/superpowers/specs/2026-11-29-baltic-cod-west-flounder-design.md` · follows
`docs/baltic_fleet_rate_recal_2026-11-28.md` (v1.24.0)

## Summary

| change | from → to | why |
|---|---|---|
| fsh0 western cod rate | 0.182 → **0.85** | ICES F ≈ 0.9; SSB now 6.7–7.2 kt vs ICES 6.7 kt |
| flounder additional M (`mortality.additional.rate.sp3`) | 0.006 → **0.3** /yr | almost no natural death made heavy fishing the only brake |
| fsh3 flounder rate | 1.368 → **0.15** | ICES has flounder lightly fished (F/Fmsy 0.1–0.45, B/Bmsy 1.0–1.7) |
| fsh8 eastern cod rate | 0.044 → **0.0315** | re-solved to ICES catch once its floor stopped binding |
| certifier tiering | cod_east assessed → **indicative** (explicit override) | its target is the 2018–22 exception, and a 50-yr run scores its decline (below) |

**Result:** certification **assessed 4/4** (before 3/4 under the same tiering); all 9 species
persist; legacy figure 7/9. Western cod is inside the ICES SSB envelope for the first time
(0.97–1.04×; it was 2.0–2.4×).

## Diagnostics that decided it (`docs/diagnostics/`)

**Western cod sits at its ICES state on the high-F side** (`sweep_fsh0.json`,
`sweep_fsh0_newflounder.json`). The v1.24.0 solver searched only the lower-F root, but ICES's
western cod is fished at F 0.9 against Fmsy 0.26. On the final flounder base:

| fsh0 | SSB (C#, 2 seeds) | catch |
|---:|---|---:|
| 0.75 | 7.7, 8.1 kt | 3.2 kt |
| **0.85** | **6.8, 7.0 kt** | 3.0 kt |
| 0.90 | 6.0, 5.9 kt | 2.7 kt |
| 0.95 | 4.7, 4.4 kt | 2.1 kt |
| 1.05 | 2.1, 1.7 kt | 0.9 kt — the cliff |

0.85 was chosen over 0.9, the spec's "highest rate in band". 0.95 is already out of band and
collapse begins near 1.05–1.1, so 0.9 leaves one step of margin and 0.85 two. 0.85 also sits at
ICES's mean SSB. The C# sweep files carry no trend field because the field was added to
`scripts/fleet_rate_sweep.py` after they ran. The "not declining" check comes from the Python
confirmation only (years 41–50). Python confirmation on 8 seeds (42 123 7 999 2024 1 2 3,
`confirm_fsh0_python.json`): SSB 5.97–7.66 kt on every seed, years 40–50 trend −1.7 to +1.8 %/yr
(no sustained decline; years 41–50). 0.9 was also in band on all 8, so 0.85 has margin. Catch is 2.6–3.35 kt:
inside the ICES band (0.12–3.26 kt) on 7 seeds and just above it on one. Catch is ~2× ICES's mean
(1.43 kt), so the model's western cod is somewhat more productive than ICES's.

**Flounder: ICES has it lightly fished; the model was overfishing it.** From the snapshots:

| stock | ICES F/Fmsy 2020–25 | B/Bmsy or index | catch |
|---|---|---|---|
| fle.27.2223 | 0.22 → 0.08 | B/Bmsy 1.5–1.7 | 0.9 → 0.3 kt |
| bzq.27.2628 | 0.47 → 0.28 | B/Bmsy 1.0–1.2 | 2.0 → 1.1 kt |
| bzq.27.2425 (~70% of catch) | — | index flat 113–155 over 2012–2025 | 20 kt (2014) → 2.7 kt (2025) |

The largest stock's index is flat while its catch fell 7×: the catch decline is not a stock
decline. (This replaces the 2026-11-28 report's unsourced "lower demand" sentence.)

The model had additional M = 0.006/yr. The stock was held in its 20–100 kt envelope only by
fishing at 1.37, about 4× the model's own peak-catch rate. Sweeping M × rate (`sweep_fsh3_M*.json`,
`sweep_fsh3_peak_M*.json`):

| M | rate | biomass | catch |
|---:|---:|---:|---:|
| 0.15 | 0.05–0.2 | 114–177 kt (above envelope) | 8.5–21 kt |
| 0.2 | ~0.09 for 9.5 kt | ~120 kt (above envelope) | — |
| **0.3** | **0.15** | **73 kt** | **9.4 kt** |
| 0.5 | 0.05–0.2 | 38–47 kt | 1.9–5.6 kt (below ICES) |

At M 0.3, catch keeps rising up to rate 1.2 (19 kt) with no interior peak (fishing starts at age
2, so there is no growth overfishing). Taking the rate at ~95% of the plateau (~0.8) as the
model's F_msy, F = 0.15 gives F/F_msy ≈ 0.19 (ICES 0.1–0.45) and B ≈ 2.0× B at that rate (ICES
1.0–1.7, slightly above).

**Caveat on M (owner to note).** The model's **total** adult flounder natural mortality is
0.3 additional + 0.16–0.19 predation + 0.01 starvation = **0.47–0.50/yr** (annual medians, last
10 yr of 50, seeds 1–3), against a realised F of 0.10. That is above the conventional ~0.2/yr
assumed for flatfish, and a literature search (scite) found no Baltic-specific value (7 of 8 hits
had full text withheld). Additional M is acting as the knob that reconciles the ICES catch with
the literature biomass envelope ("ICES Baltic flounder combined … rough estimate"). A better
flounder biomass reference would let M come down.

**Eastern cod is still declining at year 50; it is not at equilibrium.** A first reading of years
30–48 (98 → 114 → 105 → 85 → 71 → 61 → 71 → 76 → 64 → 52 kt) looked like a ~14-yr cycle. A
150-yr run (C#, seeds 42 and 123) shows a decline instead: about 96 kt at year 30, 61 kt at 40,
46 kt at 50, then a **plateau at ~33 kt from year ~70 to 150**. **This is not caused by this
change:** v1.24.0 (master) does the same, plateauing at ~35 kt (seed 42). This change lowers the
plateau by about 6%. Evidence: `docs/diagnostics/cwf_150yr_and_variants.md` (master production:
seed 42 only). So every 50-yr certification of eastern cod since at least v1.24.0 has scored
the transient (61–64 kt final decade) rather than the stock. Its long-run level is half its 70 kt
target, which is also the 2018–22 exception. **OPEN for the owner.**
It is now INDICATIVE through `INDICATIVE_OVERRIDE` in `scripts/baltic_stability_certify.py`, not
the CSV `weight` column, which calibration objectives also read. `persists` still binds.

## Certification (Python, cert seeds, 50 yr; `cwf_cert_before.md`, `cwf_cert_after.md`)

| species | before (v1.24.0) | after | envelope |
|---|---|---|---|
| cod_west | 16.3–16.8k ✗ | **7.1–8.9k ✓** | 5.3–9.1k |
| herring | 2.00–2.12M ✓ | 2.08–2.10M ✓ | 0.8–3M |
| sprat | 0.99–1.00M ✓ | 1.00–1.01M ✓ | 0.8–2.5M |
| flounder | 46–48k ✓ | 73–76k ✓ | 20–100k |
| *cod_east (indicative)* | 61–64k ✓ | 60.1–62.8k ✓ | 60–85k |
| *stickleback (indicative)* | 57–75k ✓ | 55–65k ✓ | 50–500k |
| **assessed** | **3/4** | **4/4** | |
| indicative | 3/5 | 3/5 | |

Western cod's pass is thin: its highest seed reads 8.9k against the 9.1k ceiling. The certifier
compares `biomass()` (fish ≥ 0.5 yr, immature included) with an SSB range, which reads ~10–20%
high for this stock; on the SSB output the validator puts it at 0.97–1.04× ICES. A change that
raises western cod by a few percent will flip this verdict.

## Catch vs ICES 2020–24 (Python, 5 cert seeds; `cwf_final_catch.json`)

| fleet | rate | catch | target | |
|---|---:|---:|---:|---:|
| cod_west | 0.85 | 2 885 t | 1 428 t | 2.02× (in band) |
| cod_east | 0.0315 | 1 516 t | 1 566 t | 0.97× |
| herring | 0.121 | 212 kt | 229 kt | 0.93× |
| flounder | 0.15 | 9.8 kt | 9.5 kt | 1.03× |
| sprat | 0.369 (anchor) | 294 kt | 273 kt | 1.07× |

## ICES validator (seeds 1–3, last 5 of 50 yr, window 2020–24)

| species | SSB 2026-11-28 morning | after v1.24.0 | now | ICES |
|---|---:|---:|---:|---:|
| cod_west | 2.3–2.5× | 2.0–2.1× | **0.97–1.04× ✓** | 5.3–9.1 kt |
| sprat | 0.95× ✓ | 0.95× ✓ | 0.94–0.95× ✓ | |
| herring | 1.7–1.8×* | 2.4×* | 2.3–2.4×* | partial envelope |

\* The herring envelope covers only the tonnes-unit stocks.

Cod predation M2 vs WGSAM SMS: herring 0.31× (was 0.37×), sprat 1.24× (was 1.33×). The heavier
western cod fishing removes some cod predation on both.

## SP1b

Re-solved (`docs/diagnostics/sp1b_solve.json`). Both rates moved this time: cod_east 9.029 →
9.066, cod_west 8.940 → 9.133. Baselines cod_east 105 389 t, cod_west 2 911 t (15-yr runs).

## Demo variants (checked on C#, 50 yr, seeds 42 and 123, against master)

`baltic_a2` and `baltic_depensation` take production's fishing rates. `baltic_a2` keeps its own
flounder M (0.0045); `baltic_depensation` takes M 0.3. Both were **already broken on master
(v1.24.0)**:

| variant | master (v1.24.0) | this branch |
|---|---|---|
| `baltic_depensation` western cod | **0, extinct** | 0, extinct |
| `baltic_a2` eastern cod | **0, extinct** | declines to ~1.7 kt |
| `baltic_a2` flounder | ~530 kt | ~870 kt (low M + low F) |

Not fixed here; they need their own calibration. `data/baltic_ev` has its own fishing file and is
unaffected.

## Western cod margin

A 0.1 rise in fsh0 (0.85 → 0.95) takes western cod's SSB below its band, and 1.05 is near collapse.
Any scenario that adds cod mortality (more seals, cormorants, a closure ending) will push it over.
Over 150 yr (C#) it holds at 8.4–9.4 kt, the top of its band.

## Update (later 2026-11-29): eastern cod back to ASSESSED — certification 5/5

The INDICATIVE override for cod_east is **reverted**. Both reasons given for it were wrong:

- **The 50-yr window is not a transient; it is a hindcast aligned with ICES.** The
  reproductive-volume gate maps model year 0 to **1974** (`reproduction.rv.gate.start.year`
  defaults to the series' first year) and replays the observed spawning-volume decline to 2020
  (250–380 → ~50). Past 2020 it **holds** the last value by design (`recruitment_gate.py`: "no
  major Baltic inflows since"). So model years 46–50 are 2020–24, the ICES window, and eastern
  cod's fall over the run is the designed recruitment narrative, not a seeding artefact.
- **Its 70 kt anchor still holds for 2020–24.** ICES's relative SSB index (`cod.27.24-32`) has been
  flat since 2018: 2018–22 mean 15.2, 2020–24 mean 15.4 (ratio 1.01), 2025 19.0.

In that window the model reads 60.1–62.8 kt (Python, cert seeds; 55–58 kt on C# seeds), about
0.8–0.9× the anchor. Certification (`docs/diagnostics/cod_east_assessed_cert.md`): **assessed 5/5**
(cod_west, cod_east, herring, sprat, flounder), indicative 2/4, persists 9/9. It is the first 5/5
on the current target set. cod_east's pass is narrow (its lowest seed is 0.1% above the 60 kt
floor).

**The remaining open issue is the long-run projection, not the hindcast.** With 2020 conditions
held, the model keeps falling for ~25 more years to a ~33 kt equilibrium (0.47× the anchor; master
~35 kt), while the real index has stayed flat for 7 years. The model's equilibrium under current
reproductive volume is about half of ICES's level. It matters only for runs well past the
hindcast (scenarios, projections). Fixing it is a calibration of eastern cod's equilibrium
(M 0.9, the gate's reference level, or recruitment), which the owner deferred.
