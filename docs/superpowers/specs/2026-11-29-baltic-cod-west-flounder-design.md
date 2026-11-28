# Baltic western cod + flounder to their ICES states — design

**Date:** 2026-11-29 · **Owner decisions:** all three picks (fsh0 ≈ ICES F; flounder M 0.3 + light
F; cod_east indicative) · follows `docs/baltic_fleet_rate_recal_2026-11-28.md` (v1.24.0)

## Intent

v1.24.0 left two stocks off their ICES state:
- western cod SSB ~2× ICES;
- flounder catch ~4× ICES, in an *overfished* model state where ICES says lightly fished.

Diagnostics on 2026-11-29 (`docs/diagnostics/sweep_fsh0.json`, `sweep_fsh3_M*.json`) found both
fixable by parameters ICES itself supports:

- **Western cod.** At fsh0 ≈ 0.9 (ICES F) the SSB is 6.6 kt (ICES 2020–22 mean 6.7 kt) and the
  catch 3.0 kt (band 0.12–3.26). A collapse cliff sits above ~1.05. The v1.24.0 solver never looked
  on the high-F side.
- **Flounder.** Its additional natural mortality is 0.006/yr, so fishing at 1.37 was the only
  thing holding the stock in its envelope. ICES has every flounder stock at F/Fmsy ≈ 0.1–0.45 and
  B/Bmsy ≈ 1.0–1.7, and the largest stock (bzq.27.2425) flat by index while its catch fell 7×. At
  M = 0.3 and F 0.1–0.2 the model gives biomass 67–84 kt and catch 7.4–11.2 kt.
- **Eastern cod is not at equilibrium.** It cycles with a ~14-yr period, in phase on every seed
  (forcing-driven), e.g. 98 → 114 → 61 → 76 → 52 kt over years 30–48. Its 60 kt floor verdict
  depends on which phase a window lands on, and its target is the 2018–22 exception that ICES can no
  longer give in tonnes.

## Goals

1. fsh0 at a rate with western cod SSB in 5.3–9.1 kt and persisting on every seed, re-swept on the
   new flounder base.
2. Flounder: `mortality.additional.rate.sp3` 0.006 → **0.3** (pending the literature check in
   step 1) and fsh3 solved to its 9.52 kt catch target. The model's F and B relative to its own
   peak-catch state must sit in ICES's ranges.
3. cod_east becomes **indicative** in certification (`persists` stays binding) through an explicit
   certifier override, not the CSV `weight` column, which also weights calibration objectives.
4. Certification: no persisting species lost; the assessed in-envelope count is not lower than
   "before", with "before" re-certified under the same tiering.

## Non-goals

- `data/baltic_ev`, `data/baltic_a2`: separately calibrated variants with their own values;
  unchanged.
- Fixing eastern cod's cycle.
- Sprat, herring: unchanged.

## Order (each step's numbers feed the next)

1. **Flounder M.** From the peak sweep (`sweep_fsh3_peak_M{0.2,0.3}.json`), find the model's
   peak-catch rate per M. Pick the M whose solved state has F/F_peak in 0.1–0.45 and
   B/B_at-peak in 1.0–1.7. Check the model's TOTAL flounder M (additional + predation +
   starvation, annual medians from the mortality output) against the literature (scite). Then
   solve fsh3 to 9.52 kt with `scripts/recalibrate_fleet_rates.py --fleets fsh3` (C#), with sp3 M
   set.
2. **Western cod.** Re-sweep fsh0 0.75–1.1 (C#, step 0.05) on the new flounder base. Choose the
   highest rate with SSB in band and persisting on both seeds and not declining over years 40–50.
   If its catch is above 3.26 kt, SSB wins: SSB is the ICES quantity that is well-assessed here,
   and the catch band is floored at a single year. **Fallback written now:** 0.75 if the Python
   check below fails.
3. **Python confirm** at the chosen fsh0 and one step above it: 5 cert seeds + 3 others (1, 2, 3).
   Any seed failing `persists`, or SSB declining over years 40–50 at the chosen rate, → fallback.
4. **Eastern cod tiering.** Add `INDICATIVE_OVERRIDE = {"cod_east": "<reason>"}` in
   `scripts/baltic_stability_certify.py` (both the Python `_species_row` path and the Java table
   use the same tiering). Re-certify "before" (v1.24.0 config) under the new tiering. Then certify
   "after".
5. **fsh8 (offered, owner may decline):** with the floor no longer binding, re-solve fsh8 to its
   1.57 kt target (currently 1.36×). Default: re-solve, since it is now unconstrained.
6. Remove `cod_west` from `F_KNOWN_EXCEPTIONS` (`tests/test_baltic_ices_validation.py`).
7. SP1b re-solve last (report if infeasible near the cliff); full + C# suites; re-derive any
   absolute fixture with an isolated A/B; ICES re-check; report; PR.

## Success criteria

- western cod SSB within 5.3–9.1 kt (5-seed Python mean), persisting on all 8 seeds.
- flounder catch within ±10% of 9.52 kt, biomass in 20–100 kt, F/F_peak and B/B_peak in ICES ranges.
- Certification gate as in goal 4; full and C# suites green.
