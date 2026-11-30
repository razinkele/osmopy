# Baltic stability — SP-A certification

**Params:** current  ·  **horizon:** 50 yr  ·  **seeds:** [42, 123, 7, 999, 2024]  ·  **seeding:** config default  ·  **engine:** Python

| species | persists | in-envelope | min biomass | final-decade mean range |
|---|---|---|---|---|
| cod_west | ✓ | ✗ | 8.73e+03 | [9118.765249373168, 10085.146277427653] |
| cod_east | ✓ | ✗ | 4.46e+04 | [59461.76771933646, 60788.48929870703] |
| herring | ✓ | ✓ | 1.93e+06 | [2012857.597230817, 2075320.6881216664] |
| sprat | ✓ | ✓ | 9.63e+05 | [1033757.4461161622, 1046778.4037925635] |
| flounder | ✓ | ✓ | 7.22e+04 | [75234.14928528454, 78517.39518910644] |
| perch | ✓ | ✓ | 3.58e+04 | [38140.21678513702, 39960.61824231919] |
| pikeperch | ✓ | ✗ | 5.19e+05 | [547962.3938271757, 550740.0909828229] |
| smelt | ✓ | ✗ | 5.85e+05 | [612634.568205854, 628210.4235375461] |
| stickleback | ✓ | ✓ | 3.67e+04 | [55287.35661072833, 65822.51228394991] |

**Python verdict: 3/5 ASSESSED species persistent & in-envelope.** Not 5/5 — SP-B gate: the failing ASSESSED species are candidates params alone cannot stabilise; record whether sweeping their params moved them (structural vs tunable).

*Indicative tier: 2/4 (perch w=0.2, pikeperch w=0.2, smelt w=0.3, stickleback w=0.2).* These targets are **not ICES assessments** — ICES does not assess Baltic pikeperch, perch, smelt or stickleback. `biomass_targets.csv` sources them as literature estimates at weight ≤ 0.3, noting the coarse grid under-resolves species concentrated in estuaries and lagoons. They are reported for information and are **not** part of the verdict; do not tune against them. (Legacy all-species figure, for comparison with notes written before 2026-08-04: 5/9.)
