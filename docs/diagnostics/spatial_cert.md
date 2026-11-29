# Baltic stability — SP-A certification

**Params:** current  ·  **horizon:** 50 yr  ·  **seeds:** [42, 123, 7, 999, 2024]  ·  **seeding:** config default  ·  **engine:** Python

| species | persists | in-envelope | min biomass | final-decade mean range |
|---|---|---|---|---|
| cod_west | ✓ | ✗ | 7.03e+03 | [7714.327223516321, 9348.52066050466] |
| cod_east | ✓ | ✓ | 4.53e+04 | [60269.969050516105, 62175.986364132936] |
| herring | ✓ | ✓ | 1.92e+06 | [1988112.3754128006, 2027166.5062912267] |
| sprat | ✓ | ✓ | 9.70e+05 | [1025705.4520183712, 1045409.8924532993] |
| flounder | ✓ | ✓ | 7.00e+04 | [72328.12443926404, 75323.58424355494] |
| perch | ✓ | ✓ | 2.05e+04 | [23890.671599284306, 25912.406040049475] |
| pikeperch | ✓ | ✗ | 4.91e+05 | [556908.5727318868, 574084.7423987954] |
| smelt | ✓ | ✗ | 5.87e+05 | [628878.2855827252, 645366.0791868558] |
| stickleback | ✓ | ✓ | 4.13e+04 | [59535.09842186597, 66260.81695501467] |

**Python verdict: 4/5 ASSESSED species persistent & in-envelope.** Not 5/5 — SP-B gate: the failing ASSESSED species are candidates params alone cannot stabilise; record whether sweeping their params moved them (structural vs tunable).

*Indicative tier: 2/4 (perch w=0.2, pikeperch w=0.2, smelt w=0.3, stickleback w=0.2).* These targets are **not ICES assessments** — ICES does not assess Baltic pikeperch, perch, smelt or stickleback. `biomass_targets.csv` sources them as literature estimates at weight ≤ 0.3, noting the coarse grid under-resolves species concentrated in estuaries and lagoons. They are reported for information and are **not** part of the verdict; do not tune against them. (Legacy all-species figure, for comparison with notes written before 2026-08-04: 6/9.)
