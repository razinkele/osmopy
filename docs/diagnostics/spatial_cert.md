# Baltic stability — SP-A certification

**Params:** current  ·  **horizon:** 50 yr  ·  **seeds:** [42, 123, 7, 999, 2024]  ·  **seeding:** config default  ·  **engine:** Python

| species | persists | in-envelope | min biomass | final-decade mean range |
|---|---|---|---|---|
| cod_west | ✓ | ✗ | 9.04e+03 | [9637.234171417897, 10307.988825898892] |
| cod_east | ✓ | ✗ | 4.40e+04 | [58413.444418490304, 61724.40948956454] |
| herring | ✓ | ✓ | 1.99e+06 | [2019056.3932738989, 2090689.3500574282] |
| sprat | ✓ | ✓ | 9.59e+05 | [1033799.4882296808, 1051918.3363277568] |
| flounder | ✓ | ✓ | 7.13e+04 | [75557.71724946292, 76977.1701629586] |
| perch | ✓ | ✓ | 3.37e+04 | [38639.79498237895, 41409.86951742042] |
| pikeperch | ✓ | ✗ | 5.03e+05 | [540734.322213086, 556599.2465736788] |
| smelt | ✓ | ✗ | 5.87e+05 | [615837.428785867, 630834.4822803191] |
| stickleback | ✓ | ✓ | 4.55e+04 | [60252.05025962328, 64338.86210576538] |

**Python verdict: 3/5 ASSESSED species persistent & in-envelope.** Not 5/5 — SP-B gate: the failing ASSESSED species are candidates params alone cannot stabilise; record whether sweeping their params moved them (structural vs tunable).

*Indicative tier: 2/4 (perch w=0.2, pikeperch w=0.2, smelt w=0.3, stickleback w=0.2).* These targets are **not ICES assessments** — ICES does not assess Baltic pikeperch, perch, smelt or stickleback. `biomass_targets.csv` sources them as literature estimates at weight ≤ 0.3, noting the coarse grid under-resolves species concentrated in estuaries and lagoons. They are reported for information and are **not** part of the verdict; do not tune against them. (Legacy all-species figure, for comparison with notes written before 2026-08-04: 5/9.)
