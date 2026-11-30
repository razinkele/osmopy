# Baltic stability — SP-A certification

**Params:** current  ·  **horizon:** 50 yr  ·  **seeds:** [42, 123, 7, 999, 2024]  ·  **seeding:** config default  ·  **engine:** Python

| species | persists | in-envelope | min biomass | final-decade mean range |
|---|---|---|---|---|
| cod_west | ✓ | ✗ | 9.12e+03 | [9507.936990979117, 10183.023454447071] |
| cod_east | ✓ | ✗ | 4.41e+04 | [59771.592153124024, 62369.53107629784] |
| herring | ✓ | ✓ | 1.93e+06 | [2020621.3244050227, 2084886.3965077843] |
| sprat | ✓ | ✓ | 9.80e+05 | [1043317.2758257929, 1050688.1865041137] |
| flounder | ✓ | ✓ | 7.52e+04 | [77245.81521821374, 80026.58579495578] |
| perch | ✓ | ✗ | 4.68e+04 | [49631.36402743994, 50614.60918542625] |
| pikeperch | ✓ | ✗ | 5.15e+05 | [542133.525909117, 548635.4905788694] |
| smelt | ✓ | ✗ | 5.78e+05 | [609585.2614616888, 622854.959967872] |
| stickleback | ✓ | ✗ | 4.32e+04 | [48772.55309462901, 63157.215421444605] |

**Python verdict: 3/5 ASSESSED species persistent & in-envelope.** Not 5/5 — SP-B gate: the failing ASSESSED species are candidates params alone cannot stabilise; record whether sweeping their params moved them (structural vs tunable).

*Indicative tier: 0/4 (perch w=0.2, pikeperch w=0.2, smelt w=0.3, stickleback w=0.2).* These targets are **not ICES assessments** — ICES does not assess Baltic pikeperch, perch, smelt or stickleback. `biomass_targets.csv` sources them as literature estimates at weight ≤ 0.3, noting the coarse grid under-resolves species concentrated in estuaries and lagoons. They are reported for information and are **not** part of the verdict; do not tune against them. (Legacy all-species figure, for comparison with notes written before 2026-08-04: 3/9.)
