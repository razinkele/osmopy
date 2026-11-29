# Baltic stability — SP-A certification

**Params:** current  ·  **horizon:** 50 yr  ·  **seeds:** [42, 123, 7, 999, 2024]  ·  **seeding:** config default  ·  **engine:** Python

| species | persists | in-envelope | min biomass | final-decade mean range |
|---|---|---|---|---|
| cod_west | ✓ | ✓ | 7.07e+03 | [7529.403183773078, 8976.575372491661] |
| cod_east | ✓ | ✗ | 4.55e+04 | [59225.92433178802, 62448.81214727867] |
| herring | ✓ | ✓ | 1.82e+06 | [1937862.627198346, 1998555.9394578065] |
| sprat | ✓ | ✓ | 9.74e+05 | [1027079.6020880869, 1042691.1368474733] |
| flounder | ✓ | ✓ | 7.01e+04 | [72530.3393029375, 74336.1806483984] |
| perch | ✓ | ✓ | 2.24e+04 | [24648.762428603837, 26582.532847651957] |
| pikeperch | ✓ | ✗ | 5.08e+05 | [565662.850832024, 581992.8225966124] |
| smelt | ✓ | ✗ | 5.99e+05 | [629133.7412302886, 636000.0427758276] |
| stickleback | ✓ | ✓ | 4.38e+04 | [59594.45222438932, 66075.84661382664] |

**Python verdict: 4/5 ASSESSED species persistent & in-envelope.** Not 5/5 — SP-B gate: the failing ASSESSED species are candidates params alone cannot stabilise; record whether sweeping their params moved them (structural vs tunable).

*Indicative tier: 2/4 (perch w=0.2, pikeperch w=0.2, smelt w=0.3, stickleback w=0.2).* These targets are **not ICES assessments** — ICES does not assess Baltic pikeperch, perch, smelt or stickleback. `biomass_targets.csv` sources them as literature estimates at weight ≤ 0.3, noting the coarse grid under-resolves species concentrated in estuaries and lagoons. They are reported for information and are **not** part of the verdict; do not tune against them. (Legacy all-species figure, for comparison with notes written before 2026-08-04: 6/9.)
