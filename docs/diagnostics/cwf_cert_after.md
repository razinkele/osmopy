> **Note (2026-11-29):** generated before the cod_east override reason was corrected. The
> embedded text below says cod_east "cycles"; a 150-yr run showed a decline to a ~33 kt plateau
> instead (`cwf_150yr_and_variants.md`). The verdicts and numbers are unaffected.

# Baltic stability — SP-A certification

**Params:** current  ·  **horizon:** 50 yr  ·  **seeds:** [42, 123, 7, 999, 2024]  ·  **seeding:** config default  ·  **engine:** Python

| species | persists | in-envelope | min biomass | final-decade mean range |
|---|---|---|---|---|
| cod_west | ✓ | ✓ | 6.39e+03 | [7055.539198183435, 8904.183650513869] |
| cod_east | ✓ | ✓ | 4.48e+04 | [60056.34916850816, 62818.134277464975] |
| herring | ✓ | ✓ | 1.97e+06 | [2075596.5999236808, 2103073.7522996184] |
| sprat | ✓ | ✓ | 9.43e+05 | [999245.9005032595, 1011741.5732532631] |
| flounder | ✓ | ✓ | 6.96e+04 | [72980.048782224, 75829.03327426204] |
| perch | ✓ | ✓ | 2.88e+04 | [30264.41971167304, 32321.711405185302] |
| pikeperch | ✓ | ✗ | 4.86e+05 | [535613.4278283328, 546499.004152067] |
| smelt | ✓ | ✗ | 5.94e+05 | [631653.9028347248, 639033.6873602448] |
| stickleback | ✓ | ✓ | 4.06e+04 | [54942.71280058475, 65114.77272650572] |

**Python verdict: 4/4 ASSESSED species persistent & in-envelope.** All 4 pass — candidate is certifiable; verify value round-trip before writing data/baltic.

*Indicative tier: 3/5 (cod_east w=1, perch w=0.2, pikeperch w=0.2, smelt w=0.3, stickleback w=0.2).* These targets are **not ICES assessments** — ICES does not assess Baltic pikeperch, perch, smelt or stickleback. `biomass_targets.csv` sources them as literature estimates at weight ≤ 0.3, noting the coarse grid under-resolves species concentrated in estuaries and lagoons. They are reported for information and are **not** part of the verdict; do not tune against them. cod_east is indicative by override: its 70 kt target is the 2018-22 exception (ICES publishes cod.27.24-32 SSB only as a relative index since), and its biomass cycles with a ~14-yr period in phase on every seed, so a fixed-window floor verdict reads the phase, not the stock (2026-11-29). (Legacy all-species figure, for comparison with notes written before 2026-08-04: 7/9.)
