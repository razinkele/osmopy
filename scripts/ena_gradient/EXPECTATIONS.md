# Pre-registered expectations (written 2026-12-02 before any gradient run)

Source: Ito et al. 2023, Ecol. Indic. 147, 110011, Sect. 3.2 + Table 3/4, OSMOSE EEC column.
Direction of each indicator as the F_MSY multiplier lambda goes 0 -> 2.

| indicator | ALL | HTL | LTL |
|---|---|---|---|
| TSTp | down | down | down |
| AMI | up | up | up |
| H | down | down (signif.) | no clear response |
| OH | down | down | down |
| A/DC | up (plateau after ~0.6) | up (signif.) | no clear response |
| R/DC | down (n.s.) | negligible | down (signif.) |
| APL | down (sharp to ~0.8) | n.s. | n.s. |
| C | down | down | down |

Also: in OSMOSE, cod and whiting collapsed in scenario ALL before F reached F_MSY.

Agreement criterion: for each (indicator, scenario) where the paper states a direction,
the sign of Spearman rho(lambda, indicator) computed on the replicate means matches, AND the
same sign holds in at least 2/3 of the individual seeds' series. Cells the paper calls
"no clear response" / "n.s." / "negligible" are reported but not scored.
Primary figure: indicators computed per model year, then averaged over the final window
(the paper's procedure); the flows-first average is reported alongside.
Replicates use the same seeds at every lambda (paired / common random numbers), so seeds are
not independent across lambda.
