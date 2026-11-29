# 150-yr production and demo-variant checks — 2026-11-29

Raw output of a throwaway script (C# engine, in-memory, `biomass()` in kt). Columns: variants
(50 yr) every 4 yr from year 30 (30, 34, ..., 50); production (150 yr) every 10 yr from year 30
(30, 40, ..., 150). The master run is from a clean worktree of origin/master (v1.24.0) using the
same C# build (this branch does not change `csharp/` or `osmose/engine_cs/`); production on
master was run for seed 42 only.

## This branch (diag/cod-west-flounder)

```
baltic_a2 seed 42 cod_west  119.1 110.3 125.0 112.5 121.8 119.5
baltic_a2 seed 42 cod_east  52.3 59.1 33.0 15.7 9.3 1.7
baltic_a2 seed 42 flounder  845.4 863.7 835.9 857.3 889.7 876.9
baltic_a2 seed 123 cod_west  119.4 115.9 120.5 110.4 115.6 113.8
baltic_a2 seed 123 cod_east  48.7 56.0 30.4 14.0 9.1 1.9
baltic_a2 seed 123 flounder  859.4 886.9 888.9 926.3 911.5 874.9
baltic_depensation seed 42 cod_west  0.0 0.0 0.0 0.0 0.0 0.0
baltic_depensation seed 42 cod_east  135.2 158.5 105.8 89.2 106.3 71.5
baltic_depensation seed 42 flounder  100.8 99.0 99.7 100.8 101.4 97.6
baltic_depensation seed 123 cod_west  0.0 0.0 0.0 0.0 0.0 0.0
baltic_depensation seed 123 cod_east  136.4 161.3 107.0 90.7 104.9 70.1
baltic_depensation seed 123 flounder  95.4 101.0 95.2 101.5 103.6 102.3
baltic seed 42 cod_west  6.3 7.5 8.3 9.0 8.7 9.0 8.6 9.1 9.2 9.1 9.4 8.4 8.5
baltic seed 42 cod_east  96.5 61.2 46.0 35.0 32.3 33.4 33.0 33.2 32.9 32.5 32.4 33.0 33.4
baltic seed 42 flounder  73.9 72.9 73.8 78.5 77.3 79.9 76.7 73.3 76.9 78.8 77.3 74.8 70.6
baltic seed 123 cod_west  4.8 7.1 8.3 8.6 9.3 8.1 9.1 8.5 8.6 9.3 9.1 9.0 9.1
baltic seed 123 cod_east  95.7 62.6 46.7 34.7 31.5 33.9 34.5 32.7 32.5 33.4 33.6 32.0 32.3
baltic seed 123 flounder  71.4 72.1 77.3 77.5 76.6 75.9 76.6 74.2 76.6 77.8 77.7 74.6 75.8

[exited with code 0]
```

## master (v1.24.0)

```
baltic_a2 seed 42 cod_west  140.8 134.7 148.2 151.9 149.6 163.6
baltic_a2 seed 42 cod_east  0.0 0.0 0.0 0.0 0.0 0.0
baltic_a2 seed 42 flounder  522.9 534.4 531.1 528.6 544.6 523.9
baltic_a2 seed 123 cod_west  144.8 141.9 139.4 122.1 129.8 145.3
baltic_a2 seed 123 cod_east  0.0 0.0 0.0 0.0 0.0 0.0
baltic_a2 seed 123 flounder  540.2 568.2 529.0 526.2 533.3 529.9
baltic_depensation seed 42 cod_west  0.0 0.0 0.0 0.0 0.0 0.0
baltic_depensation seed 42 cod_east  135.5 157.4 107.1 89.6 104.3 71.4
baltic_depensation seed 42 flounder  59.8 60.1 58.3 64.0 59.6 61.3
baltic_depensation seed 123 cod_west  0.0 0.0 0.0 0.0 0.0 0.0
baltic_depensation seed 123 cod_east  136.0 156.1 107.0 89.0 102.7 70.5
baltic_depensation seed 123 flounder  60.2 59.9 59.6 65.6 62.3 59.6
baltic seed 42 cod_west  16.6 16.6 16.1 16.8 16.4 16.5 16.9 16.2 16.8 16.4 16.7 16.5 17.1
baltic seed 42 cod_east  99.3 62.2 47.6 37.1 34.9 35.9 35.4 35.3 35.6 35.2 34.9 35.2 35.7
baltic seed 42 flounder  44.9 47.4 46.5 47.1 49.3 51.2 47.3 43.8 47.4 47.5 49.4 45.8 47.8

[exited with code 0]
```
