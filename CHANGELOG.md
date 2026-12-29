# Changelog

All notable changes to this project will be documented in this file.

Format based on [Keep a Changelog](https://keepachangelog.com/), generated from [Conventional Commits](https://www.conventionalcommits.org/).

## [1.63.12] - 2026-12-29

### Bug Fixes

- **grid:** say the whole map's classes are on the map only once the map got them (de42138)
- **grid:** remember the camera once its message is out, not after the whole update (86ce98f)

### Other

- Merge pull request #547 from razinkele/fix/grid-classes-failed-update (50cf4a5)

### Tests

- **grid:** a press of the whole-map button must change the count (9c59ad8)
- **grid:** say which EEC plankton uses four of the seven colours (e91736c)

## [1.63.11] - 2026-12-29

### Features

- **ui:** Domain map: colour classes for the map view on a button; the map's camera is sent once per grid and load (e78c667)

### Bug Fixes

- **grid:** let the colour-class buttons wrap instead of cutting their labels (19ece9c)
- **grid:** say that the even share holds over all time steps (95ffe33)
- **grid:** say that the whole map's classes share out values, not cells (cecbe52)
- **ui:** review round, the two notes in the review's body (db81f94)
- **ui:** review round on the Domain map's view classes and camera (7e55266)
- **ui:** Domain page: the colour-class controls take no room on a map that does not show them (5077528)

### Other

- Merge pull request #521 from razinkele/feat/domain-map-view-classes (fa226d7)
- Merge branch 'master' into feat/domain-map-view-classes (f690f20)

### Tests

- **ui:** the Domain map's browser test checks that the map frames the grid after a load (c5dec68)

## [1.63.10] - 2026-12-28

### Chores

- **data:** private data pointer for the rebuilt maps-only lagoon model (0db0fb8)

### Other

- Merge pull request #544 from razinkele/chore/private-pointer-326ffdd (e55a8db)
- Merge pull request #543 from razinkele/test/lagoon-maps-exempt-salinity-oxygen (af75802)

### Tests

- **lagoons:** exempt the bottom salinity and oxygen fields from the maps-only size limit (0933f76)

## [1.63.9] - 2026-12-27

### Bug Fixes

- **deploy:** info and error print backslash sequences in their message as they are (e4c1288)

### Other

- Merge pull request #541 from razinkele/fix/deploy-info-error-printf (329c826)

## [1.63.8] - 2026-12-27

### Chores

- **deps:** test shiny_deckgl 1.21.1, the version production runs (cefd626)

### Other

- Merge pull request #539 from razinkele/chore/shiny-deckgl-1-21-1 (02a9d5b)

## [1.63.7] - 2026-12-27

### Bug Fixes

- **deploy:** warn prints backslash sequences in its message as they are (06dc8ca)

### Other

- Merge pull request #537 from razinkele/fix/deploy-warn-printf (e24cd8a)

## [1.63.6] - 2026-12-26

### Documentation

- **deploy:** the read -r step for the old symlink target needs a single-line target (1be14dd)
- **deploy:** read the old symlink target with read -r before ln (3be7838)
- **deploy:** quote the old target in the symlink command (1eb73f9)

### Other

- Merge pull request #535 from razinkele/docs/deploy-single-line-target (43221a2)
- Merge pull request #534 from razinkele/docs/deploy-read-old-target (0eb99c4)
- Merge pull request #533 from razinkele/docs/deploy-quote-old-target (93050af)

## [1.63.5] - 2026-12-26

### Bug Fixes

- **deploy:** say what a failed restart request and the undo leave (6f68b22)
- **deploy:** disarm the undo only as the restart is asked for (6497576)
- **deploy:** an interrupt (Ctrl-C, HUP, TERM) stops the deploy once the command running at that moment returns; it is ignored while the restart is asked for and the previous C# build deleted (ce5f661)
- **deploy:** undo waits for a running git command; build stays with its ref (7895592)
- **deploy:** undo says what it could not put back; interrupts tested (c48ca9f)
- **deploy:** every check that does not need the new code runs before the first change, and a failure before the restart is asked for puts the previous ref, private data and C# build back; DEPLOY.md, "What a failed deploy changes", lists what is not put back and when to restart the service (50d334d)

### CI/CD

- give the browser tests 60 minutes (c14eaa4)

### Documentation

- **deploy:** point a repointed served symlink back before the restart (f3dcd53)
- **deploy:** restart the service after an undo that followed the checkout (b45d1f1)

### Other

- Merge pull request #531 from razinkele/docs/deploy-restart-after-undo (6461f9e)
- Merge pull request #530 from razinkele/fix/deploy-order-no-change-on-failure (9c77c0b)
- Merge pull request #529 from razinkele/ci/browser-tests-60-min (c1151d4)

## [1.63.4] - 2026-12-25

### Chores

- **deps:** test shiny_deckgl 1.21.0, the version production runs (79cd490)

### Other

- Merge pull request #527 from razinkele/chore/shiny-deckgl-1-21 (a219e2b)

## [1.63.3] - 2026-12-25

### Chores

- **deps:** support shiny 1.10, the version the shared env now runs (52e5544)

### Other

- Merge pull request #525 from razinkele/chore/shiny-1-10 (a7bb988)

## [1.63.2] - 2026-12-25

### Bug Fixes

- **engine:** place a map school on its map when every rejection draw misses (329d5ed)

### Documentation

- the C# design spec and a test docstring describe the placement fallback (ba72c00)

### Other

- Merge pull request #522 from razinkele/fix/map-placement-fallback (ac1cd2a)

## [1.63.1] - 2026-12-24

### Features

- **demo:** list the fine-grid lagoon model as maps only (baltic_lagoons_fine) (95a2c08)

### Bug Fixes

- **run:** read the forcing keys as the engine does; browser tests wait for the page after a load (7f2ba4c)
- **run:** a legacy config with a total for every resource needs no plankton file (4be992e)
- **run:** refuse a start when a plankton or background file is not found (eb6405a)
- **ui:** Map Builder: the fullscreen button no longer lies on the polygon button (684f137)
- **ui:** Map Builder review round: land the reader painted, sea in any number, drawn polygons go with the grid (19d37d1)
- **ui:** Map Builder says when painted cells are dropped; one reader of the mask (f33e5da)
- **ui:** the Map Builder draws the grid of the loaded model and moves to it (77fc0c2)
- **ui:** tooltip names the cell on Spatial Results, Map Viewer and Map Builder; one viridis ramp (5ca370c)
- **ui:** overlay classes from every time step; a failed read is not remembered (8fdb839)
- **ui:** Domain map tooltip names the cell; overlays get a value legend, in view (84bb9dc)

### Chores

- **data:** private data pointer for the baltic_lagoons_fine maps-only model (1ac610b)

### Other

- Merge pull request #519 from razinkele/feat/baltic-lagoons-fine-maps (a84f5b3)
- Merge pull request #518 from razinkele/fix/map-builder-draws-grid (7b22fa9)
- Merge pull request #517 from razinkele/fix/map-pages-tooltip-ramp (e2c03f8)
- Merge pull request #516 from razinkele/fix/domain-map-tooltip-legend (461334c)

### Tests

- **ui:** say where the Domain map browser tests run (2a0a9b9)

## [1.63.0] - 2026-12-22

### Features

- **demo:** list the Baltic model with the Curonian Lagoon (baltic_lagoons, experimental) (7bd685e)

### Chores

- **data:** private data pointer for the baltic_lagoons model (d568881)

### Other

- Merge pull request #514 from razinkele/feat/baltic-lagoons-model (54bc2b4)
- README (1ce020c)

### Tests

- **baltic_lagoons:** an input path that resolves outside the model folder fails the folder test (0f7d2e3)

## [1.62.0] - 2026-12-09

### Features

- **engine:** background-species biomass read by year (5914143)
- **engine:** plankton (LTL) forcing read by year when its steps per year are declared (6af0ba8)
- **engine:** oxygen and temperature forcing read by year (45615de)

### Bug Fixes

- **engine:** review round on forcing by year (empty files, nonpositive declarations, legacy LTL keys, warnings) (8cee043)

### Other

- Merge pull request #511 from razinkele/feat/forcing-by-year (c012d06)

## [1.61.0] - 2026-12-08

### Features

- generate a fishing history as one catchability matrix per period (ce1998e)
- **engine:** catchability by year and season on the fleet path (a574b88)

### Bug Fixes

- second review round on the catchability schedule and its generator (877209f)
- **engine:** the fishery loaders work again without the run's length (029816d)
- review findings on the catchability schedule and its generator (f11b05a)
- **fishing-history:** say which reference years were used; keep provenance (0b1f68f)
- **engine:** refuse scheduled matrices whose fleet columns differ (afe24cb)
- **engine:** read the catchability schedule keys whatever their case (bb9b8b2)
- **java-staging:** never rewrite a matrix outside the staged copy (1f739a7)

### Other

- Merge pull request #509 from razinkele/feat/fishery-catchability-schedule (acf78ba)

### Tests

- the frozen key list names the catchability keys (12329af)

## [1.60.0] - 2026-12-07

### Features

- **ui:** Run page status panels as pure views (M3 tenth step) (dfbfde0)

### Other

- Merge pull request #506 from razinkele/feat/ui-run-views (ce54ee0)

## [1.59.0] - 2026-12-07

### Features

- **ui:** movement-map ages shown again; Grid overlay choices as a pure helper (M3 ninth step); sensitivity store follows the history override (3e799ba)

### Bug Fixes

- **ui:** an overlay file that cannot be resolved is skipped, not fatal (88a3a82)

### Other

- Merge pull request #504 from razinkele/feat/ui-bundle-next (a96fb58)

## [1.58.0] - 2026-12-07

### Features

- **ui:** tests keep runs out of data/history; last literal colour a token; Calibration live panels as pure views (M3 eighth step) (0c56ea0)

### Other

- Merge pull request #502 from razinkele/feat/ui-test-isolation (6817ad8)

### Tests

- **e2e:** Scenario Diff fixtures write to the history the app reads; empty override counts as unset (1ef06d8)

## [1.57.0] - 2026-12-06

### Features

- **ui:** last inline colours become theme tokens (M1 done); Results chart choice as pure helpers (M3 seventh step) (115b1a8)

### Other

- Merge pull request #500 from razinkele/feat/ui-m1-tokens (22398d1)

## [1.56.0] - 2026-12-06

### Other

- Merge pull request #498 from razinkele/feat/ui-m3-run-handlers (4710f6a)

### Refactoring

- **ui:** Run page decisions as pure helpers (M3 sixth step); fix docs e2e flake (5b2e968)

### Styling

- **tests:** ruff format test_run_page_decisions.py (65533bc)

## [1.55.0] - 2026-12-06

### Features

- **ui:** calibration outcomes as toasts; worker inputs as shared helpers (M3, M4) (11af104)

### Bug Fixes

- **copernicus-mcp:** keep legacy download filename at default depths; fix parity test for confined outputs (2142f2c)
- **copernicus-mcp:** scrub longest secret first and URL-encoded forms; close datasets on write error (652fdd3)
- **copernicus-mcp:** confine LTL/physics outputs, scrub login errors, strip dates (c1485f7)
- **copernicus-mcp:** YYYY-MM dates, confined outputs, depth in filename, no credential rewrite (328abd3)

### Chores

- **mcp:** drop copernicus-marine from .mcp.json; served by the copernicus-marine plugin (0338e90)

### Other

- Merge pull request #494 from razinkele/feat/ui-m3-run-engines-m4 (7546ee0)
- Merge pull request #493 from razinkele/fix/copernicus-mcp-master (783d198)

## [1.54.0] - 2026-12-06

### Bug Fixes

- **ui:** live map pacing sends no unchanged frame and re-checks a held one (accfab2)
- **ui:** pace the live movement map to what the browser can paint (6b28d2c)

### Other

- Merge pull request #491 from razinkele/fix/e2e-cancel-flake (9b3362b)

### Tests

- **e2e:** live map pacing timeout path, and a settle-then-silence frame check (4a54952)

## [1.53.0] - 2026-12-06

### Bug Fixes

- **ui:** single-objective NSGA-II runs save again; Spatial map and calibration records as pure helpers (M3) (2311a57)

### Other

- Merge pull request #489 from razinkele/feat/ui-cal-run-record-spatial (33ae2e2)

### Styling

- sort the spatial_map_layers import (c289501)

## [1.52.0] - 2026-12-05

### Features

- **ui:** quiet Calibration timers while idle; Grid map layers as pure helpers (H1, M3) (d5f7b46)

### Other

- Merge pull request #487 from razinkele/feat/ui-cal-poll-gate-grid-map (116be6b)

## [1.51.0] - 2026-12-05

### Other

- Merge pull request #485 from razinkele/test/e2e-parallel-isolation (eb1bf27)

### Tests

- **e2e:** isolate Scenario Diff per xdist worker; exact theme checks in the M6 test (aa91ffa)

## [1.50.0] - 2026-12-05

### Other

- Merge pull request #483 from razinkele/refactor/ui-m3-cal-grid (90a264c)

### Refactoring

- **ui:** split calibration_handlers and grid_helpers by area (M3) (fe580f1)

## [1.49.0] - 2026-12-05

### Other

- Merge pull request #481 from razinkele/refactor/ui-m3-results-run (f901b71)

### Refactoring

- **ui:** move Results and Run page helpers into their own modules (M3) (6326704)

### Styling

- **ui:** put the helper re-exports above _log (E402 under the pinned Ruff 0.9.0) (cd2a4bc)

## [1.48.0] - 2026-12-05

### Features

- **ui:** the last nine page charts update in place (M6 complete) (c0acd49)

### Other

- Merge pull request #479 from razinkele/feat/ui-batch-m6-third (b212821)

## [1.47.0] - 2026-12-05

### Features

- **ui:** nine more charts update in place; live_plotly skips hidden outputs (M6) (7599572)

### Bug Fixes

- **ui:** keep a failing live chart inside the chart; deflake the M6 e2e (af6a22d)

### Other

- Merge pull request #477 from razinkele/feat/ui-batch-m6-charts (57b4d1f)

## [1.46.0] - 2026-12-04

### Features

- **ui:** live_plotly helper; diet and F/Fmsy charts update in place (M6) (e1b4068)
- **ui:** multi-value fields get an Edit in Advanced button (M5) (a5aa486)
- **ui:** Cancel in the busy pill during a run (M4) (dc1e62a)

### Bug Fixes

- **css:** keep the light body background shorthand (M1) (6e91d13)

### Documentation

- record the M2 revert and the M1 check (70167d3)
- UI analysis progress for the M1-M6 batch (9d0f86c)

### Other

- Merge pull request #475 from razinkele/feat/ui-batch-m1-m6 (801f37f)
- Revert "refactor(css): remove 54 unneeded !important flags (M2)" (11f8da4)

### Refactoring

- **ui:** move stateless calibration helpers to calibration_helpers.py (M3) (c343974)
- **css:** remove 54 unneeded !important flags (M2) (f3ea840)
- **css:** drop 33 light-theme declarations the tokens already give (M1) (0bdbc13)

## [1.45.0] - 2026-12-04

### Features

- **ui:** inline schema-range validation on generated inputs (M5) (2de4f65)

### Other

- Merge pull request #473 from razinkele/feat/form-bounds-validation (034d065)

## [1.44.0] - 2026-12-04

### Features

- **ui:** Results empty state with a Go to Run action (L1) (97d755c)

### Other

- Merge pull request #471 from razinkele/feat/results-empty-state (f835730)

## [1.43.0] - 2026-12-04

### Features

- **ui:** Results chart updates in place; full-screen chart cards (M6) (6f27340)

### Other

- Merge pull request #469 from razinkele/feat/results-live-chart (1ddc11c)

## [1.42.0] - 2026-12-03

### Features

- **ui:** reconnect after a dropped connection; nav column width and keyboard fixes (L2/L3/L6) (37f3bdc)

### Other

- Merge pull request #467 from razinkele/feat/ui-sidebar (7ff0ec6)

### Tests

- **visual:** refresh baselines for the wider nav column (807841e)
- **e2e:** close the What's-new modal before the Results structure test clicks (6b464d1)

## [1.41.0] - 2026-12-03

### Features

- **ui:** one Results entry with Overview / Fisheries / Spatial sub-tabs (H5) (497b920)

### Other

- Merge pull request #465 from razinkele/feat/results-merged (8a863be)

### Tests

- **visual:** refresh nav_chrome baseline (Results merges Fisheries and Spatial) (3b448d4)

## [1.40.0] - 2026-12-03

### Features

- **ui:** Advanced page as a Shiny module (H4 complete) (b3ce492)

### Other

- Merge pull request #463 from razinkele/feat/advanced-module (8404974)

## [1.39.0] - 2026-12-03

### Features

- **ui:** Species page as a Shiny module (H4, fourth page) (ddbf26c)

### Other

- Merge pull request #461 from razinkele/feat/setup-module (3db89f9)

### Tests

- **e2e:** contrast probe uses the setup-namespaced switch id (625bc0e)

## [1.38.0] - 2026-12-02

### Features

- **ui:** Forcing page as a Shiny module (H4, third page) (6fce267)

### Documentation

- ENA indicators along a fishing gradient on eec_full (977bc26)

### Other

- Merge pull request #459 from razinkele/feat/forcing-module (036ec59)
- Merge pull request #458 from razinkele/docs/ena-fishing-gradient (4420930)
- ENA fishing-gradient scripts (F_MSY sweep, gradient, scorecard) (ed16cce)

## [1.37.0] - 2026-12-02

### Features

- **ui:** Food-Web Network tab on the Results page (731d397)

### Other

- Merge pull request #456 from razinkele/feat/results-network-tab (6da64f5)

## [1.36.0] - 2026-12-02

### Features

- ENA food-web network indicators from predatorPressure (Ito et al. 2023) (cf8b221)

### Other

- Merge pull request #454 from razinkele/feat/network-indicators (a16375d)

### Tests

- skip the Baltic real-run indicator test without the private data (3e70cde)

## [1.35.0] - 2026-12-02

### Features

- **ui:** Fishing page as a Shiny module (H4, second page) (5c706b2)

### Other

- Merge pull request #452 from razinkele/feat/ui-fishing-module (2fc58a8)

## [1.34.0] - 2026-12-02

### Features

- **ui:** Movement page as a Shiny module (H4, first page) (3b378ea)

### Other

- Merge pull request #450 from razinkele/feat/ui-movement-module (a56085d)

## [1.33.0] - 2026-12-01

### Bug Fixes

- **ui:** readable plain headings on the light theme (5334af4)

### Other

- Merge pull request #448 from razinkele/fix/ui-light-heading-contrast (fd49440)
- Merge pull request #447 from razinkele/fix/e2e-changelog-dismiss-retry (f147514)

### Tests

- **visual:** refresh setup baseline (FishBase heading now readable) (7409c8c)
- **e2e:** retry the changelog-modal close until it is hidden (15516ed)

## [1.32.0] - 2026-12-01

### Features

- **ui:** run simulations through an ExtendedTask bound to both Run buttons (8a64305)

### Other

- Merge pull request #445 from razinkele/feat/ui-runs-extended-task (bf724aa)

## [1.31.0] - 2026-12-01

### Features

- **ui:** Start page with the model picker; nav regrouped; light-theme muted text (f9c8e25)

### Bug Fixes

- **ui:** lock the Start page while a run is busy (7e4db7f)

### Other

- Merge pull request #443 from razinkele/feat/ui-start-section (484bdbb)

### Tests

- **visual:** refresh nav_chrome and setup baselines (d7e16a0)
- **visual:** scroll test runs on the Species page (682acda)

## [1.30.0] - 2026-12-01

### Features

- **ui:** quick wins from the 2026-12-01 UI analysis (25216e2)

### Bug Fixes

- **deploy:** prod-clone fetch must not recurse into data/private (ac94d57)

### CI/CD

- **visual:** fix the malformed step that disabled the workflow (a24998e)

### Documentation

- UI improvement analysis (2026-12-01) (25e5151)

### Other

- Merge pull request #441 from razinkele/feat/ui-quick-wins (9e027b0)
- Merge remote-tracking branch 'origin/master' into feat/ui-quick-wins (97f9e68)
- Merge pull request #440 from razinkele/fix/visual-workflow-yaml (a307949)
- Merge pull request #439 from razinkele/fix/deploy-fetch-no-submodule-recursion (fc4a8b2)

### Tests

- **visual:** refresh the Advanced page baseline (191a87f)

## [1.29.0] - 2026-11-30

### Features

- **ui:** readable model Info button; provenance in every model's description (c908ddc)

### Bug Fixes

- **calibration:** process pool workers drop crn_seeds (23246c4)
- hide the no-sea demos; move the CRN backend test to a config with sea (181a9dd)
- review on #436 - minimal predation facts, Info button contrast (17ea9ef)

### Documentation

- minimal and reduced EEC grids load with no sea cells (8e48ccb)

### Other

- Merge pull request #437 from razinkele/fix/drop-dead-grid-demos (1e2b0f1)
- Merge pull request #436 from razinkele/feat/model-info-provenance (10904c6)

## [1.28.0] - 2026-11-30

### Features

- Baltic/Curonian data move to the private submodule data/private (ea97719)
- run cleanly without the private Baltic data (c0807f6)

### CI/CD

- private-data fetch in container jobs; apptainer drops dangling links (91bdb8e)

### Other

- Merge pull request #434 from razinkele/feat/private-data-submodule (7f03b51)
- Merge pull request #433 from razinkele/feat/private-data-guards (d35b18d)

### Tests

- listed private-data modules skip even when named explicitly (d738831)
- Baltic overlay fixtures move to the private repo too (7bb96be)

## [1.27.0] - 2026-11-30

### Bug Fixes

- **c3_bioen:** herring m0 to production 14.5 cm; #424 diagnosis revised (9b68e98)
- **baltic_spatial:** map builder syncs the fishing block's seasonality (f2c147b)
- **baltic_spatial:** class-ratio effort correction, half-open rectangles (d865cbd)
- **baltic_spatial:** VMS effort uses class midpoints where the value is withheld (7d17b00)
- **baltic_spatial:** coastal nets from rectangle-spread 2007 catch + VMS seasonality (f7ba356)

### Documentation

- **#427:** sizing run, pike-perch and smelt knocked down by fishing (35fc286)
- **baltic_spatial:** diagnostics re-run on the consistent config (20b4629)
- **baltic_spatial:** diagnostics and info page on the reviewed maps (dd00b52)
- **baltic_spatial:** info page rebuilt from the corrected-map diagnostics (796ee4c)
- **baltic_spatial:** final diagnostics on the corrected maps (218de32)

### Other

- Merge pull request #431 from razinkele/fix/bioen-maturation-424 (00398a8)
- Merge pull request #428 from razinkele/feat/baltic-spatial-coastal (16f110b)
- **baltic_spatial:** corrective catch pass on the reviewed maps (04d596a)
- **baltic_spatial:** western cod x0.7 (SSB 7.95 kt, 8 Python seeds) (b90b894)
- **baltic_spatial:** re-solved on the corrected maps (joint, pass 2) (343dd92)

## [1.26.0] - 2026-11-29

### Features

- **certify:** --model to certify another Baltic example (5976e95)
- **results:** yield_by_fishery() for in-memory runs; mixed-fleet calibration driver (3853505)
- **calibration:** species-scale evaluator for mixed fleets (8d13259)
- **baltic:** 3 gear fleets (no-op restructure) (49e19c4)
- is_mixed_fleet; single-fleet tools refuse mixed-fleet configs (d5a92a9)
- 'Baltic Sea - November 2026' model with a detailed info page (a2fc96f)

### Bug Fixes

- review findings (HELCOM pull safety, coastal-net seasonality documented) (0301ab5)
- **ui:** cap the fishery panel count at the input maximum (e09a45b)
- **ui:** Fishing page shows every fishery of the loaded config (e5ad50e)
- **types:** narrow selected before demo_details (pyright) (637729c)
- **certify:** eastern cod back to assessed; certification 5/5 (597635b)

### Chores

- remove the baltic_a2 and baltic_depensation demos (12d1266)

### Documentation

- **baltic_spatial:** model info page (vs November) + pinned catchabilities (fefc157)
- **baltic_spatial:** final certification 4/5 (cod_east lowest seed 59.2 kt vs 60 kt floor) (9a92d83)
- **plan:** Baltic mixed fleets (ea6aef9)
- **spec:** sprat to ICES catch (owner) (93a0f77)
- **spec:** mixed fleets — builder-check resolutions (37674d0)
- **spec:** Baltic real fleet geography + mixed fleets (58f7779)

### Other

- Merge pull request #425 from razinkele/feat/baltic-mixed-fleets (64762e8)
- **baltic_spatial:** cod_east corrective pass (x1.12): catch 1.00x ICES (5a950b0)
- **baltic_spatial:** western cod x3.0; certification 4/5 (cod_west biomass vs SSB) (2e7c59d)
- **baltic_spatial:** western cod catchability x2.75 (SSB 7.4 kt, 8 Python seeds) (da650ae)
- **baltic_spatial:** catchabilities solved to ICES 2020-24 / Nov-2026 catches (57ab92b)
- **baltic_spatial:** catchability splits calibrated to 2007 net shares (frozen) (c925fac)
- **baltic:** HELCOM gear effort maps + seasonality (4ae9efe)
- Merge pull request #423 from razinkele/feat/baltic-nov2026-model (9e07f66)
- Merge pull request #422 from razinkele/fix/cod-east-assessed (980feb7)
- Merge pull request #421 from razinkele/chore/remove-broken-baltic-variants (be83210)

### Refactoring

- spatial mixed fleets become their own model, baltic_spatial (f14e486)
- **validate:** nominal F over fleets; realised_f helper (5413565)

### Styling

- ruff format (a38075d)

### Tests

- **baltic_spatial:** engine reads 4 quarterly maps per fleet + seasonality; C# sweep record (73a7e03)
- percid F and F_MSY sweep tests follow the mixed-fleet Baltic (413ca80)

## [1.25.0] - 2026-11-29

### Features

- **baltic:** SP1b re-solved after the cod_west/flounder change (331b05d)
- **baltic:** western cod and flounder to their ICES states (2d4147c)
- **certify:** cod_east indicative by explicit override (1120616)

### Bug Fixes

- review findings (150-yr evidence committed, stale note flagged, M marked unsourced) (8955cde)
- advisor checks — cod_east decline (not cycle), variants, driver default (798eeba)

### Documentation

- Baltic western cod + flounder report; replace unsourced 'lower demand' (d72fba2)
- **spec:** Baltic western cod + flounder to their ICES states (a25b409)

### Other

- Merge pull request #419 from razinkele/diag/cod-west-flounder (b4ee421)
- fleet-rate sweep tool + cod_west and flounder sweeps (3caa856)

### Styling

- unused variable in fleet_rate_sweep (30e0317)

### Tests

- cod_west leaves F_KNOWN_EXCEPTIONS (fsh0 0.85 vs ICES ~0.9) (52eeec1)

## [1.24.0] - 2026-11-29

### Features

- **baltic:** SP1b re-solved after fleet recal; stickleback band re-derived (657b065)
- **baltic:** fleet rates re-solved to ICES 2020-2024 catch (6d866ab)
- **scripts:** fleet-rate recalibration driver + 2020-24 baseline (5297f99)
- **calibration:** fleet-rate solver (sweep + lower-root bisection) (1460470)
- **baltic:** ICES targets on the 2020-2024 window (e9e3848)

### Bug Fixes

- final-review findings (zero-catch solver, report wording) (6140f49)

### Documentation

- Baltic fleet-rate recalibration report (131d2af)
- **plan:** Baltic fleet-rate recalibration (83bc54e)
- **spec:** Baltic fleet-rate recalibration to ICES 2020-2024 (e755299)

### Other

- Merge pull request #417 from razinkele/feat/baltic-fleet-rate-recal (46413a7)

## [1.23.0] - 2026-11-28

### Features

- Baltic writes map outputs; Spatial Results shows only maps (04c9659)

### Documentation

- Baltic model vs ICES assessments and advice (2026-11-28) (006c4f9)

### Other

- Merge pull request #414 from razinkele/feat/spatial-results-baltic (02ceaee)
- Merge pull request #415 from razinkele/docs/baltic-ices-check-2026-11-28 (c9c049f)

### Styling

- ruff format test_java_background_staging (a90bc57)

## [1.22.0] - 2026-11-27

### Features

- **ui:** start a run from a restart file (Run page) (8b82277)

### Other

- Merge pull request #412 from razinkele/feat/run-restart-input (a9d8be8)

## [1.21.2] - 2026-11-27

### Bug Fixes

- **ui:** server-driven modal dismiss survives the fade-in (927a41a)

### Documentation

- **readme:** bring the Status section up to date (v1.21) (f35f165)

### Other

- Merge pull request #409 from razinkele/test/e2e-modal-waits (42478e5)
- Merge pull request #410 from razinkele/docs/readme-status (0d39e93)

## [1.21.1] - 2026-11-27

### Documentation

- **readme:** restart files section (v1.21.0) (1286283)

### Other

- Merge pull request #407 from razinkele/docs/readme-restart (280f52f)

## [1.21.0] - 2026-11-26

### Features

- restart files in Java's format, Python and C# (#120 follow-up) (4d4f433)

### Bug Fixes

- **restart:** no '..' literal for the key scanner (os.pardir) (fdedf3d)
- **restart:** validate restart files and paths (security review) (3f33cc7)

### Other

- Merge pull request #405 from razinkele/feat/restart-files (d799814)

## [1.20.2] - 2026-11-26

### Documentation

- **perf:** three-engine benchmark on v1.20.1 (Numba pin + NetCDF fix); README table (b2e4290)

### Other

- Merge pull request #403 from razinkele/docs/perf-2026-11-26 (2023c8c)
- ci/deploy: warm the Numba cache (Numba 0.65 compiles ~90 s cold) (62f076f)

## [1.20.1] - 2026-11-26

### Performance

- open NetCDF by backend class (no xarray plugin scan); follow-up findings (59cd5bb)

### Other

- Merge pull request #401 from razinkele/perf/env-and-collection (1b5fef6)
- pin numba <0.66 (0.66+ runs the mortality kernels ~50% slower) (6930cd6)

## [1.20.0] - 2026-11-25

### Features

- output.start.year honoured (UI refuses empty runs), BoB inert keys, additional mortality by size (e640be7)

### Bug Fixes

- library code that shortens a run keeps its outputs (start year reset when beyond the run) (8c3202c)

### Other

- Merge pull request #399 from razinkele/feat/bob-keys (4125ae5)

## [1.19.1] - 2026-11-25

### Documentation

- **perf:** re-measure Java/Python/C# on EEC (v1.19.0); README table updated (24cc98d)

### Other

- Merge pull request #397 from razinkele/docs/perf-2026-11-25 (82280c2)

## [1.19.0] - 2026-11-25

### Features

- **outputs:** staged diet (Java output.diet.stage.*) in Python and C# (aeaec2c)

### Other

- Merge pull request #395 from razinkele/feat/staged-diet (c490dc7)
- **outputs:** staged diet in the Python engine (C# next) (6e57274)

## [1.18.0] - 2026-11-25

### Features

- **outputs:** honour output.file.prefix; readers detect the run's prefix (77e1bb5)

### Other

- Merge pull request #393 from razinkele/feat/output-file-prefix (82e17be)

## [1.17.0] - 2026-11-25

### Features

- **outputs:** yield by fishery in Python and C#; output.fisheries.enabled inert (8a3b5dc)

### Other

- Merge pull request #391 from razinkele/feat/yield-by-fishery (4974c43)
- Merge remote-tracking branch 'origin/master' into feat/yield-by-fishery (64c56ee)

## [1.16.0] - 2026-11-25

### Features

- **outputs:** yield by size, catch mean size/TL, mortality by size in Python and C# (b59fa0e)

### Other

- Merge pull request #389 from razinkele/feat/outputs-catch-families (9716d50)

## [1.15.0] - 2026-11-25

### Features

- **outputs:** biomass by TL, mean size by age, mean TL by size in Python and C# (6b2ae2c)

### Bug Fixes

- **outputs:** literal switch keys so the key validator sees them (b02e7fe)
- **outputs:** validate distribution bins, parse them only for enabled families (42be089)

### Other

- Merge pull request #387 from razinkele/feat/outputs-state-distributions (c259ba3)

## [1.14.1] - 2026-11-24

### Bug Fixes

- **types:** fishing_map's Optional return at the two lookups that never pass None (6c92dc5)
- **fishing:** normalise fishing maps as Java does (G5), in both engines (45f1ae8)

### Other

- Merge pull request #385 from razinkele/fix/fishing-map-normalisation (0707d60)

## [1.14.0] - 2026-11-24

### Features

- **csharp:** per-fishery fishing in the C# engine (bundle contract 3) (a5da813)
- **fishing:** per-fishery fishing path (Java's model) for configs per-species arrays can't represent (f20a64e)

### Bug Fixes

- **#123:** don't list Java-only keys whose value already matches, or dead grid keys (ad593f6)

### Other

- Merge pull request #383 from razinkele/feat/per-fishery-csharp (1efb8df)
- Merge remote-tracking branch 'origin/master' into feat/per-fishery-csharp (224aa00)
- Merge pull request #382 from razinkele/fix/inert-matching-and-grid (ad8a91f)

### Tests

- per_fishery_fishing joins the implemented C# features (b8da08b)
- Baltic lists 19 Java-only keys once the fishery-map keys are read (33afa5d)

## [1.13.1] - 2026-11-24

### Bug Fixes

- **#123:** warn only on Java-only keys that can matter; honour cutoff.enabled; reject stage.structure=size (3e369aa)

### Other

- Merge pull request #380 from razinkele/fix/issue-123-signal (94a076c)

## [1.13.0] - 2026-11-24

### Bug Fixes

- **genetics:** pass imax_school to _mortality only when a trait evolves it (65d44af)
- **genetics:** evolving imax acts in mortality; validate trait targets; warn without bioen (fd21e7b)
- **validator:** find resources by species.type at any index (Benguela sp300+) (45b9465)

### Other

- Merge pull request #378 from razinkele/fix/genetics-imax-and-validation (d4a1684)
- Merge pull request #377 from razinkele/fix/validator-typed-resources (718fa31)

### Styling

- ruff format (7b43089)

### Tests

- economics+genetics fixture used the unread target 'ingestion_rate' (7972b17)
- **fie:** re-diagnose the FIE xfail -- imax now acts (A/B 2.20x vs 1.0000 pre-fix); remaining gap is selection strength (fdb2cbf)

## [1.12.0] - 2026-11-22

### Bug Fixes

- test-env robustness, pandas deprecations, last pyright error (abbb464)
- address CodeRabbit review on #374 (b930772)
- **types:** PyVisNetworkController handle typed Any (library defines it twice) (27dd42a)
- **types:** explicit nlargest keywords in trophic tooltip (2a4ad6c)

### Chores

- pyvis-optimized>=5.0, drop pre-1.9.2 shiny_deckgl legend shim, document micromamba dev env (b14b7e5)

### Documentation

- **CLAUDE.md:** dynesty now in the shiny env; how to add packages there (b23c7b7)
- **CLAUDE.md:** working pytest invocation for the micromamba shiny env (6e5e6c0)

### Other

- Merge pull request #375 from razinkele/fix/test-env-and-warnings (b4ab2d9)
- Merge pull request #374 from razinkele/feat/ui-contrast-and-lib-features (88e098c)
- switch rows as flex so long labels wrap beside the track (56791bb)
- **spatial:** percentile value filter via shiny_deckgl data_filter_extension (eaf38fc)
- **maps:** fix Reset View (NaN), drop Screenshot, series-wide bins, legend, editor theme (cda8a83)
- contrast reaches Shiny's native checkboxes/radios; accent-as-text token (1cbeb54)
- gap between check/switch controls and their labels (303d41a)
- **advanced:** multi-value arrays in input_code_editor, one element per line (45ddc45)
- **calibration:** input_task_button for Start / Validate / Sensitivity (3031bdf)
- completion toasts, themed busy indicators, trophic graph follows theme (9e0b87b)
- **results:** trophic network on pyvis.shiny native output (1710f4f)
- render.download -> render.download_button (deprecated in shiny 1.9) (f0f8e69)
- **maps:** shiny_deckgl timeline, binned palettes, reset/screenshot widgets (47d2215)
- control contrast >= 3:1 in both themes; muted text >= 4.5:1 (f83a7cc)

### Tests

- **visual:** regenerate setup/fishing/movement baselines (CI container) (3a6bb78)

## [1.11.3] - 2026-11-22

### Bug Fixes

- **ui:** review: a heading named like an earlier suffix gets its own id (ae96a03)
- **ui:** README and CHANGELOG links work in the app, and their pictures load (2dcf550)

### Documentation

- **readme:** Python and C# measured on the Baltic model (af405f9)

### Other

- Merge pull request #372 from razinkele/docs/readme-baltic-python-csharp (7411872)
- Merge branch 'master' of https://github.com/razinkele/osmopy into docs/readme-baltic-python-csharp (65425db)
- Merge pull request #371 from razinkele/fix/about-page-links (0c48254)

## [1.11.2] - 2026-11-22

### Bug Fixes

- **bench:** review: count the partial last window, fail a run that left no outputs (4e4d7b3)
- **deploy:** resolve the ref before deleting the C# build (8184288)
- **deploy:** releases rebuild the C# engine, and a deploy that removes it says so (6acfa64)
- **deploy:** review: a build that cannot be removed is not reported as removed (e10ead8)
- **deploy:** a C# deploy restarts once more and requires the app to offer the engine (b8e509f)

### CI/CD

- **e2e:** the browser job also starts for README.md and CHANGELOG.md (86a8765)
- **e2e:** correct the header's claim about the release PR's run (ac9993d)
- **e2e:** the browser job starts for any change in the osmose package (f646769)
- **e2e:** the browser job also starts for engine, results and data changes (7013912)
- **e2e:** the path filter covers both e2e helper modules (f0be968)
- **e2e:** run every browser test, not 4 of the 22 files (06cccfc)
- test the shiny and shiny_deckgl versions production runs (e1991c6)

### Documentation

- **readme:** Java, Python and C# measured on the same model (ed29bc7)
- **release:** a C# engine error does not always mean prod runs without the engine (b344c2d)

### Other

- Merge pull request #369 from razinkele/docs/readme-three-engine-benchmark (da9d615)
- Merge pull request #368 from razinkele/fix/deploy-warn-csharp-removal (c920fbb)
- Merge pull request #367 from razinkele/fix/deploy-csharp-restart (fe87b20)
- Merge pull request #366 from razinkele/ci/e2e-trigger-readme-changelog (4a4a965)
- Merge pull request #365 from razinkele/ci/e2e-trigger-all-osmose (bf6b41b)
- Merge pull request #364 from razinkele/ci/e2e-trigger-engine-results-data (2ad29bf)
- Merge pull request #363 from razinkele/ci/e2e-all-files (794c730)
- Merge pull request #362 from razinkele/ci/align-shiny-deckgl-with-prod (e823a4d)

### Tests

- **deploy:** run the restart-and-check block with stubs; say 000 once (28dfccf)
- **visual:** the stale-scroll test asserts the page is past the rail's top (950af0b)
- **visual:** every capture starts from the top of the page (0647ec4)

## [1.11.1] - 2026-11-21

### Bug Fixes

- **deploy:** review: --no-user, safe clone repair, split recovery (cd18e8e)
- **deploy:** Step 0 changes a package only below its floor (9eabbd6)

### Documentation

- **deploy:** clone repair lists untracked state as shiny, and its rollback (97161d5)

### Other

- Merge pull request #360 from razinkele/fix/deploy-floor-only (7194abf)

## [1.11.0] - 2026-11-20

### Features

- spawning deaths count in the carbon carcass pathway (review) (24af633)
- **csharp:** bundle contract version 2 for the nine-wide result buffers (review) (51d709c)
- **csharp:** the C# engine carries the ninth cause too (always zero) (036a6bb)
- **csharp:** the C# engine carries the ninth cause too (always zero) (59737bb)
- **engine:** OSMOSE 4.4.x output regions (#137) (419a6b9)
- **engine:** movement maps from NetCDF files, movement.netcdf.enabled (#137) (e27c0fe)
- **engine:** OSMOSE 4.4.x post-reproduction (semelparous) mortality (#137) (16cba1e)
- **engine:** OSMOSE 4.4.x gradient movement (#137) (23a13f6)
- **engine:** OSMOSE 4.4.x simplified (lite) bioenergetic model (#137) (4fa3d58)
- **engine:** OSMOSE 4.4.x's ninth mortality cause, SPAWNING, in every output (#137) (46ea2ab)
- **engine:** OSMOSE 4.4.x mortality multiplier and seasonality, and the neonate scenario (#137) (ce169ae)
- **engine:** OSMOSE 4.4.x density-dependent larval mortality (#137) (afc6e62)
- **engine:** species.is.enabled (OSMOSE 4.4.1, #137) (fe47ea7)
- **engine:** OSMOSE 4.4.0's stochastic maturity ogive (#137) (116ad21)
- **engine:** three OSMOSE 4.4.x keys (#137): school multiplier, log background multiplier, resource variable name (48c9733)
- **engine:** the log form of a predator's share of a resource (OSMOSE 4.4.0, #137) (ec43ad8)
- **genetics:** offspring inherit on the standard reproduction path, as in Java 4.4.1 (#338) (6a78efa)
- **csharp:** depletable resources; the baltic_a2 demo runs (plan task 3.1) (225c530)
- **csharp:** the depensation recruitment gate (plan task 3.6, that gate only) (748bcec)
- **csharp:** the growth cap and immobile species run on the C# engine (task 2.2 leftovers) (52b8902)
- **engine:** OSMOSE 4.4.x keys simulation.fixed.seed.enabled and simulation.kill.if.no.school.enabled (#137) (7f8ab97)
- **validation:** a cell that is one number on every arm is listed, not counted (owner's amendment) (462c090)
- **calibration:** calibrate_baltic.py --engine csharp (G2: opt-in, script unblocked) (9089bff)
- **validation:** C# engine 2.8 - Baltic cross-check harnesses and the record for gate G2 (af0149b)
- **ui:** C# engine 2.7 - the UI offers three engines (a070d80)
- **engine_cs:** C# engine 2.6c - the diet; full_outputs implemented, stock configs run (5a2d326)
- **engine_cs:** C# engine 2.6b - distributions by age and size, SSB, yield in numbers, mean size and TL (0e40e6e)
- **engine_cs:** C# engine 2.6a - life-stage outputs and per-step rates (d77f52d)
- **engine_cs:** C# engine 2.1 - background species; Baltic runs with minimal outputs (580334b)
- **engine_cs:** C# engine 2.4 - the salinity movement gate (510ca7f)
- **engine_cs:** C# engine 2.3 - recruitment: the four curves, the seeding mode, the RV gate (345dcc9)
- **engine_cs:** C# engine 2.5 - bottom oxygen scales a resource's carrying capacity (287da1b)
- **deploy:** package the C# engine with a deployment self-test (task 1.13) (21e1e6a)
- **perf:** C# engine EEC performance per spec 10.4 (task 1.11) (0c3e1d1)
- **validation:** criterion 1 uses a Bonferroni interval (owner decision); EEC and BoB pass (5eb347c)
- **engine:** C# engine task 1.12 - choosing the engine by name (2ac5adf)
- **scripts:** the C# engine's ensemble acceptance in cross_engine_parity_440 (task 1.10, part 2) (8032e75)
- **validation:** the ensemble-equivalence rule of the C# engine spec (task 1.10, part 1) (19607c2)
- **engine_cs:** C# engine task 1.9 - parallel cells and movement, deterministic (b500a81)
- **engine_cs:** C# engine task 1.8b - CSharpEngine, the bridge's run, and core implemented (8947828)
- **engine_cs:** C# engine task 1.8a - the step pipeline, outputs and record windows (f1019a3)
- **engine_cs:** C# engine task 1.7 - life cycle (floor, growth, aging, reproduction) (09827c4)
- **engine_cs:** C# engine task 1.6 - movement (5ab1da5)
- **engine_cs:** C# engine task 1.5 - one whole mortality step and the death-accounting check (ff3531d)
- **engine_cs:** C# engine task 1.4 - typed model parameters and per-step preparation (cb2de4d)
- **engine_cs:** C# engine task 1.3 - SchoolStore with the one-pass Regroup (af6c3d7)
- **engine_cs:** C# engine task 1.2c - movement tables, random domains, result buffers (b95c9aa)
- **engine_cs:** C# engine task 1.2c (part) - resource tables (51ed916)
- **engine_cs:** C# engine task 1.2b - bundle builder: fishing and reproduction tables (968892f)
- **engine_cs:** C# engine task 1.2a - bundle builder: header and static tables (bd04f32)
- **engine_cs:** C# engine task 1.1 - feature catalogue, key coverage, EngineParameters header (69e59ad)
- **engine_cs:** C# engine task 0.3 - the parameter bundle and its file format (c7eef0b)
- **engine_cs:** C# engine task 0.5 - counter-based Philox4x64-10 draws (c350367)
- **engine_cs:** C# engine Phase 0.1+0.2 - skeleton, build, CI job, pythonnet bridge spike (6f58fab)

### Bug Fixes

- review of #355 - map patterns searched in every data directory, frame schedule in the guide (8b8cb94)
- review of #357 - cleaned-name maps, per-species region files skipped by the readers (97590e8)
- NetCDF map land cells are NaN, as Java's GridMap stores them (review) (912eb57)
- review of #354 - the whole-grid candidates in Java's ocean-cell order (baecc9d)
- review of #353 - infinite temperatures and an optimum on a limit refused (b09670a)
- **security:** NetCDF map paths resolved like every other data file (4e1e740)
- review of #352 - scenario chosen before parsing, by-step species skipped, finite values (a1f4a5e)
- review of #350 and #351 - bioenergetics refused, Java's reading of the switch (4bd1529)
- **engine:** depletable regrowth starts from the capacity at most, in both engines (#337) (3cf21e1)
- no plain background multiplier next to a log one in a 4.4.x config; larval row wording (48315bf)
- **engine:** the log-form key is read as Java reads it; parity note for #343 (c9d60fb)
- **types:** the bioenergetic report also holds float parent weights (3508f2f)
- **genetics:** seed allele pools with a stable hash of the trait name (#344) (4a58229)
- **genetics:** under bioenergetics a parent weighs the eggs it released, as in Java (2014f8c)
- **genetics:** the missing-parents error says what sets gonad weight (#338) (022885d)
- **engine:** seed every species for the longest lifespan when the seeding period is unset (#334) (c2495c6)
- **engine:** the depensation term stays finite when a power overflows (review of #335) (08fe681)
- **engine:** the diet's prey axis is focal, background, resources (#322) (5200660)
- **results:** a grid lying on its side, and a heatmap with no numeric pair (review) (f91a952)
- **results:** split a diet column where the matrix says, not at the first underscore (#329) (096854e)
- **engine:** a time-series file with no rows is an error, not a hang (67b49c0)
- **engine:** time-varying mortality files set in a config are read (#297); the validator knows them and the fleet keys (80d0848)
- **ui:** a run-panel override reaches the Python and C# engines whatever its case (657fef4)
- **engine_cs:** Benguela runs on the C# engine; incoming flux is refused when used, not when switched on (b527673)
- **calibration:** a run reads its own engine's earlier results first, and says when it does not (49c760e)
- **validation:** a gap in an output that always exists fails the families ensemble (679e720)
- **validation:** an output one engine filled with zeros fails the families ensemble (680861d)
- **validation:** the families ensemble fails when an engine omits an output; three more review fixes (4620c47)
- **ui:** an unreadable or failing C# probe must not stop the app; the run gate sees the overrides (f84c590)
- **ui:** the live pane says it is Python-only whatever an earlier run left; cancel from a thread tested (48808b8)
- **engine_cs:** two tests outside the C# files that the full_outputs flip changed; review (15f0a0b)
- **engine_cs:** a Java-only output key with an index-like segment; Bay of Biscay end to end (e840fb1)
- **perf:** the A/B harness picks its gate by the config FILE and resolves the path (cf02af9)
- **deploy:** address review on the privilege fix (5ad96df)
- **deploy:** run the shiny child without a controlling terminal (dcae6d3)
- **deploy:** root never executes or writes through shiny-owned paths (bd54f63)
- **deploy:** stage and self-test the C# build before activating it (review) (615f19e)
- **deploy:** build the C# engine as the service user, not root (6e7d6f4)
- **validation:** rounding residue is not spread; pairwise diagnostics and raw replicates (b6ad85c)
- **validation:** type the KS result and the per-criterion counts for pyright (5c6c5c1)

### Performance

- **engine_cs:** a run collects its own arrays before it returns (memory budget) (cadd9c4)
- **csharp:** the A/B harness takes a config; an indicative Baltic reading (e9c8580)
- **csharp:** the C# path no longer imports Numba (peak memory budget) (75bcb89)
- **calibration:** matched-budget optimizer comparison harness + pre-stated rule (item 5b) (6f82641)

### Documentation

- **perf:** the regrowth fix against the refit arm and the shipped demo (110da7f)
- **perf:** the stacked ensemble note says what the pooled interval excludes, and what it does not (ce8ac17)
- **perf:** the stacked ensemble note: one open cell (pikeperch), and a claim corrected (ea22eee)
- **perf:** depletable resources with the oxygen coupling: a failed ensemble, traced to its seeds (39b7f9e)
- four comments still said the depletable and depensation demos are Python-engine only (a637373)
- **engine:** what else the seeding-period fix touches, and a bytecode misreading corrected (#334) (0bdb1c1)
- **csharp:** the plan records gate G2 and the state of Phases 2 to 4 (aceed9e)
- **perf:** the Benguela note's commands use the project's interpreter (3c1691e)
- **validation:** the families ensemble at 32 replicates; constant cells are listed, not hidden in the count (2ce2ce2)
- **validation:** the calibration comparison with its control (64f2162)
- **validation:** the memory claim for G2 says what was measured (15a4e18)
- **validation:** the gate and the memory budget on the final code; a calibration generation on Baltic (73f9087)
- **claude:** the UI's three engines are asked about by predicate (1eb45c1)
- **perf:** an indicative Baltic equivalence ensemble (8 reps x 5 yr): PASS (1cd9e90)
- **perf:** the Baltic gate is measured with minimal outputs (spec 10.4) (01c33e8)
- **csharp:** record the owner's decisions: bundle budget reading, G1 = GO (76d342e)
- **csharp:** Phase 1 acceptance cross-check (the plan's deliverable) (884c8d8)
- **perf:** C# vs Python ensemble equivalence, EEC and Bay of Biscay (task 1.10) (52bc6eb)
- **perf:** G0 report - baseline check against real mortality(), draws/kernel decomposition, exact per-round minimum (05616a2)
- **perf:** 5b write-up - per-seed comparison with production, DE rep 3 flat, label the wall-time explanation as untested (f45fcdb)
- **perf:** C# engine Phase 0 spikes and the G0 report; benchmark/fixture script fixes (392a710)
- **perf:** item 5b results - matched-budget optimizer comparison; pre-stated rule orders no pair (c500292)
- **spec:** re-check D3 independently, fix the runtime-loading call, separate the two speed gates (cac15b4)
- **spec:** record the owner's answers to the C# engine open questions (9152252)
- **spec:** C# engine design spec and phased implementation plan (Fable 5.2) (ab576b7)

### Other

- Merge pull request #357 from razinkele/feat/output-regions (b1f98b0)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/output-regions (4d08c2b)
- Merge pull request #358 from razinkele/feat/semelparous (3011713)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/output-regions (afbc060)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/semelparous (7ed81f2)
- Merge pull request #355 from razinkele/feat/movement-netcdf-maps (387653c)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/output-regions (426bc71)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/semelparous (e8d7878)
- Merge pull request #356 from razinkele/feat/mortality-cause-spawning (195c18d)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/movement-netcdf-maps (8a6afcc)
- Merge pull request #354 from razinkele/feat/movement-gradient (74e2ebf)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/output-regions (b91b75f)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/movement-netcdf-maps (99df27b)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/mortality-cause-spawning (83c0b89)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/movement-gradient (286914b)
- Merge pull request #353 from razinkele/feat/bioen-lite (a82c6ab)
- Merge branch 'feat/mortality-cause-spawning' into feat/semelparous (b6825e4)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/bioen-lite (e1276c2)
- Merge pull request #352 from razinkele/feat/mortality-multiplier-seasonality (9b2c9d2)
- Merge pull request #351 from razinkele/feat/larva-density-dependence (4fbdf33)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/larva-density-dependence (d4a02cc)
- Merge pull request #350 from razinkele/feat/species-is-enabled (313aa3e)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/larva-density-dependence (db9edd8)
- Merge pull request #349 from razinkele/fix/depletable-regrowth-nonnegative (13be7ac)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/larva-density-dependence (d4a57b7)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/species-is-enabled (ba9a8f4)
- Merge pull request #347 from razinkele/feat/osmose44-small-keys (51e2871)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/species-is-enabled (3999160)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/larva-density-dependence (e704bc9)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/osmose44-small-keys (70233b6)
- Merge pull request #348 from razinkele/feat/stochastic-maturity (6bb47ab)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/osmose44-small-keys (0a031ef)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/stochastic-maturity (aed3783)
- Merge pull request #346 from razinkele/feat/resource-percent-log (948c361)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/osmose44-small-keys (43721c6)
- Merge pull request #343 from razinkele/feat/genetics-standard-path-parentage (290cd38)
- Merge pull request #345 from razinkele/fix/genetics-stable-allele-seed (ed1151c)
- Merge pull request #341 from razinkele/docs/csharp-depletable-stacked (f48fc8c)
- Merge pull request #339 from razinkele/feat/csharp-depletable-ltl (e43f04d)
- Merge pull request #340 from razinkele/fix/genetics-no-parents-message (ee7fe98)
- Merge pull request #336 from razinkele/fix/seeding-period-longest-lifespan (4a2a500)
- Merge pull request #335 from razinkele/feat/csharp-depensation-gate (a8ddcc3)
- Merge pull request #333 from razinkele/feat/csharp-lmax-movement-none (e9dc4fa)
- Merge pull request #332 from razinkele/feat/osmose-44-seed-alias (08e3e03)
- Merge pull request #331 from razinkele/fix/diet-background-prey-column (b11d2b8)
- Merge pull request #330 from razinkele/fix/diet-reader-name-split (8b21ddb)
- Merge pull request #327 from razinkele/fix/engine-camelcase-keys (eba27d2)
- Merge pull request #328 from razinkele/feat/equivalence-constant-cells (dc9d5e1)
- Merge pull request #326 from razinkele/docs/csharp-plan-g2 (338dee9)
- Merge pull request #325 from razinkele/fix/run-override-key-case (e54a681)
- Merge branch 'master' of https://github.com/razinkele/osmopy into docs/csharp-plan-g2 (4a242d6)
- Merge pull request #324 from razinkele/feat/csharp-benguela (453d310)
- Merge pull request #323 from razinkele/feat/csharp-calibrate-baltic (e72d950)
- Merge pull request #321 from razinkele/feat/csharp-engine-2.8 (1558ee0)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-2.8 (49999a4)
- Merge pull request #320 from razinkele/feat/csharp-engine-2.7 (0df269c)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-2.7 (60c2345)
- Merge pull request #319 from razinkele/feat/csharp-engine-2.6c (4c2cb06)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-2.6c (f1618c6)
- Merge pull request #318 from razinkele/feat/csharp-engine-2.6b (5ff13c1)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-2.6b (95982e3)
- Merge pull request #317 from razinkele/feat/csharp-engine-2.6a (89bb96f)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-2.6a (6db2520)
- Merge pull request #316 from razinkele/perf/csharp-ab-config (41fdcee)
- Merge branch 'master' of https://github.com/razinkele/osmopy into perf/csharp-ab-config (2affc3d)
- Merge pull request #315 from razinkele/feat/csharp-engine-2.1 (969f430)
- Merge pull request #314 from razinkele/feat/csharp-engine-2.4 (c974976)
- Merge pull request #313 from razinkele/feat/csharp-engine-2.3 (655ca9e)
- Merge pull request #312 from razinkele/feat/csharp-engine-2.5 (95d2a2e)
- Merge pull request #311 from razinkele/docs/csharp-phase1-cross-check (dbf77c9)
- Merge pull request #309 from razinkele/fix/deploy-root-git (e876e83)
- Merge remote-tracking branch 'origin/master' into fix/deploy-root-git (e2a7292)
- Merge pull request #310 from razinkele/perf/csharp-builder-no-numba (af0f1fd)
- Merge pull request #306 from razinkele/feat/csharp-engine-1.13 (48c4187)
- Merge pull request #308 from razinkele/feat/csharp-engine-1.12b (fe703ce)
- Merge pull request #307 from razinkele/feat/csharp-engine-1.11 (8278cf9)
- Merge pull request #305 from razinkele/feat/csharp-engine-1.10 (1650988)
- Merge pull request #304 from razinkele/feat/csharp-engine-1.12 (06d6651)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-1.10 (1f42406)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-1.12 (5051c8f)
- Merge pull request #303 from razinkele/feat/csharp-engine-1.8 (404297f)
- Merge branch 'feat/csharp-engine-1.8' into feat/csharp-engine-1.12 (95e3665)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-1.8 (ef4e37d)
- Merge pull request #302 from razinkele/feat/csharp-engine-1.7 (7e70062)
- Merge branch 'feat/csharp-engine-1.7' into feat/csharp-engine-1.8 (5ed42ef)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-1.7 (9c981d6)
- Merge pull request #301 from razinkele/feat/csharp-engine-1.6 (32c6c92)
- Merge branch 'feat/csharp-engine-1.6' into feat/csharp-engine-1.7 (01ab2e6)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-1.6 (f9965de)
- Merge pull request #300 from razinkele/feat/csharp-engine-1.5 (ccc862f)
- Merge branch 'feat/csharp-engine-1.6' into feat/csharp-engine-1.7 (d8bf542)
- Merge branch 'feat/csharp-engine-1.5' into feat/csharp-engine-1.6 (ba0d870)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-1.5 (d7d4db5)
- Merge pull request #299 from razinkele/feat/csharp-engine-1.4 (c29c8ff)
- Merge branch 'feat/csharp-engine-1.4' into feat/csharp-engine-1.5 (c2a150b)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-1.4 (cdc783c)
- Merge pull request #298 from razinkele/feat/csharp-engine-1.1 (b0c5396)
- Merge branch 'feat/csharp-engine-1.1' into feat/csharp-engine-1.2a (143adeb)
- Merge pull request #295 from razinkele/perf/optimizer-comparison (8a16d63)
- Merge pull request #296 from razinkele/feat/csharp-engine-fixtures (5906e91)
- Merge branch 'master' of https://github.com/razinkele/osmopy into perf/optimizer-comparison (62d328b)
- **engine_cs:** make_fixtures --both writes real and zero-rate fixtures from one capture (c7370a9)
- Merge branch 'master' of https://github.com/razinkele/osmopy into feat/csharp-engine-fixtures (49ca838)
- Merge pull request #294 from razinkele/feat/csharp-engine-bundle (2cc1de0)
- Merge pull request #293 from razinkele/feat/csharp-engine-philox (45a3770)
- **engine_cs:** benchmark gates on the production (prange) kernel; work totals; scaled tier-L error (4b6d88a)
- **engine_cs:** tasks 0.4 + 0.6 - fixture capture, C# mortality kernel, oracle checks, benchmark (7fa0c8b)
- Merge pull request #292 from razinkele/feat/csharp-engine-phase0 (b6c9e59)
- Merge branch 'feat/csharp-engine-philox' into feat/csharp-engine-fixtures (6bf714e)
- fixture capture script (task 0.4) (ee6a4a3)
- Merge pull request #291 from razinkele/docs/csharp-engine-spec (6839860)
- Merge pull request #290 from razinkele/docs/rng-adjacent-seeds (ae41534)

### Refactoring

- **ui:** the C# gate and the in-process run build their config with one function (8661041)

### Styling

- **engine_cs:** ruff format __init__.py (cc6cda8)

### Tests

- gradient movement review - re-entry, species stream, salinity gate refused (303de28)
- unused names in the lite bioenergetics step test (lint) (c6a14a9)
- the additional-mortality mock says density-dependent larval mortality is off (2272c36)
- **calibration:** the depletion base is accepted on the C# engine; the refused example moves (23b7233)
- **results:** the real Baltic diet matrix is read with its own species; heatmap infers from numeric columns (c26c89f)
- **ui:** pin the Java override path at its call site (2aafc4f)
- **engine_cs:** each output switch alone through both engines; a round trip of real records (02d3041)
- **engine_cs:** stage records at 1, 2 and 14 threads, on EEC and the Baltic-derived config (f3357e7)
- **calibration:** address review on the C# calibration acceptance test (d6fe5cd)
- **calibration:** close task 1.12's acceptance for engine=csharp (4ed9d27)
- **engine_cs:** xUnit catalogue tests for core implemented (1.8b follow-up) (7e53587)
- **engine_cs:** do not assume NumPy's exp ever differs from libm's (d34cea3)
- **engine_cs:** exercise discards in the whole-step comparison (bf258d6)
- **engine_cs:** resource references built the way simulate() builds them (4fa67ff)
- **engine:** adjacent replicate seeds share no stream; settle plan section 7 (450049d)

## [1.10.8] - 2026-11-17

### Features

- **calibration:** opt-in common random numbers for the NSGA-II problem (item 5a) (ab0767e)

### Bug Fixes

- **ui:** judge bool and enum representability on the unstripped value (10552e8)
- **ui:** show raw text for bool and enum values a widget cannot represent (#277) (4d30360)

### Performance

- **engine:** opt-in minimal outputs for calibration (item 4, -8.7%) (d30884e)

### Other

- Merge pull request #288 from razinkele/perf/calibration-crn (09c38c3)
- Merge pull request #287 from razinkele/perf/output-minimal (eb056a7)
- Merge pull request #286 from razinkele/fix/unrepresentable-values (99e8107)

## [1.10.7] - 2026-11-17

### Bug Fixes

- **ui:** the browser confirms a render before its inputs are written (#283) (2e1f040)
- **calibration:** phase 14 builds on the production base (#243); pre-state the rerun (c248980)
- **data:** baltic_a2 after the cod split: cod_east mortality, resource indices (9f79d6b)
- **engine:** candidate builder falls back on NaN lengths, clamps inverted windows (b92e762)

### Performance

- **engine:** per-predator Phase 1a candidate lists, built once per step (9493ef8)
- **engine:** Phase 1a length prefilter, v2 checkpoint (index built once per step) (9371ceb)

### Documentation

- **diagnostics:** phase-14 FR identifiability rerun on the production base (#232) (bbb69e2)
- **perf:** prange candidate build does not ship; correct the prange note (44b174f)

### Other

- Merge pull request #284 from razinkele/fix/client-confirmed-render-gen (078cd1a)
- Merge pull request #282 from razinkele/fix/phase14-production-base (04e1070)
- Merge pull request #281 from razinkele/fix/baltic-a2-post-split (de8a97b)
- Merge pull request #280 from razinkele/docs/phase1a-prange-result (f442c3d)
- Merge pull request #279 from razinkele/perf/phase1a-prefilter (1a254f2)

## [1.10.6] - 2026-11-16

### Bug Fixes

- **ui:** seed only indices the config has no key for; three more write paths (1710d1b)
- **ui:** seed only from a configured count, keep re-added age-based maturity (e1efc98)
- **ui:** lock the config tabs while a run is in progress (3e3c144)
- **ui:** viewing a tab never writes an untouched input (ed8dc04)

### CI/CD

- run the edit-lock browser test in the E2E job (a1bd9f6)
- run the UI config-integrity browser tests on UI pull requests (fb5123b)

### Other

- Merge pull request #276 from razinkele/fix/lock-editing-while-busy (88b8333)
- Merge pull request #274 from razinkele/fix/tab-defaults-engine-equivalent (8ff3ca7)
- Merge branch 'master' of https://github.com/razinkele/osmopy into fix/tab-defaults-engine-equivalent (8744c70)
- Merge branch 'master' of https://github.com/razinkele/osmopy into fix/lock-editing-while-busy (112fc00)
- Merge pull request #275 from razinkele/ci/e2e-config-integrity (0cc9640)

## [1.10.5] - 2026-11-15

### Bug Fixes

- **ui:** never sync a file-upload value over a configured path (b73ec09)
- **ui:** the Grid sync must not write defaults into every loaded config (27d6135)
- **ui:** Grid/Forcing edits now save; per-table copy events; type-aware value check (3aa8e3f)
- **ui:** never sync inputs rendered for an earlier config load (8ca88a5)

### Other

- Merge pull request #271 from razinkele/fix/stale-inputs-on-reload (16d1892)

### Tests

- **e2e:** live-movement test selects cod_west (Baltic cod was split E/W) (bb40f65)

## [1.10.4] - 2026-11-15

### Bug Fixes

- **ui,config:** never replace an unparseable value with the default; accept a lone separator on array fields (8a761da)
- make comma arrays key-aware; keep bounds usable as calibration ranges (6b51111)
- **ui,config:** treat per-stage arrays as the engine does; correct two schema bounds (33804fb)

### Other

- Merge pull request #269 from razinkele/fix/multivalue-comma (b15ec41)

## [1.10.3] - 2026-11-15

### Bug Fixes

- **schema:** drop the 1.0 cap on reproduction.rv.gate.ref (29add34)

### Other

- Merge pull request #267 from razinkele/fix/rv-gate-ref-bound (dbdd75a)

### Tests

- validate demos the way the UI does; excuse only benguela's known errors (03abb92)

## [1.10.2] - 2026-11-15

### Bug Fixes

- **perf-probe:** undefined occupancy statistics are null, never NaN (6fe002f)
- **perf-probe:** count steps with no school as zero in per-step means (70f3f14)
- **calibration:** DE checkpoint re-eval runs in a forked child with forked workers (c176197)
- **perf:** sweep harness rejects worker counts outside the pool's 1..32 clamp (a9dcab1)
- **perf:** apply the worker thread rule in the children, never a forking parent (a70fdb3)

### Performance

- engine worker pools apply max(1, physical // W) Numba threads per worker (3e370bd)
- worker x threads-per-worker sweep harness (perf plan item 1) (a3404c1)

### Documentation

- **perf:** qualify #264's coverage and the Phase 1a ceilings; probe scrubs GIT_* env (e768ea0)
- **perf:** split Phase 1a into testing vs eligible-prey work; prefilter ceiling 11-13% (1c04fd9)
- **perf:** Phase 1a scan costs ~25% of one-thread mortality time (perf plan item 6) (f3b8fce)
- **perf:** item 4 note cites only the checks that can see the collector (bdc56da)
- **perf:** Baltic serial tail profile; life-stage bincount not shipping (perf plan item 4) (124646a)
- **perf:** years 6-10 eligible fraction is 11.8%, not 11.9% (84d9682)
- **perf:** Baltic cell occupancy and predation pairs (perf plan item 3) (61de752)
- **perf:** plan item 2 -- Baltic movement is the serial seeded kernel; no code change (9548ef2)
- **perf:** pre-state the worker x thread sweep (perf plan item 1) (a2d9b1b)
- **baltic:** v1.10.1 notes -- herring C4 row unattributed, ratio bound, seeding mode measured (3d56a9f)
- **baltic:** SMS v1.10.1 section does not attribute sprat's juvenile-rate change (b49e109)
- **baltic:** re-run the stale Baltic results on v1.10.1 (5d56ee4)
- **perf:** review the performance plan; revise it to the findings (c526eef)
- **perf:** add the performance optimization plan draft as received (0119c53)

### Other

- Merge pull request #265 from razinkele/docs/perf-item6-phase1a-cost (0bc1509)
- Merge pull request #263 from razinkele/docs/perf-item4-serial-tail (62d7fda)
- Merge pull request #262 from razinkele/docs/perf-item3-occupancy (4e117d5)
- Merge pull request #264 from razinkele/test/output-parity-baseline (819ddef)
- Merge pull request #260 from razinkele/fix/de-checkpoint-fork-safety (dd19643)
- Merge pull request #261 from razinkele/docs/perf-item2-movement (40250ae)
- Merge pull request #259 from razinkele/perf/worker-thread-sweep (f288de7)
- Merge pull request #258 from razinkele/docs/baltic-refresh-v1.10.1 (07681b9)
- Merge pull request #257 from razinkele/docs/perf-plan-review (664be2e)

### Tests

- fixed-seed parity for every output the core baseline omits (c52210d)
- check the checkpoint's evaluator through run_calibration, not by substring (bef9603)

## [1.10.1] - 2026-11-14

### Bug Fixes

- **ui:** re-render the species table after copying species 0 (03c3f42)
- **ui:** age-based maturity is decided from the config in sync and copy (a7d51ce)
- **bioen:** age-based species keep a maturity length for bioen (fb41e74)
- **ui:** rendering the species table no longer imposes a maturity age of 3 yr (eeab880)
- **validation:** SSB is scored even without a biomass series; pin magnitude_factor (6c9bc30)
- **validation:** footer for an all-no-verdict run; README says SSB envelope (47d0778)
- **validation:** compare model SSB, not biomass, with the ICES SSB envelope (4ca3f47)

### Documentation

- **baltic:** pre-stated note names the right SP1b test file (before any run) (31658de)
- **baltic:** pre-state the sprat maturity-age criteria (95e1b34)
- **baltic:** SMS addendum points its validator follow-up to #253 (2db85fe)
- **baltic:** attribution note names v1.9.0 where it said 'current' (2bff895)
- **baltic:** C4 attribution stated as unmeasured; label 6 flagged as refuted; safe reproduce path (3f0ffbc)
- **baltic:** C4 re-run on v1.10.0 -- both cod responses now clear signals (87f24e7)
- **baltic:** B2 re-run on v1.10.0 -- herring now -50% / -71% under warming (b45d9e1)
- **baltic:** Java cross-check and SMS M2 re-run on v1.10.0 (5b8bdbc)
- **baltic:** mark the v1.9.0-era herring notes as historical since v1.10.0 (922075b)

### Other

- Merge pull request #255 from razinkele/calib/baltic-sprat-maturity-age (9dfbee6)
- Merge remote-tracking branch 'origin/master' into calib/baltic-sprat-maturity-age (afb5553)
- Merge pull request #254 from razinkele/fix/ui-maturity-defaults (5705d35)
- **baltic:** sprat matures by age only (1 yr); SP1b re-solved (b0858e4)
- **baltic:** sprat maturity age 1 yr (f199afe)
- Merge pull request #253 from razinkele/fix/validator-ssb-vs-ssb (e835e1e)
- Merge pull request #252 from razinkele/docs/baltic-refresh-v1.10.0 (dacc853)

### Tests

- **e2e:** Baltic sprat's maturity-size cell renders age-based (33e79ae)
- **e2e:** an age-based species 0 copied to all turns a size input age-based (28f1e33)
- **e2e:** copying species 0 refreshes an age-based destination cell (76b7f68)
- **e2e:** opening the Species tab must not impose a maturity age (a815346)

## [1.10.0] - 2026-11-12

### Bug Fixes

- **calibration:** review follow-ups on the phase-14 bound and harness (7fa16bc)
- **calibration:** phase-14 upper K bound reaches the engine; one shared phase-14 base (f782c36)

### Documentation

- **baltic:** herring recalibration note -- SP1b and test results (5176147)
- **diagnostics:** state G2's tolerance against the pre-stated 'exactly' (4a1fdab)
- **diagnostics:** G2's annual check equals a per-step one (factor is constant within a year) (9293974)
- **baltic:** herring growth and maturity against BITS and SMS data (#247) (9ac6f26)
- **baltic:** review corrections to the B2/C4 re-run notes (d70d052)
- **baltic:** C4 salinity arms re-run on v1.9.0 -- cod_east now the clearest responder (a609b1b)
- **baltic:** B2 RCP x load re-run on v1.9.0 -- herring's warming response halved (8c626d1)
- **baltic:** SMS M2 re-run on v1.9.0; the 15-yr protocol overstates cod M2 ~2x (b9e53a3)
- **baltic:** Java cross-check re-run on v1.9.0's corrected food field (fdb3aec)
- **parity:** 16-rep EEC refresh on v1.9.0 -- 66/70 equivalent, worst 1.6x (d1239be)

### Other

- Merge pull request #250 from razinkele/calib/baltic-herring-maturity-mortality (31e7f1d)
- **baltic:** pin the grid's control/reference to v1.9.0 values; save results as they finish (5accfec)
- Merge remote-tracking branch 'origin/master' into calib/baltic-herring-maturity-mortality (02ba6b7)
- **baltic:** herring maturity 14.5 cm, adult M 0.2/yr, larval rate re-fitted (#247) (070f5c0)
- Merge pull request #248 from razinkele/diag/herring-compensation (f314ae0)
- Merge pull request #249 from razinkele/docs/herring-growth-maturity-check (36e66cc)
- **baltic:** grid harness survives an extinct-herring run and saves after every run (8216772)
- **baltic:** pre-state the herring maturity + adult-mortality recalibration (#247) (1cbba80)
- **baltic:** review fixes to the herring compensation breakdown (4c59b7f)
- **baltic:** herring compensation breakdown -- the channel is spawning biomass per fish (b3c95b2)
- **baltic:** pre-state the herring compensation breakdown (A0 vs A4) (6d40b5c)
- Merge pull request #246 from razinkele/diag/b2-herring-attribution (35fc94e)
- **baltic:** review corrections to the B2 herring attribution (a85f06b)
- **baltic:** B2 herring attribution -- #236 holds the gap, no single change does (1353158)
- **baltic:** pre-state the B2 herring attribution A/B (f5774b6)
- Merge pull request #245 from razinkele/docs/baltic-b2-c4-rerun-2026-11-11 (481cf1a)
- Merge pull request #244 from razinkele/calib/phase14-fr-identifiability (562e444)
- **calibration:** report the control-gated outcome, not only the raw flags (d52e5b7)
- Merge pull request #242 from razinkele/docs/baltic-refresh-2026-11-11 (2fb3d4b)
- Merge pull request #241 from razinkele/docs/eec-parity-refresh-2026-11-11 (e1f40b0)
- **calibration:** step the K upper bound one ULP down so the engine accepts it (163da59)
- **calibration:** pre-state the phase-14 FR K identifiability test (#232) (a90b00a)

## [1.9.0] - 2026-11-09

### Features

- **calib:** targeted larval-rate solve onto the Baltic biomass targets (1d24625)

### Bug Fixes

- **sp1b:** re-solve per-stock larval rates for the corrected-LTL recalibration (fe0bae8)
- **baltic:** fold herring's autumn egg share into spring (sourced: about 1% or less today) (b499765)
- **baltic:** eastern cod spawn in SD 25 (Bornholm Basin + Slupsk Furrow) (eae0f04)

### Documentation

- **baltic:** parity was re-run after #233; biomass holds, and the yield regression is fixed in #237 (934db8a)
- **baltic:** commit the pre-stated readings; flag cross-engine parity as unverified since #233 (d1eda38)
- **baltic:** record the corrected-LTL recalibration and bring current-state docs up to date (f00ad06)

### Other

- Merge pull request #239 from razinkele/docs/parity-reverified (14c406a)
- Merge pull request #236 from razinkele/calib/baltic-corrected-ltl (55b55e1)
- Merge master into calib/baltic-corrected-ltl (after #234, #235) (377b2c8)
- **baltic:** re-fit herring and cod_west larval mortality on the corrected config (5ada81e)
- **baltic:** regenerate the LTL forcing with the corrected generator (#229) (f242063)
- Merge fix/ltl-depth-integral (#234) for the corrected LTL generator (8060137)

### Tests

- anchor the LTL coverage test's data paths to the repo, not the cwd (eedd208)

## [1.8.8] - 2026-11-08

### Bug Fixes

- **java:** fishery matrices get one trimmed row per species, not per accessibility stage (4dbcd41)
- **forcing:** integrate the LTL water column properly and fill coastal regrid holes (#229) (1fe48d8)
- **sp1b:** re-solve per-stock larval rates after the T3 + T1 engine fixes (fbb54b8)
- **engine:** no length cap at L-infinity unless species.lmax is set, as in Java (T1) (6bd4a6b)
- **engine:** a school with fewer than one fish is dead, as in Java (T3) (d40305e)

### Documentation

- **baltic:** replace the April adult-mortality values with the live ones (5754006)

### Other

- Merge pull request #237 from razinkele/fix/java-reconcile-fishery-stage-rows (7595316)
- Merge pull request #235 from razinkele/docs/baltic-adult-m-values (99d2e61)
- Merge pull request #234 from razinkele/fix/ltl-depth-integral (8c3bdf5)
- Merge pull request #233 from razinkele/fix/engine-sub-one-fish-floor (dd6642e)
- Merge master into fix/engine-sub-one-fish-floor (after #230) (71f8089)

### Tests

- say 'barely identifiable' (issue #232), not 'dead knob', for GreySeal's FR halfsat (08d8853)
- re-derive what the L-infinity fix moved; assert the thermal gate at its mechanism (9dd04e9)

## [1.8.7] - 2026-11-08

### Bug Fixes

- **sp1b:** re-solve per-stock larval rates after the herring autumn-packing removal (c36a135)
- **baltic:** stop packing every adult herring onto a 10-cell map each autumn (9f31b8e)
- **sp1b:** re-solve per-stock larval rates after the GreySeal column (682a68a)
- **baltic:** give GreySeal an accessibility column (it ate every prey at 1.0) (4a3c25d)

### Documentation

- **baltic:** source the herring autumn spawning share (about 1% or less today, not 25%) (f803808)
- **baltic:** say plainly that pikeperch and smelt are not credibly represented (5e997c2)
- **baltic:** the herring/sprat out-of-domain mortality never applies (c1940f6)
- address review on the reference-demo change (22539fd)
- make the full EEC the reference demo; say what Bay of Biscay can't do (01dcf8e)

### Other

- Merge pull request #230 from razinkele/fix/baltic-herring-autumn-packing (0011fe3)
- Merge master into fix/baltic-herring-autumn-packing (after #226, #227, #228) (ebaa3e1)
- Merge pull request #227 from razinkele/fix/baltic-greyseal-accessibility (dc315da)
- Merge pull request #228 from razinkele/docs/baltic-percid-limitation (1adb930)
- Merge pull request #226 from razinkele/docs/baltic-out-mortality-inert (31309a7)
- test+docs(baltic): guard map orientation and the removed herring packing; record every certification (be28eff)
- Merge pull request #225 from razinkele/docs/eec-reference-demo (13d5ba6)

## [1.8.6] - 2026-11-07

### Bug Fixes

- **scripts:** baltic_440_smoke finds this repo and stages like every Java run (b4799f2)
- **parity-harness:** stage Java arms through the shared staging (a383709)
- **calibration:** stage the base config for the jar on the Java path (2f49095)
- **staging:** don't copy the stage directory into itself (81eaa5f)

### Other

- Merge pull request #223 from razinkele/fix/java-staging-all-paths (9b2c0fb)

### Refactoring

- **staging:** move Java staging into osmose.java_staging (e766aa7)

### Tests

- give the migration test's calibration problem a real base config (8f1fdcb)
- **calibration:** run the opt-in cross-engine test where it can compare (df32832)

## [1.8.5] - 2026-11-07

### Bug Fixes

- **validate_engines:** stage Java's config, find the Python output, compare year means (02a24e9)
- **staging:** give the 4.3.3 jar the resource step count it requires (1fd2615)

### Other

- Merge pull request #221 from razinkele/fix/java-433-staging-and-validate-engines (feb84f2)

## [1.8.4] - 2026-11-07

### Documentation

- correct the remaining "8/8 Bay of Biscay" parity claims (738e961)
- **claude-md:** Hake's weight and abundance ratios are not factors of its biomass ratio (541a669)

### Other

- Merge pull request #219 from razinkele/docs/parity-claims-7of8 (0ad7dd4)
- Merge pull request #218 from razinkele/fix/java-parity-test-staging (031fc98)

### Tests

- **parity:** seed the Java arm so the cross-check is repeatable (7496782)
- **parity:** revive the Python-vs-Java cross-check; correct the 8/8 BoB claim (c4067b1)

## [1.8.3] - 2026-11-07

### Bug Fixes

- **movement:** random walk deals a uniform accessible cell within range (674b101)

### Other

- Merge pull request #216 from razinkele/fix/random-walk-kernel (562971e)

## [1.8.2] - 2026-11-07

### Bug Fixes

- **movement:** place unlocated "random"-method schools over their whole domain (ddcc741)

### Documentation

- **review:** record S1 placement fix (#214) and its measured null (e49c47a)
- **review:** S1 walk-kernel stay probability is per axis, not per cell (d3f7d85)
- **review:** temporal and spatial dynamics against ODD, Java 4.3.3 and literature (2a29522)

### Other

- Merge pull request #214 from razinkele/fix/random-distribution-placement (30d46a8)
- Merge master (#213) into fix/random-distribution-placement (ba5bff6)
- Merge pull request #213 from razinkele/docs/temporal-spatial-review-2026-11-07 (bf34ef7)

## [1.8.1] - 2026-11-07

### Bug Fixes

- **java:** rescale background weights to tonnes when staging for Java 4.4.x (957339f)

### Documentation

- **baltic:** Java 4.4.1 cross-check re-run after the Cormorant multiplier fix (f333895)

### Other

- Merge pull request #211 from razinkele/fix/java-background-weight-units (c560a40)
- Merge pull request #210 from razinkele/docs/java-crosscheck-2026-11-06 (ca65689)

## [1.8.0] - 2026-11-06

### Features

- **config:** OSMOSE 4.4.1 forcing-key alignment + parity status doc (#137 phase 1) (462bb09)
- **output:** background predators in dietMatrix (b9c70b1)

### Bug Fixes

- **validation:** stage predation rate as the annual median, not the mean (b9b2dd3)

### Documentation

- **output:** Java 4.4.1 writes background predators in dietMatrix (3b9359f)
- **claude:** a stage emptied completely writes inf, not just a large rate (e723ae2)
- **sms-m2:** the October juvenile sprat rate was a one-year spike (c2c7a2b)

### Other

- Merge pull request #207 from razinkele/feat/diet-background-predators (24808f8)
- Merge pull request #206 from razinkele/data/ices-2026-refresh (d90a9b7)
- Merge pull request #205 from razinkele/docs/stage-rate-inf (dfaecb1)
- Merge pull request #208 from razinkele/feat/osmose-441-phase1 (e88dda4)
- **baltic:** refresh ICES SAG snapshots to the 2026 advice (#133, #135) (f15cc3a)
- Merge pull request #204 from razinkele/fix/stage-rate-median (7b8850b)
- Merge pull request #203 from razinkele/docs/sms-m2-juvenile-spike (1467756)

### Tests

- **config:** add the 4.4.1 Java-only forcing keys to the frozen allowlist snapshot (321d4c6)
- **validation:** the --json payload keeps the stage-rate mean (review) (6160c3f)

## [1.7.0] - 2026-11-05

### Features

- **output:** background predators in predatorPressure (0d11fdd)

### Bug Fixes

- **sp1b:** re-solve per-stock larval rates after the sprat F change (1aef6ce)
- **output:** predatorPressure's last window divides by its own length (b834f1b)
- **baltic:** cod_west catch target from landings + discards incl. 2022; pin every catch row to the derivation (ffe3b98)
- **baltic:** correct bzq.27.2628's swapped catch columns; assert all flounder exclusions (review) (963e103)
- **baltic:** flounder catch target covers all four ICES stocks (468849f)
- **release:** refuse in dry-run, on [Unreleased] or a missing CHANGELOG (review) (03ed2a3)
- **release:** insert only the new CHANGELOG section on a bump (36ef09a)

### Documentation

- **sms-m2:** close the predation budget with seal and cormorant (f098476)

### Other

- Merge pull request #201 from razinkele/docs/sms-m2-background-budget (a4b6adc)
- Merge pull request #200 from razinkele/fix/pressure-partial-window (76c646a)
- Merge pull request #199 from razinkele/fix/sp1b-resolve-after-sprat-f (99eb703)
- Merge pull request #198 from razinkele/feat/predator-pressure-background (a862a06)
- Merge pull request #197 from razinkele/fix/cod-west-catch-target (a12d082)
- Merge pull request #196 from razinkele/fix/flounder-catch-all-stocks (12dad5b)
- Merge pull request #195 from razinkele/fix/release-changelog-splice (c070172)

### Tests

- **thermal-gate:** assert pikeperch at age-0 recruitment, not biomass (a763396)
- **derive:** fail on duplicate committed catch rows (review) (a298853)

## [1.6.4] - 2026-11-03

### Bug Fixes

- **validation:** measure F/M on the most-fished stage only (ccc731c)

### Documentation

- **validation:** qualify F/M header and exploited_stage claim (review) (927072d)

### Other

- Merge pull request #193 from razinkele/fix/fm-dominant-stage (eb918c7)

## [1.6.3] - 2026-10-31

### Bug Fixes

- **validation:** read Python-engine mortality labels (F was silently 0) (632a5ed)
- **validation:** address review — neutral 'relative' label, blank F-type guard (14eaeea)
- **validation:** no F verdict where ICES publishes relative F (cod_east, flounder) (897ce5b)

### Other

- Merge pull request #191 from razinkele/fix/mortality-labels-python-engine (ead8330)
- Merge pull request #190 from razinkele/fix/validator-relative-f (c7dd04d)

### Tests

- **stock_status:** sum expected F within a year (review) (60953a2)

## [1.6.2] - 2026-10-29

### Features

- **baltic:** sprat F to the ICES value (0.1637 -> 0.369), certified 5/5 (3d74d57)

### Bug Fixes

- **validation:** report herring F without a verdict (partial ICES coverage) (0daae42)

### Documentation

- **baltic:** herring/sprat F vs ICES — evidence and recommendation (721c391)

### Other

- Merge pull request #188 from razinkele/feat/baltic-sprat-f-ices (6c07e5e)

## [1.6.1] - 2026-10-29

### Bug Fixes

- **trophic:** keep the stage-count divisor numeric under pandas 3.1 (5f7f664)
- **types:** sum via .to_numpy() so pandas 3.1's Series.sum() typing passes pyright (228bcc6)
- **deploy:** key the pyvis floor on the import package; depend on pyvis-optimized (a3fa576)

### CI/CD

- pin apptainer-smoke to ubuntu-24.04 (e56ed71)

### Other

- Merge pull request #186 from razinkele/fix/deploy-pyvis-optimized (a31a96a)

## [1.6.0] - 2026-10-03

### Features

- **validation:** WGSAM SMS cod-predation M2 as a Baltic validation target (#136) (2017007)
- **output:** opt-in fish-mediated carbon-flux diagnostic (#134) (f86aebb)
- **sp1b:** freeze per-stock rates (sweep 1) with JOINT_TOL = 0.05; drift guard restored (3e73728)
- **sp1b:** return the best sweep, not the last; split the drift guard (ce8a0ca)
- **sp1b:** per-stock solve CLI + diagnostic; overshoot helper (fff8d15)

### Bug Fixes

- **validation:** every consumer of the manifest's cod key follows the split; --report keeps Findings (89147a0)
- **validation:** review follow-ups for #182 (51a86e1)
- **validation:** SAG validator follows the cod E/W split (#182) (2ef99eb)
- **validation:** SMS M2 wording + report-only guard (CodeRabbit on #183) (e68425a)
- **validation:** numpy conversions where CI's pyright sees looser pandas return types (8baa569)
- **validation:** close the predation budget — the residual is pikeperch, not the seal (9764075)
- **validation:** prey biomass denominator must not collide with the prey's predator column (67b2129)
- **carbon:** keep coefficient key literals inside a walker-recognised helper (e190afe)
- **carbon:** parser enforces the schema's [0, 1] bounds on the coefficients (24fa12e)
- **carbon:** carcass pathway excludes egg schools (d5eb34a)
- **sp1b:** solve record carries best_sweep, sweep_history and a replacement note (dd2aa33)
- **bistability:** larval lever and chunk-C prey reach cod_east (#130) (db2e7a5)
- **docs:** address PR #169 review — stale credential rows, whiting wording, pinned repro (e3712e0)
- **scripts:** make a failed Java run in validate_engines.py report its actual cause (446809b)
- **pyright:** pin venvPath/venv so a bare pyright resolves the venv; retire two stale concerns (a4d5759)

### Documentation

- first SMS M2 comparison on the production Baltic config; #136 resolved (4be4af6)
- #134 resolved; data/minimal never predates (gotcha) (3c08e18)
- **tests:** conftest thread-state fixture cites the drift guard's current shape (27f4902)
- **sp1b:** per-stock solve record — 47 evaluations, joint NOT converged at 2% (3a3b1ee)
- the 21 local pyright errors come from pandas-stubs, not the pandas version (fc4325c)
- pyright 0 errors is CI's result, not a guarantee for every venv (103113f)
- stop the feedback-v2 deploy doc naming a live prod SHA (26d1604)
- run the Python-Java cross-check and record the result (59/70 equivalent) (d3ee111)
- **claude:** sharpen the PYTHONPATH/worktree note with a measurement (43547ca)

### Other

- Merge pull request #184 from razinkele/worktree-fix-sag-validator-cod-split-182 (cf8e52c)
- Merge pull request #183 from razinkele/worktree-feat-sms-m2-validation-136 (3fd623d)
- Merge pull request #181 from razinkele/worktree-feat-carbon-flux-134 (d05f7c1)
- Merge pull request #180 from razinkele/docs/conftest-thread-fixture-docstring (9b48799)
- Merge pull request #179 from razinkele/worktree-fix-sp1b-per-stock-recal-131 (a2616c9)
- Merge pull request #178 from razinkele/fix/bistability-harness-cod-east-130 (a6a4f0c)
- Merge pull request #177 from razinkele/docs/pyright-cause-is-pandas-stubs (aee80e7)
- Merge pull request #169 from razinkele/claude/deep-app-review-xvuga (276d2a1)
- Merge pull request #176 from razinkele/fix/jit-determinism-vacuous-113 (428d85e)
- Merge pull request #175 from razinkele/docs/prod-pointer-no-live-sha (7ef8494)

### Refactoring

- **sp1b:** per-stock recal rates frozen with their solved-against d0 (3a28e37)

### Styling

- **sp1b:** _fmt_rates takes a Mapping (pyright) (efbb875)
- **sp1b:** satisfy ruff 0.16 (DTZ011, ISC004) in the two scripts (868b39d)

### Tests

- **jit:** make the H9 determinism tests non-vacuous and stop the env leak (#113) (380940c)
- **scripts:** cover resolve_jar's precedence chain; document the pyright venv trap (7189fce)

## [1.5.0] - 2026-09-28

### Bug Fixes

- **c4:** assert the builder's salinity ramp bounds match the production config (c6ca9d7)
- **runner:** block Java runs of configs using the thermal or salinity gate (38985c8)
- **ui:** light mode painted table cells with the dark Bootstrap body background (#160) (d61eb6c)

### Chores

- **mcp:** verify the fastmcp>=2,<5 bound end to end and keep the probe (b0d8846)

### Documentation

- mark the feedback-v2 deploy doc superseded by the v1.4.0 release (5bf7148)

### Other

- Merge pull request #173 from razinkele/chore/c4-ramp-bound-seam (66a87ba)
- Merge pull request #172 from razinkele/chore/java-block-thermal-salinity (d68d9d5)
- Merge pull request #171 from razinkele/chore/verify-fastmcp-bound (45ec8ac)
- Merge pull request #170 from razinkele/fix/light-table-bg-160 (11f4952)
- Merge pull request #168 from razinkele/docs/prod-v140-deploy-pointer (b4fb04a)

### Tests

- **visual:** re-bless advanced + setup baselines after the light-mode table fix (#160) (b8ca80c)

## [1.4.0] - 2026-09-16

### Features

- **feedback:** one-click GitHub issue promotion from the review page (d7015a5)
- **feedback:** token-gated maintainer review page (20c5490)
- **feedback:** required-message hint; de-flake the changelog dismissal (a5cefce)
- **feedback:** modern submit modal with validation, honeypot, rate limit (6b8e785)
- **feedback:** in-process rate limiter for public submission (3e7b773)
- **feedback:** store email out of band, keyed by feedback id (bdb455d)
- **feedback:** cap contact, validate email shape, bound store size (d24573a)
- **baltic:** predation harness -- add all-ages maximal dose, fix E4, separate dark-instrument from window-limited (a91b7db)
- **calibration:** optional juvenile ingestion-cap boost in the bioen offline fit (374bc26)
- **scripts:** commit the C3 growth-deficit diagnosis (418b9d5)
- **baltic:** C3 bioen A/B harness -- gates C/D/E/F, three arms x five seeds, e-bar/g-hat and length-at-age instruments, pre-registered decision rule (0c9f0c1)
- **baltic:** C3 bioen parameter set fitted offline (T_p solved from growth optima, m at 16 C) + flat scenario overlay (2fc89ba)
- **baltic:** two-layer temperature climatology data + wire into baltic_ev (55c2a48)
- **baltic:** two-layer temperature forcing builder (script + unit tests) (9891306)
- **c3:** Gate B cross-engine parity script -- Java 4.3.3 bioen key staging, non-degeneracy precondition, mean_size metric (3aff2ca)
- **calibration:** offline Java-form bioen growth model, T_p solve from growth optimum, (Imax, r) fit; Gate-B BoB bioen config (29a0113)
- **engine:** temperature forcing loader (Java precedence, frame guard), per-species depth layers, gridded f_o2, meanEnetFaced output (f7ede84)
- **bioen:** flip both dispatch gates -- bioen now runs on the Numba kernels (2cc1f69)
- **engine:** bioen-aware Numba mortality kernels -- all five behaviours (05689df)
- **baltic:** add C4 5-arm salinity-gate sensitivity harness + helper tests (947533c)
- **baltic:** C4 salinity forcing builder with sampler-aware instruments (7506c87)
- **c4:** delta-spec JSON + validation test for salinity sensitivity arms (6ed46fd)
- **baltic:** B2 6-arm scenario harness -- knob/oxygen overlays, blocking checks (60de419)
- **baltic:** B2 forcing builder — wet-mask O2 offset + real K-weighted predicted-dK (f07c892)
- **scripts:** C1 knob A/B harness -- constant-T arms, bit-identity check (3f577ee)
- **scripts:** C1 cod_west BH-exp(T) fit, pre-registered criteria (lag, detrend) (11fc458)
- **scripts:** C1 thermal series builder (SST Q3 / bottom-T Q4, SD22-24) (30a8d15)
- **engine:** exponential thermal-gate response + negative-offset guards (C1) (b04d32d)
- **scripts:** F1 hindcast harness — 2 arms, pre-registered metrics (6c3646b)
- **scripts:** F1 by-year F derivation from cached ICES snapshots (3ec702c)
- **schema:** register mortality.fishing.rate.byyear.file.sp{idx} (62bce96)
- **engine:** fail fast when a by-year F series is shorter than the run (195175e)
- **baltic:** adopt the O2->benthos K coupling into the production config (dcd6ba9)
- **config:** add osmose.configuration.oxygen to the PY_HONORED allowlist (2d9605b)
- **engine:** bottom-O2 scales benthos K (f_o2 dose-response, config-gated, bioen-independent oxygen loading) (e8bd362)
- **baltic:** bottom-O2 forcing file (CMEMS o2b 2024 monthly, 24 frames, model grid) (ab50a00)
- **baltic:** a2r bounded-recalibration results (depletion on, gate-species objective) (4fd9387)
- **baltic:** bounded recalibration phase a2r + A/B --extra-arm (Phase 1 contingency) (6ff18dd)
- **certify:** --java arm pins Python-only depletion off via a tested seam (e4797da)
- **baltic:** depletable-LTL A/B harness — explicit off arm, benthos-literature arm, identity gate (2f34516)
- **certify:** weight-aware verdict — separate assessed targets from literature estimates (d5b3f21)
- **certify:** --seeding-mode flag so params are certified under the mode they were fitted under (#143) (01a9e2a)
- **calib:** --seeding-mode passthrough for the #143 A/B refit (802a3c6)
- **engine:** population.seeding.mode — stock_recruitment (default) or linear (Java parity) (#143) (92bb472)
- **engine:** emit predatorPressure — Java's absolute prey-biomass-eaten output (88f038d)
- **engine:** split mortality output by life stage (Eggs/Juvenil/Adult) — #140 second half (22cdf22)
- **java:** reconcile disaggregated config for Java 4.4.1 cross-check (1e3325e)
- **baltic:** reconcile percid removals onto master (disaggregated config) (0fc6c49)
- **baltic:** extend calibration + apply + certify to 9 species (cod E/W) (63683a0)
- **baltic:** cod_east RV gate (raw_cap) + elevated M + separate fishery (7539052)
- **baltic:** disaggregate ICES cod target into cod_east + cod_west (e95987a)
- **baltic:** expand predation matrix for cod_west + cod_east (c7720b6)
- **baltic:** salinity-niched cod_west/cod_east distribution maps (c278af3)
- **baltic:** disaggregate cod into cod_west (sp0) + cod_east (sp8) (e4fbf14)
- **baltic:** add species re-indexing tool for focal-species insertion (2946480)
- **baltic:** enable RV recruitment gate for cod (mean_preserving) (77bccee)
- **baltic:** eastern-cod reproductive-volume series for the RV recruitment gate (3da3c2e)
- **baltic:** enable salinity-gated cod occupancy (realism; fit-neutral) (4e95f2d)
- **uq:** beta identifiability check on the calibrated Shepherd baseline (71b6ca7)
- **baltic:** commit equilibrium-calibrated Shepherd baseline (5/8 ICES, no collapse) (4f79b87)
- **calib:** apply_calibration.py — write calibrated params into tracked CSVs in place (e93d608)
- **uq:** add emulator_holdout_coverage (Phase B method-validation metric) (7c1245e)
- **uq:** parallelize the design loop via opt-in batch-capable evaluator (8b870a7)
- **uq:** wire predictive ranges into run_surrogate_bayes/UQResult (Phase 3) (bef2652)
- **uq:** add per-species marginal_coverage check (Phase 3) (db2bd57)
- **uq:** add posterior-predictive marginal ranges (Goal 2 diagnostic) (Phase 3) (af4f0a4)
- **uq:** add run_surrogate_bayes orchestrator with fail-fast validation (Phase 2c) (8fc4f5b)
- **uq:** add UQResult + derive_sigma_seed_sq (Phase 2c) (c6d4391)
- **uq:** bound DynestySampler run_nested with maxiter/maxcall (Phase 2c) (fb39145)
- **uq:** add DynestySampler (nested sampling, box prior, dimension cap) (Phase 2b) (3981d19)
- **uq:** add SamplerResult (weight-aware) + dimension cap + [uq] extra (Phase 2b) (1cb54cf)
- **uq:** compose prior + likelihood into log_posterior + fit_emulators (Phase 2a) (42054fc)
- **uq:** add BandFaithful ABC-kernel likelihood with tail-stable interval prob (Phase 2a) (f06a359)
- **uq:** add GaussianLogBiomass split-normal likelihood with Jensen correction (Phase 2a) (1320f41)
- **uq:** add uniform sampling-space prior (Phase 2a) (c26fe21)
- **uq:** add bounded design-growth loop + synthetic acceptance (Phase 1) (65aa10e)
- **uq:** add design executor with injectable evaluator + per-key censoring (Phase 1) (70fcbb7)
- **uq:** add coverage/PIT emulator-calibration gate (Phase 1) (059a6f7)
- **uq:** add design helpers point_to_overrides + lhs_design (Phase 1) (0cd82fc)
- **uq:** return aligned test_idx from cross_validate for the calibration gate (Phase 1) (57ae748)
- **uq:** add variance-returning cross-validation to GP emulator (Phase 0) (d3946f8)
- **uq:** add GP emulator fit/predict with co-scaled heteroscedastic noise (Phase 0) (796bc66)
- **uq:** add target keying + per-species output-stats (Phase 0) (7428eb0)
- stream Python-engine WARNING+ logs into the UI run console (6310ff3)
- reset_run_warnings() clears the engine warning-dedup caches (per-UI-run) (d36b805)
- **#123:** warn on Java-only keys at the Python-engine run seam (5b23263)
- **#123:** java_only_keys_set matcher + #120 restart carve-out (8a3db49)
- **#123:** partition allowlist into PY_HONORED/JAVA_ONLY + correctness guards (9a3b8e9)
- depensation hysteresis validation harness (Unit 3) (bc68de7)
- depensation bistability placement harness (Unit 2 grid sweep) (4e963f3)
- baltic_depensation overlay scaffold (operating point TBD from sweep) (19bd551)
- Java guard + schema registration for depensation gate (220571d)
- **engine:** wire depensation gate into reproduction (skipped when seeded) (911f56f)
- **engine:** _load_depensation_gate + EngineConfig plumbing (8a143fb)
- **engine:** pure depensation/Allee gate factor (b8cefa9)
- **diagnostic:** render recruitment section in evaluate_calibration_vs_ices (03b6c81)
- **calibration:** gated {sp}_recruitment_mean stat in run_simulation (a8c8a54)
- **diagnostic:** ICES recruitment geomean + verdict helpers (c795110)
- **calibration:** derive ICES catch targets into biomass_targets.csv (b2462b9)
- **calibration:** Baltic DE driver dispatches catch targets via reference_point_type (1b2dcf6)
- **calibration:** surface {sp}_yield_mean in run_simulation (96bd184)
- **calibration:** reference_point_type dispatch in make_banded_objective (0ee900f)
- **run:** apply single-run thread policy in UI run + benchmark (ff9b6a3)
- **engine:** single-run Numba thread resolver (affinity-capped physical cores) (e3ce0b8)
- **calib:** Apply picked Pareto solution to config (+ Current/New preview) (a6bcd5b)
- **calib:** apply_solution_overrides — merge a Pareto solution into a config dict (9f41410)
- **baltic:** Phase 3 RV hindcast harness (3-arm shared-ref A/B + skill delta) (3370e82)
- **baltic:** Phase 0 offline RV-vs-observed-cod correlation (2690392)
- **engine:** fail-fast when an interannual RV run would wrap past the forcing period (96e44f5)
- **baltic:** build + commit interannual RV field (1993-2021) (0ac1d85)
- **forcing:** build_rv_field_interannual (chronological per-year RV field) (39da865)
- **runner:** block Java engine for depletable-plankton configs (baltic_a2) (b5c6f70)
- **baltic:** register baltic_a2 demo preset (overlay generator + picker metadata + allowlist) (e8e3fe8)
- **baltic:** baltic_a2 preset delta CSVs (converged A2 mortality + depletion) (2d4e584)
- **baltic:** --weight-floor calibration knob + re-weighting iteration — negative (percids structural) (#108) (0f5f483)
- **baltic:** subprocess-isolated DE evaluator — fixes the A2-calibration hang; DE converges (#107) (ef3e46b)
- **baltic:** --a2 DE calibration (depletion-on) + per-sim timeout guard (#105) (2de1529)
- **baltic:** Chunk C clupeid→cod-egg predation experiment — negative (#103) (27b4567)
- **engine:** depletable plankton (Chunk A2) — opt-in resource regrowth + calibration lever (#104) (d63f893)
- **baltic:** warm-start regime-shift sweep — deployed Baltic confirmed MONOSTABLE (#102) (bc96552)
- **engine:** warm-start standing-stock initialization (opt-in, inert by default) (#101) (ca220fe)
- **benguela:** bundle Southern Benguela as a Python-engine demo (#100) (78f95ac)
- **bob:** migrate Bay of Biscay to native OSMOSE 4.4.1 + Phase 3 ICES consistency (#98) (f5e343b)
- attribution-ladder runner (correct target loader, wide biomass, area-guarded GO/NO-GO) (a9b05f2)
- assemble 4x baltic-fine config; variants differ only by movement sub-file (e090e2a)
- conserving biomass regrid + gap-filled fine salinity + shape guards (18bbc17)
- occupancy upsampler for maps + fishing distribution maps (c6c5087)
- binary thin-littoral percid maps (threshold + spawning salinity gate, area vacuity guard) (2f7d920)
- EMODnet tiled grid/mask builder script (+rasterio dep) (a3118c8)
- sub-grid shallow-fraction pure core (TDD) (708a8c9)
- **baltic:** spatial cod egg-survival (SP1) + mean-neutral larval-M recalibration (SP1b) (#97) (94106a7)
- real CMEMS-thetao percid thermal sidecar + real-field A/B result (5df2291)
- percid thermal-gate A/B diagnostic + example sidecar (Task 6) (cbf1f3d)
- percid summer-SST builder core + CMEMS thetao download + driver (Task 5) (84336e4)
- apply percid thermal gate in reproduction(), inert by default (Task 4) (ccbd7a3)
- _load_thermal_gate loader + EngineConfig fields + from_dict + schema (Task 3) (49913a2)
- percid thermal-gate pure helpers + per-step factor (Tasks 1-2) (8e4b888)
- Baltic salinity-gate A/B diagnostic (real bottom-salinity field) (133418e)
- wire real bottom-salinity field into Baltic config (gate inert by default) (a05d44c)
- streaming Baltic bottom-salinity climatology builder + generated artifact (2555b07)
- bottom-extract + ocean-NaN-fill helpers for salinity forcing (096a3dd)
- apply salinity gate on the Numba movement batch path (f339b27)
- movement() salinity-gate caller wiring + inert-by-default parity (99a3078)
- salinity_weight_grid gate in _map_move_school (3a nanmax, 3b weighted) (5b6196e)
- _load_salinity_gate loader + EngineConfig fields + wiring (c8951a8)
- schema fields for salinity-gated occupancy (de4b891)
- salinity occupancy-weight pure helpers (salinity_gate.py) (4971812)
- Baltic cod recruitment-ceiling A/B boom/bust diagnostic + generated sidecar (0cb4587)
- derive_recruitment_ceiling CLI (F=0 run -> per-season sidecar) (5fe9cdf)
- unfished-level recruitment ceiling clamp in reproduction() (435bd42)
- _load_recruitment_ceiling loader + EngineConfig wiring (092f11a)
- schema fields for recruitment ceiling config keys (ed5426c)
- **run:** stream the Java engine console live (fire-and-forget, like the Python path) (496bab5)

### Bug Fixes

- **mcp:** cm.subset takes `overwrite`, not `overwrite_output_data` (closes #162) (a132c3e)
- **mcp:** point the Copernicus server at this repo, not the old checkout path (d4450c6)
- **engine:** fail loudly when a movement map cannot be loaded (b22d00c)
- **runner:** allowlist -D system properties, and actually enforce the validator (5258e79)
- hold master's merged-in code to this branch's ruff 0.16 + pyright standards (1832af9)
- **feedback:** create both stores 0600, in code rather than per-deployment (24f6c8d)
- **deploy:** install pyvis, and make the floor check able to catch the wrong one (595bb2e)
- **feedback:** bound nav_tab -- the last uncapped client field (c9e244d)
- **feedback:** final review fixes -- close the type oracle, retract a wrong prediction (d021e95)
- **feedback:** fix round 1 -- the silent fourth degraded mode, PII store parity, honest failure copy (d75d7ea)
- **feedback:** fix round 1 -- log the 500, make card and issue agree, delete a tautology (9a864df)
- **feedback:** review-page fix round 1 -- honest docstring, availability, flag, no-store (2a5621c)
- **feedback:** derive the post-write step total instead of hardcoding it (0c293ed)
- **feedback:** independent post-write steps; drop the unshipped success copy (ef552bc)
- **feedback:** close the honeypot oracle; harden the submit path (0082959)
- **feedback:** consolidated cleanup of the rate limiter (round 6) (8de52f9)
- **feedback:** backward-clock immunity, table capacity visibility, and sweep test coverage (38a4a04)
- **feedback:** replace eviction with time-amortised sweep and fail-closed refusal (31ecb7f)
- **feedback:** memory bounds and O(n) sweep amplification in rate limiter (351b66a)
- **java:** BG_ACCESS lost both cod stocks after the E/W split -- Java arms had no seal predation on cod (0f2ba69)
- **claude:** correct the accessibility detector -- resolve_name is a UNION, not a per-role test (9460323)
- **baltic:** VOID the C3 predation verdict -- GreySeal has no accessibility column and gets coeff 1.0 (aff328e)
- **baltic:** CORRECT the C3 size-ceiling claim -- it is ATTRITION, not a growth ceiling (2a401b9)
- **baltic:** predation harness -- E3 reads LONG format, E4 reads WIDE (4ab46a7)
- **baltic:** predation harness -- E1 crash, blind E3, and add the window check E4 (71ab3fd)
- **scripts:** run_baltic(out_dir=...) crashed for any directory outside the repo (94b3c77)
- **types:** clear 2 pyright errors CI's newer checker reports (9199fec)
- **data:** restore biomass_targets.csv that my --help probe overwrote (3e7a289)
- **types:** clear all 13 pyright errors, unredding the last CI job (b73a0dd)
- **tests:** make baltic_ev preflight gate deterministic under xdist, gate FIE demo cost (3c7405d)
- **baltic:** C3 review F1/F2/F4 -- portable overlay path, self-contained baltic_ev forcing, correct kernel docs (00b708f)
- **baltic:** C3 bioen generator emits relative temperature.filename (b0db8e0)
- **baltic:** C3 bioen decision rule -- undetermined state for NaN inputs (b14c7eb)
- **baltic:** C3 harness -- correct in-memory bioen output column names (8a574ab)
- **baltic:** C3 Task 11 fix round 1 -- close untracked-file blind spot in commit provenance guard (113adc7)
- **baltic:** C3 Task 11 fix round 1 -- remove broken widen escape hatch, document RMS-pin blindness, guard commit provenance (c825c98)
- **baltic:** C3 Gate B -- verify isOut() dead-code claim on the Java side, not Python instrumentation (d46e98f)
- **baltic:** C3 Gate B harness -- R38 mean_size root-cause correction, R39 vacuous-pass hardening (7eb1756)
- **data:** open LargeZoo/SmallZoo access for the four frozen bioen species (65618b5)
- **data:** correct transposed accessibility matrix in examples_bioen (b84d763)
- **bioen:** C3 Task 7 fix round 2 -- narrow zlayer guard to when oxygen is actually consumed per-species (5164fbb)
- **bioen:** C3 Task 7 fix round 1 -- correct false oxygen-depth-axis claims, guard silent layer-0 read (a2b60e1)
- **bioen:** C3 Task 6 fix round 1 -- close cross-species allele leak, fix xfail texts, land D.8 (20fdd05)
- **bioen:** close final-review F1/F2 -- untested FORAGING exemption, mis-documented starvation guard (6de46a3)
- **bioen:** identity-check the end-to-end threading test; self-enforce bench cache freshness (2828cba)
- **engine:** Task 0 preconditions -- supersede Task 4b, bioen overlay, 5-cause RNG fix (29543a8)
- **engine:** bioen reproduction parity -- Java egg release, nSchool unlocated eggs, shared recruitment regulation, egg length from egg weight (77c9c94)
- **engine:** bioen mortality parity -- per-fish Imax cap in the loop, survivor scaling, interleaved starvation, no batched Numba under bioen (387bab8)
- **engine:** bioen energy budget in Java's per-school tonnes framework; enet_faced; rho clamp semantics (68eabea)
- **engine:** bioen Tp/e.D read from lowercase keys; larval threshold key; merged Imax for background predators (bb14e00)
- **baltic:** C4 builder review fixes -- per-stage prey overlap, nanmean, docstrings (594875f)
- **baltic:** B2 results doc -- cite realized-SST context estimate, narrow amplification/wiring claims (19b1ee6)
- **baltic:** B2 harness -- strengthen §4b to a three-way assert, dedupe zero-arm def (a2cd5bd)
- **baltic:** B2 harness -- accurate docstring claims + equal_nan comment (960d077)
- **engine:** round-trip float parsing in thermal/RV gate CSV loaders (C1) (ff1c421)
- **thermal-series:** NaN-safe spatial means + README suffix contract (11e348c)
- **scripts:** import HATCH_START from the thermal-series builder, not a copy (fbd02fc)
- **thermal-series:** single source of truth for the year window (516da92)
- **thermal-series:** DataUnavailable exception, fallback_rows function, no exception swallowing (e6ac034)
- **thermal-series:** critical indexing bug, exception handling, gap detection (ace9241)
- **thermal-series:** CMEMS download integration, bbox subset, degradation handling (5ecc931)
- **schema:** close mode-choices desync and drop unauthorized beta default (C1 follow-up) (849865c)
- **schema:** strengthen byyear-file field and test (160c160)
- **engine:** by-year/by-dt fishing keys now resolve from reader-produced configs (1039854)
- **tutorial:** re-derive pyramid bands for the adopted O2->benthos coupling (31c0b78)
- **tests:** reconcile Java-block and include-parity tests with adoption (a707ab6)
- **certify:** pin the O2->benthos coupling off in the Java cross-check arm (e2646e8)
- **engine:** guard oxygen frame count against ndtperyear; cover constant and regrid paths (bf7786e)
- **test:** correct O2 bound provenance comment and harden the wet-mask assertion (0d8591b)
- **baltic:** guard --a2 + --phase a2r hybrid (final-review fix wave) (1ddfe36)
- **spec:** percid diagnosis corrected again — size-window escape, not predation release (a831a8f)
- **engine:** predatorPressure was left on the old prey axis — e121c6d was incomplete (#146) (3e320ff)
- **engine:** diet prey axis is schools-then-resources, not focal-plus-background (#146) (e121c6d)
- **tutorial:** retarget the 30-min tutorial to total_cod and re-derive every number (#129) (d989a56)
- **certify:** persists tests the final decade, not the seeding transient (556ba3d)
- **engine:** dietMatrix carries per-predator PERCENTAGES, matching Java (closes #144) (61668be)
- two regressions from this session's mortality/trophic changes, caught by the full suite (54ce1a8)
- **results:** parse Java 4.4.1's ragged mortality header (closes #141) (40115d7)
- **engine:** predatorPressure is a per-step MEAN over the window, matching Java (1bc7888)
- **engine:** attribute mortality to the life stage held at time of death (#142) (e7db9f6)
- **engine:** sum per-step mortality rates over the recording window, matching Java (0de82b9)
- **engine:** mortalityRate output emits rates, not death counts (closes #140) (053742b)
- **baltic:** certify_java read Java biomass by raw name — reported live cod as extinct (2250824)
- **baltic:** give trawlcodeast a fishing distribution map (closes #139) (ff9dc48)
- **java:** reconcile the staged config on the UI run path (closes #138) (832bcee)
- **baltic:** correct stale species indices in the calibrator after the cod split (c12873f)
- **baltic:** retarget bistability harness to cod_east (was aggregate cod) (62851df)
- **baltic:** sweep disaggregation stale-cod tail across depensation/FR/rv-spatial (e68c4ca)
- **calibration:** mean_cod handles disaggregated cod; skip stale SP1b drift-guard (5811575)
- **baltic:** java-safe fishery name + update stale predation-matrix tests (198b2cc)
- **baltic:** regenerate stale fishery-discards.csv to match catchability (5c8348f)
- **baltic:** nudge cod_east M 1.0->0.9 -> in-envelope at ~83kt (6d25b97)
- **baltic:** cod_east persistence — realistic M + softened RV ref (was extinct) (5d4311c)
- **engine:** RV recruitment gate clamps (not wraps) beyond the series end (d30e473)
- **review:** portable results path, assert coverage, stale docstring (bde5f03)
- **calib:** apply_calibration writes larval rate * ndtperyear (reader divides on read) (b44bedf)
- **calib:** tighten Shepherd beta bounds to [1.0, 3.0] (forbid under-compensation / over-crush) (f3890fa)
- **uq:** validate lower<upper at posterior construction + reject NaN in prior (Phase 2a) (8baeb5c)
- **uq:** validate grow_until_calibrated inputs to prevent infinite loop (Phase 1) (daf6281)
- **#123:** read-clearance guard excludes the #120 restart carve-out keys (058a45a)
- **#120:** warn when the Python engine ignores a restart request (4438f82)
- **#121:** correct conversion2tons allowlist comment to name actual consumers (1b8b365)
- **#121:** de-allowlist 5 dead invented keys + correct false comments (Layers B/C) (7bac4db)
- **#121:** bundled examples produce the output they request (Layer B configs) (ceec2f0)
- **#121:** engine honors upstream output.tl/module.bioeconomics keys (Layer A) (38875d0)
- fold final-review minors into hysteresis harness (1898f06)
- polish recruitment report display path (final-review minors) (bdbc7f4)
- **calibration:** exclude catch rows from biomass-only ICES validators/reporters (5cb3af5)
- **calibration:** surface yield in UI banded path + fail-loud wrapper validation + version bump (5864f00)
- **calibration:** derive catch targets from ICES catches (not incomplete landings) (a91e91e)
- **calibration:** strict == parity guard + eager reference_point_type validation (2c91c04)
- **calib:** narrow diff-row change type for pyright (str|None -> str) (d5b4c25)
- retry EMODnet WCS on transient 5xx/network errors (was aborting e2e run on a 502) (3e684eb)
- single-pass EMODnet fetch in percid-map build + self-contained fine config (final-review) (410293f)
- **apptainer:** pin base to bookworm so openjdk-17 installs (CI apptainer-smoke) (75afd6e)
- resolve the real CI pyright errors (clean-venv reproduction) (147d543)
- resolve 27 pre-existing pyright type errors (CI type-check gate) (e83bdaa)
- builder guards — loud missing-mask + post-fill ocean-NaN assert + cross-file grid check (8d38385)
- warn on salinity-gate Numba no-op + public-API type hints (ef86614)
- harden check_stationarity (frac>0.5 guard + ignore near-zero season buckets) (5657ecf)
- warn when derivation late window overlaps seeding-eligible period (f149878)
- **baltic:** lower default simulation.time.nyear 50 -> 15 (stable horizon) (cf97ae7)
- **run:** surface Java-engine run failures in the UI (no more silent 'no text output') (6609d25)

### Performance

- **tools:** harden benchmark_engine against the two traps that fooled me (66fbbef)
- **tools:** add scripts/profile_engine.py; correct the profile I published (9234b5e)

### CI/CD

- **lint:** bring scripts/ and app.py into the ruff scope (14e0f80)

### Chores

- **visual:** refresh the stale `advanced` baseline (694 -> 710px) (d39d80e)
- **lint:** re-run the sweep after rebasing onto master (cc5b349)
- **lint:** clear extended-ruff findings in tests/ (cdce4e0)
- **lint:** clear extended-ruff findings in osmose/ and ui/ (2b574a5)
- **lint:** adopt ruff 0.16 extended rules — auto-fixes, policy, judgment calls (481aedf)
- **visual:** refresh stale visual baselines (advanced/movement/nav_chrome/setup) (95464a9)

### Documentation

- blank line before the bullet list in stability.py's module docstring (3e6611a)
- **deploy:** mark the sequence EXECUTED and the pyvis item resolved (1217cc9)
- **deploy:** warn that steps 1-2 land on the still-running v1 (5b7cc78)
- **deploy:** ordered v1->v2 feedback deploy sequence, and correct two wrong bullets in DEPLOY.md (4675544)
- **ci:** mark the -n 12 advice superseded by the per-worker thread cap (aca696d)
- **feedback:** operator runbook and PII gotcha (2ca2e34)
- **plan:** feedback v2 -- modern submit, private email store, maintainer triage to GitHub (ad99d16)
- **baltic:** the pikeperch exception resolved -- it is a BENEFICIARY of the collapse (b496b8d)
- **baltic:** write up the maturation-bottleneck resolution (1088b48)
- **baltic:** record the gonad-flush refutation and the spawner-deficit decomposition (2ec248f)
- **claude:** record the stale BG_ACCESS cod key -- Java arms lose seal predation on both cod stocks (a541663)
- **claude:** record the accessibility -1 trap; pre-register the GreySeal column repair (6259abb)
- **baltic:** link the juvenile-multiplier literature check from C3 results §9 (2bf630b)
- **baltic:** correct two claims in the juvenile-multiplier check -- spread, not rank, is the finding (819dab2)
- **baltic:** literature check on the juvenile intake multiplier -- direction yes, magnitude no (d4ceb90)
- **baltic:** growth account REFUTED by intervention; recruitment is the new candidate (9804c53)
- **baltic:** locate C3's growth deficit -- the fit's objective, not c_m/Imax/beta (586345d)
- **plan:** record the CI outcome — run 694 green, two lessons (de3759f)
- **plan:** explore the predation algorithmic win — negative, with the data (be17b15)
- **plan:** profile the hot path; rule out the next perf step with data (ecb26b3)
- **plan:** Python-vs-Java performance section, and retract the Phase-4 speedup (5f89949)
- **plan:** final suite figure 4,434, and fix a claim the update broke (2f5860d)
- **plan:** record the Java cross-check attempt and what it displaced (da7bd78)
- **plan:** confirm full suite green after the pyright fixes (d0f3180)
- **plan:** mark the pyright cause fixed and record the scipy seed trap (c279816)
- **plan:** record the final green full-suite result (ed7c08a)
- **plan:** record the red-CI finding and correct the output.py read (8885604)
- **baltic:** C3 bioen Stage-1 results -- fix review findings F1-F5, root-cause NaN (fa7962c)
- **baltic:** C3 bioen Stage 1 A/B results -- CLOSE BY CHARACTERIZATION (8ae6d8a)
- **baltic:** C3 bioen Stage 1 results doc scaffold -- parity finding, param table, pointers (b2a9ff9)
- **plan:** mark Task 11's widen mechanism superseded -- it was removed as broken (5700166)
- **baltic:** C3 Task 11 fix round 1 -- regenerate c3_bioen overlay commit provenance after 113adc7 (65bf9e5)
- **baltic:** C3 Task 11 fix round 1 -- regenerate c3_bioen overlay with clean provenance and pin-blindness docs (ddc564e)
- **baltic:** C3 Gate B -- state explicitly that the byte-identity enumeration signposts, not closes (2c5b6a7)
- **c3:** Gate B results -- bioen PASS, control Hake REVIEW traced to known matrix defect (d041135)
- **test:** date the FIE xfail's measured numbers to their pre-fix commit (c8f39c6)
- **genetics:** record the zero-row trap in the deferred neutral-alleles fix (5543f47)
- **bioen:** correct two drifted line citations and the plan's stale F2 claim (05e9e39)
- **review:** durable record of the bioen-Numba-kernel final review (b439708)
- record three repo-level traps found by the bioen-kernel branch (b93b8b7)
- **plan:** tick the bioen-Numba-kernel plan's steps -- all four tasks complete (d9ff38e)
- correct the record on 2828cba's commit message -- the ratio grows with horizon (42936a6)
- **plan:** record the horizon dependence of the speed-up with both measurements (32d27e7)
- **plan:** withdraw the reseeding-pathology caveat -- the reviewer measured it and retracted (45619b3)
- **plan:** correct the 152x figure -- it never reconciled with its own inputs (490c33d)
- **plan:** correct Task 1's Step 3 and Step 4 from what Task 1 measured (7be650c)
- **plan:** revise the bioen Numba kernel plan after a 29-agent adversarial review (8546627)
- **plan:** executable plan for the bioen-aware Numba mortality kernel (dd59227)
- **plan:** insert Task 4b -- bioen-aware Numba mortality kernel (32f621d)
- **engine:** fix-round comments -- decision-18 divergence, background beta provenance, survivor-factor clamp (39c43a2)
- **plan:** C3 bioen Stage 1 implementation plan -- 14 TDD tasks (parity fix, loader/layers, offline fit, Gate B, builder, harness, run) (b71569a)
- **spec:** revise C3 Stage 1 per 5-lens review -- reproduction parity + regulation, Numba dispatch, Tp case bug, flat overlay, e/g decision rule (743ed32)
- **baltic:** replace stale EXPERIMENTAL banner on the production config header (75e92da)
- **spec:** C3 bioenergetics Stage 1 design -- parity fix, two-layer temperature forcing, offline fit, pre-registered A/B (b956851)
- **baltic:** C4 salinity-arms results -- relocate fix narrative, clean up retraction prose (2833ba5)
- **baltic:** C4 salinity-arms results -- fix review findings, sprat secondary signal, gate-b count (9522043)
- **baltic:** C4 salinity-arms results -- graded chain absent, cod_west null-control corrected (3b4aab0)
- **plan:** C4 salinity arms implementation plan — 4 tasks, B2 clone + sampler-aware instruments (28efe9a)
- **spec:** revise C4 per 5-lens review — sampler-aware instruments, -3 arm, stated expectations (de70a60)
- **spec:** C4 salinity-gate sensitivity arms — mechanism characterization, not projection (2b6881d)
- **baltic:** B2 literature-delta scenario results -- ALL GATES PASS, load axis dominates for demersal stocks (09c76b5)
- **plan:** B2 scenarios implementation plan — 4 tasks, no engine changes (2dbcdc0)
- **spec:** revise B2 per deep 6-lens review — Table-10 deltas in, checks redesigned (b09145b)
- **spec:** B2 literature-delta RCP scenario arms — evidence-adjusted from the Baltic Earth assessment (ddb1d81)
- **baltic:** fix C1 knob A/B window claim, section lettering, and citation (40a6359)
- **baltic:** fix C1 knob A/B identity scope, note overlay mode equivalence (b012a5d)
- **baltic:** C1 thermal knob A/B results -- PASS, herring-only, scenario overlay (6281956)
- **plan:** C1 thermal knob implementation plan — 6 tasks, TDD, constant-T A/B (c2f7be0)
- **spec:** revise C1 spec per 5-lens adversarial review — constant-T arms, lagged fit (d4439cc)
- **spec:** C1 temperature-recruitment scenario knob — Voss & Quaas form, cod_west+herring (798f2af)
- **baltic:** fix pre-merge review findings in F1 hindcast doc (c2ae67c)
- **baltic:** fix cod_west median rho transcription (0.964 -> 0.963) (170390f)
- **baltic:** F1 historical-fishing hindcast — results and verdict (91d3bd5)
- **plan:** fix F1 plan per adversarial review — allowlist guard tests, verified APIs (9efcc3a)
- **plan:** F1 historical-fishing hindcast implementation plan — 8 tasks, TDD (66d6e4c)
- **spec:** revise F1 hindcast spec per 5-lens adversarial review — 10 confirmed findings (2c9aee5)
- **spec:** F1 historical-fishing hindcast — Stage 1 of B1, F1-first staging (5c4e82d)
- **baltic:** surface the RV-gate re-derivation into the docs readers actually open (65a564f)
- **baltic:** functional response PARTIAL -- combined model explains shift-2 to 1pp, halves shift+2 gap (ffe5083)
- **baltic:** spatial co-location SUPPORTED on the shift-2 limb, shift+2 still unexplained (66c2912)
- **baltic:** temporal overlap REFUTED structurally; residual reported unexplained (b839f17)
- **baltic:** predator size-class attribution -- size-gate REFUTED, coupling is not mass-action (4ef480d)
- **report:** add the herring-stickleback predation finding to the status docx (d3f32f5)
- **baltic:** re-certify production config and read stickleback's margin against the herring finding (0018ec8)
- **baltic:** HERRING IDENTIFIED as the predator -- Run 7's refutation retracted (57ac35a)
- **baltic:** predator attribution NULL -- herring candidate refuted, pressure output is stage-blind (f4c3fe8)
- **baltic:** mortality in [0,0.5)yr attributed -- PREDATION carries the change; Run 5 'flat' withdrawn (1c7da56)
- **claude:** document the output-cutoff-age and mortality-rate-sum conventions (af9f247)
- **baltic:** POSITIVE ID -- swing is survival to the 0.5yr cutoff, not production; plus the cutoff convention that reframes the series (605a67c)
- **baltic:** egg production REFUTED as the driver -- eggs run opposite to abundance (7672e18)
- **baltic:** quantitative competition refuted on the growth limb; egg candidate killed on units (3fb63a6)
- **baltic:** RETRACT the equilibrium-shift hypothesis and scope back the H1 refutation (1e3c566)
- **baltic:** diet extraction fixed — competition refuted on both limbs; equilibrium shift now leading (ac2f7db)
- **baltic:** stickleback swing — competition refuted, predation insufficient, mechanism unresolved (5616714)
- **baltic:** A0 findings — predation, not starvation; hypothesis refuted by its own pre-registered test (d91ecc6)
- **baltic:** A0 herring phenology — signal found, and it contradicts the literature hypothesis (6638863)
- **spec:** withdraw the herring phenology spec — 5 criticals, one found by all four reviewers (4c46882)
- **spec:** herring spawning phenology under warming winters (C1, herring arm) (c8e8ae2)
- **baltic:** the existing thermal gate's shape does not fit cod or herring — literature check before C1 (acb2d0e)
- **baltic:** map the recruitment pathway from the code, before designing against it (cc3f216)
- **baltic:** annotate the Bornholm defect record — its consequence is smaller than I claimed (c461a2c)
- **spec:** withdraw the Bornholm spawning fix — three fatal flaws, one destructive (daa4e9f)
- **spec:** repair the cod spawning maps — Bornholm Deep back to cod_east (497abd9)
- **baltic:** label the RV series honestly, and file the Bornholm spawning defect (cb620f7)
- **baltic:** explain the RV divergence — the prescribed series is a recruitment narrative (20c6d2f)
- withdraw the C2b spec — the computed RV does not reproduce the prescribed series (5c25e4f)
- **spec:** computed reproductive volume for the cod recruitment gate (C2b) (2dee768)
- correct the C2(b) blocker — it is a data task, not an engine task (b1c9885)
- **spec:** C2(b) is blocked on B1 — computed RV over climatology is a constant (ab654c1)
- **baltic:** re-derive the RV-gate tolerance on the adopted config — the band inverted (f51d76c)
- **baltic:** re-measure the RV gate post-adoption — still load-bearing, but the old tolerance is void (7642586)
- **tutorial:** correct an unsupported band claim with the measured verification run (4dfd0a0)
- **baltic:** certify the adopted O2->benthos coupling — 5/5 ASSESSED (181588d)
- **baltic:** hypoxia->benthos gate verdict — PASS, all 7 gated species hold (33d0bf2)
- **plan:** rev.2 Phase 2a — 7 confirmed review findings, incl. a critical response-shape defect (0e45c57)
- **plan:** Phase 2a hypoxia->benthos coupling — o2b forcing, f_o2 on benthos K, gated adoption (52b9992)
- **plan:** record bounded-recalibration outcome — gate FAIL, Phase 1 closed negative (e8faf50)
- **baltic:** a2r fitted-candidate gate verdict — FAIL (cod_east, herring, sprat, flounder) (784cfbf)
- **plan:** Task 2 extraction must use log10_parameters — linear 'parameters' field double-exponentiates (aa514f0)
- **plan:** bounded recalibration plan (a2r) — 6 params, gate-species objective (b3e55a6)
- **plan:** record Phase 1 execution outcome — gate stopped adoption (54ea904)
- **baltic:** depletable-LTL A/B — GATE [on] FAIL (cod_east, herring, sprat); adoption stopped (6ed821f)
- **plan:** rev.2 Phase 1 plan — 11 confirmed review findings incorporated (f2c31bf)
- **plan:** Phase 1 depletable-LTL implementation plan — A/B-first, identity-gated (a8c2411)
- **spec:** close the residual salinity finding — C4 occupancy/movement avenue added (d2a4840)
- **spec:** rev.2 of improvement-avenues spec — 19 confirmed review findings incorporated (d2bb1c3)
- **spec:** Baltic improvement avenues — explicit plankton dynamics without an IBM (0dcb720)
- **report:** Baltic calibration & status recap (.docx) with generator (64f1bbf)
- **report:** update the docx with the intervention results, target re-derivation and weight-aware verdict (2709241)
- **baltic:** re-derive pikeperch and smelt targets — both retained, and one of my claims retracted (aaca7d7)
- **baltic:** RESOLVED — the pikeperch target is a weight-0.2 literature estimate, not an ICES envelope (9a4961f)
- **baltic:** production side fails too — B ~ ssbhalf^0.42, overshoot is over-determined (b7509fb)
- **baltic:** size-window diagnosis fails its intervention test — predator field too small by 10x (2d4427d)
- **baltic:** resolve the GreySeal question — full access already, but ~30x too small to matter (7b36877)
- **baltic:** third diagnosis — size-window escape — plus an unresolved missing-predator default (6bbcd43)
- **report:** Baltic pikeperch overshoot report (.docx) with references, plus its generator (693a8b4)
- **spec+plan:** rewrite percid refactor — supply diagnosis refuted, predation release promoted (2d4515d)
- **spec+plan:** percid trophic refactor — design and implementation plan (1395005)
- **proposal:** percid trophic refactor — drop offshore pelagics, seasonalise smelt (ccc90db)
- **baltic:** full F sweep — pikeperch is supply-limited, not mortality-limited (ef4b9ad)
- **baltic:** percid overshoot is a SUPPLY-side defect — bay-resident predator tapping the basin pool (a2495a3)
- **baltic:** offshore-forage lever tested and rejected — pikeperch routes around it, 7/9 -> 5/9 (7bfc6a2)
- **baltic:** percid overshoot — eliminations, one refuted hypothesis, and where the anomaly moved (200d9fe)
- **spec:** record the Phase 0 GO decision — approved on realism, not fit (#145) (6973de5)
- **baltic:** re-derive the SP-B attributions — candidate list drops from 7 species to 3 (a2c3254)
- **tutorial:** re-derive the trajectory shapes and record why the old drift guard missed the split (5294078)
- **baltic:** reconcile the two shipped-arm figures and stop over-quoting the soft band edge (e9c2733)
- **baltic:** valid RV-gate tolerance from a ref sweep — 0.331-0.449, and the constraint is asymmetric (021e8ca)
- **spec:** verify the biomass_by_age guidance instead of asserting it — two traps found (e2e2e48)
- **baltic:** retract the RV-gate tolerance band — the fit mixed a time-average against a constant (8dae7e8)
- **baltic:** measure the RV gate — it is load-bearing for cod_east's envelope PASS, with 2.2% headroom (bcfa734)
- **spec:** fix Phase 0 mechanism test — gate-on/gate-off passes on unmodified master (5de768f)
- **baltic:** correct the phase-1 report's inherited 2/8 citation — finding stands, corroboration does not (824af13)
- **spec:** define Phase 0's success criterion against in_envelope and mechanism (#145) (b03736d)
- **baltic:** 8-species baseline measured at 5/8 under the corrected criterion — settles #145's caveat (fe89588)
- **spec:** link Phase 0's missing success criterion to #145 (dea64c3)
- **spec:** thread the disaggregation corrections into the body, matching the top-down spec (5da1259)
- **spec:** thread the pikeperch variability caveat into the gate and the magnitude bar (e3f904c)
- **spec:** Lever 8 re-derived at 646a36d too — risk is real but mis-attributed to perch (6761f2e)
- **spec:** Lever 8 re-derived on final-decade stats — destabilisation NOT supported (f37ec0c)
- **spec:** apply the remaining four corrections into the spec body (9d33822)
- **spec:** rewrite the Step-0 go/no-go gate on final-decade statistics (4a9b55e)
- **specs:** in-loop review — append corrections to both Baltic specs (persists criterion) (9b91ed4)
- **claude:** record the persists criterion change and its scope (225c791)
- **baltic:** close the loop on the certification audit — artifactual signal != wrong decision (b4f0192)
- **baltic:** cod_east M=0.9 is warranted on the mean — NOT reverted (6b65886)
- **baltic:** audit prior stability conclusions against the corrected persists criterion (594cdfb)
- **baltic:** seeding A/B concludes — both arms 7/9, mode immaterial at equilibrium (#143) (6b749ae)
- **baltic:** recertify stock_recruitment under the corrected persists criterion — 2/9 -> 7/9 (d27429f)
- **baltic:** seeding mode A/B — equilibrium unchanged, transient dominates (#143) (21524fd)
- **baltic:** record the dietMatrix semantic mismatch as #144 (7548641)
- **baltic:** file the seeding divergence as #143 (6007af7)
- **baltic:** MECHANISM FOUND — Java seeds by linear unit conversion, Python by stock-recruitment (8542802)
- **baltic:** SeedingInterface partial read — conversion not located, recorded as incomplete (96d6187)
- **baltic:** seeding gap narrowed to the biomass->eggs conversion (a391d63)
- **baltic:** Java's seeding-window default MATCHES Python — schedule eliminated (cd91ada)
- **baltic:** seeding path first look — Python seeds eggs via stock-recruitment, window is a fallback (1444670)
- **baltic:** early clupeid gap is an ABUNDANCE difference, not growth — and it reverses (a67bc22)
- **baltic:** causation REFUTED as kernel difference — it is a denominator effect (8f819c8)
- **baltic:** corrected kernel comparison undercuts the predation-process conclusion (0138de2)
- **baltic:** kernel comparison result REJECTED — contradicts the mortality measurement (25dd3f6)
- **baltic:** per-pair kernel comparison BLOCKED — Python emits no predatorPressure (f953617)
- **baltic:** causation re-tested — evidence favours CAUSE (predation process differs, upstream) (19a8949)
- **baltic:** the residual 3x is gone too — larval mortality agrees within 1%, #142 closed (2c8f261)
- **baltic:** RETRACT the causation finding — it was my instrumentation, not the engine (544c86e)
- **baltic:** Java is the reference — larval rate applies iff isEgg (opened #142) (aff596d)
- **baltic:** CAUSATION RESOLVED — larval additional mortality applied to a different stage (8f8f677)
- **baltic:** Eggs/Juvenil boundary RESOLVED from Java bytecode — engines already agree (15f1bb5)
- **baltic:** causation-direction test does not work — negative result recorded (805a8d6)
- **baltic:** corrected adult-stage table — imposed causes now agree, divergence is in predation (798bf13)
- **baltic:** adult-stage diagnostic finds clupeid predation ~4-5x heavier on Java (4241202)
- **baltic:** #140 fix verified on real output; mortality diagnostic still inconclusive (a66bda3)
- **baltic:** mortality diagnostic blocked — Python emits death counts labelled as rates (#140) (2d17f21)
- **baltic:** retract the cutoff explanation — measured, it moves Python by 1.0-1.4x (edbe0ef)
- **baltic:** the Java cross-engine comparison is structurally invalid — full diagnosis (171d8e5)
- **baltic:** correct both Java cross-checks — cod is 11-14x OVER envelope, not extinct (6a4e224)
- **baltic:** re-run the cod_east Java cross-check after the fsh8 fix — conclusions stand (82d3e0d)
- **issues:** open #139 — missing fisheries map8 deactivates trawlcodeast in Java (98b69a7)
- **issues:** mark #138 resolved by 832bcee (secondary fishery-map item still open) (4261bff)
- **issues:** open #138 — UI Java staging skips reconcile_config_for_java (bd59a17)
- **issues:** open the 5 literature-alert drafts on GitHub (#133-#137) (40300b3)
- **issues:** update literature-alert drafts with 2026-07-28/29 progress (24c4bee)
- **issues:** mark stage_background idempotency draft opened as GitHub #132 (26ed72a)
- **issues:** mark SP1b draft opened as GitHub #131 (b3fd54e)
- **issues:** mark bistability draft opened as GitHub #130 (069aa31)
- **issues:** mark tutorial draft opened as GitHub #129 (d77ebae)
- **issues:** draft remaining disaggregation-cleanup items (839e395)
- **issues:** draft 2 latent disaggregation bugs with fix plans (bef0549)
- **java:** record cross-check ceiling — cod_east unvalidatable, forcing decays (b7c3611)
- **java:** correct cross-check interpretation — prey-release is cod-independent (97c8e62)
- **baltic:** Java cross-check on M=0.9 disagg config — fails to stage (root cause) (1e10b3b)
- **baltic:** certify cod_east fix — persists ~58kt, forage fish held (34b8931)
- **baltic:** certify disaggregated+percid config — perch holds in-envelope (6c479d9)
- **baltic:** extended findings summary DOCX (cod disaggregation + percid removals + redesign) (fe092d6)
- **baltic:** flag disaggregated config as EXPERIMENTAL (not production) (9ec84f8)
- **baltic:** record re-calibration result — bar not cleared, finding robust (45462de)
- **baltic:** comprehensive Phase 1 cod E/W disaggregation report (170d71f)
- **baltic:** Task 7 calibration finding — apex-predator-release + fsh8 fidelity clamp (7762809)
- **baltic:** RV gate validation on the 5/8 baseline (Task 3) (646a36d)
- **plan:** fix plan technical accuracy (in-loop review) (6b93bdd)
- **plan:** Baltic cod E/W disaggregation Phase 1 implementation plan (631a585)
- **plan:** Baltic RV recruitment gate implementation plan (Phase 0) (5227fad)
- **baltic:** certify 5/8 baseline (2/8 stable over 50yr); spec Phase-0 = RV gate (cd986a1)
- **spec:** Baltic stock disaggregation design (fidelity-reviewed) (2fe3c8b)
- **baltic:** percids are a proven spatial-resolution limitation (2cf9e31)
- **baltic:** fold beta-identifiability result into report 4.7 (cea54d0)
- **baltic:** report reflects the committed 5/8 calibrated baseline (no collapse) (59c4989)
- **plan:** reproducible Baltic calibration baseline (beta bounds + write-back + UQ) (1bfbd43)
- **baltic:** add Baltic OSMOSE model report (structure, ICES fit, improvements) (528bb9a)
- **uq:** k-sweep addendum — herring sharpens with k, sp7 prior-dominated at all k (0611dc3)
- **uq:** evidence-back run 2 interpretation (sp7 sub-band, competition finding) (75d65b7)
- **uq:** self-consistency run 2 results — layer WORKS on real dynamics (status ok) (9e6313f)
- **uq:** self-consistency run 1 results — core goal MET, gate correctly refused herring (d405a61)
- **uq:** self-consistency validation design (Goldilocks box, 2 params/2 targets) (5a6a9fa)
- **uq:** real-data validation blocked — Baltic model can't support it as scoped (2d16f7d)
- **uq:** real-data validation log + parallel-design-loop spec (7b562c8)
- **uq:** fix Phase 3 plan Task 2 import (re-add EmulatorPredictiveRanges) (c3902f5)
- **uq:** add Phase 3 implementation plan (predictive diagnostic) (5296a20)
- **uq:** add Phase 2c implementation plan (run_surrogate_bayes orchestrator) (01e9a65)
- **uq:** add Phase 2c watch-points from whole-branch review (run_nested bounds, converged-flag scope) (7d3041b)
- **uq:** add Phase 2b implementation plan (dynesty sampler) (e87c575)
- **uq:** correct Phase 2a decay-margin figure + add Phase 2b watch-points from whole-branch review (34386dd)
- **uq:** add Phase 2a implementation plan (prior + likelihood + posterior) (d62b030)
- **uq:** add total_var epsilon-floor Phase 2 watch-point from whole-branch review (6681feb)
- **uq:** add Phase 1 implementation plan (design + calibration gate) (1dfcccb)
- **uq:** carry Phase 0 whole-branch review findings into Phase 1 watch-points (c021238)
- **uq:** add Phase 0 implementation plan (emulator GP substrate) (e090818)
- **uq:** add surrogate-based Bayesian UQ design spec (v4) (a2fbce5)
- consolidate reference material from osmose scratch folder (0305ac9)
- revise UI-warnings plan after plan-review workflow (2 Important + 3 Minor) (ed5aae3)
- implementation plan — surface Python-engine warnings in the UI Console (a50104b)
- revise UI-warnings spec after in-loop review round 2 (CONVERGED) (13a37b1)
- revise UI-warnings spec after in-loop review round 1 (5 findings) (63a24d9)
- design spec — surface Python-engine warnings in the UI Console (1317e24)
- **#123:** revise plan+spec after plan-review workflow (3 findings) (4506058)
- **#123:** implementation plan (partition + matcher + run-seam warning) (17fec00)
- **#123:** bank round-6 latent scope caveat; spec CONVERGED (7b6417c)
- **#123:** revise spec after in-loop review round 5 (metadata-clearance) (c9a8fec)
- **#123:** revise spec after in-loop review round 4 (framing correction) (83bf6ee)
- **#123:** revise spec after in-loop review round 3 (guard soundness) (a961650)
- **#123:** revise spec after in-loop review round 2 (4 new findings) (52d8ff1)
- **#123:** revise spec after in-loop review round 1 (6 findings) (924a283)
- **#123:** design spec — systemic known-but-unread config-key warning (17e6260)
- **#120:** reframe the restart trap from silent to loud (59ddadc)
- implementation plan for #120 (warn on ignored restart) (7b65938)
- #120 spec round-3 convergence amendments (650f8e8)
- #120 spec round-2 fixes (test barriers, guide passage, #124 sequencing) (48b1b67)
- revise #120 spec after in-loop review (both keys, warn-only) (2c4b18b)
- design spec for #120 (warn on ignored restart) (f343b86)
- **#121:** fix stale config.py line-ref in guard test comment (final review) (a65d7db)
- **#121:** reframe the two now-fixed traps in the migration guide (6e67e83)
- revise #121 plan after adversarial workflow (GO-WITH-FIXES, 9 survivors) (aa52c66)
- implementation plan for #121 fix (5 tasks, A+B+C + guide reframe) (4750897)
- design spec for #121 (allowlisted-but-unread keys) — layers A+B+C (e63dfc0)
- migration guide section 6 + appendix (21935bf)
- fix section 5 self-review findings (ed89ea1)
- migration guide section 5 - calibration (f349b2f)
- migration guide sections 3-4 - run, read and plot (70ca190)
- migration guide section 2 - the config trap and two-tool prescription (f4c8ab4)
- soften unverified calibrar-capability comparison in guide sec 1 (ecf369f)
- fix taxonomy-bucket miscount in migration guide sec 1 self-review (d2f348c)
- add R->Python migration guide skeleton + section 1 (320fd2f)
- make the #120 tripwire dual-channel (Task 2 concern) (26a88dc)
- fix false provenance citation in the plan's fixture (Task 1 review) (6a66039)
- fix Task 2 Step 3 — mutate the CODE, not the assertion (381341d)
- finish the severity-ranking swap — 3 residues the first pass missed (052ddce)
- fix plan from workflow review — 3 hard walls + the trap that actually bites (a49893f)
- spec fixes from workflow review (8th bucket, severity inversion, Java precedence) (11184f6)
- implementation plan for the R->Python migration guide (426b975)
- trim migration-guide spec 509 -> 367 lines (round-4 architect cut-list) (d4f7f0d)
- fix 4 verification errors found in review round 4 (2318a3e)
- retract the rename table; fix taxonomy + prescription (review round 3) (54efe6a)
- revise migration-guide spec after in-loop review round 1-2 (1fd9321)
- R OSMOSE → Python migration guide design (e84eca8)
- depensation placement sweep (SP1 Task 8) — NO-GO (315b021)
- implementation plan for depensation gate + bistability placement (SP1) (a89bbc0)
- fold in-loop review round 8 (fmsy_sweep symbol-name fix) (76a0165)
- fold in-loop review round 7 (base-F dead-key fix) into depensation spec (a4b7533)
- fold in-loop review round 6 (adversarial soundness + SP2-fit) into depensation spec (04cf0f3)
- depensation spec CONVERGED (in-loop review round 5 clean) (2cd9b9a)
- fold in-loop review round 4 (narrow textual fixes) into depensation spec (13d04bc)
- fold in-loop review round 3 into depensation spec (32992e9)
- fold in-loop review round 2 into depensation spec (ed1d7e6)
- fold in-loop review round 1 into depensation spec (556c711)
- spec for depensation gate + bistability placement (SP1) (8f0536f)
- depensation/Allee de-risk spike — GO (manufactures bistability) (f80c063)
- SSB-trajectory F-hindcast de-risk spike — HONEST NEGATIVE (NO-GO Spec 3) (f75af63)
- fold plan-review workflow findings (recruitment diagnostic) (3842c99)
- implementation plan for recruitment diagnostic (Spec 2) (6baf930)
- fold in-loop review findings into recruitment-diagnostic spec (0fe6c7f)
- spec for recruitment diagnostic (Spec 2, re-scoped from objective) (fcb532b)
- implementation plan for ICES catch-target (Spec 1) (d9eb82f)
- spec for generalized ICES calibration targets + catch objective (d4d1f5a)
- **perf:** mortality thread-oversubscription investigation record (75d897d)
- fold round-2 CRITICAL — determinism test uses eec_full, not minimal (c1e1cbe)
- fold round-1 in-loop review findings into thread-policy plan (6c522aa)
- implementation plan for single-run Numba thread policy (45fe89d)
- spec for single-run Numba thread policy (physical-core cap) (47b84e1)
- **calib:** implementation plan for Apply-Pareto-solution (4699d52)
- **calib:** fold in-loop review into apply-Pareto-solution spec (0a13547)
- **calib:** design for 'Apply Pareto solution to config' (6a5170b)
- **perf:** SchoolState validation refactor = honest negative (NO-GO) (5d6d1c8)
- **baltic:** interannual RV cod hindcast results (A/B skill delta) (88093c8)
- **baltic:** fold multi-agent plan review into RV-hindcast plan+spec (1bef179)
- **baltic:** implementation plan for interannual RV cod hindcast (a7626ad)
- **baltic:** spec review round 2 — experimental-design + consistency fixes (b3d64bb)
- **baltic:** spec for interannual reproductive-volume cod hindcast (be2fe01)
- **demo:** clarify engine field is display-only; gating is java_engine_block_reason (ac8ef4c)
- **baltic:** plan refinements from execution (incremental imports; uniqueness-test in Task 2 scope) (a8ffcdf)
- **baltic:** record baltic_a2 preset local validation + deployment note (49001b8)
- **baltic:** fold multi-agent plan review into A2-preset plan+spec (2308ac7)
- **baltic:** implementation plan for A2-calibrated preset (855b132)
- **baltic:** spec for A2-calibrated bundled preset (15f5029)
- **bob:** tidy forcing-characterization note (#99) (7857060)
- fix cmems so-file path in plan Task 4 (data/cmems_cache not data/baltic/cmems_cache) (4bdba8d)
- plan v2 — fold in adversarial plan-review (3 critical + 14 important) (30e8f4b)
- TDD plan — Baltic finer-grid percid-habitat deciding experiment (8283c1e)
- spec §4.1 — EMODnet access confirmed via spike (WCS GeoTIFF + rasterio) (ef2b915)
- spec v2 — fold in 5-lens review (1 critical + 8 important) (c735d03)
- spec — Baltic finer-grid percid-habitat deciding experiment (63fa890)
- final Baltic percid-overshoot conclusion (8 levers ruled out, structural) (f203ca6)
- preserve percid thermal-gate spec + plan from superseded branch (d820375)
- mechanism — cod salinity gate suppresses percids via stickleback release (e129e10)
- make A/B diagnostic NOTE direction-neutral (percid response is emergent) (0650c97)
- implementation plan for Baltic bottom-salinity forcing + A/B (07999b5)
- salinity-forcing spec — data blocker cleared, resuming build (7e2dcb6)
- real CMEMS salinity forcing design — BLOCKED on full-depth re-download (61f4d04)
- note wmax isnan-vs-isfinite invariant for the CMEMS follow-up (1f442cd)
- implementation plan for salinity gate on Numba movement path (90a3230)
- harden Numba-path salinity-gate spec via 4-round in-loop review (converged) (8b2320c)
- salinity gate on Numba movement path — design (follow-up #1) (241c010)
- implementation plan for salinity-gated cod occupancy (spike) (4967cdf)
- harden salinity-gate spec via 6-round in-loop review (converged, 2 clean) (91fe1c0)
- salinity-gated cod occupancy prototype design (spike) (6c1f264)
- literature review — low-salinity refugia & marine predation on Baltic percids (8518121)
- strengthen Task 3 tests to exercise real reproduction() clamp (b9fd5c3)
- implementation plan for Baltic recruitment ceiling (2c21837)
- tighten recruitment-ceiling spec per scientific validation (93b924e)
- recruitment-ceiling design spec + supporting lit review (45eee76)
- mirror Claude memory store into docs/claude-memory (#95) (48d29a9)

### Other

- Merge pull request #166 from razinkele/test/c3-sustained-crutch (0e053f3)
- Merge pull request #165 from razinkele/test/c3-cod-east-seeding-crutch (c72c2ca)
- Merge pull request #164 from razinkele/build/declare-mcp-extra (a7cb067)
- declare an [mcp] extra so the MCP servers' deps are bounded (1ef9a7a)
- Merge pull request #163 from razinkele/fix/copernicus-subset-overwrite-kwarg (d0835ef)
- Merge pull request #161 from razinkele/fix/copernicus-mcp-repo-paths (8848cd7)
- Merge pull request #159 from razinkele/fix/movement-maps-fail-loud (f2f971d)
- Merge pull request #158 from razinkele/fix/java-opts-system-property-allowlist (2af9207)
- Merge pull request #157 from razinkele/chore/visual-baseline-advanced (2a5cb9c)
- Merge pull request #147 from razinkele/claude/deep-app-review-xvuga (d01516c)
- Merge pull request #156 from razinkele/fix/docs-stability-docstring (fb57d07)
- Merge origin/master into claude/deep-app-review-xvuga (0be59d9)
- Merge pull request #155 from razinkele/docs/deploy-doc-pyvis-resolved (2883176)
- Merge pull request #154 from razinkele/fix/feedback-store-file-mode (43bdd1c)
- Merge pull request #153 from razinkele/docs/deploy-ordering-caveat (54ccac8)
- Merge pull request #152 from razinkele/fix/deploy-install-pyvis (bee2996)
- Merge pull request #151 from razinkele/docs/feedback-v2-deploy-sequence (e9a39a1)
- Merge pull request #150 from razinkele/docs/ci-comment-superseded (55cadb6)
- Merge pull request #149 from razinkele/fix/xdist-numba-thread-cap (9067152)
- Merge pull request #148 from razinkele/fix/xdist-contention-hardening (61a0ecf)
- declare python-dotenv in [dev] — 2 test modules ERROR without it (9c0fe2c)
- pin ruff below 0.16 and add dynesty to [dev] to unred CI (004a416)
- Close out deep-review remediation plan (r10): perf, tests, UI cleanup (7e9f4ca)
- **baltic:** B2 delta spec — Meier 2022 Table 7/10, all cells cited (b4abd04)
- **baltic:** C1 thermal series + cod_west fit verdict (56be9fa)
- **baltic:** by-year F series 1993-2023 for the F1 hindcast (4 stocks) (a3e808a)
- **baltic:** harden percid-removals plan per deep-review workflow (7752385)
- **baltic:** percid missing-removals implementation plan (0034846)
- **baltic:** scope design to percid missing-removals only (124a1e2)
- **baltic:** revise design after 3-reviewer in-loop review (premise correction) (3dee2d2)
- **baltic:** fishing-forced cod + calibrated top-down control design (52f2232)
- **baltic:** reconcile SP-A stability branch onto master (core + RV-gate design) (0fad552)
- Merge pull request #128 from razinkele/feat/ui-surface-python-warnings (c21349d)
- Merge pull request #127 from razinkele/fix/issue-123-restart-guard (fe23fa7)
- Merge pull request #126 from razinkele/fix/issue-123-known-but-unread-keys (42625b4)
- Merge pull request #125 from razinkele/fix/issue-120-restart-warning (c69a712)
- Merge pull request #124 from razinkele/fix/issue-121-allowlisted-unread-keys (c08cdac)
- Merge pull request #122 from razinkele/docs/r-to-python-migration-guide (ac826f7)
- docs+test: pin the spatial-inputs trap + four prose fixes from final review (bec6b77)
- Fix #120 tripwire test to capture dual-channel warnings (bf1a652)
- Fix false provenance citation in rdialect_config.R (3b373ce)
- Fix F401 unused-import lint errors in test file (1f09311)
- Merge pull request #119 from razinkele/docs/depensation-placement-nogo (1928a90)
- Merge pull request #118 from razinkele/feat/depensation-gate (9834b54)
- Merge pull request #117 from razinkele/spike/depensation-bistability (1e00252)
- Merge pull request #116 from razinkele/spike/ssb-f-hindcast (8ff6c89)
- Merge pull request #115 from razinkele/feat/recruitment-diagnostic (98af7ee)
- Merge pull request #114 from razinkele/feat/ices-catch-target (470c828)
- Merge pull request #112 from razinkele/perf/single-run-thread-policy (a292c08)
- Merge pull request #111 from razinkele/chore/visual-baseline-refresh (093639a)
- Merge pull request #110 from razinkele/feat/pareto-apply-solution (6f63e95)
- Merge pull request #109 from razinkele/feat/baltic-rv-interannual-hindcast (f213e2d)
- exclude jinja templates from coverage measurement (7df3eef)
- **baltic:** observed eastern-Baltic cod SSB+R 1993-2021 (ICES 2023 assessment) (2840299)
- Merge origin/master (concurrent CI/fix commit) into local master (00acec2)
- Merge branch 'feat/baltic-fine-grid-percid': fine-grid percid deciding-experiment pipeline (9f989c5)
- Merge branch 'percid-thermal-gate-alt': percid thermal recruitment gate (inert) (72a8356)
- Merge branch 'baltic-salinity-forcing': real CMEMS bottom-salinity forcing + Baltic A/B (b212a09)
- Merge branch 'salinity-gate-numba-path': salinity gate on the Numba movement path (7147028)
- Merge branch 'salinity-gated-cod-occupancy': salinity-gated cod occupancy (prototype) (e1cb41b)
- redact burned credential literal from tracked memory-mirror docs (7eb692c)
- Merge branch 'baltic-recruitment-ceiling': unfished-level recruitment ceiling (McGregor 2019) (66b374f)
- Baltic cod reproductive-volume recruitment gate (config-gated, inert-by-default) (#96) (756dc0b)
- lower Baltic default nyear 50->15 (stable horizon; collapse is config not engine) (7d77862)
- stream the Java engine console live (fire-and-forget run path) (22eea67)
- surface Java-engine run failures in the UI (fix silent 'no text output') (b3b0574)

### Styling

- satisfy the pinned ruff 0.16 lint gates (2fef5a9)
- apply ruff format to the 17 files CI would reject (8f363ca)
- **gate-b:** wrap seven over-100-char lines in the cross-engine harness (a730e55)
- **tutorial:** apply ruff format to _tutorial_config.py (4f5f86f)
- ruff-format _EEC_DIR (fix lint regression from 37c78bf) (c768cc2)
- ruff format thermal-gate files (CI format gate) (a44bee9)
- ruff format test_config_migration_440.py + fisheries.py (CI format gate) (284a4fa)

### Tests

- **c3:** recruitment was never the binding constraint — sustained-crutch test (e6776bc)
- **c3:** close the cod_east question — it is the seeding crutch, not egg→recruit (bd4939d)
- **numba:** cap each xdist worker's thread pool at 8 (4e0a36a)
- **numba:** restore the thread count after every test, as an invariant (f8feef6)
- **java:** give the Java comparison fixture a contention-tolerant budget (13b94e8)
- **feedback:** exercise the byte cost of a capped nav_tab (f394a8d)
- **feedback:** integration coverage of the submit path that runs by default (26cc553)
- **feedback:** assert WHICH guard rejects a non-http repo_url (7f4eeb1)
- **feedback:** assert the review page actually renders the repo link (fcaac29)
- **feedback:** make the new e2e assertions actually able to fail (23214c0)
- **feedback:** close the two mutation blind spots found in round 4 (ad83e7e)
- **feedback:** make the backward-clock and saturation-warning tests actually gate (b429553)
- **baltic:** the m0 lever is REFUTED -- lowering the threshold is harmful, not helpful (726f0c4)
- **baltic:** pikeperch predation-release REFUTED -- it is pool size, not release (77c0ff0)
- **baltic:** pre-register the pikeperch predation-release intervention (5729f46)
- **baltic:** RESOLVED -- the C3 collapse is a MATURATION BOTTLENECK (0f24e67)
- **baltic:** pre-register the SSB decomposition -- fewer fish, fewer mature, or smaller? (9ef350f)
- **baltic:** gonad-flush REFUTED; the egg deficit is fewer SPAWNERS, not fewer eggs per spawner (6d66eb2)
- **baltic:** pre-register the gonad-flush test -- the mechanism behind the 16-24x egg deficit (c31ad30)
- **baltic:** ANSWERED -- the BIRTH side caps abundance, 16-24x fewer eggs (77952fd)
- **baltic:** pre-register the abundance balance -- births AND deaths by cause (1e0b04c)
- **baltic:** certify the restage at 5 seeds -- THE STAGE-1 VERDICT STANDS (f009c50)
- **baltic:** restage at 5 seeds -- hold the null to the same standard as the claim (3c9c7a2)
- **baltic:** restage at production seeding, 50 yr -- THE STAGE-1 VERDICT STANDS (7036b6e)
- **baltic:** pre-register the repaired-matrix restage at production seeding, 50 yr (12e52e1)
- **baltic:** repair the GreySeal column -- it caps SIZE, not NUMBERS (36d7b12)
- **baltic:** SEALGATE -- the cod_west ceiling was GreySeal at an accessibility nobody wrote down (0f4aedb)
- **baltic:** pre-register SEALGATE -- is GreySeal what kills cod_west at 10-20 cm? (a21eeac)
- **baltic:** pre-register the C3 growth-ceiling diagnosis (script only, not yet run) (d18a8fb)
- **baltic:** C3 predation tested by intervention -- the answer is a SIZE CEILING, not predation (d19bb6a)
- **baltic:** pre-register the C3 predation intervention (script only, not yet run) (cd7eea5)
- **baltic:** C3 recruitment tested by intervention -- ILL-POSED, not refuted (6c345e1)
- **baltic:** pre-register the C3 recruitment intervention (script only, not yet run) (413bce8)
- **bioen:** skip the exp-divergence characterisations when the CPU agrees (705ce53)
- **tutorial:** widen the markdown-exec timeout 300 -> 900 s (fb51bac)
- **economics:** cover fleet-revenue accumulation; make validate_engines find any jar (b1e2d11)
- **checkpoint:** skip read-only-dir probe when running as root (e369527)
- **state:** assert repo-anchored scenarios_dir default (3ed594c)
- **c3:** realistic-config bioen smoke regression past the seeding window; bioen run-time recorded (3b36d21)
- **baltic:** mutation-check _assert_baltic_pins -- every branch shown to fire (c6bc831)
- **forcing:** gate the shipped Baltic temperature file; fix a September/August mislabel (cf028a1)
- **calibration:** mutation-check bioen offline fit; replace vacuous rms_len_pct ceiling with a real self-consistency check (69a071c)
- **bioen:** reconcile legacy bioen suites with the Java-parity contract; Gate A IDENTICAL (75e92da fixture) (b46d599)
- **bioen:** Task 4 fix round 1 -- separation-verdict extraction, dispatch witness on the Python arm, wording/doc fixes (7138b3b)
- **bioen:** Task 4 -- whole-run distributional smoke check, honestly labelled (cb90d63)
- **engine:** Task 1 fix round 2 -- measure the kernel's draws, don't read them (c0e7b34)
- **engine:** Task 1 fix round 1 -- a bioen tripwire that actually trips (77598c4)
- **engine:** Task 1 -- bit-exact equivalence gates for the mortality kernels (9694873)
- **engine:** xfail the bioen imax-trait growth test -- the cap moved to the mortality loop (e242c65)
- **c3:** commit Gate-A master fixture (production Baltic, 5 seeds x 50 yr, engine 75e92da) + check script (1d8d48c)
- **engine:** add RV-gate sibling of the thermal-gate round-trip regression (8c47d54)
- **baltic:** assert the O2->benthos coupling is wired and live in production (62fba00)
- **baltic:** pin the shipped RV gate factor profile — it sets what cod_east's certification means (d747925)
- **baltic:** update stale calibration tests for 8->9 species disaggregation (b12d2b6)
- **baltic:** cod_east M realistic-not-elevated (RV gate carries the collapse) (8fa2c40)
- **baltic:** update RV-gate integration tests for disaggregated config (5cb9a27)
- **uq:** add no-Jensen regression guard + document predictive_ranges None cases (Phase 3 review polish) (abb6449)
- **uq:** silence expected ConvergenceWarning in real-gate acceptance test (Phase 2c) (14e2aa4)
- **uq:** acceptance for run_surrogate_bayes (gate-failed, not-converged, fail-fast, real-gate) (Phase 2c) (32893c8)
- **uq:** add weight-sensitive credible_interval regression guard (Phase 2b review polish) (0794207)
- **uq:** equifinality-ridge + convergence-flag acceptance for the sampler (Phase 2b) (4993aed)
- **uq:** strengthen variance-floor + prior-short-circuit tests into real regression guards (Phase 2a review polish) (35cf6f0)
- **uq:** synthetic acceptance for Phase 2a posterior (recovery, band shape, misspecified guard) (22821b5)
- **uq:** remove dead _const_evaluator param + add LOO-band gate test (e206e69)
- **tutorial:** make trophic-cascade assertions environment-robust; run in CI (6a0dc53)
- repoint EEC integration fixtures to osmose-reference archive (37c78bf)
- pin the two verified migration traps with two-sided assertions (097f0fe)
- pin strict-mode asymmetry (surveys loud, restart silent) (054c9f2)
- pin the R-dialect parse mechanism for the migration guide (e645af5)
- add depensation gate key to demo-uniqueness distinguishers (b876854)
- **calibration:** make yield-window regression test load-bearing + guard empty yield (4b9e4f0)
- **engine:** drive determinism test off Numba's thread max, not os.cpu_count (408be51)
- **engine:** clarify forkserver isolation test is a regression guard (c226cc4)
- **ui:** update py_threads-wired assertion after Task 2 rewiring (ac228cf)
- **engine:** bit-identical determinism + calibration-isolation guards for thread policy (bdbc098)
- **baltic:** use repo-relative paths in RV tests (fix CI failures) (e6e8b2c)
- skip ladder smoke until fine-grid artifacts built (end-to-end) (c59fd50)
- numba-vs-python agreement + drop obsolete numba no-op warning test (10170b3)
- cover recruitment-ceiling fail-fast branches (enabled-col, empty-file, missing season_idx) (ff61d0f)

## [1.3.0] - 2026-06-30

### Features

- **c2:** wire background staging + version-aware gate into the UI Java run path (8d1471e)
- **c2:** version-aware java_engine_block_reason + thread jar_version through engine_capabilities (77e033f)
- **c2:** extract+generalize Baltic Java-4.4.1 staging into osmose/java_background_staging.py (7e2239b)
- **440:** flip write/jar/calibration defaults to 4.4.1 + keep native source validator-clean (880d7c0)
- **440:** convert minimal/baltic/baltic_ev to native 4.4.0 (parity PASS, Baltic Java 4.4.1 smoke green) (5faa67d)
- **440:** conversion tool + convert EEC to native 4.4.0 (canary, parity PASS 0.00) (2708965)
- **parity:** round-trip parity harness for the 4.4.0 cutover + capture 4.3.3 baselines (C1 Task 2) (b286a34)
- **baltic:** stage + run Baltic on Java 4.4.1 (inline bg biomass + authored accessibility) + smoke harness (257c21a)
- **aliases:** emit 4.4.x background-species keys (species.multiplier/beta) on the 4.4.x write path (d87ddec)
- **grid:** info button opens the selected model's modal + fix clipped label (cd988ad)
- **grid:** Model-selection rename + per-model info modal (ℹ button) (3f50c52)
- **demo:** DEMO_INFO registry + demo_info() accessor (per-model metadata) (2946024)
- **run:** Run button in the Live Movement pane + phenology date in the status (e844b3d)
- **engine:** pass map_sets to the step observer (output-side; enables egg placement) (b0c3b41)
- **live:** place unlocated eggs on spawning grounds + phenology date_label + map_sets observer arg (7b2a0b4)
- **run:** wire mode-aware legend into live map + remove pre-run hint (40a6867)
- **live:** live_legend_widget — mode-aware legend (species swatches / biomass gradient) (44abe6e)
- **run:** Live Movement species-from-config + stage selector + 3-col layout + empty-state (1ac7875)
- **live:** stage_filter threaded through the render call graph (composed mask + count) (73b36a5)
- **live:** MovementSnapshot carries per-school life stage (egg/larva/juvenile/adult) (22273d2)

### Bug Fixes

- **ui:** DEMO_INFO baltic/eec_full are no longer 'Python only' (run on Java 4.4.1) (9a1d0a1)
- **440:** keep bare write defaults at 4.3.3 (jar-derived 4.4.1) + skip-if-exists conversion + test sweep (C1 Task 7) (6a28e3e)
- **aliases:** make to_target_keys larval-rate transform source-version-aware (no double-scale on native 4.4.0) (fdf00e7)
- **baltic-smoke:** fail the harness on species collapse / no predator feeding (6662bf1)
- **live:** explicit ocean_mask in egg-fallback test + use cx_full in egg mask (review) (8766d5a)
- **live:** distinct deck.gl layer ids for heatmap vs dots (filter no longer blanks the map) (3743122)

### Documentation

- implementation plan for C2 (UI Java-4.4.1 for nbackground>0) + in-loop review (5de28e2)
- revise C2 spec per in-loop review (run directly; subagents spend-limited) (a412954)
- spec for C2 — run nbackground>0 configs on Java 4.4.1 from the UI (208c805)
- revise C1 plan per in-loop review (run directly; subagents spend-limited) (f29a70e)
- implementation plan for C1 native 4.4.0 cutover (76776a8)
- revise C1 spec per in-loop review (run directly; subagents spend-limited) (43cac24)
- spec for C1 — standardise bundled Python stack to native OSMOSE 4.4.0 (984efa1)
- revise Baltic-4.4.x plan per in-loop review (2 reviewers; jar-bytecode-resolved) (3e635a4)
- implementation plan for Baltic 4.4.x background-key adaptation (245da82)
- revise Baltic-4.4.x spec per in-loop review (2 reviewers, jar-bytecode-grounded) (b5f65d8)
- spec for adapting Baltic background species to OSMOSE 4.4.x keys (sub-project A) (09df6c7)
- implementation plan for context-sensitive info button + visibility fix (0d1adda)
- spec for context-sensitive info button + visibility fix (7f5bed4)
- revise plan per in-loop review (2 reviewers) (2a1e758)
- implementation plan for Model-selection rename + info modal (cc24c43)
- spec for Model-selection rename + per-model info modal (c395463)
- **baltic-lifecycle:** document the reproductive-volume / saltwater-inflow gap (0e67da8)
- scientific review of the Baltic fish life-cycle document (scite/ICES/HELCOM) (91a1a4e)
- detailed Baltic fish life-cycle description (a468793)
- revise plan per in-loop review (2 reviewers) (ad8ef5f)
- implementation plan for live-pane eggs + run button + dates (2a938e9)
- revise live-pane spec per in-loop review (2 reviewers) (c6696c7)
- spec for live-pane egg-placement + run button + phenology dates (cab2fef)
- revise plan per in-loop review (2 reviewers) (8624fba)
- implementation plan for live-map legend + hint removal (e3bb357)
- revise live-map legend spec per in-loop review (2 reviewers) (ca22b4d)
- spec for live-map legend widget + empty-state hint removal (7abe781)
- implementation plan for Live Movement stage filter + species fix (73d4ed4)
- revise Live Movement spec per in-loop review (2 reviewers) (bd7c8a8)
- spec for Live Movement species fix + life-stage filter + horizontal layout (ee0b9dc)

### Other

- release v1.3.0 (OSMOSE 4.4.x adoption) (550a0f4)
- v1.3.0 — OSMOSE 4.4.x adoption (Java 4.4.1 default, native configs, UI background runs) (4caf932)
- fix stale 'Python only' model-info labels for baltic/eec_full (now Java 4.4.1 + Python) (23d9762)
- C2 — run nbackground>0 configs on Java 4.4.1 from the UI (de169f9)
- C1 — standardise bundled Python stack to native OSMOSE 4.4.0 (ac03be0)
- **aliases:** undo the source-aware larval-rate change from fdf00e7 (H1 was a phantom) (6cc1ea6)
- Baltic background species adapted to OSMOSE 4.4.x keys (sub-project A) (072b388)
- info button opens the selected model's modal + fix clipped label (4f0e57d)
- Baltic fish life-cycle documentation + scientific review (cdfc66c)
- 'Model selection' rename + per-model info modal (2fabefc)
- Live Movement pane — eggs on spawning grounds + run button + phenology dates (f694660)
- live-map legend widget + remove pre-run hint (bacc17b)
- fix Live Movement filter blanking the map (deck.gl layer-id swap) (ee2031c)
- Live Movement species fix + life-stage filter + horizontal layout (ed5ab21)

### Refactoring

- **440:** demote canonicalize_config to a documented legacy 4.3.3 adapter (C1 Task 6) (ccf861a)

### Tests

- **baltic-smoke:** assert augment_accessibility leaves the source matrix byte-identical (9bc9c4c)

## [1.2.0] - 2026-06-26

### Features

- **validate:** add size-structure metric (mean weight) + dogfish/mackerel diagnosis (d555226)
- **validate:** deepen Phase 2 — multi-metric + formal TOST/MEF (N=16) (8ff4ded)
- **validate:** Phase 2 cross-engine ensemble parity harness + EEC results (8320ffc)
- **config:** emit 4.4.x species.biomass.{file,varname,nsteps.year,mode} for NetCDF resources (94e2254)

### Bug Fixes

- **results:** read Java cross-species distribution outputs per-species (70b6a8a)

### Documentation

- **validate:** refute the inverted-size-ratio diagnosis (source-verified) (5a2a1fc)

### Other

- v1.2.0 (b296dcf)
- read Java cross-species distribution outputs per-species (7686cd9)
- correct the inverted-size-ratio diagnosis (refuted by source) (77668fb)
- Java 4.4.1 EEC adoption — resource-forcing migration + Phase 2 cross-engine validation (a421681)

## [1.1.0] - 2026-06-26

### Features

- **hpc:** Apptainer definition (Python+Java+numba, JAR + baked numba cache, read-only-friendly) (87c3e34)
- **cli:** osmose run --jar defaults to $OSMOSE_JAR (container-friendly) (bb1493d)
- **ui:** show reference-point source (model/ICES/user) on the Fisheries page (95d652a)
- **fmsy:** load model reference sidecar (precedence user>model>ICES; conditional label) (716d2db)
- **fmsy:** CLI to compute + write the model reference-point sidecar (d69ae70)
- **fmsy:** yield-vs-F sweep runner + compute_model_reference_points (ProcessPool, realized-F) (ff336e3)
- **fmsy:** derive_reference_points (peak/boundary/multi-peak/B0/Blim, pure) (ae3b680)
- **fmsy:** fishing-override resolver (mode detection + species->fishery map) (3bf5c0c)
- **ui:** indicative Fisheries stock-status page (Kobe + F/Fmsy + F/M bars) (e536b03)
- **plotting:** indicative Kobe + B/Bmsy & F/Fmsy ratio timeseries (b93c282)
- **validation:** indicative stock-status computation (SSB/Bmsy, exploited-stage F/Fmsy) (12d2b93)
- add fisheries_reference.py — per-species reference-point resolver (Task 4) (908e6e2)
- **fisheries:** annual_by_year aggregator (cadence-correct, absolute-year) (deb4df3)
- **engine:** SSB CSV/in-memory/NetCDF writers + results.ssb reader (4b3086b)
- **engine:** SSB collector + config flags + StepOutput (parity-safe output) (a9fe0ec)
- **output:** mark yieldN/meanSize produced; regression sweep green (9d76477)
- **output:** yieldN/meanSize NetCDF writer + run-path wiring + source=netcdf reader (1aaf672)
- **output:** yieldN/meanSize CSV writers + in-memory results wiring (82fa38a)
- **output:** yieldN/meanSize collectors + StepOutput fields + accumulation (175f00d)
- **output:** config flags + schema key for yieldN/meanSize (3d00653)

### Bug Fixes

- **hpc:** harden build-provided-JAR copy under set -eu (store glob result in a var) (cb9a531)
- **calibrate:** honor OSMOSE_RESULTS_DIR (container-friendly results dir) (cf85484)
- **fmsy-cli:** --grid nargs=+ (reject empty), honest n_years estimate, top-level import (0180e21)
- **ui:** wire ices_snapshot_dir, drop dead _refs, sanitize input IDs, log SSB-hint errors, add Results links (4a0e7d0)
- **validation:** narrow _exploited_f_by_year catch (drop AttributeError; stub carries output_dir) (07795aa)
- **test:** Task 3 test self-contained — drop premature stock_status/ReferencePoint imports (407858d)
- **engine:** gate egg predation on the released fraction (Numba + Python paths) (94f1bfb)
- **engine:** apply fleet-effort on the pure-Python fishing fallback path (41337c9)
- **calibration:** let _worker_eval propagate unexpected errors (no inf-swallow) (8cef769)
- **engine:** suppress standard starvation on the Numba path for bioen (c273c8f)
- **engine:** stop double-counting bioen starvation mortality (457ac55)

### Performance

- **engine:** vectorize movement method masks + bincount diet aggregation (c99097c)

### CI/CD

- **hpc:** build the Apptainer image with --fakeroot + smoke (CLI/engine/numba-cache/java/sweep) (be4f19f)

### Documentation

- **hpc:** fix SLURM config paths (real masters) + drop --jar under --contain (env default) (5e57de1)
- **hpc:** Apptainer build + run guide (read-only rule, SLURM job array, smoke) (557e2b8)
- implementation plan for OSMOSE HPC Apptainer container (3c9fae7)
- revise HPC Apptainer spec per in-loop review (3 reviewers) (d058fa8)
- spec for OSMOSE HPC Apptainer/Singularity container (82fb7b7)
- **fmsy:** clarify _FORCE_OUTPUTS — only output.ssb.enabled gates in-memory; yield flag inert (6564063)
- fix model-refpoints plan per apply-and-run workflow review (21 findings) (a1d6cf1)
- implementation plan for model-internal fishery reference points (188a3b3)
- revise model-refpoints spec per in-loop workflow review (19 findings, 5 critical) (e367ba7)
- spec for model-internal fishery reference points (Fmsy/Bmsy/Blim sweep) (3488090)
- fix fisheries plan per in-loop workflow review (9 findings) (8788990)
- implementation plan for fisheries stock-status diagnostics (e5dc3f6)
- revise fisheries spec per round-3 multi-angle review (22 findings) (b923bae)
- reframe fisheries spec per deep literature review (indicative; B=user Bmsy; ICES Fmsy only) (d728c31)
- revise fisheries stock-status spec per in-loop workflow review (77afc6e)
- spec for fisheries stock-status diagnostics (Kobe / B-ref / F-Fmsy) (07b8f79)
- split semicolon-joined test statements (ruff E702) in yieldN/meanSize plan (1cad736)
- fix yieldN/meanSize plan per multi-angle workflow review (4b07d1e)
- implementation plan for Python-engine yieldN + meanSize (CSV + NetCDF) (799c71a)
- revise yieldN/meanSize spec per in-loop review (b56b0f5)
- spec for Python-engine yieldN + meanSize outputs (CSV + NetCDF) (5d0bb80)
- **perf:** fix RNG-spike plan per in-loop workflow review (e6f2bd8)
- **perf:** implementation plan for Stage-0 RNG-reproduction spike (d2c7191)
- **perf:** spec for Stage-0 RNG-reproduction feasibility spike (0270755)
- **spike:** task-6 post-review fixes note (run_all defaults + boundary_probe hoist) (d65ef8c)
- **spike:** update task-6 report with run_all results (1dba643)
- **spike:** task-6 boundary-free bench report (cfd867b)
- **spike:** task-4 C kernel build report (7812235)
- **perf:** round-2 plan clarifications (non-blocking) (5f55b78)
- **perf:** fix kernel-spike plan per in-loop review round 1 (6c7aeab)
- **perf:** implementation plan for native-predation-kernel spike (7b93119)
- **perf:** revise kernel-spike spec per in-loop review (2766c05)
- **perf:** spec for native predation-kernel feasibility spike (83d65e6)
- round-2 plan review (execution-ready) + fix egg-test size-ratio keys (7bcbe76)
- rework remediation plan per 5-angle plan-review workflow (24 defects) (e44dfb6)
- implementation plan for high-findings remediation (08f16b7)
- resolve high-findings spec open questions (EEC/Java parity, keep Fix 2, fallback now) (6007478)
- rework high-findings spec against the production (Numba) dispatch path (b76aa89)
- design spec for deep-review high-findings remediation (f06190b)
- **readme:** fix dots screenshot (was a heatmap) + clearer caption (b163fa6)
- **readme:** add live-movement screenshots (heatmap + dots) from Baltic (90c2807)

### Other

- v1.1.0 (1b96984)
- OSMOSE HPC Apptainer/Singularity container (ddc0d2c)
- model-internal fishery reference points (Fmsy/Bmsy/Blim sweep) (c78c15d)
- indicative fisheries stock-status diagnostics (ede0a77)
- Python-engine yieldN + meanSize outputs (CSV + NetCDF) (af19fa0)
- Merge Stage-0 RNG-reproduction feasibility spike (dbca0e1)
- **rng:** orchestrator + RNG-reproduction feasibility artifact + verdict (a552a31)
- **rng:** C-vs-Numba per-cell RNG-gen speed probe (3f42aff)
- **rng:** bit-exact parity gate (C vs njit oracle across n x seed grid) (57081bf)
- **rng:** C NumPy-legacy MT19937 (seed+permutation+shuffle) + cffi build (a9e9ae7)
- **rng:** scaffold + njit cell-RNG oracle (mirrors mortality.py:1479-1497) (4b2c925)
- Merge engine perf: vectorize movement masks + bincount diet aggregation (c415c19)
- Merge native-predation-kernel feasibility spike (610f517)
- **perf:** gitignore build artifacts + untrack SDD scratch (4a9dbb8)
- **perf:** orchestrator + native-predation-kernel spike artifact + verdict (b1a8d90)
- **perf:** boundary-free throughput bench + boundary-cost probes (4fb9d0d)
- **perf:** C-vs-Numba parity gate (<=1e-12 op-order rounding) (a75b830)
- **perf:** C leaf transcription + cffi build (portable & native) (eed83a6)
- **perf:** leaf-arg reconstruction + p10/p50/p95 cell selection (7a374c5)
- **perf:** capture cell-loop pre-state via monkeypatched parallel kernel (79c31c6)
- **perf:** native-predation harness scaffold + provenance guards (67dfdff)
- Merge fix/high-findings-remediation: deep-review high findings (668021f)

### Tests

- **engine:** recalibrate the two Baltic bands shifted by the egg-retention fix (f2e1834)
- **tutorial:** xfail biomass-pyramid band shifted by the Java-validated egg-retention fix (a4a2a00)
- **engine:** Java cross-check + EEC/BoB parity baselines for egg-retention fix (02b14b0)
- **engine:** xfail type-III FR invariant flipped by the egg-retention equilibrium shift (9b0d9ba)

## [1.0.0] - 2026-06-22

### Features

- **scenarios:** compare in a modal with shared diff table + edge states (95fef3b)
- **config-diff:** shared classify + render component (88138d7)
- **run:** live card collapse = stream gate; heatmap fallback; 0.5s throttle; drop switch/auto-enable (d4027c6)
- **run:** compact busy indicator (corner pill, not full overlay) (ab69f7f)
- **run:** default the UI engine to Python (Java still selectable) (a36f170)
- **run:** choose_live_layer (dots->heatmap fallback) + dot_cap 5000->2000 (acbe0e2)
- **run:** auto-enable live movement for spatial (regular-grid) configs (d363ee1)
- **run:** wire py_threads -> numba.set_num_threads (0=auto), drop dead py_verbosity (54ac7f6)
- **run:** Python progress bar + in-place console line (reuses step_observer) (c7b4bb6)
- **run:** pure run-observer + spatial predicate + progress label (af9617d)
- **forcing:** convert-only CLI (bring-your-own downloaded file) (a2f1a00)
- **forcing:** NetCDF writers + package public API (fee1ec7)
- **forcing:** phy_to_physics temperature/salinity conversion (5787f18)
- **forcing:** bgc_to_ltl 6-group conversion (Mode A/B), grid-general (00c1feb)
- **forcing:** grid-parameterized regrid/resample/mask helpers (a8605c9)
- **run:** capability panel render from describe_engine (65ed363)
- **run:** active-engine indicator slot (ab6e08d)
- **capabilities:** describe_engine for the Java engine + total fallback (26623d5)
- **capabilities:** describe_engine for the Python engine (c1e0e36)
- **capabilities:** EngineCapability dataclass + truthiness helper (3e3814a)
- **ui:** Scenario Wizard — guided New-Scenario flow on the Scenarios page (#82) (a8f3b80)
- **maps:** Map Builder page — author spatial grid maps on the config grid (#81) (2fd868d)
- **config:** canonicalize at validators + allowlist 4.4.0 keys (717934d)
- **engine:** canonicalize config at from_dict + unified-ingestion/new-key reads (1c93a4a)
- **config:** to_target_keys inverse (leaf-scoped, merge non-invertible) + drift guard (882f70f)
- **config:** canonicalize_config wrapper + malformed-version hardening (bc9f1cf)
- **config:** add 4.4.0 migration chain entry + skip-if-target-exists applier (e98b064)
- **config:** lock OSMOSE 4.4.0 rename set (ported from Releases.java $15) (cefad37)
- **engine:** enable meanTL in Baltic config + e2e community-output integration test (cb8d6b8)
- **engine:** write community biomass/abundanceDistribBySize CSVs (1839706)
- **engine:** write 1D meanTL CSV from captured per-species mean TL (915fd89)
- **engine:** capture biomass-weighted per-species meanTL into StepOutput (337179b)
- **engine:** add output.meanTL.enabled config flag (output_meantl) (77914a3)
- **results:** wire Sheldon spectrum, ABC chart + community-metrics panel into Diagnostics (ad43ab3)
- **plotting:** Sheldon NBSS + ABC dominance-curve charts (00ae25e)
- **community-metrics:** community_report orchestrator + markdown formatter (f11c4ba)
- **community-metrics:** Warwick ABC W-statistic + dominance curves (ed3f4e1)
- **community-metrics:** Mean Trophic Level + Marine Trophic Index (1cff03b)
- **community-metrics:** Sheldon NBSS mass spectrum + size diversity + totals (37102a4)
- **community-metrics:** shared helpers (window-mean, species cols, L-W coeffs) (966b884)
- **fishbase-ui:** surface inline bootstrap panel on the species setup page (683fe08)
- **fishbase-ui:** review/apply helpers + inline bootstrap panel server (4568075)
- **fishbase:** TRAIT_MAP + fetch_traits (median/range, Speccode quirk, a/b check) (6420e7f)
- **fishbase:** resolve_species (scientific/common, FB→SLB fallback) (6c0c03e)
- **fishbase:** client skeleton — _load_table with disk cache + typed errors (d1c26a9)
- **run:** make the three Run-page cards body-collapsible (22abf2d)
- **calibration:** select process backend at NSGA-II sites + benchmark switch (7a87c86)
- **calibration:** ProcessPoolExecutor backend for NSGA-II (forkserver, broken-pool recovery) (681bd7f)
- **calibration:** picklable BiomassRMSE/DietDistance objective functors (6cde163)
- **feedback:** header modal + token-gated read API route (insert before catch-all) (602cc3b)
- **ui:** feedback modal + submit handler (appends, no HTTP POST) (6d435ff)
- **feedback:** osmose/feedback store + token check (pure core) (ace5320)
- **ui:** wire startup changelog modal (shiny:connected, once per version) (1fb2a3b)
- **ui:** About modal renders README/Changelog + startup changelog modal (f802f42)
- **docs:** osmose/docs_content loader + changelog parser (9370244)
- **ui:** Parameter Sensitivity Explorer page + app registration (9d4690b)
- **calibration:** persist live sensitivity result via sobol_io (148c874)
- **ui:** make_sobol_tornado horizontal Sobol chart builder (22898ee)
- **calibration:** sobol_io artifact store + pure view helpers (b43baa2)
- **scenario-diff:** render config-diff panel + wire accordion (4685459)
- **scenario-diff:** add _classify_config_diffs classifier (50ff30c)
- **ui:** live movement view on the Run page (map + queue + poll + render) (46be06a)
- **engine:** optional step_observer hook in the Python simulate loop (6aeadb8)
- **live-movement:** add deck.gl heatmap + dots layer builders (b088c0e)
- **live-movement:** add MovementSnapshot + build_snapshot + queue observer (aa171a2)
- **ui:** embed Scenario Diff tab + sub-server in Results page (26ab806)
- **ui:** add scenario_diff tab module (nav panel + server) (782e1de)
- add biomass_long normalizer + make_biomass_overlay chart (fb4c536)
- **ui:** add make_diff_map + shared NaN→None serializer (a6b685a)
- **spatial:** add spatial_diff_2d + grid_latlon for scenario diff (78bb307)
- **calibration:** Pareto solution picker + config export (0ade369)
- **ui:** per-cell time-series panel on Spatial Results (14f0093)
- **spatial:** cell_timeseries backend for per-cell NetCDF extraction (14491a3)
- **ui:** live config validation panel on the Setup page (2a331b6)
- **config:** add summarize_config_validation helper (single source of truth) (dc198d8)
- **ui:** Results Trophic Network sub-tab (pyvis iframe, cached layout, index slider) (3c843ad)
- **trophic:** species_layout fixed positions + make_trophic_network_html pyvis builder (82e338d)
- **trophic:** diet_network_at per-timestep species aggregation (prey-sum, dead-stage-excluded predator mean) (e13ffac)
- **trophic:** pyvis dep + dietMatrix wildcard reader + label/time/universe helpers (7a3adc6)
- **config:** check_config.py CLI for parse diagnostics (2ed40a4)
- **config:** recursive-ref diagnostics + shipped-config regression (2b59546)
- **config:** line-numbered unparseable/empty_key/duplicate_key diagnostics (7261f73)
- **config:** ConfigDiagnostic dataclass + format/has-errors helpers (eaf0f7f)
- **size-spectrum:** compute_size_spectrum.py CLI (945978a)
- **plotting:** make_size_indicator_timeseries trend chart (873269f)
- **size-spectrum:** per-timestep indicator series + markdown report (70ec335)
- **size-spectrum:** compute_size_spectrum + LFI/slope/mean-size indicators (07ed094)
- **size-spectrum:** community by-size reader + reshape/window helpers (09d6dd5)
- **history:** RUN_HISTORY_DIR constant + default_run_history() helper (ba9cc28)
- **ui:** Compare Runs output-delta chart + table (run_delta wired) (908fc2a)
- **ui:** _delta_for_selected helper for Compare Runs output delta (320bd4b)
- **delta:** compare_runs CLI (5c17d7d)
- **delta:** diverging-bar run-delta chart (0e757e0)
- **delta:** markdown delta report (dac5f7e)
- **delta:** SpeciesDelta + run_delta (union, abs/pct, from-zero, ranked) (2a7927f)
- **delta:** per-species windowed-mean normalizer (wide + long output shapes) (bc160fe)
- **fisheries:** fix mortalityRate reader + compute_mortality_balance CLI (b55b15e)
- **fisheries:** F/M bar chart (d046c55)
- **fisheries:** F/M markdown report (7d32137)
- **fisheries:** MortalityBalance + compute_mortality_balance (F/M) (d00dedf)
- **fisheries:** annual_rate aggregation (per-step → annual, windowed) (b48beae)
- **fisheries:** mortalityRate CSV reader (2-row header + trailing comma) (23bd3b7)
- **fr:** shepherd-fr eval mode + FR-on/off process diagnostic (4c1f111)
- **fr:** phase-14 calibration scaffolding + reconstructed phase-13 base (a5846c1)
- **fr:** functional-response branch in numba kernel + njit arg threading (92efe26)
- **fr:** functional-response branch in Python predation kernel + kernel-vs-oracle value test (e909dee)
- **fr:** EngineConfig fr_shape/fr_halfsat 4-layer wiring + fixture fix (ddf84a9)
- **fr:** parse functional-response keys on background-predator path (8eb65f3)
- **fr:** parse functional-response keys with strict validation (focal path) (861610e)
- **fr:** add predator functional-response schema fields (d9465df)
- **tutorial:** pivot substrate to data/baltic/ subset (5 synthetic-3sp T4 attempts BLOCKED) (6a193ea)
- **tutorial:** stub _tutorial_config helper module (f69b435)
- **calibration-ui:** N-other-live-runs disclosure badge with [switch] stub (6523583)
- **calibration-ui:** current best parameters block with bound-distance hints (cb987ee)
- **calibration-ui:** convergence chart shows best-ever reference line from history (44de081)
- **calibration-ui:** per-species ICES proxy table with magnitude factor (3d5432b)
- **calibration-ui:** run header + liveness_state + pure-helper tests (e4dc2f7)
- **calibration-ui:** module-level RESULTS_DIR + scan helpers + LiveSnapshot reactive (3affb6e)
- **calibration:** NSGA-II callback writes checkpoint + save_run; chart-update regression-pinned (98d5596)
- **calibration:** surrogate-DE writes CalibrationCheckpoint per real-eval round (fe97352)
- **calibration:** CMA-ES writes CalibrationCheckpoint each generation (e518c3c)
- **calibration:** DE wires save_run on completion with tempfile 0o600 fallback (167e6f3)
- **calibration:** DE writes CalibrationCheckpoint with main-thread residual re-eval (4d0603c)
- **calibration:** make_banded_objective returns (callable, residuals_accessor) (d8f6631)
- **calibration:** _ObjectiveWrapper captures per-species residuals + sim_biomass (51b5723)
- **calibration:** LiveSnapshot for atomic per-tick scan results (ab9ed59)
- **calibration:** is_live + probe_writable + liveness_state classifier with boundary tests (1cd64b5)
- **calibration:** read_checkpoint with 4-kind discriminator, size guard, invariant-error catch (07c004b)
- **calibration:** write_checkpoint with atomic tmp+rename and numpy coercion (636623e)
- **calibration:** CheckpointReadResult discriminated union with two-sided invariants (e70ca55)
- **calibration:** CalibrationCheckpoint dataclass with 14 __post_init__ invariants (3cabd6c)
- **calibration:** scaffold checkpoint module with default_results_dir (b950754)
- **economics:** DSVM bioeconomic demo + spatial-output bugfix (#47) (cd590c1)
- **validation:** ICES output validation harness (#46) (969351f)

### Bug Fixes

- **config-diff:** use plain-dict impl per spec, drop unused typing imports (97b757e)
- **run:** session.on_ended cancels the run + _session_alive guards (no DestroyedReactiveError cascade) (b00f674)
- **forcing:** narrow phyc/zooc to non-None for pyright in Mode A (7d3abe2)
- complete the incomplete remediation edges (PR-C) (#93) (c0728e7)
- **scenarios:** harden scenario-store deserialization + validation (PR-B) (#92) (701d026)
- **maps:** Map Builder correctness (polygon mask-edit, lonlat edge, blank shape) (#91) (f3846ac)
- **packaging:** working Docker image + runtime CI gate + demo data resolution (#89) (dc65979)
- **config:** config/schema hardening (validate_value coercion + 4.4.0 migration gates) (#88) (286d375)
- **calibration:** one failure policy — a bad candidate scores inf on all backends (#87) (643aac9)
- **engine:** warn loudly on parsed-but-unapplied mortality features (#86) (f5b0fcf)
- PR-4 IO robustness (cancelled-run status + empty-CSV reader) (#85) (922dd59)
- **scenarios:** backup path appends '.bak' instead of replacing the suffix (#84) (ac5bdea)
- **plotting:** apply theme template + title dict to new charts (house style) (19f9f44)
- **community-metrics:** cast pd.to_numeric for pyright (08dd7df)
- **trophic:** parse the Python-engine diet matrix (<pred>_<prey>) — fixes KeyError 'Prey' (888a482)
- **results:** isolate _get_result_data memo cache to stop diet_chart recalc desync (578879d)
- **fishbase:** ruff format + rename e2e to test_e2e_fishbase.py (CI collect-ignore glob) (d184810)
- **fishbase:** pyright-clean reductions (numpy float array + casts for pandas stubs) (cb0071e)
- **fishbase:** defensive column guards in _match_in_db (review finding) (6747143)
- **deploy:** poll the HTTP health check instead of a single early probe (9ed8a7f)
- **deploy:** run prod from a git clone + guard Shiny OTel source extraction (1dcac33)
- **run:** block the Java engine for background-species configs (Baltic is Python-only) (9f45cff)
- **ui:** render diet heatmap from the engine's <predator>_<prey> matrix (9d1359f)
- **calibration:** OSMOSE_RESULTS_DIR override + StateDirectory so prod checkpoints are writable (8b48545)
- **types:** suppress reportPrivateImportUsage for layer_legend_widget under shiny_deckgl v1.9.2 (6182b4b)
- **ci:** declare httpx in [dev] for the feedback-endpoint TestClient tests (003336c)
- **tests:** skip copernicus mcp-env tests when fastmcp/copernicusmarine absent (6fa0769)
- **ui:** fire-and-forget Python run so the live view streams mid-run (476071b)
- **scenario-diff:** resolve pyright errors, show real time in map titles, add changelog (eb7dcc0)
- **ui:** render species-dimmed spatial output in Map/Flat views (81d6609)
- **types:** cast pandas reductions to silence real groupby unions; drop mis-diagnosed pyright pin (93e2413)
- **ci:** pin shiny<1.6 and pyright<1.1.410 to stop unpinned CI drift (6a56528)
- **types:** resolve pyright errors in trophic_network/size_spectrum/fisheries (2ab217a)
- **ui:** keep validation panel full-width above the split layout (aebfb6b)
- **trophic:** don't double-apply threshold (sub-5% slider was silently clamped) (5197f15)
- **ui:** populate Compare Runs selector from run history on Results-tab entry (7215809)
- **ui:** drop vestigial output_dir guards from Compare Runs readers (2958eee)
- **ui:** Run tab + Compare Runs use canonical run-history dir (default_run_history) (b0b96cc)
- **fisheries:** F/M on exploited life stage(s), excluding unfished-stage natural mortality (fec2172)
- **fisheries:** sum F and M across life stages (fishing is on Pre-recruits, not Recruits) (ccbcebb)
- **fr:** diagnostic preserves per-predator calibrated K + seeds=1 warning (b4fa377)
- **fr:** phase-14 raises (not warns) when frozen phase-13 base is missing (fcff417)
- scope bit-exact parity to Python 3.12 and omit JIT modules from coverage (2e9fcc9)
- **pyright:** silence 57 errors only visible against the CI-mirror venv (eda4273)
- resolve pyright errors (28 -> 0) — incl. one real runtime bug (2bc6305)
- **docker:** install git so pip can resolve shiny_deckgl git+https dep (d437597)
- **deps:** correct shiny_deckgl git URL and pin tag that exists (599dd1d)
- **ui:** Results tab now displays after a Run (df48294)
- **tutorial:** preserve Beat 6 edits across re-runs (conditional copytree) + enforce strict-key validation in regression test (75c2a32)
- **calibration:** reject duplicate param_keys + banded_loss-without-targets (8dbe54e)

### Performance

- **engine:** replace np.add.at with np.bincount in _collect_spatial_outputs (P2) (#41) (c59ae85)
- **engine:** hoist predation scratch buffers per-cell (K1/P1) (#40) (255f060)

### CI/CD

- add numba-disabled leg exercising pure-Python engine fallbacks (98d3e53)
- **visual:** target the visual test file so collection skips [dev]-only-dep modules (c1b1c16)
- **visual:** drop ini addopts in workflow (xdist's --dist not in [viztest]) (b2d0721)
- **visual:** runbook + opt-in digest-pinned gate with per-page baseline updates (a342100)
- **actions:** bump checkout/setup-python/upload-artifact to Node 24 majors (4d22db9)
- **type-check:** type-check the 3.13 path via pyright --pythonversion matrix (032a87e)
- install numba in dev deps so tests don't run the slow fallback path (f854978)

### Chores

- gitignore e2e screenshot + calibration-history artifacts (f623fc6)
- **run:** ruff format fixups for run-feedback UI changes (9ef440a)
- **config:** PR1 final gate fixes (001c530)
- **deploy:** silence benign pip noise (root-user warning + leftover ~dist dirs) (c608a06)
- **live-movement:** widen dot-jitter period, drop dead test branch, fix stale comment (dc97ad0)

### Documentation

- amend scenario-diff plan per 3-angle in-loop review (19b48fb)
- implementation plan for scenario-diff polish (19d8e1e)
- round-2 clarity fixes to scenario-diff spec (90e95d0)
- amend scenario-diff spec per 3-angle in-loop review (ce4768d)
- design spec for scenario-diff polish (shared component + modal) (4ba0f51)
- amend hardening plan per in-loop plan review (blocker + 2 major + minor) (380228d)
- implementation plan for deep-review latent-item hardening (dc15a7d)
- amend hardening spec per in-loop review (2 major + minors) (115b562)
- design spec for deep-review latent-item hardening (a1edda0)
- Sphinx + GitHub Pages API reference site (#94) (1f3a37e)
- harden Run-page-rework plan per workflow review (dot_cap override, layer key, stale tests, CancelledError, e2e race) (910e1ab)
- implementation plan for Run-page rework (547d112)
- spec for Run-page rework (python default, compact UI, live-stream crash fix) (be4c323)
- **jar-swap:** retarget resume plan to v4.4.1 (v4.4.0 resource-forcing bug fixed upstream) (d1aee23)
- run-feedback plan 2nd-pass review fixes (drain placement, e2e budget, comments, docstring) (73fa6c3)
- harden run-feedback plan per multi-angle workflow review (025b296)
- implementation plan for Python run-progress feedback (f50cf91)
- spec round-3 fixes (year off-by-one via 1-based done + pure label helper, py_threads min=0) (7bb1816)
- spec round-2 fix (e2e_baltic.py:57 also clicks the live toggle) (809da1d)
- spec round-1 review fixes (progress lifecycle, ndtperyear key, e2e toggle, threads idempotency) (5380229)
- spec for Python run-progress feedback (788c978)
- **forcing:** add osmose/forcing to CLAUDE.md architecture tree (ef6438b)
- harden CMEMS-forcing plan per multi-angle workflow review (984651f)
- plan round-1 review fixes (parity mask, package init, lint scope) (7a40c22)
- implementation plan for CMEMS forcing conversion core (sub-project A) (30b1d4f)
- spec for CMEMS forcing conversion core (sub-project A) (c3c7654)
- plan round-3 fix (update stale e2e comment, don't delete) (de825df)
- plan round-2 polish (stale-ref grep, files header, e2e id note) (416d766)
- plan round-1 review fixes (panel_conditional, e2e, citations) (156dcce)
- implementation plan for Run-page engine-capability transparency (bb15f0c)
- spec for Run-page engine-capability transparency (f227a49)
- deep-review remediation plan (2026-06-20) (#83) (271e2c7)
- OSMOSE 4.4.0 jar-swap resume plan (cross-engine + ICES validation) (#80) (64ba5ec)
- **plan:** PR1 2nd in-loop review fixes (CI/pitfalls/DRY angles) (eab16dd)
- **plan:** PR1 in-loop review fixes (3 angles, all verified) (ed86058)
- **plan:** PR1 (core config migration to 4.4.0) — 8 TDD tasks (9be003e)
- **spec:** config-migration v3 — ground in Releases.java, fix merge direction (1f28b6d)
- **spec:** config-key migration v2 after in-loop review (2 rounds) (a52bdfa)
- **spec:** config-key migration to OSMOSE 4.4.0 (canonical=new, read-aliases) (57a465d)
- in-loop review fixes for community-outputs spec+plan (8be75f7)
- **plan:** Python-engine community outputs (DistribBySize + meanTL) (c47bb31)
- **spec:** Python-engine community outputs (DistribBySize + meanTL) (396ac22)
- **changelog:** community size-spectrum extension (Sheldon NBSS + MTL/MTI/ABC) (b172c43)
- in-loop review fixes for community size-spectrum spec+plan (e3a4cae)
- **plan:** community size-spectrum extension implementation plan (e32bd24)
- **spec:** community size-spectrum extension (Sheldon NBSS + community metrics) (0644eb0)
- **plan:** full Baltic e2e test implementation plan (inline, 3 phases) (98e5fd3)
- **spec:** full Baltic e2e (run + live movement + Results outputs) design (8a3432a)
- **changelog:** add FishBase/SeaLifeBase trait bootstrap to Unreleased (33e00a1)
- **plan:** round-3 review fixes — SLB per-table degrade, cache evict, sentinel filter, multi-candidate picker, inline panel (drop render-in-modal) (2c700bd)
- **plan:** round-2 nit — correct Task 7 e2e header (modal-open smoke, no network) (4eccb08)
- **plan:** round-1 review fixes — pyarrow dep, field.description, Shiny-safe ids, modal reset, busy indicator (b4f6858)
- **plan:** FishBase trait bootstrap implementation plan (8 tasks, TDD) (810db98)
- **spec:** correct FishBase access to Source Cooperative parquet snapshots (4081c8a)
- **spec:** FishBase/SeaLifeBase species-trait bootstrap design (c53dc2f)
- fix visual plan/spec per live-run findings (#main_nav clip, gate-tolerance self-consistency) (369b936)
- revise visual-regression spec+plan per efficacy/maintenance/cost/operability review (b8a9553)
- revise visual-regression plan per in-loop review (upload-artifact@v6, branches/permissions, max_ratio doc) (c5a1241)
- implementation plan for UI visual regression tests (5cc4291)
- revise visual-regression spec per 3-round in-loop review (eb7e125)
- design spec for UI visual regression tests (1c8d73d)
- record shiny 1.6.x as the supported runtime (DEPLOY.md, CHANGELOG) (1e91671)
- implementation plan for the shiny 1.6.3 port (6996297)
- round-2 spec fixes (Bootstrap-match rationale, deploy.sh version-aware, cma np.Inf, floor-vs-lock) (2d71206)
- revise shiny-1.6 spec per round-1 review (6de1284)
- design spec for porting to shiny 1.6.3 everywhere (9d79645)
- DEPLOY.md — restart osmose-shiny.service after every pull (96b43d1)
- round-2 plan review of NSGA-II (blocker + major, verified by running) (729a60e)
- address plan review of NSGA-II speedup (blocker + majors) (ec21408)
- implementation plan for NSGA-II ProcessPoolExecutor speedup (b056407)
- round-4 review of NSGA-II spec (1 major guardrail + nit) (8df47d0)
- round-3 review of NSGA-II spec (1 major + nit) (9579e41)
- round-2 review of NSGA-II spec (blocker + 2 majors) (7e55f5d)
- address round-1 review of NSGA-II process-pool spec (3 majors) (2e13f64)
- spec for NSGA-II ProcessPoolExecutor speedup (8db6640)
- round-2 plan-review fix — read_feedback docstring <=100 cols (b78b7b1)
- plan-review nits for feedback system (all 3 angles converged) (81b169f)
- implementation plan for feedback system (sub-project 2) (436f9c3)
- address round-1 review of feedback-system spec (blocker + 2 majors) (b0c3375)
- spec for feedback system (sub-project 2) (826ac0e)
- freshen README + cut CHANGELOG v0.13.0; bump __version__ (86adb6b)
- plan-review nits for docs-in-app (all 3 angles converged) (e5e8969)
- implementation plan for docs-in-app (sub-project 1) (4acac33)
- round-2 review fix for docs-in-app spec (converged) (5db432b)
- address round-1 review of docs-in-app spec (ab06a22)
- spec for Docs-in-app (sub-project 1) (15b7bf9)
- plan-review fix — structure test asserts unique nav value (d40cf59)
- implementation plan for Parameter Sensitivity Explorer (c6ca9a4)
- round-4 review fixes for sensitivity-explorer spec (converged) (5155f83)
- address round-3 review of sensitivity-explorer spec (917f685)
- address round-2 review of sensitivity-explorer spec (4 majors) (736d985)
- address round-1 review of sensitivity-explorer spec (78b9c45)
- spec for Parameter Sensitivity Explorer page (f92a86e)
- plan-review nits (badge cell format-clean; spec table font-size) (1ca2790)
- implementation plan for config-diff panel (e67b7bf)
- round-2 review fixes for config-diff spec (converged) (42da847)
- address in-loop review of config-diff spec (e5b5149)
- spec for Scenario Diff config-diff panel (1929afd)
- **live-movement:** add CHANGELOG entry; clarify MovementSnapshot.status (3cb20a1)
- **live-movement:** add converged spec + implementation plan (d8644e5)
- **scenario-diff:** add converged spec + implementation plan (a1289a1)
- **usage:** add task-oriented usage guide + docs index; fix stale README API sketch (a1fc860)
- **plans:** add backlog infra+viewers plan (CI matrix, narrative docs, viewers) (b85de20)
- **changelog:** note live config validation panel (51869ab)
- implementation plan for real-time config validation (e1c1b43)
- fold round-2 in-loop spec review (fresh angles, executed vs real code) (79acb47)
- fold in-loop spec review (2 reviewers, executed vs real code) (d1fac36)
- real-time config validation in the form — design (5a06504)
- **changelog:** property-based tests via Hypothesis (e61407d)
- fold in-loop plan review (executed the plan's code) (18df305)
- property-based tests (Hypothesis) implementation plan — 7 tasks (2e81fea)
- fold round-3 in-loop review (empirical mutation + post-edit consistency) (26cd978)
- fold round-2 in-loop review (teeth + operational angles) (728f4b1)
- fold in-loop spec review (2 executing reviewers, prototyped vs real code) (f59a87d)
- property-based tests (Hypothesis) design — focused 4 targets (1cbc91f)
- **changelog:** trophic-network animation (pyvis) (42827db)
- trophic-network animation (pyvis) implementation plan (738a16a)
- round-2 clean — fix debounce primitive (throttle/debounce, not reactive.event) (4144166)
- fold pyvis in-loop review (2 BLOCKERs) into trophic-network spec (3eedc61)
- revise trophic-network spec to pyvis node-link (Sankey killed by review) (bdc5bde)
- **changelog:** config parser diagnostics (d335964)
- in-loop review fixes for config-parser-diagnostics plan (395cdd8)
- config parser diagnostics implementation plan (b13cbd2)
- round-2 clean — classify empty-key on the post-rstrip value (f892ef8)
- in-loop review fixes for config-parser-diagnostics spec (b115f95)
- CMEMS temperature forcing design spec (engine NetCDF-temp loader + baltic_ev) (7dc9627)
- **changelog:** community size-spectrum diagnostics (d7003de)
- in-loop review fixes for size-spectrum plan (2c4a6ac)
- size-spectrum diagnostics implementation plan (356c782)
- round-2 clean — note the private _read_output_csv coupling (bf62283)
- revise size-spectrum spec per round-1 in-loop review (b0945c3)
- community size-spectrum diagnostics design spec (1d38809)
- **changelog:** Compare Runs works without a loaded output dir (32347e4)
- in-loop review fixes for compare-runs decouple plan (c3401ac)
- compare-runs decouple-from-output-dir implementation plan (d62e850)
- in-loop review fixes for compare-runs decouple spec (4a4ba3a)
- compare-runs decouple-from-output-dir design spec (3ec348c)
- in-loop review fixes for run-history plan (126aaae)
- run-history canonical-dir implementation plan (e679f05)
- run-history canonical-dir reconciliation design spec (49ebd70)
- **ui:** document Compare Runs output-delta section (110b011)
- **ui:** in-loop review polish (broaden render guards, prompt clarity, structure note) (8a64263)
- **ui:** Compare Runs output-delta implementation plan (3d990f8)
- **ui:** Compare Runs output-delta section design spec (7070a0e)
- **delta:** document compare_runs CLI + deferred follow-ons (dfcb422)
- **delta:** round-2 deep-review fixes (fixture preamble + window guard) (8760cd9)
- **delta:** fix plan after deep 4-angle in-loop review (eb7dd6e)
- **delta:** implementation plan + spec wide-format correction (9773993)
- **delta:** result delta-tracking design spec (5de6746)
- **fisheries:** document F/M diagnostics CLI + deferred Kobe follow-up (6d8b2f5)
- **fisheries:** rescope to F/M diagnostics after 4-angle in-loop review (0c2c9f6)
- **fisheries:** fisheries-diagnostics implementation plan (535ea90)
- **fisheries:** fisheries stock-status diagnostics design spec (78f64cc)
- percid overshoot diagnostic — proven cause, fix deferred (9dad350)
- **fr:** phase-14 Baltic FR verdict + diagnostic per-predator K reporting (f04b2c2)
- **fr:** clarify PR-B review nits (predator-set sync note, override comment) (0370697)
- **fr:** config keys + cross-feature caveats + prey-predation-reduction consequence test (e1f4173)
- **fr:** final clean-pass polish (prey-survival test robustness) (89d274b)
- **fr:** round-7 confirmation-review fixes (a7054a0)
- **fr:** round-6 plan rewrite after 4-angle in-loop review (7bb68bc)
- **fr:** round-5 spec re-review fix + implementation plan (705525d)
- rewrite FR spec after round-4 review (2 CRITICALs) (93e88b8)
- fold round-3 diagnostic refinements into FR spec (44cb1e9)
- revise FR spec after round-1+2 in-loop review (e58c942)
- add predator functional response (aggregate, opt-in) design spec (7d18047)
- **plan:** refine density-dependent recruitment plan per review (441ac54)
- **plan:** density-dependent recruitment implementation plan (c01684c)
- **plan:** density-dependent recruitment design (hockey-stick + Shepherd) (5198ed9)
- revise PR #48 plan after second deep review (3b33118)
- implementation plan for PR #48 rebase + Task 11 (3dcd2cc)
- revise PR #48 design after deep multi-angle review (6fde858)
- design for PR #48 rebase + Task 11 resolution (c2122b9)
- **plan:** Ev-OSMOSE FIE-on-cod spec + r2 plan with review fixes (03941da)
- **tutorial:** polish — log_y axis + honest narrative about Baltic transient dynamics (c2ba915)
- **tutorial:** top-of-page README callout + doc-index row + tutorials index (735f350)
- **tutorial:** Beats 2-6 + closing + troubleshooting (Baltic substrate) (aa3631c)
- **tutorial:** preamble + Beat 1 paste-and-run script (Baltic substrate) (694bc99)
- **plan:** r3 of 30-min tutorial plan — fix duplicated suffix, wire numba_warmup, add Predator-extinct branch (3c582ba)
- **plan:** r2 of 30-min tutorial plan — apply round-1 review (TDD discipline, parameter pre-tuning, stopping criterion, conditional commits) (4b1654e)
- **plan:** 30-min 3-species tutorial implementation plan (12 tasks) (f9c3ee3)
- **spec:** r6 of 30-min tutorial — fix stale 0.8/0.99 reference in Task 9 (5502bf2)
- **spec:** r5 of 30-min tutorial — apply round-5 polish (CONFIG/build_config cleanup, accessibility 0.99, BASELINE_PERTURBATION used, ruff-clean skeleton, task ordering) (1585599)
- **spec:** r4 of 30-min tutorial — apply round-4 review (CONFIG/build_config naming, row count, relativefecundity, accessibility scaling, headless fallback) (2349b62)
- **spec:** r3 of 30-min tutorial — apply rounds 1-3 in-loop review (8bd86c9)
- **spec:** 30-minute 3-species tutorial design (e35625a)
- **calibration:** design spec + implementation plan for progress dashboard (95039b2)
- **perf:** 2026-05-08 perf arc overview (#45) (09bdb8a)
- **perf:** P4b not-shipping — __post_init__ bypass below 2% gate (#44) (45a0556)
- **perf:** P4 not-shipping — state.replace cache below noise floor (#43) (9b8ed62)
- **perf:** P3/A4 not-shipping — compute_feeding_stages already below gate (#42) (8a2f9da)
- **plan:** post-v0.12.0 perf plan — K1 + np.add.at + state.replace (r3) (#39) (d5e71d5)

### Other

- v1.0.0 (2849b96)
- Merge feat/scenario-diff-polish: shared config-diff component + compare modal (3624c11)
- record real run duration_sec across both engine paths (f77528d)
- sweep osmose_wizard_/osmose_maps_/osmose_val_ temp dirs (e4b411c)
- warn on unsupported fishing selectivity types 2/3 (silently knife-edged) (8f40eea)
- Merge feat/run-page-rework: Python default, compact Run UI, live-stream crash fix (70c9499)
- Merge feat/python-run-feedback: Python-engine run-progress feedback (f1682ae)
- Merge feat/cmems-forcing-core: CMEMS->OSMOSE forcing conversion core (sub-project A) (9d39da0)
- Merge feat/run-engine-capability: Run-page engine-capability transparency (8560cc6)
- redact leaked credential from tracked docs + scan whole tree (#90) (de6537d)
- OSMOSE 4.4.0 jar swap — PR-A: config value-migration layer (#79) (c9454d9)
- Config-key migration to OSMOSE 4.4.0 — PR2 (UI/writer/calibration wiring) (#78) (dc2d701)
- declare pyarrow runtime dep for fishbase parquet reads (6094c84)
- version-aware dependency upgrade (cma/shinyswatch/shinywidgets/deckgl) with floor check (d8eadad)
- promote shiny to 1.6.x; pin shinyswatch>=0.11, shinywidgets>=0.7, cma>=4.0, shiny_deckgl@v1.9.2 (1e71007)
- Apply ruff formatting to app.py (fix: code-quality) (c82d27c)
- **trophic:** fold in-loop plan-review fixes (5d46d25)
- **temperature-forcing:** close the line — no engine bug, blocked behind calibration (34c558b)
- **helcom:** freeze HOLAS-3 fish snapshot; no validator (rescoped after in-loop review) (c890e12)
- test(history)+docs: lock writer==reader run-history dir invariant (77c1324)
- **run-history:** round-3 clean — sync File Structure header with Step-1b files (818a059)
- **run-history:** fold round-2 findings — writer-test CWD-pollution fix + grep-count correction (77e8f5f)
- Density-dependent recruitment: Shepherd stock-recruitment (+ hockey-stick) (#50) (0b1fc27)
- Ev-OSMOSE FIE-on-cod: genetics plumbing + engine fixes + baltic_ev fixture (#48) (29b5206)
- Merge pull request #49 from razinkele/fix/shiny-deckgl-pin (3e58091)

### Refactoring

- **scenario-diff:** delegate config table to shared component (e2c8ba1)
- **run:** assert choose_live_layer (drop dead layer-builder re-exports + noqa) (e2c3ae7)
- **mcp:** delegate generate_osmose_* to osmose.forcing core (55b47fb)
- **run:** engine tabs -> client-side conditional settings (no input race) (4ef6746)
- **config:** route Run gate and CLI through summarize_config_validation (DRY) (a394bb1)
- **ui:** extract _compare_run_choices helper (0fdf6c0)

### Styling

- **e2e:** ruff format test_e2e_baltic.py (lint = check + format) (584979a)
- **fishbase:** apply ruff format (the format changes that the prior bad git-add aborted) (2603697)
- apply ruff format to 91 drifted files (6a7e941)
- **test:** drop unused pytest import in test_ices_proxy (2cfb168)
- **test:** hoist E402 imports (7e13ed0)

### Tests

- **e2e:** compare-scenarios modal renders a diff (e483786)
- assert a fresh session config_dir survives a normal-age cleanup sweep (c3d5bff)
- **e2e:** expand live card (new stream gate) instead of the removed switch (a0de6b8)
- **e2e:** drop manual live-toggle clicks (auto-on); assert plain-run progress (df47e80)
- **capabilities:** cover unknown-engine fallback, list isolation, truthiness edges (f9d34ce)
- **config:** bioen ingestion-unification parity gate (base-wins, intended change) (b6babf8)
- **engine:** parity note + final gates for community outputs (a9a3017)
- **community-metrics:** real-data eec smoke + final gate pass (9d176d3)
- **e2e:** assert Baltic spatial output renders (pill enables + map) + screenshot (ac92437)
- **e2e:** assert Baltic biomass chart + diet heatmap render (regression guard) (dc9daf3)
- **e2e:** Baltic full-run skeleton — load + Python run + live movement (1912dec)
- **visual:** refresh setup baseline for the FishBase bootstrap panel (3afae99)
- **fishbase:** e2e smoke — bootstrap panel renders on setup page (aa3a40e)
- **fishbase:** record cod + green-crab parquet fixtures (634b637)
- **otel-guard:** defer app import into test bodies to fix CI collection (b141bfa)
- **visual:** suppress Shiny toast to fix movement-page snapshot flake (b9179af)
- **visual:** authoritative container baselines (5 pages, inspected) (82428a2)
- **visual:** retry-until-stable capture (fixes Setup non-determinism in CI container) (46612f5)
- **visual:** use top-level import re instead of __import__ (final-review nit) (19f3d78)
- **visual:** Fishing, Movement, Advanced page snapshots (b55d81f)
- **visual:** Playwright harness + nav-chrome and Setup snapshots (4b50b32)
- **visual:** pure compare_images core (ratio + pixel-floor + mean-delta) with unit tests (d769c55)
- **visual:** add viztest extra, visual marker, collection guard, gitattributes (eb942f9)
- **e2e:** dismiss the startup changelog modal before nav clicks (4e740cb)
- **feedback:** e2e submit→store + CHANGELOG entry (ab6e6ed)
- **docs:** restore hardened e2e modal dismissal (focus-independent + localStorage poll) (044db54)
- **docs:** restore plan-verbatim e2e modal dismissal (fix: spec-compliance) (e5439bb)
- **docs:** e2e startup modal + About tabs; CHANGELOG entry (06e6541)
- **sensitivity:** e2e explorer page + CHANGELOG (3eb4873)
- **scenario-diff:** e2e config-diff panel + CHANGELOG (0624769)
- **e2e:** live movement view streams during a Python run + cancel path (da7a430)
- **e2e:** scenario diff tab renders overlay + spatial maps (cfaf086)
- harden csv-overlay perf guard against xdist contention (02c43d3)
- parallelize suite with pytest-xdist (~3.5x faster) (30efbca)
- skip eec/baltic data-dependent tests when gitignored artifacts absent (7d07de7)
- **hypothesis:** make window property two-sided (final-review teeth fix) (e7268bb)
- **hypothesis:** size-spectrum helper properties (convexity, LFI boundary, bin-width, window) (1c09159)
- **hypothesis:** diet_network_at properties (bounds, monotonicity, prey-sum, dead-stage) (512559b)
- **hypothesis:** preamble-detection properties (detect-k, no-raise, cache-invalidation) (2baea1b)
- **hypothesis:** config writer->reader round-trip properties (aa6d5a0)
- **hypothesis:** shared property-test strategies (f9c15bb)
- **hypothesis:** add hypothesis dev dep + deterministic ci profile (34f73a6)
- **fr:** background-inclusive diet aggregator + width-16 diagnostic test (4aefd36)
- **fr:** bit-exact parity-off gate + type1==absent + background-on + inert-prey-only (8356f54)
- **fr:** wire numba=False to the Python predation fallback via _HAS_NUMBA patch (57fa1ba)
- **fr:** shared run harness + FR config-injection helpers (cb8211e)
- **tutorial:** share Baltic sim across tutorial tests via module-scoped fixtures (06163ca)
- **conftest:** ignore e2e modules at collection when playwright missing (9e523d8)
- **tutorial:** encode measured equilibrium bounds (Baltic, seed=42) (3db8d5f)
- **tutorial:** replace numba_warmup stub with real session-scoped warmup (8e261f7)
- **tutorial:** regression test in final form (RED until Tasks 4-9) (3a23a3c)
- add tmp_results_dir + synthetic species fixtures for calibration tests (c3f573f)

## [0.12.0] - 2026-05-08

### Features

- **schema:** choice_labels for fisheries.selectivity.type ENUM (Phase 2 finisher) (#27) (f436be5)

### Bug Fixes

- **validation:** close broad schema-engine parity TODO from C1 (#28) (8b5908d)
- **engine:** average distribution dicts across recording window (M1) (#22) (f8dfd42)
- **ui+engine:** cooperative cancellation through simulate() (C4 Phase B) (#18) (f7d8e28)
- **ui:** render multi-value config entries as read-only text inputs (H12) (#17) (3958b41)
- **app:** defer cleanup_old_temp_dirs() until first session start (H11) (#15) (e0ead58)
- **engine:** Phase 3 — M4 Gompertz bounds, M5 accessibility/n_dead clamps, RNG docs (#11) (f16a057)
- **engine:** reproduction parameter bounds (H10) (#10) (8ff56a7)
- **schema:** field-quality fixes from Phase 2 plan (#9) (dc95f55)
- **validation:** close schema-coverage gaps on examples + minimal (H1, H4, H2) (#8) (dd55620)
- **schema:** movement keys (C1) — engine reads movement.{property}.map{N} (#5) (06b432e)
- **ui:** invalidate state.output_dir on failed/cancelled run (C4 Phase A) (#7) (65b0d7e)
- **ui:** path-traversal hardening in results page (C3) (#6) (de9bfa0)
- **schema:** output.bioen.sizeInf -> sizeinf; engine never read camelCase (C2) (#4) (b62ff8e)
- **validation:** allowlist baltic background-species keys (C5) (#3) (d7b9a6d)

### Performance

- **engine:** vectorise _precompute_map_indices per-species (A2) (#36) (1f717fe)
- **engine:** vectorise accessibility school-index lookup (A1) (#35) (70cc1da)
- **mortality:** drop redundant n_dead zeros allocation (H6 partial) (#31) (e0e1d94)
- **bench:** --config flag + per-fixture grid resolution + name-list guard (#30) (38dc8f3)
- **engine:** vectorise biomass_by_cell DSVM accumulator (H7) (#29) (8c6621e)

### Documentation

- **perf:** A3 not-shipping post-mortem (#37) (3c0b66c)
- **plan:** vectorise the non-JIT'd Python-side perf hot paths (#34) (ceb59f5)
- **plan:** kernel-surgery plan for remaining Phase 4 perf items (r2, post-review) (#32) (39725cf)
- **plan:** add deep-review remediation plan (9-iter loop-converged) (3851b9e)

### Other

- v0.12.0 — Python-side perf wins + deep-review remediation + B-H (#38) (31a2386)
- K4 — eec_full 5yr profile + go/no-go decisions for K1/K2/K3 (#33) (1839a1c)
- Merge origin/master into local master (ebe8343)
- bounded-runtime DE — patience + wall-clock cap (post-incident) (cf5cb8e)
- DE intermediate checkpointing — interrupt-safe long runs (a6c596b)
- optimizer benchmark on synthetic problems (fe0c04c)
- --optimizer flag wires CMA-ES + surrogate-DE into calibrate_baltic (135aa8f)
- **surrogate-de:** nfev accounting, GP fit recovery, warm-start warn (8edffa4)
- **cmaes:** correctness fixes for success flag, bounds, NaN handling (54b61d1)
- harden D4 sensitivity script against silent data loss (b7a5708)
- add GP surrogate-assisted DE runner (Tier C1 speedup) (8649e55)
- add CMA-ES runner (Tier C2 speedup) (6a90cf6)
- add Sobol sensitivity script for phase 12 param pruning (D4) (15e610f)
- launch wrapper for Tier A+B fast phase 12 calibration (f775df3)
- warm-start, tunable tol, and Tier A speedup knobs (1ae7630)
- **phase12:** enable Beverton-Holt density-dependent recruitment (816d5c1)
- **background:** set length on background schools (bg-predation fix) (92088c9)
- v0.10.0 — calibration on PythonEngine in-memory (d4eebe1)

### Refactoring

- **schema:** Phase 2 field-quality bundle — predation, bioen, ltl, fishing (#26) (936769c)
- **ui:** consolidate state.loading into state.busy (M10) (#19) (27fe142)
- **ui:** extract input_id_for_field/key helpers (M13) (#16) (6dda518)
- **ui:** make _inject_random_movement_ncell pure (H3) (#14) (7133fa3)

### Tests

- **engine:** NaN propagation through fishing_mortality (H8 — final) (#25) (c654f7d)
- **engine:** JIT determinism across thread counts (H9 — verified) (#24) (399339c)
- **engine:** NaN propagation extensions for reproduction/accessibility/starvation (H8) (#23) (30b04f6)
- **engine:** pin size-bin Java parity (M3 — verified, no code change) (#21) (6aa5cc4)
- **engine:** NaN/Inf propagation audit through mortality processes (H8) (#20) (9c85a8b)
- Phase 5a — L brittleness fix, M7 lifespan boundary, M8 runner failure modes (#13) (64a623a)
- **engine:** pin feeding-stage Java parity (M2 — verified, no code change) (#12) (a0574e4)

## [0.11.0] - 2026-04-28

### Bug Fixes

- **engine:** slice per-species arrays to focal-only in reproduction (37bc1d1)

### Documentation

- **plan:** Beverton-Holt + Ricker stock-recruitment implementation plan (c6b1b2f)
- **spec:** add .docx version of non-rectangular grids study (2daf029)
- **spec:** non-rectangular grid feasibility study (a5481b1)
- **plan:** round-3 cleanups — commit-message pattern + _expected_errors note (15673e7)
- **plan:** tighten __init__ signature decision (round-2) (d1202f3)
- **plan:** calibration plan round-1 review fixes (836625b)
- **plan:** calibration-python-engine implementation plan (dc5faae)
- **spec:** round-3 final-pass fixes (cb94146)
- **spec:** pin cache-key authoritative source (round-2 cleanup) (080fd78)
- **spec:** calibration spec round-1 review fixes (ea185fa)
- **spec:** calibration throughput — port NSGA-II to PythonEngine in-memory (d7fa894)

### Other

- bump 0.10.0 -> 0.11.0 (origin already has v0.10.0 tag at d4eebe1) (a24090d)
- docs+version: Beverton-Holt SR documented as post-parity divergence (e74326d)
- **reproduction:** apply stock-recruitment to per-step eggs (1c9cb28)
- **reproduction:** cleanup — NDArray annotations, diagnostic mismatch error, sharper zero-SSB test (57ad8b4)
- **reproduction:** add apply_stock_recruitment helper (B-H + Ricker) (db9338e)
- **config:** cleanup — docstring, schema desc trim, top-level pytest import, n_bkg consistency (bdaa398)
- **config:** parse stock.recruitment.{type,ssbhalf} per species (33c216f)
- add stock.recruitment.{type,ssbhalf} fields per species (05eed2f)
- compare two phase-12 calibration runs (d8df5db)
- activate grey seal + cormorant background species (f54bb26)
- widen mortality bounds instead of background species (edcea8b)
- handle --phase 12 (joint optimization) (a9b43d4)
- add joint phase 1+2 option (--phase 12, 24 params) (ef802c2)
- cap DE workers at 8 (from -1) to avoid RAM exhaustion (8b42497)
- enable DE process-pool parallelism (da7956d)
- widen flounder + pikeperch fishing upper bounds (8c8a349)
- Revert "baltic: add grey seal + cormorant as background species" (6541e9f)
- add grey seal + cormorant as background species (4d5e7fb)
- 2026-04-21/22/23/24 session work — map fixes, calibration, plan (0d1cdf3)

### Tests

- **reproduction:** multi-step integration smoke for B-H + Ricker (9e74dd8)
- **reproduction:** derive season from cfg.n_dt_per_year, isolate rng per call (c58f702)
- **reproduction:** pin linear-formula regression for type=none across SSB sweep (52653ab)
- **reproduction:** fix misleading SSB comment, isolate RNG per call (62c715c)

## [0.10.0] - 2026-04-21

### Documentation

- parity roadmap STATUS-COMPLETE audit — mark Phases 2/3/4 shipped (9f8af75)

### Other

- v0.10.0 — calibration on PythonEngine in-memory (d4eebe1)

## [0.9.3] - 2026-04-19

### Features

- **predation:** public predation_for_cell API (Phase 7.1 commit 1) (72f80a3)

### Documentation

- CHANGELOG entry for Phase 7.1 predation reconciliation (0b82e68)
- **tests:** fix stale predation() docstring in rng_consumers (20649e0)
- parity-roadmap §7.1 STATUS-COMPLETE (Phase 7.1) (7f9a3e7)
- **plan:** round-2 clarify cell_x/cell_y irrelevance for dispatch (af256ff)
- **plan:** Phase 7.1 plan round-1 review fixes (f4914d1)
- **plan:** Phase 7.1 predation-reconciliation implementation plan (e8d10cc)
- **spec:** Phase 7.1 round-4 review — bug-hunting pass (4fec5c8)
- **spec:** Phase 7.1 review-driven revisions (6c3aced)
- **spec:** Phase 7.1 predation-reconciliation design (0f16837)

### Other

- v0.9.3 (ea31ac8)

### Refactoring

- **predation:** update stale comments in predation_for_cell (Phase 7.1 task 3 follow-up) (009c781)
- **predation:** delete batch predation() orchestrator (Phase 7.1 commit 3) (37ceeb1)
- **tests:** expand single-school resource test to 2 schools (Phase 7.1 task 2 follow-up) (ed62a76)
- **tests:** migrate test_engine_rng_consumers to predation_for_cell (Phase 7.1 commit 2f) (2aa6018)
- **tests:** migrate test_engine_feeding_stages to predation_for_cell (Phase 7.1 commit 2e) (12c8255)
- **tests:** migrate test_engine_background to predation_for_cell (Phase 7.1 commit 2d) (5ca231a)
- **tests:** migrate test_engine_predation to predation_for_cell (Phase 7.1 commit 2c) (ec3edd3)
- **tests:** migrate test_engine_diet to predation_for_cell (Phase 7.1 commit 2b) (9461419)
- **tests:** migrate test_engine_predation_helpers to predation_for_cell (Phase 7.1 commit 2a) (0ca3c60)

## [0.9.2] - 2026-04-19

### Features

- **config:** unknown-key validation at EngineConfig.from_dict (Phase 7.3) (327a20c)

### Bug Fixes

- **config:** spec-review polish — restore UnknownKey export + strip empty-key artefact (66b3dcd)

### Documentation

- update README + CLAUDE.md for Phase 7.3 config validation (3af9f9a)
- CHANGELOG entry for Phase 7.3 config validation (f29c91d)
- **plan:** iter-4/5/6 review fixes — warn-mode integration, glob helper, arithmetic cleanup (008a8bb)
- **plan:** iter-3 Step 7 hint fixes (744ae1b)
- **plan:** iter-2 fixes — drop unused functools import + rewrite stale path prose (5761a72)
- **plan:** iter-1 review patches to config-validation plan (bad68cb)
- **plan:** config-validation implementation plan (Phase 7.3) (33b0478)
- **spec:** remove stale +13/d124de6 baseline paragraph (iter-2 fix) (557ee1b)
- **spec:** iteration-1 review patches to config-validation design (1a0c996)
- **spec:** self-review fixes to config-validation design (e8294ee)
- **spec:** config validation design (Phase 7.3) (4d273e6)
- **parity-roadmap:** Phase 7 honesty pass — 7.2 shipped, 7.1+7.3 scoped accurately (d124de6)
- **parity-roadmap:** Phase 6 STATUS-COMPLETE (bioenergetic module) (ede19d3)

### Other

- v0.9.2 (0e59258)
- **config:** align logging + canary loader with project conventions (d7181ca)

## [0.9.1] - 2026-04-19

### Features

- **economics:** wire write_economic_outputs into simulate end-of-run + STATUS-COMPLETE Front 6 (1dcffd7)

### Chores

- replace deprecated update_navs + gitignore ephemeral paths (b1e9328)

### Other

- v0.9.1 — Front 6 wire-up + post-release cleanups (7c68e7a)

### Tests

- **e2e:** sync Playwright assertions to current tab labels (259d3d1)

## [0.9.0] - 2026-04-18

### Features

- **output:** spatial outputs — biomass / abundance / yield-biomass NetCDF (901b3be)
- **output:** NetCDF per-species distributions + mortality-by-cause (d5947f0)
- **output:** diet CSV Java-parity — one file, one row per recording period (5e96916)
- **calibration-ui:** Pareto/Weighted toggle for surrogate optimum (84e5ab7)
- **calibration-ui:** n_workers numeric input for preflight (95e858d)
- **calibration-ui:** red-banner modal for PreflightEvalError (c8b2e32)
- **calibration:** ICES SAG validator for Baltic F rates and biomass envelopes (2be016f)
- **calibration:** problem.py robustness (timeout/stderr/cleanup) (8358725)

### Bug Fixes

- **baltic:** post-rename cleanup + Java-compat regression tests (89734a0)
- **calibration:** unit-aware F weighting + defensive snapshot pull + coverage tests (590240e)
- **calibration:** surrogate multi-obj returns Pareto or weighted-sum (6d75310)
- **calibration:** loud failures + abort threshold in preflight eval (4de10ae)

### Performance

- **calibration:** parallelize preflight eval with ThreadPoolExecutor (a454758)

### Chores

- gitignore .bak + calibration_results; archive sensitivity plan (355e7f4)

### Documentation

- post-session roadmap STATUS-COMPLETE for fronts 1-4 (7482b6f)
- SP-4 changelog + Phase 5 STATUS-COMPLETE (445f354)
- **plans:** fix stale test-count arithmetic in SP-4 plan self-review (e03a69c)
- **spec,plans:** iteration-2 spec + plan patches for SP-4 (47349a8)
- **spec:** SP-4 spec iteration-1 patches (internal consistency + Java parity) (fc7b4cc)
- **plans:** iteration-2 patches to SP-4 plan (542bcf9)
- **plans:** rewrite SP-4 plan after 4-reviewer ground-truth audit (0c74795)
- **plan:** SP-4 output system implementation plan (e036338)
- **spec:** scrub two residual output.spatialized.* config-key references (8ad2103)
- **spec:** SP-4 review-round-1 corrections (553ece4)
- **spec:** SP-4 output system design (Front 4) (b77e85d)
- changelog for calibration UI Phase 3 (62f628b)
- **plan,spec:** plan review-round-1 corrections (a476a0e)
- **plan:** calibration UI Phase 3 implementation plan (aef168f)
- **spec:** fix SilentException import path to shiny.types (was shiny.reactive) (0bbfdfb)
- **spec:** calibration UI Phase 3 review-round 1 corrections (38676a1)
- **spec:** calibration UI Phase 3 design (Front 3) (1cafed5)
- modernize README (TOC, Baltic example section, doc index) + changelog for review fixes and provenance doc (034f614)
- **baltic:** full provenance doc for the Baltic example (sources, scripts, per-parameter refs) (4031138)
- changelog for Baltic ICES cross-validation (9797e2f)
- **baltic:** document ICES snapshot refresh workflow (722f21f)
- **baltic:** summarize ICES cross-validation findings and known limits (2926436)
- **baltic:** scaffold ICES SAG snapshot directory + manifest (028beb7)
- roadmap for closing remaining fronts (ICES MCP → Java fishery reformat → UI Phase 3 → SP-4) (2fa0737)
- **plans:** STATUS-COMPLETE banners on three more shipped plans (fb08acc)
- **plans:** STATUS-COMPLETE banners on five already-shipped plans (934b46b)
- **plans:** loop-review patches to ICES SAG validation plan (518de4b)
- **plans:** mark UI Phase 2 complete; fix ICES plan MCP-shape drift (a313866)
- plan for ICES SAG cross-validation of Baltic calibration (d923ad0)
- changelog for calibration/sensitivity fixes (b8a58b4)

### Other

- v0.9.0 — full Phase 5 output-system parity + calibration UI Phase 3 + Baltic ICES validation (37bdafb)
- **baltic:** strip underscores from fishery names for Java-engine compatibility (98f478e)
- **baltic:** freeze ICES SAG snapshots for eight Baltic stocks (2024 advice, cod.27.22-24 on 2022) (a7d65a5)
- load-example picker on grid page + calibrate_baltic popsize_mult (fc5f271)
- **baltic:** grid-mask rebuild + ICES validation + whitefish→smelt swap (d61ea1c)

### Refactoring

- **scripts:** return-type hint + itertools counter in calibrate_baltic (7ace2f3)
- **calibration:** split detect_issues into per-category helpers (95db190)
- **calibration:** split run_preflight into Morris/Sobol stages (13f9474)

### Tests

- make_minimal_engine_config helper for SP-4 tests (0779581)
- **calibration:** regression fence for F-rate and biomass-envelope drift vs ICES (0435fde)

## [0.8.1] - 2026-04-17

### Features

- auto-load .env in copernicus MCP server (9b8d197)
- **data:** add Baltic NetCDF grid and fix LTL trophic level key (f1bcd8f)
- **engine:** wire XorshiftRNG into simulation via java_compat_rng flag (9bf9d11)
- **engine:** add Java-compatible Xorshift RNG for bit-exact parity (70425ee)
- add dynamic accessibility, Python engine UI, Baltic example, and renderer badge (396e496)
- **engine:** wire bioen starvation into mortality loop with bioen_enabled switch (24e8296)
- **engine:** add foraging mortality function with constant and genetic modes (60dc41f)
- **engine:** add by-dt-by-class additional mortality variant (eb6f977)
- **engine:** add fishing scenario auto-detection from config keys (0579da2)
- **engine:** wire Gaussian/log-normal selectivity into fishing mortality (3e8c509)
- **engine:** add catch-based proportional allocation fishing variants (f713b7a)
- **engine:** add rate-by-dt-by-class fishing mortality variant (cdeb063)
- **engine:** add Gaussian and log-normal fishing selectivity types (496dbce)
- **engine:** add SingleTimeSeries and GenericTimeSeries with CSV loading (f976c7b)
- **ui:** add preflight screening checkbox, modal, and handler wiring (4f7b565)
- **calibration:** export preflight API from __init__ (47d0fc0)
- **calibration:** add run_preflight() two-stage orchestrator (fe6229a)
- **calibration:** add preflight issue detection logic (4ad9231)
- **calibration:** add Morris screening with multi-objective aggregation (36db8b4)
- **calibration:** add preflight data model — enums and dataclasses (165d1ba)
- **calibration:** export history module from __init__.py (a1a63d8)
- **calibration:** add banded loss, validation, history, and 2D sensitivity handlers (6a9bb06)
- **calibration:** restructure tabs, add banded loss/validation/history/correlation UI (1da6bdf)
- **calibration:** add history persistence module (2b42a0b)
- **calibration:** add correlation chart, upgrade sensitivity for multi-objective (aa242e7)
- **calibration:** export new public API from __init__.py (953405a)
- **calibration:** add evaluation cache and schema validation to problem (ec2b148)
- **calibration:** add surrogate cross-validation and fit_score_ (00c724d)
- **calibration:** extend sensitivity analysis for multi-objective (d1dd600)
- **calibration:** add multi-seed validation and candidate ranking (c1a27e2)
- **calibration:** add composable banded loss objectives (855b594)
- **calibration:** add BiomassTarget data model and CSV loader (9af1cd7)

### Bug Fixes

- **engine:** keep Numba enabled with java_compat_rng flag (3270bc1)
- **engine:** distinguish null-map migrations from placement failures in warning (679b70f)
- **tests:** update tests for new fishing config fields and sigmoid API (64c5676)
- apply test coverage + dependency ordering review to plan (653149d)
- apply code correctness + spec alignment review to plan (7027c98)
- **deploy:** add --root-path /osmose for reverse proxy WebSocket routing (b28db08)
- **calibration:** single-obj Pareto crash, NSGA-II convergence persistence, absolute HISTORY_DIR (6716e99)
- **calibration:** track duration_seconds, fix surrogate convergence format, add post_validation API (6861b26)
- **docs:** Phase 2 plan — fix except placeholder, thread-safe history save, dead code (d6a043e)
- **docs:** Phase 2 spec — add objective_names to history JSON, derive species_names (b5d1e27)
- **docs:** correct Phase 2 spec — navset names, tmpl params, run_id conflicts (74a07ee)
- **calibration:** guard worst_species_penalty against empty list, document first-objective-only metrics (87baf55)
- **engine:** align egg detection to first_feeding_age_dt (F4E) (6d7502c)
- **ui:** accessibility, UX safety, and consistency improvements (cb35aef)
- **config:** validation, writer routing, scenario persistence fixes (3b5601c)
- **engine:** safety and correctness fixes across engine processes (39ad713)

### Performance

- **calibration:** gate history buttons on tab selection + reactive trigger (d6d3f29)

### Chores

- gitignore operational dirs (.remember, logs, cmems_cache) (9b427ec)
- clean up ruff F401/F841 in non-CI-scoped scripts (d1ee962)
- register ICES MCP server in .mcp.json (ab3fd88)

### Documentation

- ship osmose-master java test/build-discipline patch (34707a4)
- add 2026-04-17 deep-review fixes plan (4525c92)
- apply 4-task review to SP-5 bioen activation plan (01b6fad)
- add SP-5 bioen activation implementation plan (123bdd1)
- apply 3-task review to SP-2 additional mortality plan (bb32dd7)
- add SP-2 additional mortality variants implementation plan (cc72bdb)
- apply 5-task review to SP-1 fishing plan (bec15e8)
- add SP-1 fishing system completion implementation plan (8011c4d)
- apply 5-task review to SP-3 timeseries plan (4bac915)
- add SP-3 time-series framework implementation plan (104b784)
- apply 5-iteration Java source review to parity spec (4f3863a)
- apply review fixes to Java parity spec (9 issues) (cb8ae1d)
- add full Java OSMOSE 4.3.3 parity design spec (3bcdd3e)
- apply 10-task review to preflight implementation plan (540c96f)
- add pre-flight sensitivity analysis implementation plan (c9e202a)
- apply 6-iteration review to pre-flight sensitivity spec (9c24e33)
- add pre-flight sensitivity analysis design spec (dcad6a7)
- add ICES data access implementation plan (b4cf65e)
- apply 4-iteration review to ICES data access spec (a6e1558)
- add ICES data access MCP server + skill spec (b1a78ef)
- add calibration UI Phase 2 implementation plan (9ab6b31)
- add calibration UI Phase 2 design spec (0b8cc86)
- add calibration library gaps Phase 1 implementation plan (b2b110d)
- fix 10 issues in calibration library gaps spec (f8c6f03)
- add calibration library gaps Phase 1 design spec (7dbb43b)

### Other

- v0.8.1 — deep-review fixes (credentials, types, docs) (e2bedc2)
- 2026-04-17 deep-review fixes (credentials, types, docs) (2c45323)
- encode calibration preflight invariant via _require_preflight helper (5a50a36)
- widen param_names annotation for pandas DataFrame columns (0caf824)
- annotate reactive.value generics for cal_X/cal_F (b036a1f)
- broaden load_timeseries return, align ByYearTimeSeries param name (f23e733)
- narrow stage_accessibility and access_matrix for prey-scale path (b5e47c2)
- cast bioen eta to float to match bioen_starvation signature (4653d81)
- hoist fishing_catches to narrowed local in catch allocator (dde6d78)
- declare SchoolState.imax_trait and guard None in fields() iterators (59ccca1)
- remove committed CMEMS credentials from .mcp.json, document env setup (6e71a2e)
- require CMEMS credentials from env, remove hardcoded fallback (ddb742b)
- add reference_point_type and metadata to Baltic targets CSV (a8a56ef)

### Refactoring

- extract _require_creds helper, add behavioral guard test (3973069)
- **deploy:** switch from shiny-server to standalone Uvicorn service (2eb860a)

### Styling

- format calibration UI Phase 2 files (597b592)
- format calibration library gap files (b9c5881)

### Tests

- detect literal CMEMS credentials under any mcpServers env block (3b618e4)

## [0.8.0] - 2026-04-13

### Features

- **engine:** add movement.map.strict.coverage config key (M-7) (9911cc7)
- **engine:** add uncovered-slot fixture + strict parameter to MovementMapSet (M-7) (e3c218a)
- **ui:** extract parse_nspecies to shared _helpers.py (M-9) (2c5ba61)
- **engine:** MPAZone validates grid shape and binary values (I-8) (195b873)
- **engine:** validate bioen_* field coupling at EngineConfig construction (I-2) (ed009b3)
- **engine:** add SchoolState.validate() for biological invariants (I-1) (936eb33)
- add Java/Python tabbed layout to Run page (f6bc5c9)
- wire new pages with engine-gated nav items (578a2ac)
- add Ev-OSMOSE genetics stub page module (14d2332)
- add Python engine diagnostics page module (3d02fac)
- add economic module stub page module (2febf66)
- add Java/Python engine selector toggle in header (9991f74)
- add engine_mode reactive field to AppState (d20862d)
- register Map Viewer tab in app navigation (0d1b778)
- add Map Viewer page with file list and deck.gl preview (842594a)
- move model info into header bar, remove second row (e8a2f42)
- deep review fixes, CSV separator fix, automation setup, map display tests (634498e)
- add species distribution and fishing maps to grid overlay selector (b141fcd)
- wire Spatial Results page into nav with disabled pill state (b4f7cf6)
- implement spatial_results_server with data loading and map rendering (74ca06d)
- add spatial_results page skeleton with UI layout (6a32e18)
- **genetics:** seeding phase + config fields for transmission_year and neutral loci (579bf66)
- **genetics:** add neutral loci to GeneticState and inheritance (d6b6295)
- **genetics:** wire trait_overrides into _bioen_step and _bioen_reproduction (1b3384a)
- **economics:** add economic CSV output files (261d2fb)
- **economics:** add annual reset and catch memory update in simulation loop (c659736)
- **economics:** add full cost model, stock catchability, and catch memory (136a5b0)
- **economics:** add travel cost and stock-dependent revenue calculations (5b5afaf)
- **economics:** integrate effort map into fishing mortality scaling (b7c7ae1)
- **simulate:** wire genetics and economics into simulation loop (884cb21)
- **config:** add genetics_enabled and economics_enabled flags to EngineConfig (a564167)
- **economics:** add DSVM logit choice model and effort aggregation (b138f17)
- **economics:** add FleetConfig, FleetState, and config parsing (9612e98)
- **genetics:** add gametic inheritance with fecundity-weighted parent selection (8157bf4)
- **genetics:** add trait expression and phenotype override mechanism (3274519)
- **genetics:** add GeneticState with compact/append sync and initial genotype creation (3d5bc5e)
- **genetics:** add Trait dataclass and TraitRegistry with config parsing (7381795)

### Bug Fixes

- **ui:** log exc_info in _close_spatial_ds instead of bare pass (M-8) (04b5824)
- **engine:** apply _require_file to 4 adjacent silent-failure sites (26cf198)
- raise KeyError on NetCDF variable name mismatch for background species (C-8) (3d2d134)
- raise on missing config files instead of silent fallback (C-3..C-7) (fa0c5f9)
- pad fishing_seasonality/discard_rate for background species (C-1, C-2) (f177926)
- **tests:** register osmose plotly template in conftest to fix isolation failures (3bf4bf2)
- gracefully skip invalid scenario names in import_all (M6) (7c5af1a)
- reject oversized ZIP entries in scenario import_all (M10) (de264ed)
- reset key_case_map between read() calls on same reader (M7) (1cdb77a)
- normalize partial-year spawning tail with warning (M2 followup) (4d80db1)
- normalize spawning season per-year chunk instead of total (M2) (55349dd)
- sanitize exception messages in UI notifications (H14) (3f981c0)
- add path traversal guard to comparison_chart and config_diff_table (H12, H13) (adcbb38)
- register atexit cleanup for export and demo temp dirs (H10, H11) (6179e8d)
- move state.dirty.set inside reactive.isolate in forcing sync (H8) (616efeb)
- raise ValueError on asymmetric species column in RMSE merge (H7 followup) (4c8c622)
- include species in RMSE merge to prevent cross-product (H7) (f7e9319)
- filter internal _-prefixed keys from config writer output (H6) (0b4407f)
- aggregate movement map coverage warning instead of per-slot flooding (H5) (d6d42ec)
- use integer sampling instead of round() to avoid boundary cell bias (H4) (c4cce5a)
- preserve distribution dicts in _average_step_outputs (H3) (2dda4c4)
- use live abundance*weight in Python fallback predation (H1) (f05c2fb)
- explicit NotImplementedError in JavaEngine.run_ensemble (C7) (96925fd)
- **tests:** add W=c*L^b value pin and tighten bounds in weight-length test (C6 followup) (0f6f12a)
- replace tautological weight-length test with meaningful assertions (C6) (083ae5f)
- consume reactive.poll result so calibration UI updates (C5) (b9ce68e)
- CSV map orientation, colormap, layer toggle, multi-value config guard (247a232)
- restore hasattr fallback in make_legend for server compatibility (92ec20a)
- address round 3 review findings (9b004bd)
- add type annotations for reactive values, fix f-string lint warning (e8db4a7)
- handle all-NaN data in spatial scale info display (5c91e27)
- guard shiny:connected handler against duplicate registration (44473be)
- address review findings across spatial results implementation (c76ba79)
- remove unused math and _sdgl imports from grid.py (c2eb8ff)

### Performance

- **calibration:** reuse problem instance and add cleanup (a57f681)
- **ui:** add config value accessor and cache grid NetCDF loads (ea82aa8)
- **io:** add CSV/preamble caching and fix double stat() (83f5ea3)
- **engine:** vectorize hot-path loops and reduce allocations (7006418)
- vectorize temperature lookups in _bioen_step via get_grid (M13) (ea8e5c3)
- vectorize load_csv_overlay cell loop with NumPy (44e1e54)

### Chores

- delete unused JavaEngine stub + Engine Protocol + redundant Path import (I-10, M-2) (3f707ea)
- gitignore superpowers workspace + skill review HTML (41c8f29)
- fix remaining ruff errors (FleetState forward ref, ambiguous l) (d31fdcd)
- **tests:** ruff auto-fix unused imports and drop duplicate classes (d980e89)

### Documentation

- update README, CHANGELOG and bump version to 0.8.0 (cb2f447)
- **engine:** document population.seeding.year.max is global-only per Java parity (M-5) (48bb1c8)
- remove duplicate focal_starvation_rate_max in plan 1 task 3 (review loop 2) (9930818)
- fix 8 blockers in v3 deferred plans after thorough review loop (feb98ec)
- add implementation plans for 3 v3 deferred items (I-3, M-7, D-1+M-5+M-9) (be2e62f)
- add design specs for 3 v3 deferred item plans (I-3, M-7, D-1+M-5+M-9) (f914e51)
- **engine:** clarify cell_id expression when resources is None (M-6) (51e1c19)
- make output.py TODOs actionable / link to roadmap (M-4) (1eee064)
- revise v3 remediation plan after 5 review loops (e9bad01)
- add deep review v3 remediation plan (28 tasks, 7 phases) (e387de7)
- add fresh deep review v3 findings document (34 items) (441b378)
- **engine:** pin phi_t Arrhenius fallback behavior for e_d==e_m (C3) (e9dd7c0)
- add deep review v2 Phase 3-5 implementation plan (a7b59e6)
- enable bypass permissions and mark UI tightening plan complete (4cd9edd)
- add UI tightening + engine selector spec and plan (b0edf1b)
- add implementation plan for Grid / Spatial Results split (521d7e9)
- add spec for splitting Grid & Maps into Grid + Spatial Results (bab5d72)
- add Ev-OSMOSE + DSVM fleet dynamics design specification (0a33fe9)

### Other

- Merge branch 'refactor/from-dict-split-2026-04-12' — I-3 from_dict monolith split (e4100f3)
- docs+test: pin SimulationContext diet field two-way coupling (M-14) (592d0c6)
- docs+test: pin StepOutput age/size distribution pairing invariant (M-13) (9c3531b)
- Merge feat/ev-osmose-economic-mvp: Ev-OSMOSE genetics + DSVM fleet dynamics Phase 1 MVP (5b0e0aa)

### Refactoring

- **engine:** extract _parse_output_flags from from_dict (I-3 step 5/5) (05d1d03)
- **engine:** extract _merge_focal_background from from_dict (I-3 step 4/5) (3dd4551)
- **engine:** extract _parse_predation_params from from_dict (I-3 step 3/5) (52c65a4)
- **engine:** extract _parse_reproduction_params from from_dict (I-3 step 2/5) (a21c8c7)
- **engine:** extract _parse_growth_params from from_dict (I-3 step 1/5) (de71cde)
- **ui:** wire parse_nspecies into forcing.py (M-9) (034a1cc)
- **ui:** extract format_timing_pairs from diagnostics.py (M-9) (4fd32a4)
- **ui:** extract collect_resolved_keys from fishing.py (M-9) (ab2f327)
- **ui:** extract count_map_entries + wire parse_nspecies in movement.py (M-9) (4658092)
- **engine:** extract _accessibility_path_or_none helper (M-3) (b251f0d)
- **engine:** consolidate per-species timeseries CSV loaders into one helper (I-9) (b586642)
- extract _DEFAULT_VIEW_STATE in map_viewer.py (07fba24)
- consolidate FakeInput into shared test helpers (24dd1e4)
- replace string sentinels with named constants in grid.py (d8eaa48)
- extract _compute_half_extents to deduplicate finite-difference logic (e3fe543)
- extract _find_config_file helper to deduplicate file search (cf62ac0)
- extract _overlay_label and discover_spatial_files into grid_helpers (81a3394)
- remove Spatial Distribution tab from Results page (4c11a2b)
- rename Grid & Maps tab to Grid (f9c5ff1)
- move make_legend and make_spatial_map to grid_helpers for sharing (53af11a)

### Styling

- tighten nav pills, card headers, and content gap spacing (ede6e39)
- tighten header bar spacing and reduce element sizes (546b7e1)
- compact header padding, nav pill spacing, and section labels (b500011)
- add osm-disabled class for greyed-out nav pills (242cc17)
- ruff format remaining genetics and economics files (f185d95)
- fix ruff lint warnings in genetics and economics tests (dcc040b)

### Tests

- update tests for performance optimizations (8195aa2)
- **ui:** pin reactive.isolate write-propagation semantics (D-1) (23397ef)
- **ui:** add pure-helper unit tests for spatial_results._nc_label (M-9 partial) (4b5bfab)
- strengthen construction-only assertions in config validation tests (M-12) (bab8013)
- deduplicate test_parse_label (M-11) (42821ed)
- strengthen test_zero_rate_no_mortality with non-zero control school (M-10) (19d3129)
- pin additional_mortality_by_dt override step-rotation (I-7b) (ea827e9)
- pin out_mortality rate application when is_out=True (I-7a) (948078f)
- cover reproduction 'n_eggs < n_new' collapse branch (I-6) (6b50c83)
- pin _average_step_outputs multi-element branch contract (I-5) (8869743)
- add direct behavioral test for _predation_on_resources (I-4) (166d917)
- add coverage for output.step0.include and partial flush (H18) (00ff908)
- assert movement map warning fires once per species (H5 followup) (53b5690)
- add _map_move_school uniform placement regression test (H4 followup) (2d3596a)
- add E2E Playwright tests for Map Viewer page (6f9c070)
- add e2e tests for Spatial Results disabled pill and Grid rename (97278a1)
- **genetics:** 5 statistics tests for trait expression and neutral loci (78b9258)
- **economics:** add multi-fleet non-interference tests (4cced56)
- **economics:** add days-at-sea tracking and forced port tests (786431c)
- add integration tests for genetics and economics modules (b60f0c0)

## [0.7.0] - 2026-04-05

### Features

- add __post_init__ validation to MPAZone, ResourceSpeciesInfo, BackgroundSpeciesInfo, CalibrationPhase (H10) (a3465fa)
- add context manager protocol to OsmoseResults (H4) (4d58ee0)
- add __post_init__ validation to OsmoseField, Grid, and SchoolState (H3a-c) (ef96bbf)
- add EngineConfig __post_init__ validation for array lengths and biological constraints (dd56db5)
- FreeParameter uses Transform enum + bounds validation (81385dd)
- emit ImportWarning when Numba is unavailable in engine processes (079ad59)
- add strict mode to OsmoseResults to raise on missing data (399d485)

### Bug Fixes

- remove stale Phase 1 docstring and align output prefix to 'osm' (C6, H13) (9d59d9e)
- default strict=True for OsmoseResults, fix version fallback, narrow UI catches (C4, H7, H8) (72c1b5b)
- close OsmoseResults in calibration and handle malformed CSVs (C3, C5, M17) (d9e8216)
- add epsilon guards to f_o2 and phi_t to prevent NaN on edge cases (C2) (c3fab38)
- abort calibration when >50% of candidates fail (H6) (033de9a)
- use age_dt < first_feeding_age_dt for larvae check instead of is_egg (C2) (87e8ce9)
- wrap xr.open_dataset in context managers to prevent file handle leaks (H2) (0e0fa73)
- add logging for empty DataFrame returns and ncell injection skip (H5, SF3) (92786ab)
- use hasattr guard instead of broad except AttributeError in sync_inputs (C8) (5f7f231)
- validate CSV grid dimensions in movement map loader (C7) (f18370a)
- guard against division by zero when size_ratio_min is 0 (C1) (f63adf0)
- update bioen test to use lowercase sizeinf config key (C5 follow-up) (deddf6b)
- add missing calibration objective exports to __all__ (H8) (7778964)
- use _log.warning instead of warnings.warn for Numba fallback (H7) (979a4ac)
- replace assert with if/raise for bioenergetics validation (C3) (0f92a81)
- use mortality.additional key pattern in calibration auto-detect (C6) (286a4f4)
- lowercase config key lookups for ndtperyear and bioen sizeinf (C4, C5) (b746f37)
- add path traversal guard to _resolve_file (68cc9ba)
- address all remaining review findings (minor+medium) (a458236)
- add global_map_idx bounds check + clamp inf in nan_to_num (1462d6c)
- address review findings — guards, NaN clamping, tests (f833582)

### Performance

- vectorize fishing spatial map and MPA lookups (H12) (0d8e020)
- precompute species masks once in _bioen_step instead of 6 times (M1) (24770b1)

### Chores

- add .worktrees to .gitignore (deef65f)

### Documentation

- bump v0.7.0 — update CHANGELOG, README, and version for deep review #2 remediation (e167049)
- fix misleading comments across 7 files (M19-M25) (1add9fb)
- fix misleading comments across 7 files (M19-M25) (7768b82)
- fix comment quality issues from deep review (d1438a9)
- fix stale comments, schema descriptions, and docstrings (H9, M10-M14) (016a2d3)
- update README with latest benchmarks and EEC biomass parity table (16bd43d)

### Other

- Merge branch 'deep-review-2-remediation' (58b9740)

### Refactoring

- extract shared Numba mortality cause-dispatch, eliminating 3x duplication (H2) (d8dc189)
- split _collect_outputs into focused sub-functions with shared species-mean helper (H5) (ac3ca6c)
- make SchoolState and StepOutput frozen to enforce immutable-replacement pattern (H9) (367b777)
- consolidate 4 duplicated path resolvers into shared module (H6) (9729e8c)
- replace module-level mutable globals with SimulationContext (C1) (341e930)
- BFS deque, Scenario validation, batch append, mask UI warning, reader skip count (M4-M9) (1a34715)
- move _last_key_case_map from module global to AppState (H1 partial) (7d27ab3)
- add type annotations to config validator public API (M15) (5102268)

### Styling

- apply ruff format across codebase (9431c75)

### Tests

- add UI state and ensemble edge case tests (T7, T8) (bd286f2)
- add numerical edge case and ENUM validation tests, fix validate_field ENUM gap (T3, T6) (5544cd1)
- add config reader error path tests for circular refs, path escape, file size (T2) (cd83324)
- add _bioen_step orchestration tests for temperature branches and edge cases (T1) (302e1d4)
- add coverage for out_mortality formula, config errors, writer semicolon, resource depletion (T1,T4,T5,T7) (d955e1c)

## [0.6.0] - 2026-03-22

### Features

- wire Numba movement batch into movement() and simulate() (cd3224f)
- add _map_move_batch_numba for compiled movement (001355e)
- add _precompute_map_indices for movement Numba path (fd4fc46)
- add _flatten_all_map_sets for Numba movement data (1d13a44)
- wire batch cell loop into mortality() orchestration (Phase A) (c255eeb)
- add _mortality_all_cells_numba batch function (513720f)
- add _pre_generate_cell_rng for batch RNG pre-generation (0b6c81c)
- add --statistical mode to save_parity_baseline.py (b9edab6)

### Bug Fixes

- sp_ids[k] → sp_ids[idx] bug in movement Numba function (bfd02a0)

### Performance

- vectorize _precompute_effective_rates with NumPy (0b57e70)
- add prange parallel cell processing (Phase B) (8cce908)
- move RNG generation into Numba batch function (Phase A) (a549090)

### Documentation

- fix 3 review issues in scaling parity spec (round 3→4) (abf5447)
- add scaling parity spec (movement Numba + vectorized rates) (efb936d)
- add sync comments for duplicated Numba inner loops (5534d72)
- add parity tests to performance spec, fix review round 3 (2cbc34b)
- add Python engine performance optimization design spec (15cf94f)

### Other

- v0.6.0 — Python engine faster than Java (8509845)
- final baselines after scaling parity — Python 1.5x faster than Java on EEC 5yr (fcc8fd1)
- save EEC 5yr pre-scaling baseline (17.9s) (44b8d04)
- generate 10-seed statistical baseline for BoB 1yr (dab7e47)
- save 5yr pre-Phase-A timing baseline (69e30a7)

### Tests

- add TestStatisticalParity for cross-version RNG tolerance (6fed9fc)

## [0.5.0] - 2026-03-22

### Features

- **ui:** add ambient ocean atmosphere, sonar spinner, polished notifications (d117776)

### Bug Fixes

- preserve original key case when writing config back to Java (b9ce724)
- remove overly aggressive overlay failure notifications (9dc62a2)
- migrate from deck_legend_control to layer_legend_widget for shiny_deckgl 1.9 (c5229b1)
- **ui:** address code review findings across 11 UI files (854a7da)
- **engine:** apply larva mortality as full per-cohort rate, fix output headers (b6045bf)
- **engine:** larva mortality rate is per-timestep, not annual (c96ceaf)
- enable both biomass+abundance flags in distribution tests (4138a1e)
- warn on malformed fishing seasonality, narrow movement map exception (0aa569a)
- use utf-8 encoding with replace fallback, warn on unparseable lines (2aea6f1)
- narrow except Exception blocks to specific exceptions in UI sync code (279f470)
- register temp dir cleanup for scenario export downloads (85522d6)
- map None returncode to -1 instead of masking as success (4ddbe9b)
- remove duplicate growth_class parsing block (b74e902)
- remove double 1e-6 conversion on fishing yield (eacc5f9)
- remove duplicate age/size distribution block that overwrote correct results (8a7eaa4)
- **engine:** config-dir-aware file resolution + v4 fisheries seasonality (97ac300)

### Other

- v0.5.0 — full EEC parity (14/14) via unified predation architecture (c8de5fb)
- restore larva mortality /n_dt_per_year division (2531801)

### Tests

- add test_engine_accessibility.py for predation accessibility matrix (772b655)

## [0.4.0] - 2026-03-20

### Features

- **engine:** complete all 5 bioen output CSVs (ingestion, maintenance, rho, sizeInf) (d706678)
- **engine:** wire per-species RNG into movement and predation consumers (0ccf430)
- **engine:** wire O2 forcing into bioenergetic step (39c1d8b)
- **engine:** wire bioen reproduction — gonad-weight egg schools (96715bc)
- **engine:** add bioenergetic output CSV writers (a72c434)
- **engine:** wire bioenergetic processes into simulation loop (043c934)
- **engine:** parse all bioenergetic config keys + expand schema (a445816)
- **engine:** add energy budget process + bioen SchoolState fields (73cdb7a)
- **engine:** write size/age distribution CSV outputs matching Java format (c6f392f)
- **engine:** add bioen starvation with gonad-buffer deficit (ade8a5e)
- **engine:** add gonad-weight egg production for bioen mode (58725af)
- **engine:** add PhysicalData loader for temperature/oxygen forcing (3ee42c7)
- **engine:** add bioenergetic allometric ingestion cap (96ac549)
- **engine:** add Johnson thermal performance curve and O2 dose-response (92c48b4)
- **engine:** wire Gompertz growth dispatch with config-driven class selection (bfb5fe3)
- **engine:** add size/age distribution binning to StepOutput (4cb1db1)
- **engine:** add per-species deterministic RNG via SeedSequence (297fb01)
- **engine:** fix growth classname enum, add Gompertz schema fields, parse growth_class (fb74610)
- **engine:** add diet tracking to Numba predation path + extract shared helpers (df759f6)
- **engine:** Phases 4-5 — random patch, output frequency, yield, diet, NetCDF, step0 (65b3e21)
- **engine:** Phase 3 — spawning normalization, time-varying mortality, egg placement, seeding max (7120c2c)
- **engine:** Phase 2 — fishery seasonality, selectivity types, v3 scenarios, MPA, discards (6220046)
- **engine:** Phase 1 EEC parity fixes — maturity age, spatial fishing, lmax, resource multiplier, TL computation (d5b737e)
- **engine:** add output.cutoff.age filter — exclude young-of-year from biomass output (3360a3e)
- **engine:** per-cell per-school interleaved mortality matching Java computeMortality() (e2873e8)
- **engine:** add fisheries + stage-indexed accessibility + egg weight fix (92d97c3)
- **engine:** add feeding stages (B2) + diet matrix output (C2) (db1a93e)
- **engine:** add incoming flux — external biomass injection from CSV time-series (55ffc7d)
- **engine:** integrate map-based movement into simulation loop (42391e5)
- **engine:** add _map_move_school — per-school map-based movement algorithm (6bf860d)
- **engine:** add MovementMapSet — CSV map loading and index_maps construction (2861214)
- **engine:** update predation kernel for 2D size ratios with feeding stages (e00a9c5)
- **engine:** integrate background species into simulation loop with inject/strip pattern (0ed3e6e)
- **engine:** skip starvation/fishing/additional mortality for background species (095c9b4)
- **engine:** add NetCDF forcing support to BackgroundState (fa5b218)
- **engine:** add BackgroundState with uniform forcing and school generation (732ba88)
- add validation pipeline script (scripts/validate_engines.py) (894b2dd)
- add validation pipeline script comparing Python vs Java engines (ea28c70)
- **engine:** add fishing selectivity (knife-edge and sigmoid) (b1a2f64)
- **engine:** add mortality rate CSV output per species (20e0194)
- **engine:** interleaved mortality with egg release and cause shuffling (4ab8877)
- **engine:** add egg_retained field for retain/release mechanism (c5f1c44)
- **engine:** integrate resource species as prey in predation (37848f2)
- **engine:** implement LTL resource species with NetCDF forcing (786e01e)
- **engine:** add accessibility matrix, spawning seasons, real grid, fishing key fix for ecosystem parity (04c3718)
- **engine:** PythonEngine.run() now writes output CSV files (9b22ca8)
- **engine:** add CSV output writer matching Java format (5611ec1)
- **engine:** wire starvation and fishing into mortality sub-timestep loop (a8fee19)
- **engine:** add fishing mortality by rate (aeef341)
- **engine:** add starvation mortality with lagged predation success (241ebb1)
- **engine:** add starvation and fishing parameters to EngineConfig (6f22186)
- **engine:** wire predation into mortality sub-timestep loop (ba0b4fc)
- **engine:** add size-based predation with asynchronous prey updates (c4e59be)
- **engine:** add predation size ratio parameters to EngineConfig (59973b6)
- **engine:** wire movement and out-of-domain mortality into simulation loop (7447356)
- **engine:** add random walk movement and out-of-domain mortality (51d117a)
- **engine:** add movement parameters to EngineConfig (890c43e)
- **engine:** add larva mortality for eggs with separate rate (6046b7a)
- **engine:** wire reproduction and seeded initialization into simulation loop (7b2907d)
- **engine:** add reproduction process with egg production and seeding (6c0cd04)
- **engine:** add reproduction parameters to EngineConfig (0871d84)
- **engine:** wire growth and mortality processes into simulation loop (9ce5585)
- **engine:** add additional mortality and aging mortality processes (64e5a63)
- **engine:** add Gompertz expected length function (a60682d)
- **engine:** add Von Bertalanffy growth with predation-success gating (afa7fb9)
- **engine:** add delta_lmax_factor and additional_mortality_rate to EngineConfig (8cf2d5e)
- **engine:** wire PythonEngine.run() to simulation loop (29b77b1)
- **engine:** add simulation loop skeleton with stub processes and output collection (ca28ad2)
- **engine:** add ResourceState placeholder for LTL forcing (90571c5)
- **engine:** add Grid class with NetCDF loading and cell adjacency (01b37e1)
- **engine:** add EngineConfig for typed parameter extraction from flat config (15c7fbc)
- **engine:** add SchoolState SoA dataclass with create/replace/append/compact (8c460d8)
- **engine:** add Engine protocol with PythonEngine and JavaEngine stubs (bbb9de0)

### Bug Fixes

- remove duplicate StepOutput fields from merge artifact (70dcb78)
- resolve merge conflicts from parallel Tasks 5-12 + fix dataclass field ordering (d4d0179)
- **engine:** update stale diet test name + document predation helpers (69a4a01)
- **engine:** eggs cannot feed first timestep + fix larva mortality double-counting (719d950)
- **engine:** egg_weight_override config is in grams, convert to tonnes (* 1e-6) (b2b5849)
- **engine:** convert weight to tonnes (Java convention), remove double seeding (4864b26)
- **engine:** correct predation appetite (/n_dt_per_year), cap pred_success_rate, fix starvation rate (d23b31a)
- **engine:** resolve movement map and forcing file paths relative to config directory (14b4a96)
- **engine:** EEC config compatibility — resource keys, path resolution, grid dims, egg weight (c0b5f72)
- **engine:** correct config key case for size ratios + add selectivity (f926b1d)
- **engine:** correct predation size-ratio logic + resource species (52d50a4)
- **engine:** handle global simulation.nschool config key (77a6d70)
- **engine:** match Java behavior — egg skip, reproduction units, tests (2ca9b68)
- **engine:** correct mortality rate to match Java — D = M/(ndt*subdt) (403a4ee)
- **engine:** address code review — csr==1.0 bug, test precision, subdt guard (2694ed6)
- **engine:** address code review issues — shadowing, file leak, docs (d152fb6)
- defer shiny_deckgl import to avoid test collection errors (77e1f3c)
- filter non-spatial files from grid overlay dropdown (df30a58)
- collapsed panels now release space to siblings via CSS Grid override (89d54ea)

### Performance

- **engine:** Numba JIT predation + batch RNG — 5.9x faster, beats Java (202dbd4)

### Chores

- lint fixes + spatial bioen TODO + final cleanup (8e7a2c8)
- fix lint issues from sprint (unused imports + vars) (51aa833)
- remove worktree cache (348dca5)

### Documentation

- add engine gap closure implementation plan (ba001fa)
- fix 4 review issues in gap closure spec (26767e2)
- add engine gap closure design spec (6cee3b1)
- add Java parity sprint implementation plan (40e1de4)
- fix review round 3 — Linear references, starvation gonad-flush order (2542304)
- fix spec review issues — growth classnames, Gompertz keys, starvation formula (134edd2)
- add Java parity sprint design spec (676cff8)
- add comprehensive Java parity roadmap — 7 phases, 37 items (2679dc1)
- add B1 map movement implementation plan with review corrections (8a542b8)
- add B1 map movement design spec with Java parity fixes (38a7ba5)
- add B2 feeding stages implementation plan with review corrections (0afb2da)
- fix feeding stages spec — trailing semicolons, absent key default, indexing contract (ee9337d)
- add B2 feeding stages design spec (61d49dc)
- add complete implementation plan for remaining engine gaps (5506cfe)
- add Phase 4 movement implementation plan (9ac8dea)
- fix Phase 2 plan review issues (Gompertz, test fix, precision) (6a54f9c)
- add Python engine Phase 2 implementation plan (291a15f)
- fix 4 plan review issues (abundance snapshot, adjacency, biomass, TDD) (70b3bf9)
- add Python engine Phase 1 implementation plan (5d371b8)
- fix 3 remaining spec review issues (rev 3) (8c01f42)
- revise Python engine spec addressing 20 review issues (02b2038)
- add Python engine design specification (fb612f1)

### Other

- v0.4.0 (38c5b85)
- Merge branch 'worktree-agent-a161e3b4' (88608dc)
- Merge branch 'worktree-agent-a9a2eeb3' (487197a)
- Merge branch 'worktree-agent-abebd8cd' (e212eae)
- Merge branch 'worktree-agent-a4152a1a' (e27a122)
- Merge branch 'worktree-agent-a562217f' (bd77ce3)
- Merge branch 'worktree-agent-acf2a5a6' (a7ead1f)
- Merge branch 'worktree-agent-a87d9cd8' (Task 6: per-species RNG) (d08551a)
- Merge branch 'worktree-agent-aab44ec4' (Task 4: distribution output binning) (2f6faed)
- Merge branch 'worktree-agent-acf5f81d' (48e74b6)
- Merge C1+B3: mortality CSV output + fishing selectivity (149e189)
- Merge A1+A2+A3: interleaved mortality, egg retain/release, TL placeholder (e5dd2bb)
- Merge resource species + predation fix (eba886c)
- Merge performance optimization — Numba predation, 1.9x faster than Java (48bd1ba)
- Merge ecosystem parity — accessibility, spawning seasons, real grid (30130fb)
- Merge branch 'feature/python-engine-phase7' — output writer (64684ff)
- Merge branch 'feature/python-engine-phase6' — fishing + starvation (0cbfd78)
- Merge branch 'feature/python-engine-phase5' — predation (767fb1f)
- Merge branch 'feature/python-engine-phase4' — movement (1069d17)
- Merge branch 'feature/python-engine-phase3' — reproduction + initialization (1ce4437)
- Merge branch 'feature/python-engine-phase2' — growth + mortality (2db4f3b)
- Merge branch 'feature/python-engine-phase1' — Python engine foundation (915f075)

### Refactoring

- extract _make_bioen_config() for cross-test imports (ba64236)
- **engine:** delegate _mortality to new orchestrator module (3a44ae9)
- unify nav and panel collapse with same expand-tab pattern (43afd43)

### Tests

- **engine:** add background species stage + integration tests for feeding stages (7d8ebf0)
- **engine:** add integration tests for background species (5f29a23)
- **engine:** add background species predation participation tests (157b9bf)
- add Tier 1.5 Java comparison tests for growth and mortality (5efed58)
- add 503 full-model integration tests for all example studies (7b06427)

## [0.3.0] - 2026-03-15

### Features

- add OSMOSE Model scientific description to Help modal (bb0d019)

### Bug Fixes

- move popover init to end of body, use setInterval polling (d5eeadc)
- remove Show Help button, fix Bootstrap 5 popover initialization (7ad76d0)

### Documentation

- expand OSMOSE Model help with extensions, applications, and 30+ references (b9f699d)

### Other

- v0.3.0 — OSMOSE scientific docs, tooltip fix, Show Help removal (befbd0b)

## [0.2.0] - 2026-03-14

### Features

- add movement animation controls and cache logic to grid page (a2e478e)
- add build_movement_cache, MOVEMENT_PALETTE, and list_movement_species (19881ac)
- add derive_map_label and parse_movement_steps helpers (00db43f)
- make advanced page panel collapsible (a4e1d92)
- make scenarios page panel collapsible (3-column layout) (2dab172)
- make calibration page panel collapsible (01c4fce)
- make results page panel collapsible (7268a1c)
- make run page panel collapsible (5593c49)
- make movement page panel collapsible (93e84c4)
- make fishing page panel collapsible (ffdf6db)
- make forcing page panel collapsible (290c5c5)
- make setup page panel collapsible (9d77760)
- make grid page left panel collapsible (bc7f85f)
- add fullscreen toggle widget to grid preview map (f3d86a6)
- add CSS for collapsible nav sidebar, split-layout panels, and light theme (a89032e)
- add nav collapse JS + hamburger toggle button (a6469a4)
- add collapsible panel helpers (card header + expand tab) (97a7256)
- add layered tooltip system with hover popovers and Show Help toggle (8728cd4)
- add spatial file overlay selector to grid preview (c9376f0)
- smart results directory defaults and auto-load on tab switch (0079d4d)
- add manual tooltip text for non-schema UI fields (cd209de)
- populate species filter from config species names (218a5cd)
- wire spreadsheet species table into Setup page (37f866f)
- wire spreadsheet LTL table into Forcing page (f4e3b69)
- add render_species_table() spreadsheet component (258531f)
- rework example loading with Load button and config header (c1c0628)
- replace dirty_banner with persistent config header bar (2901508)
- add config_name, species_names, results_loaded to AppState (4d3dfb2)
- add UI scenario loading tests and fix demo dispatch bug (8971cbf)
- add eec_full demo from GhassenH/OSMOSE_EEC research config (6d907a8)
- add EEC and minimal demo scenarios (aa19d81)
- strengthen validator with schema-aware file refs, resource checks, and enum validation (95cbdfa)
- expand results parser with fishery, bioenergetics, and distribution outputs (966b106)
- expose Java CLI flags (-update, -verbose, -quiet, -Xmx) in runner (f1ecd44)
- expand version migration to cover v3.1 through v4.3.3 (57bb093)
- add CSV export, ensemble CI bands, and run comparison to Results page (e44651e)
- add Compare Runs tab with grouped bar chart and config diff table (1d37a4c)
- add compare_runs_multi() for N-way config diff (e79718c)
- add ensemble toggle with CI band rendering to Results page (796c317)
- add ensemble replicate aggregation with mean + 95% CI (c1fb675)
- add CSV download button to Results page (08f4ab2)
- add export_dataframe() to OsmoseResults for unified data export (5c40aa9)
- add food web Sankey, run comparison, and species dashboard charts (3fa57fa)
- add CLI for batch runs, validation, and reporting (29cac2d)
- add pyright type checking to CI (d26e40f)
- run history tracking with JSON records (a13615d)
- Jinja2 HTML reports with custom template support (84a0222)
- validate config before run, block on errors (f24c81a)
- responsive modals and mobile nav at 768px breakpoint (351d10d)
- field-level validation with min/max bounds (c3b2398)
- unsaved changes warning with dirty state tracking (731c85f)
- global loading overlay for long operations (7b15f5c)
- atomic scenario writes with backup-rename pattern (233e78f)
- add DataFrame column guards to analysis and plotting (74ecbff)
- add configurable timeout to OsmoseRunner.run() (2febf27)
- rename app to OSMOPY, add JAR selector, fix grid preview after demo load (1162847)

### Bug Fixes

- narrow exception handling, isolate reactive deps, add debug logging (2a8c0a2)
- nav hamburger stays visible when collapsed, expand tab uses sticky positioning (18410da)
- split movement controls into separate render output (bd50c95)
- broaden exception catches for SilentException, polish UI layout (c6e8ca4)
- add temp directory cleanup on startup and shutdown (7a40d1a)
- remove non-functional beforeunload guard (5cdffc2)
- add 10MB file size limit to config reader (778e370)
- reject path traversal in output_dir input (d24fee2)
- add path traversal check on overlay file paths (0022079)
- skip corrupt history files instead of crashing listing (0825ee7)
- notify user when run history save fails (f88dd55)
- protect stream reader from progress callback exceptions (70cda68)
- narrow surrogate/sensitivity sample exceptions to expected types (bdc700a)
- guard all nspecies int() parsing in UI pages against non-numeric values (9639dc7)
- batch low-severity fixes — cancel safety, test seeds, version fallback (d9b9d0f)
- add NetCDF cache eviction on directory switch (M14) (87411b1)
- raise error when csv_maps_to_netcdf finds no valid files (M18) (182340e)
- log unparseable config lines instead of silently skipping (M16) (6fe0bc5)
- validate calibration override keys against OSMOSE pattern (M2) (3b325cb)
- show sp0 values for indexed fields in advanced param table (M26) (17d03dd)
- use atomic write pattern for config files (M24) (dac571e)
- use load_trigger for advanced param_table rendering (M6) (a3c1b01)
- log warning for unknown export_dataframe output types (M27) (da237dd)
- catch ValueError in grid input parsing (M25) (d33da99)
- restore scenario backup on save failure (M23) (d7e7e43)
- show notification when results download has no data (M19) (e195b87)
- skip corrupt scenario files in listing instead of crashing (M17) (248251d)
- validate config reader sub-file paths stay within config dir (M4) (75d7e67)
- narrow get_theme_mode exception to expected types (2b7d026)
- add error handling to results loading (H6) (0abbe1e)
- narrow grid file-loading exceptions to expected types (H7-H10) (2d9e19b)
- handle 1D lat/lon coordinate arrays in grid preview (H18) (0ed761f)
- handle non-integer nspecies values gracefully (H17) (8889297)
- prevent results loading race condition (H4, M8) (3d8ba56)
- use load_trigger for calibration checkbox rendering (H3) (4e241fb)
- log run history save failures at warning level (H13) (584f772)
- narrow ensemble mode exception to expected types (H11) (6ec573f)
- HTML escape DataFrame output in report template (H2) (2a64c06)
- validate java_opts against safe JVM flag whitelist (4ce57d8)
- replace vacuous 'or True' assertion with real check (bcfc474)
- add path traversal protection to scenarios and history (af2bd9e)
- narrow calibration exceptions — propagate unexpected errors (7a172ef)
- add top-level exception handler to surrogate calibration thread (6980176)
- add state guards to scenario load and config import (b530c3b)
- thread-safe calibration communication via message queue (9afcce8)
- grid overlay selector scans config directly + CSV overlay support (0ab86c4)
- remove unused COLOR_MUTED import in results page (b1a1ca4)
- write flat master config to avoid duplicate parameters in run directory (547145b)
- copy entire source config directory before writing run config (270f71f)
- pass registry to check_file_references to avoid false file-path matches (769f7a9)
- config reader strips trailing separators, validator handles null/multi-values (6604dc4)
- grid preview working with deck.gl for both regular and NetCDF grids (ffad986)
- resolve dirty banner regression, button wrapping, and UI polish (202f244)
- update bundled example configs for OSMOSE v4.3.3 compatibility (badd5d5)
- migrate bundled eec_full config to v4.3.3 for out-of-box run (2d4270b)
- update remaining grid.ncolumn/nline references to nlon/nlat (b900c7a)
- align mortality schema keys and writer routing to post-v4.2.5 names (3254bf5)
- update grid schema keys to post-v3.3.3 names (nlon/nlat) (c9ebc04)
- update grid schema and example configs for OSMOSE 4.x parameter names (a2d6846)
- handle stale backup in atomic scenario save (9457257)
- harden timeout handling — race condition guard and cleaner UI wiring (b214655)
- require objective_fn in MultiPhaseCalibrator, fix work_dir type (15ad9c9)
- handle missing dirs, reject unsupported report format, rename summary_table (c051ee7)
- remove debug prints, fix temp file safety, update GitHub URL (c9d5b40)
- add cycle guard and missing sub-file warning to config reader (94e4425)
- standardize size spectrum slope to log10 (ecological convention) (fff4222)
- add reactive.isolate() to prevent infinite loop risks (8eb1b39)
- replace silent except:pass with logging and user notifications (f073a4a)

### Performance

- batch forcing page config updates (760445e)
- lazy-load result types on demand instead of all 16 eagerly (M13) (5b51c67)
- batch species parameter sync to single config update (M7) (0b658cc)
- pre-compile regexes and cache match_field lookups in registry (c4f0ee2)

### CI/CD

- coverage threshold, Python matrix, Docker smoke test, HEALTHCHECK (e321acc)

### Chores

- remove unused imports in new test files (e4e41d0)
- fix lint — move constant after imports, remove unused imports (0baa56e)
- remove unused imports in test_sync_config_pages (d851823)
- add pre-commit hooks for ruff (e0bed46)

### Documentation

- add movement visualization implementation plan (2f33f64)
- add movement visualization design spec (1582c0e)
- update codebase fixes plan with second-round analysis findings (7967985)
- add codebase fixes implementation plan (25 tasks, 4 phases) (7017df8)
- add comprehensive codebase analysis findings (2aa8daf)
- add codebase analysis design spec (c27f519)
- add UI improvements spec and implementation plan (02700fc)
- add results workflow implementation plan (7 tasks) (e4bbd4f)
- fix spec review issues — complete type map, N-way comparison, alignment strategy (b436c53)
- add results workflow enhancement design spec (1edec92)

### Other

- v0.2.0 — movement visualization, collapsible panels, codebase fixes (639ca24)
- Merge branch 'enhancement-sprint-2026-03-11': 18 enhancement tasks (production hardening, UX polish, new capabilities, dev experience) (ee1520c)

### Refactoring

- use explicit result method mapping instead of getattr (5907356)
- extract pure helper functions from grid.py into grid_helpers.py (M9, M12) (2056c84)
- standardize logging initialization across modules (M10) (97671b4)
- split calibration page into layout, handlers, and charts (1ae7fe0)
- extract Plotly theme to osmose/plotly_theme.py (c6d4888)
- consolidate shared test fixtures into conftest.py (24757b7)
- deduplicate RMSE objectives and narrow theme except clauses (55861a7)
- consolidate registry construction into schema.__init__ (75e10f8)

### Styling

- add movement animation controls CSS (e1dc098)
- format results workflow code (75d3c0b)

### Tests

- remove brittle source-inspection tests (54f7e27)
- add tests for copy_data_files and grid_helpers (H16 gaps) (3cd0e42)
- add Playwright E2E tests for reactive UI behavior (H16) (07c20ef)
- add CLI cmd_run and cmd_report error case tests (M29) (f8f36a9)
- replace vacuous hasattr tests with behavioral checks (M30) (0cc580a)
- add path traversal rejection test for scenario import (M28) (e6b56bc)
- add parallel calibration error isolation test (M20) (593bb49)
- replace brittle source inspection test with behavioral check (M21) (e2eddf4)
- add NaN/malformed input edge case tests (H14, H15) (41d2c0e)
- add comprehensive tests for all collapsible page panels (342bd64)
- add column guard tests for plotting functions (85382a9)

## [0.1.0] - 2026-03-07

### Features

- full R parity — 8 new modules, 22 output parsers, 146 new tests (33c798d)
- add Nautical Observatory theme with custom CSS and plotly template (be166cd)
- switch navigation to left-side pill list with grouped sections (6979b5f)
- add input validation tooltips showing field constraints (f6d4151)
- add scenario bulk export/import as ZIP (72f946e)
- add structured logging module with console output (007ca9b)
- add play/pause animation to spatial map time slider (b3a11e8)
- add config import preview with diff before merge (0694083)
- parallelize calibration objective evaluation (b2302cc)
- add per-generation progress callback for NSGA-II calibration (55d7af2)
- wire GP surrogate calibration into UI (ebbbf7c)
- wire Advanced page import/export handlers (cc6f4ad)
- wire Calibration Start/Stop/Sensitivity handlers (fbd5bde)
- sync Run page JAR path to AppState (d467c71)
- wire Grid, Forcing, Fishing, Movement input syncing (c89919a)
- wire Setup page input syncing to AppState (a1a6daf)
- add jar_path to AppState and sync_inputs utility (92f153b)
- add grid preview map with plotly (ecb4008)
- wire Calibration page with dynamic params and plotly charts (d9ecb33)
- wire Scenarios page to ScenarioManager (2c2d497)
- wire Results page with plotly charts (d7dd5b7)
- wire Run page buttons to OsmoseRunner (9513946)
- wire AppState into all page servers (93f1555)
- add AppState shared reactive state module (dec42bf)
- add Dockerfile, integration tests, and wire all UI pages (bde866a)
- add calibration module and UI (0e415b4)
- add run, results, scenarios, and advanced config pages (e6d51bc)
- add Shiny UI shell with param form and config pages (e258773)
- add runner, results reader, and scenario management (32ede0e)
- add config I/O (reader, writer) with roundtrip tests (3c0b5db)
- add schema-driven parameter system (base classes, registry, all modules) (eb74646)
- scaffold osmose-python project with dependencies (74c9b34)

### Performance

- lazy-import heavy dependencies for faster startup (d317b0f)

### CI/CD

- add GitHub Actions workflow for lint and test (76b276e)

### Chores

- format Phase 2 UI code with ruff (a1a7752)
- add shinywidgets dependency for plotly integration (67dbaa5)
- add CLAUDE.md, README, LICENSE, docs, lint fixes, formatting, and gitignore (cb7e743)

### Documentation

- add pill list refactoring plan (9578ce4)
- Phase 3 implementation plan (8 tasks) (eeaa0cc)
- Phase 3 design — complete Phase 2 gaps (ea59d91)
- add Phase 2 implementation plan (10 tasks) (dd2a9b4)
- add Phase 2 UI wiring design + deployment script (0b475d5)

### Refactoring

- extract inline styles to ui/styles.py constants (61684f7)
- remove redundant page_fluid wrappers from page UI functions (30f9da6)

### Tests

- add app structure tests for pill list navigation (f31335b)
- achieve 100% code coverage across all modules (a1b4e91)
