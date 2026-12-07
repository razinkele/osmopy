# UI improvement analysis — 2026-12-01

A code and UX audit of `app.py`, `ui/` (~18.6k lines) and `www/osmose.css` (2,332 lines), set
against what current Shiny for Python offers. Every finding cites a file:line that was read;
the central claims were re-checked by hand (marked ✔).

## Shiny versions: nothing to upgrade, a lot to adopt

| Package | Latest on PyPI | Production |
|---|---|---|
| shiny | 1.9.0 (2026-10-29) | 1.9.0 ✔ |
| shinyswatch | 0.14.0 | 0.14.0 ✔ |
| shinywidgets | 0.8.2 | 0.8.2 ✔ |

So the gains are **features added in 1.5–1.9 that the app does not use yet**. All of these exist
in the installed 1.9.0 (checked by import ✔): `ui.input_task_button` + `@reactive.extended_task`,
`ui.busy_indicators`, `ui.show_toast` (1.5.1), `ui.update_nav_panel` (1.5.0; `update_navs` is
deprecated), resizable `ui.sidebar` (1.5.0), `ui.toolbar*` (1.6.0), `ui.input_code_editor`
(1.6.0), `ui.offcanvas` (1.7.0), `session.allow_reconnect()` (1.8.0),
`session.run_once_when_idle()` and `render.download_button(icon=)` (1.9.0). Inline validation
needs the separate `shiny-validate` package (0.1.3, not installed; installing it into the shared
`shiny` env needs the owner's approval).

**Next release (unreleased on py-shiny main) — check before upgrading:** `reactive.poll()` will
no longer call `poll_func` at decoration time, and reading a poll outside the reactive runtime
will raise. The app has six polls (`ui/pages/run.py:577,644,666,688`,
`ui/pages/calibration_handlers.py:826,1054`) ✔. It also brings `reactive.debounce`/`throttle`,
useful for the config forms.

**1.9.0 behaviour already in effect, worth auditing:** reactive effects now run concurrently, and
setting a `reactive.value` from another thread needs `loop.call_soon_threadsafe`. The Run page's
worker thread hands results over through queues drained by polls (`run.py:1026-1043`), which is
safe; any direct `reactive.value.set` from the Java runner or the C# bridge threads would not be.
The sidebar now renders `<div>`, not `<aside>`, so any selector targeting `aside` no longer
matches.

## High priority

**H1. Run page: four 200 ms polls per session, forever.** ✔
`@reactive.poll(lambda: time.time(), interval_secs=0.2)` at `run.py:577,644,666,688`, each with
an effect. The check function changes every tick, so each connected browser costs ~20
invalidations/s, idle or not, on the shared production host.
*Fix:* one drain loop, active only while a run is in flight (gate on the run token / busy flag,
`reactive.invalidate_later` inside it); completion via `ExtendedTask` (see H2). Quick win.

*Follow-up (2026-12-05, Calibration page):* the Calibration page had the same pattern: its
message poll returned the time every 0.5 s and the task-button reset effect re-armed a 1 s timer
whatever it tracked, so each browser cost three invalidations a second while idle. The poll now
ticks only while a message waits (`message_poll_tick`), and the reset effect re-arms only while a
run thread is tracked; tracking a new thread wakes it through a reactive tick. Checked by
`tests/test_calibration_idle_timers.py` and by a browser test that runs and stops calibration
twice in one session (`tests/test_e2e_calibration_task_button.py`; it fails without the wake-up).

**H2. Two different long-running-work patterns.** ✔
Runs use a hand-rolled thread + queue + poll and disable buttons manually (`run.py:63-66,
1026-1043`); calibration already uses `input_task_button` + `extended_task`
(`calibration.py:280`, `calibration_handlers.py:1022`).
*Fix:* move `btn_run`/`btn_run_live` to `input_task_button` + `ExtendedTask`; keep the cancel
`Event` but drive it from the task. Removes manual busy/disabled bookkeeping and most of H1.

**H3. Disabled nav pills are mouse-only.** ✔
`.osm-disabled` / engine-gated pills use only `opacity: 0.4; pointer-events: none`
(`osmose.css:2091-2100`); no `aria-disabled`, no `tabindex="-1"` on the links (the only
`tabindex` in `app.py:546` is on tab content). Keyboard users can still open them, screen readers
are not told, and 0.4 opacity fails contrast.
*Fix (quick):* set `aria-disabled="true"`, `tabindex="-1"` and a `title` with the reason in the
same JS. *Better:* hide engine-gated panels server-side with `ui.update_nav_panel(..., method="hide")`.

**H4. No Shiny modules: one global input namespace.** ✔ (0 module uses)
Pages are plain `*_ui()`/`*_server()`; IDs come from `key_pattern.replace(".", "_")`
(`param_form.py:119`). Duplicate IDs silently bind one input; this already happened (commit
ca4a04c).
*Fix:* migrate page by page to `@module.ui`/`@module.server`, starting with the schema-form pages
(setup, fishing, movement, forcing, advanced). Larger; do with H6.
*Progress:* All five schema-form pages are modules: Movement (v1.34.0), Fishing (v1.35.0), Forcing (v1.38.0), Setup (v1.39.0) and Advanced (namespaces `movement`, `fishing`, `forcing`, `setup`, `advanced`, 2026-12-03).

**H5. 18 pages, no task flow; the model picker is buried on Domain.** ✔ (18 `nav_panel`s)
First action (pick a model, `grid.py:135`) is not where a new user looks; results are spread over
four tabs (Results, Fisheries, Spatial Results, Diagnostics); onboarding lives only in the Help
modal.
*Quick:* a "Start" section at the top with the model picker, its Info button and a 4-step
checklist (load → review → run → results); rename "Execute" to "Run & Analyse"; move the map
tools into Configure. *Larger:* one Results panel with `navset_card_underline` subtabs.
*Progress:* quick version shipped (v1.30.0: Start page, regrouped nav). Larger version: Results, Fisheries and Spatial Results are one Results entry with Overview / Fisheries / Spatial sub-tabs (2026-12-03); Diagnostics stays a separate entry because it is Python-engine-only.

## Medium

**M1. Hard-coded colours bypass the theme tokens.** `ui/styles.py:4-6` (`#8899aa`, `#2ecc71`,
`#e74c3c`), inline `#e67e22` at `results.py:465`, and 85 per-component `[data-theme="light"]`
overrides (from `osmose.css:914`). Each new widget needs a hand-written light rule: the failure
mode behind the invisible Info button fixed in v1.29.0. *Fix:* semantic tokens on `:root`,
overridden once for light; replace the `styles.py` hex values with `var(--…)`.

*Progress (2026-12-04):* 33 light-theme declarations that only repeated their base rule's token
were removed; two stay, commented, because a light hover/background
rule would otherwise beat the base active state, and the light `body` background shorthand stays
because it also resets background-attachment. Checked by pixel comparison against master.

*Done (2026-12-06):* no inline style in `ui/` or `app.py` carries a hex colour any more. The
Run console and the species table's category band are dark in both themes by design, so they
got their own tokens (`--osm-console-*`, `--osm-band-*`) with unchanged values, which leaves
the visual gate unaffected. Two tokens the species table used, `--osm-bg-section` and
`--osm-border-dim`, had never been defined in `osmose.css`, so their fallback hex was painting
them. `tests/test_ui_colour_tokens.py` fails on a hex colour in an inline style, on a token
used but not defined, and on band or console text below 4.5:1. The light-mode contrast of the
band is checked in the browser (`test_e2e_light_theme_contrast.py`).
*2026-12-07:* the last literal colour, the console's `rgba` border, is `--osm-console-border`,
and the guard now also fails on `rgb()`/`rgba()`/`hsl()`/`hsla()` in an inline style. The one
literal left is `spinner_color` in `app.py`, a keyword argument rather than a style string.

**M2. 217 `!important` in `osmose.css`.** ✔ *Fix:* put the overlay in `@layer osmose` (or scope
it under one app class) and remove the flags gradually; split the file by area.

*Tried 2026-12-04, reverted:* removing 54 flags section by section passed a computed-style dump
but failed the visual gate (the light gradient lost its `!important` to the base body rule). The
dump misses properties such as background-attachment; a future attempt needs pixel comparison
against a master-vs-master control, and the visual gate covers light mode.

**M3. Very large server functions.** `calibration_handlers.py` 1,882 lines, `grid_helpers.py`
1,263, `run.py`/`results.py` ~1,120; `grid_server` ~745 lines. The stale-input/sync bugs (#271,
#274) came from this coupling. *Fix:* follows from H4 — modules, pure helpers out of closures,
`@reactive.calc` as the interface between pages.

*Progress (2026-12-04):* the stateless calibration helpers (row builders, parameter selection,
stats, preflight modals) live in `ui/pages/calibration_helpers.py`; `calibration_handlers.py`
1,882 → 1,532 lines.
*2026-12-05:* the Results page's chart and table builders, run choices and output-path check live
in `ui/pages/results_helpers.py` (`results.py` 1,277 → 997 lines), and the Run page's override
parsing, run-config checks and data-file copying in `ui/pages/run_helpers.py` (`run.py`
1,184 → 1,054). Both pages re-export the moved names, so existing importers are unchanged.
*2026-12-05 (second step):* the calibration message queue, worker/weight clamps, progress callback
and NSGA-II run record live in `ui/pages/calibration_runtime.py` (`calibration_handlers.py`
1,532 → 1,271; the checkpoint-scan helpers stay, because tests patch the module globals they
read). `grid_helpers.py` (1,263 → 695) is split by area: `grid_overlays.py` (CSV/NetCDF
overlays), `grid_movement.py` (movement maps) and `grid_common.py` (the primitives both use, so
neither imports back into `grid_helpers`).
*2026-12-05 (third step):* the Grid map effect (`update_grid_map`) keeps its input reads,
notifications, animation skip and map calls; the view state, base legend, movement layers and
overlay layer are built by pure functions in `ui/pages/grid_map_layers.py`
(`tests/test_grid_map_layers.py`).
*2026-12-05 (fourth step):* the Spatial Results map effect keeps its input reads, the colour
binning over the series and the map calls; the cell polygons, the filtered data layer and the
view state are built in `ui/pages/spatial_map_layers.py` (`tests/test_spatial_map_layers.py`;
identical cells and view state to the old loop on 200 random grids). The Calibration page's
surrogate and NSGA-II workers each built their history record by hand; both now call
`calibration_run_record` in `calibration_runtime.py`, and the surrogate's convergence curve is
`running_best` (`tests/test_calibration_run_record.py`). Found on the way: with a single
objective (banded loss alone) pymoo returns 1-D `res.X`/`res.F`, so a finished NSGA-II run failed
while saving its record ("Calibration failed"), and the Pareto chart, best-parameter table and
validation, which all index `[solution, column]`, could not read it. The worker now reshapes the
result to one row per solution (`pareto_arrays`) before posting and saving it.
*2026-12-06 (fifth step):* the calibration, validation and sensitivity handlers each staged the
config into a work directory and resolved the optional JAR by hand; they now call
`stage_calibration_config` and `optional_jar` (`calibration_runtime.py`). Validation picks its
candidates with `top_candidates`. Loading a saved run goes through `history_view`. The sensitivity
worker's sample loop and its "more than 10% failed" check are `evaluate_sensitivity_samples` and
`failed_samples` (`tests/test_calibration_worker_inputs.py`). `calibration_handlers.py`
1,251 → 1,193 lines.
*2026-12-06 (sixth step, Run page):* `handle_run` keeps its input reads, console and status
writes and the launches. Whether a run may start is now `run_block` in `run_helpers.py`: the
start-year, Java-jar and C# checks, in that order, each with its heading, status and reason.
The console after validation is `validation_log`. `_render_live_map` keeps its input reads,
the frame pacing and the three sends. Its filters, camera and controls, and which message
carries a frame (`live_send_kind`: first, swap or partial), are built in
`live_movement_render.py` (`tests/test_run_page_decisions.py`, mutation-checked). The engine
thread functions stay in `run.py`, because tests patch the engine names they read there.
`run.py` 1,072 → 1,025 lines.
*2026-12-06 (seventh step, Results chart):* `_results_figure` keeps its input reads, data
loading and figure builders. Which figure a result type gets (`results_figure_kind`), its title
and its value column now live in `results_helpers.py`, with the two lookup tables and the
stacked-area type set as module constants. When ensemble mode has no replicate data the chart
asks again without it: `mortality_rate` is both aggregatable and has its own figure
(`tests/test_results_figure_kind.py`, mutation-checked). `results.py` 995 → 940 lines.
*2026-12-07 (eighth step, Calibration live run):* the run header, ICES proxy table, best-parameter
table, other-runs badge and scan-failure warning are built in `ui/pages/calibration_live_views.py`
from plain values; the renderers keep the snapshot read and the clock. Found on the way: these
panels called `html.escape` before handing text to `ui.tags` or `notification_show`, which escape
it again, so an error message, species label or parameter key with `&`, `<` or a quote showed its
entity (`&amp;`, `&#x27;`). Python quotes the filename in an `OSError`, so the scan warning
showed `&#x27;` whenever the error named a file
(`tests/test_calibration_live_views.py`, mutation-checked). `calibration_handlers.py`
1,199 → 1,056 lines.
*2026-12-07 (ninth step, Grid overlays):* which files the Grid page offers as overlays, and
under which labels, is `overlay_file_choices` in `grid_helpers.py` (identical choices, order and
labels to the old renderer on eec_full, bay_of_biscay, benguela and baltic;
`tests/test_grid_overlay_choices.py`, mutation-checked). Its third pass, which would have
labelled fishing maps "Fishing: …", could never fire (the first pass had already listed them)
and is gone. `grid.py` 815 → 729 lines. Found on the way: the movement-map age ranges were
looked up as `movement.initialAge.map{n}`, but the config reader lowercases keys, so the Grid
legend said "0+ yr" for every map and the Map viewer showed no ages. Both now share one label
format, which keeps fractional ages ("0.5-2 yr") and reads a negative initial age as 0.
`tests/test_ui_config_keys_lowercase.py` now fails on any camelCase config key in `ui/` or
`app.py`.
*2026-12-07 (tenth step, Run page panels):* the live-map status line, the engine capability
panel, the progress bar and the console are pure views in `ui/pages/run_views.py`; the
renderers keep their reactive reads, their order and their early exits (the engine gate before
any status read, no config read before a progress exists). The rendered HTML is identical to the
old renderers' on 66 cases, among them escaping, an empty step count and more than 200 log
lines; `tests/test_run_views.py` is mutation-checked. `run.py` 1,025 → 985 lines.

**M4. One global busy state locks everything.** ✔ `state.busy` drives the busy pill and makes every
config tab `inert` (`app.py:772-790`), even for a quick load. *Fix:* `ui.busy_indicators.use()`
for per-output spinners; keep `inert` for real runs; add Cancel to the pill. Use
`ui.show_toast` for completions and errors instead of notifications that stack.

*Progress (2026-12-04):* during a run the busy pill carries Cancel, handled by the Run page's own
cancel code, so a run can be stopped from any page. The lock itself stays for loads: every sync
drops writes while busy, so unlocking would lose edits silently.
*2026-12-06:* per-output spinners are Shiny 1.9's default and are on: the served page carries
`data-shiny-busy-spinners="true"` (and the pulse), styled by `ui.busy_indicators.options` in
`app.py`. Every outcome a user waits on is now a toast rather than a stacking notification:
- runs finishing or failing (already);
- a calibration finishing (already);
- calibration, validation and sensitivity failures (danger toasts named after the worker);
- validation and sensitivity finishing, with a link to their results
  (`calibration_outcome_toast`, `ui/components/toasts.py`).

Routine confirmations stay notifications. That closes M4, with the load lock kept by design
(above).

**M5. Forms: no inline validation; multi-value fields are a dead end.** Labels, units and help
popovers are good (`param_form.py:63-98,188-209`), but out-of-range values are not flagged as
typed, and `;`-arrays render read-only and send users to Advanced. *Fix:* `shiny-validate` rules
generated from schema bounds (needs the package); a small per-stage editor (row of
`input_numeric`) or a button that jumps to the key in Advanced; `ui.accordion` groups for long
species forms; later `reactive.debounce` (next Shiny) for revalidation.

*Progress (2026-12-04):* every bounded numeric input that `render_field` draws now shows
"Must be between …" inline as soon as its value leaves the schema range
(`ui/components/bounds_validation.py`, shiny-validate). A rule is attached only once its input
exists on the client, because shiny-validate reports an input it cannot read yet as an unexpected
error. A multi-value field now has an "Edit in Advanced" button that opens the Advanced page with
that key selected in its array editor. Long species forms were already grouped in accordions.

**M6. Charts re-render whole widgets.** `@render_plotly` at `results.py:640,808,981,1037`
rebuilds the FigureWidget on every filter change. *Fix:* keep the widget, update traces in place
(`batch_update()`); full-screen chart cards via `navset_card_*(full_screen=True)`.

*Progress (2026-12-03):* the Results time-series chart renders its widget once and swaps each new
figure into it (`ui/components/live_figure.py`), so a filter change no longer rebuilds the widget;
the Time Series card and the analysis tabs card have full-screen toggles. The other charts
(diet, network, comparison, delta) still re-render; move them to the same helper when touched.
*2026-12-04:* `live_plotly()` packages the pattern; the diet heatmap and the Fisheries F/Fmsy chart
use it too.
*2026-12-04 (second batch):* the food-web network, run comparison and run delta charts (Results),
the Scenario Diff biomass and map charts, and the spatial flat map and cell series use it as well;
a theme switch restyles them without rebuilding the widget (`tests/test_e2e_live_charts_m6.py`).
`live_plotly` now computes nothing while its output is hidden: an effect is never suspended the
way a hidden `@render_plotly` is, so without the gate every converted chart was built at session
start. Still on `@render_plotly`: the calibration, sensitivity and remaining Fisheries charts
(the Kobe pair lives inside a re-rendered panel). M5's accordion groups were already in place
(`render_species_params`), so M5 is complete.
*2026-12-05 (third batch):* the five calibration charts, the Sensitivity tornado and the Fisheries
F/M, Kobe and B/Bmsy charts use it too, so no page chart is on `@render_plotly` any more. The Kobe
pair used to sit inside a `@render.ui` card that was rebuilt on every view change; the card is now
static, and a `panel_conditional` shows the charts once reference points allow it. M6 is complete.

## Low

- **L1.** Results empty state is a small orange inline warning (`results.py:465`); use the
  existing `ui/components/placeholder.py` with a "Go to Run" action.
  *Done (2026-12-04):* with nothing loaded, the Time Series card shows "No results loaded" and a
  Go to Run button, overlaid on the empty chart (an overlay, not a hidden widget, since Plotly
  mis-sizes a plot first drawn while hidden). The directory-status hint under the input stays a
  one-line message.
- **L2.** One breakpoint (`osmose.css:1197`); `navset_pill_list(widths=(2, 10))` (`app.py:446`)
  squeezes the nav at tablet widths. `page_sidebar`/`layout_sidebar` collapses natively.
- **L3.** Custom `toggleNav()` JS (`app.py:393-405`) re-implements what
  `sidebar(open="desktop")` gives with correct ARIA.
- **L4.** `:focus-visible` only on form controls (`osmose.css:2159,2254-2256`); add a global
  focus ring for pills, header buttons, cards.
  *Done (quick wins):* one `:focus-visible` ring for pills, header buttons, buttons, links and
  focusable elements (`osmose.css`, "global focus ring").
- **L5.** Header actions are `href="#"` anchors opening modals (`app.py:380-382`); make them
  `<button type="button">`.
  *Done (quick wins):* About, Help and Feedback are `<button type="button">`.
- **L6.** `session.allow_reconnect()` (1.8.0) would let a long run's page survive a dropped
  connection.

*Progress (L2/L3/L6, 2026-12-03):* the session allows reconnect; the nav column keeps a 180–260 px band
instead of 2/12 of the row, and starts collapsed on phone widths when no choice is saved; a collapsed
column is `inert` (out of the tab order) and focus moves to the visible toggle. The pill list itself
stays: moving to `layout_sidebar` would mean splitting nav from content and re-implementing the
pills, which every page lock and e2e selector depends on.

## Tests to add with the changes

Keyboard reachability of disabled pills (H3), a narrow-viewport layout check (L2), and light-mode
contrast of any remaining inline colours (M1). The existing contrast e2e tests
(`test_e2e_theme_contrast.py`, `test_e2e_control_contrast.py`) are the place.

## Suggested order

1. **Quick wins (one PR, < 1 day):** H1 gate the polls, H3 aria/tabindex, L4 focus ring, L5
   buttons, M1 `styles.py` tokens, L1 placeholder.
2. **Navigation (1 PR):** H5 quick version — Start section, renamed groups.
3. **Runs on ExtendedTask (1 PR):** H2, with toasts (M4).
4. **Structural (several PRs):** H4/M3 modules page by page; M2 CSS layers; H5 merged Results;
   M5 validation and array editor (after approving `shiny-validate`).
