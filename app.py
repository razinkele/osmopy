"""OSMOPY - Python Interface for OSMOSE marine ecosystem simulator."""

import json
import logging
from pathlib import Path

from shiny import App, reactive, render, ui
from shiny_deckgl import head_includes as _deckgl_head
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Route

from osmose import __version__
from osmose.cleanup import cleanup_old_temp_dirs, register_cleanup
from osmose.engine_capabilities import ENGINE_MODES
from osmose.engine_cs import csharp_engine_available
from osmose.feedback import check_feedback_token, read_feedback
from osmose.feedback_review import render_review_html
from osmose.logging import setup_logging
from osmose.plotly_theme import ensure_templates
from ui.components.feedback_modal import feedback_modal, feedback_server
from ui.components.help_modal import about_modal, changelog_modal, help_modal
from ui.components.renderer_badge import renderer_badge_script
from ui.pages._helpers import RESULTS_NAV_ID
from ui.pages.advanced import advanced_server, advanced_ui
from ui.pages.calibration import calibration_server, calibration_ui
from ui.pages.diagnostics import diagnostics_server, diagnostics_ui
from ui.pages.economic import economic_server, economic_ui
from ui.pages.fisheries import fisheries_server, fisheries_ui
from ui.pages.fishing import fishing_server, fishing_ui
from ui.pages.forcing import forcing_server, forcing_ui
from ui.pages.genetics import genetics_server, genetics_ui
from ui.pages.grid import grid_server, grid_ui
from ui.pages.map_builder import map_builder_server, map_builder_ui
from ui.pages.map_viewer import map_viewer_server, map_viewer_ui
from ui.pages.movement import movement_server, movement_ui
from ui.pages.results import results_server, results_ui
from ui.pages.run import run_server, run_ui
from ui.pages.scenarios import scenarios_server, scenarios_ui
from ui.pages.sensitivity_explorer import sensitivity_explorer_server, sensitivity_explorer_ui
from ui.pages.setup import setup_server, setup_ui
from ui.pages.spatial_results import spatial_results_server, spatial_results_ui
from ui.pages.start import start_ui
from ui.state import AppState
from ui.theme import THEME


def _csharp_engine_offered() -> bool:
    """Whether this installation has the C# engine. Never raises: the engine is an optional
    build, and a probe that fails must not stop the app, and with it the Python and Java
    engines, from starting. It is then simply not offered."""
    try:
        return bool(csharp_engine_available()[0])
    except Exception:
        logging.getLogger("osmose.app").warning(
            "the C# engine probe failed; the engine is not offered", exc_info=True
        )
        return False


#: Decided once, at import: it is what the header offers and what the server accepts.
CSHARP_ENGINE_OFFERED = _csharp_engine_offered()


def accepts_engine_mode(mode: object, csharp_offered: bool | None = None) -> bool:
    """Whether the server takes ``mode`` from the browser as the engine. The value comes from
    the page (and from the browser's saved setting), so it is checked: one of the three
    engines, and the C# engine only where it is installed."""
    offered = CSHARP_ENGINE_OFFERED if csharp_offered is None else csharp_offered
    return mode in ENGINE_MODES and (mode != "csharp" or offered)


# Project repository — same URL the About modal links to (ui/components/help_modal.py).
_REPO_URL = "https://github.com/razinkele/osmopy"


def _harden_shiny_otel_source_ref() -> None:
    """Make Shiny's per-renderer OTel source extraction non-fatal.

    Shiny 1.6.3's ``set_renderer`` calls ``extract_source_ref(renderer_func)``
    unconditionally (it is NOT gated by ``SHINY_OTEL_COLLECT``), which runs
    ``inspect.getsourcelines``. That call wraps only ``(TypeError, OSError,
    ValueError)`` — it does NOT catch ``tokenize.TokenError``, which
    ``getsourcelines`` raises when a function's recorded line number no longer
    matches the on-disk source (e.g. the file was edited under a long-running
    process). The uncaught error aborts ``server()`` mid-registration, silently
    breaking every interactive handler for that session.

    This shim degrades that failure to empty OTel attributes (cosmetic) instead
    of a crash. It is belt-and-suspenders behind the real fix — prod running
    from an unedited release clone rather than the live dev tree — so that any
    future source/line drift can never take the whole app down again.
    """
    try:
        from shiny.session import _session as _sess
    except Exception:
        return
    orig = getattr(_sess, "extract_source_ref", None)
    if orig is None or getattr(orig, "_osmose_guarded", False):
        return

    def _guarded(func):  # type: ignore[no-untyped-def]
        try:
            return orig(func)
        except Exception:
            return {}

    _guarded._osmose_guarded = True  # type: ignore[attr-defined]
    # setattr (not direct assignment): extract_source_ref is a `from … import`
    # binding on the module, so pyright doesn't treat it as a known attribute.
    _sess.extract_source_ref = _guarded


# Apply at import time, before any session runs server() / registers renderers.
_harden_shiny_otel_source_ref()


# H11: cleanup is invoked at server() time (per session) rather than at
# import time so that simply importing this module — e.g. for tests, type
# checking, or schema-only access — does not touch the filesystem. The
# `_cleanup_done` flag below ensures filesystem cleanup runs at most once
# per process.
_cleanup_done = False


def _ensure_cleanup_registered() -> None:
    """Idempotent first-session-start cleanup (H11)."""
    global _cleanup_done
    if _cleanup_done:
        return
    cleanup_old_temp_dirs()
    register_cleanup()
    _cleanup_done = True


# Register the "osmose" Plotly templates once per process (idempotent). Page
# modules must not do this themselves — see CLAUDE.md gotchas.
ensure_templates()

_WWW = Path(__file__).parent / "www"
# The README shown on the About page has pictures in screenshots/ (the same relative paths
# GitHub resolves). Served only where the folder exists: the Docker image has none.
_SCREENSHOTS = Path(__file__).parent / "screenshots"
_STATIC_ASSETS = {
    **({"/screenshots": _SCREENSHOTS} if _SCREENSHOTS.is_dir() else {}),
    "/": _WWW,
}


def _nav_section(label: str):
    """Render a section header in the pill list sidebar."""
    return ui.nav_control(
        ui.tags.span(label, class_="osmose-section-label"),
    )


app_ui = ui.page_fillable(
    # ── Skip link for keyboard users ────────────────────────────
    ui.tags.a(
        "Skip to content",
        href="#main-content",
        class_="visually-hidden-focusable",
    ),
    # Busy indicators are on by default in shiny 1.9; match them to the amber accent.
    ui.busy_indicators.options(
        spinner_type="ring2", spinner_color="#e8a838", spinner_delay="300ms"
    ),
    # ── Custom CSS + theme toggle JS ────────────────────────────
    ui.head_content(ui.include_css(_WWW / "osmose.css")),
    ui.head_content(ui.include_css(_WWW / "deckgl-widgets.css")),
    ui.head_content(ui.include_css(_WWW / "maplibre-gl-opacity.css")),
    ui.head_content(ui.tags.meta(name="viewport", content="width=device-width, initial-scale=1")),
    ui.head_content(ui.tags.link(rel="icon", type="image/svg+xml", href="favicon.svg")),
    # ── deck.gl JS/CSS dependencies (needed for grid map) ──────
    _deckgl_head(),
    renderer_badge_script(),
    ui.head_content(
        ui.tags.script("""
        function toggleTheme() {
            var html = document.documentElement;
            var current = html.getAttribute('data-theme');
            var next = current === 'light' ? 'dark' : 'light';
            html.setAttribute('data-theme', next);
            localStorage.setItem('osmose-theme', next);
            if (typeof Shiny !== 'undefined' && Shiny.setInputValue) {
                Shiny.setInputValue('theme_mode', next);
            }
        }
        // Restore saved theme on page load
        (function() {
            var saved = localStorage.getItem('osmose-theme') || 'light';
            document.documentElement.setAttribute('data-theme', saved);
            // Notify Shiny once connected
            if (typeof Shiny !== 'undefined') {
                Shiny.addCustomMessageHandler('_noop', function(msg){});
            }
            document.addEventListener('shiny:connected', function() {
                var theme = localStorage.getItem('osmose-theme') || 'light';
                Shiny.setInputValue('theme_mode', theme);
            });
        })();
        // Bootstrap popover init is at end of body (after dependencies load)

        // ── Nav collapse (same pattern as panel collapse) ─
        function toggleNav(quiet) {
            var row = document.querySelector('body > .row');
            if (!row) return;
            var navCol = row.children[0];
            var collapsed = navCol.classList.toggle('nav-col-collapsed');
            // A width-0 column still holds focusable links: take it out of the tab order and
            // the accessibility tree while collapsed (UI analysis L3).
            navCol.inert = collapsed;
            if (collapsed) navCol.setAttribute('aria-hidden', 'true');
            else navCol.removeAttribute('aria-hidden');
            // Show/hide the expand tab
            var tab = document.getElementById('nav-expand-tab');
            if (tab) tab.classList.toggle('visible', collapsed);
            // Sync ARIA on both nav collapse and expand buttons
            var collapseBtn = document.querySelector('.osm-nav-collapse-btn');
            if (collapseBtn) collapseBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
            if (tab) tab.setAttribute('aria-expanded', collapsed ? 'true' : 'false');
            if (!quiet) {
                localStorage.setItem('osmose-nav-collapsed', collapsed ? '1' : '0');
                // Keep keyboard focus on a visible control after the toggle.
                var target = collapsed ? tab : navCol.querySelector('.nav-link.active');
                if (target) target.focus();
            }
        }
        // Nav expand tab is created at end of body (after DOM renders)

        // ── Panel collapse ────────────────────────────────
        function togglePanel(pageId) {
            var container = document.getElementById('split_' + pageId);
            if (!container) return;
            var row = container.querySelector('.row') || container.querySelector('.bslib-grid');
            if (!row) { console.warn('togglePanel: no .row or .bslib-grid in', pageId); return; }
            var left = row.children[0];
            var tab = document.getElementById('expand_' + pageId);

            var collapsed = left.classList.toggle('collapsed');
            if (tab) tab.classList.toggle('visible', collapsed);
            // Sync ARIA states on both collapse and expand buttons
            var collapseBtn = container.querySelector('.osm-collapse-btn');
            if (collapseBtn) collapseBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
            if (tab) tab.setAttribute('aria-expanded', collapsed ? 'true' : 'false');
            localStorage.setItem('osmose-panel-collapsed-' + pageId, collapsed ? '1' : '0');
        }

        // ── Card body collapse (vertical) ─────────────────
        // Collapses a single card's body, leaving its header visible.
        // Independent of the sideways split-layout collapse above.
        function toggleCardBody(btn) {
            var card = btn.closest('.card');
            if (!card) return;
            var panelId = btn.getAttribute('data-osm-card-toggle');
            var collapsed = card.classList.toggle('osm-body-collapsed');
            btn.textContent = collapsed ? '»' : '«';
            btn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
            if (panelId) {
                localStorage.setItem('osmose-card-collapsed-' + panelId, collapsed ? '1' : '0');
            }
            if (panelId === 'run_live_movement' && typeof Shiny !== 'undefined' && Shiny.setInputValue) {
                Shiny.setInputValue('live_view_expanded', !collapsed);
            }
        }
        // Idempotent: applies persisted collapse state to every body-collapsible
        // card currently in the DOM. Safe to call repeatedly (on connect / tab show).
        function restoreCardBodies() {
            var btns = document.querySelectorAll('[data-osm-card-toggle]');
            btns.forEach(function(btn) {
                var panelId = btn.getAttribute('data-osm-card-toggle');
                var card = btn.closest('.card');
                if (!card) return;
                var stored = localStorage.getItem('osmose-card-collapsed-' + panelId);
                var want = stored === null ? (panelId === 'run_live_movement') : (stored === '1');
                card.classList.toggle('osm-body-collapsed', want);
                btn.textContent = want ? '»' : '«';
                btn.setAttribute('aria-expanded', want ? 'false' : 'true');
                if (panelId === 'run_live_movement' && typeof Shiny !== 'undefined' && Shiny.setInputValue) {
                    Shiny.setInputValue('live_view_expanded', !want);
                }
            });
        }
        document.addEventListener('shiny:connected', function() { restoreCardBodies(); });
        document.addEventListener('shown.bs.tab', function() {
            setTimeout(restoreCardBodies, 100);
        });

        // ── Restore panel states on tab activation ────────
        (function() {
            var restoredPanels = {};
            function restorePanelIfNeeded(pageId) {
                if (restoredPanels[pageId]) return;
                restoredPanels[pageId] = true;
                if (localStorage.getItem('osmose-panel-collapsed-' + pageId) === '1') {
                    setTimeout(function() { togglePanel(pageId); }, 100);
                }
            }
            var pageIds = ['setup','grid','forcing','fishing','movement','genetics','economic',
                           'results','spatial_results','diagnostics','calibration','scenarios','advanced','map_viewer','map_builder'];

            document.addEventListener('DOMContentLoaded', function() {
                // Restore the initially active tab's panel
                var activeLink = document.querySelector('.nav-pills .nav-link.active');
                if (activeLink) {
                    var val = activeLink.getAttribute('data-value') || '';
                    pageIds.forEach(function(pid) {
                        if (val === pid) restorePanelIfNeeded(pid);
                    });
                }
                // Restore panels as tabs are activated (lazy rendering)
                document.addEventListener('shown.bs.tab', function(e) {
                    var val = e.target.getAttribute('data-value') ||
                              e.target.getAttribute('href') || '';
                    pageIds.forEach(function(pid) {
                        if (val === pid) restorePanelIfNeeded(pid);
                    });
                });
            });
        })();

        // Engine mode toggle is defined in end-of-body script to guarantee
        // availability before initOnceElements and onclick handlers run.
    """)
    ),
    # ── App header ──────────────────────────────────────────────
    ui.div(
        ui.tags.h4(
            "OSMOPY",
            ui.tags.span(" | Marine Ecosystem Simulator", class_="subtitle"),
            class_="osmose-logo",
        ),
        ui.tags.span(
            ui.tags.span(class_="dot"),
            f"v{__version__}",
            class_="osmose-badge",
        ),
        # Engine mode toggle
        ui.div(
            ui.tags.button(
                "Java",
                class_="osm-engine-btn active",
                id="engineBtnJava",
                onclick="setEngineMode('java')",
            ),
            ui.tags.button(
                "Python",
                class_="osm-engine-btn",
                id="engineBtnPython",
                onclick="setEngineMode('python')",
            ),
            # The C# engine is an optional build: offered only where it is installed.
            *(
                [
                    ui.tags.button(
                        "C#",
                        class_="osm-engine-btn",
                        id="engineBtnCsharp",
                        onclick="setEngineMode('csharp')",
                        title="The C# engine: the Python engine's model, faster",
                    )
                ]
                if CSHARP_ENGINE_OFFERED
                else []
            ),
            class_="osm-engine-toggle",
        ),
        ui.div(
            ui.output_ui("config_header"),
            ui.tags.button(
                ui.tags.span("\u2600\ufe0f", class_="icon-sun"),
                ui.tags.span("\u263e", class_="icon-moon"),
                class_="osmose-theme-toggle",
                id="themeToggle",
                title="Toggle light/dark theme",
                onclick="toggleTheme()",
                **{"aria-label": "Toggle light/dark theme"},
            ),
            ui.tags.button(
                "About",
                type="button",
                class_="osmose-header-btn",
                **{"data-bs-toggle": "modal", "data-bs-target": "#aboutModal"},
            ),
            ui.tags.button(
                "Help",
                type="button",
                class_="osmose-header-btn",
                **{"data-bs-toggle": "modal", "data-bs-target": "#helpModal"},
            ),
            ui.tags.button(
                "Feedback",
                type="button",
                class_="osmose-header-btn",
                **{"data-bs-toggle": "modal", "data-bs-target": "#feedbackModal"},
            ),
            class_="osmose-header-actions",
        ),
        class_="osmose-header",
    ),
    # ── Global loading overlay ───────────────────────────────────
    ui.output_ui("loading_overlay"),
    # ── Left pill navigation with grouped sections ──────────────
    ui.navset_pill_list(
        # Collapse button for nav sidebar
        ui.nav_control(
            ui.tags.button(
                "\u00ab",
                class_="osm-collapse-btn osm-nav-collapse-btn",
                onclick="toggleNav()",
                title="Collapse menu",
                **{
                    "aria-label": "Collapse navigation",
                    "aria-expanded": "true",
                    "aria-controls": "main_nav",
                },
            ),
        ),
        # Start: pick and load a model (docs/ui_improvement_analysis_2026-12-01.md, H5). One
        # entry, so no section header above it.
        ui.nav_panel("Start", start_ui(), value="start"),
        # Configure
        _nav_section("Configure"),
        ui.nav_panel("Domain", grid_ui(), value="grid"),
        ui.nav_panel("Species", setup_ui(), value="setup"),
        ui.nav_panel("Forcing", forcing_ui(), value="forcing"),
        ui.nav_panel("Fishing", fishing_ui(), value="fishing"),
        ui.nav_panel("Movement", movement_ui(), value="movement"),
        ui.nav_panel(
            ui.span("Genetics", class_="osm-engine-gated osm-disabled"),
            genetics_ui(),
            value="genetics",
        ),
        ui.nav_panel(
            ui.span("Economic", class_="osm-engine-gated osm-disabled"),
            economic_ui(),
            value="economic",
        ),
        ui.nav_panel("Map Viewer", map_viewer_ui(), value="map_viewer"),
        ui.nav_panel("Map Builder", map_builder_ui(), value="map_builder"),
        # Run & analyse
        _nav_section("Run & Analyse"),
        ui.nav_panel("Run", run_ui(), value="run"),
        # One Results entry with sub-tabs (docs/ui_improvement_analysis_2026-12-01.md, H5). The
        # sub-tabs keep the old page values, so the Spatial pill lock and panel restore still match.
        ui.nav_panel(
            "Results",
            ui.navset_underline(
                ui.nav_panel("Overview", results_ui(), value="results_overview"),
                ui.nav_panel("Fisheries", fisheries_ui(), value="fisheries"),
                ui.nav_panel("Spatial", spatial_results_ui(), value="spatial_results"),
                id=RESULTS_NAV_ID,
                selected="results_overview",
            ),
            value="results",
        ),
        ui.nav_panel(
            ui.span("Diagnostics", class_="osm-engine-gated osm-disabled"),
            diagnostics_ui(),
            value="diagnostics",
        ),
        # Optimize
        _nav_section("Optimize"),
        ui.nav_panel("Calibration", calibration_ui(), value="calibration"),
        ui.nav_panel("Sensitivity", sensitivity_explorer_ui(), value="sensitivity"),
        # Manage
        _nav_section("Manage"),
        ui.nav_panel("Scenarios", scenarios_ui(), value="scenarios"),
        ui.nav_panel("Advanced", advanced_ui(), value="advanced"),
        id="main_nav",
        selected="start",
        widths=(2, 10),
        well=False,
    ),
    # ── Modals (static HTML, triggered client-side) ─────────────
    about_modal(),
    help_modal(),
    changelog_modal(),
    feedback_modal(),
    # ── deck.gl init fallback ─────────────────────────────────────
    # CDN scripts may finish loading after shiny:connected fires,
    # leaving MapWidget divs uninitialized.  Poll until deps are
    # ready, then re-dispatch the event so deckgl-init.js catches up.
    ui.tags.script("""
    (function() {
        var t = setInterval(function() {
            if (typeof maplibregl === 'undefined' || typeof deck === 'undefined') return;
            if (!window.__deckgl_instances) return;
            var maps = document.querySelectorAll('.deckgl-map');
            if (!maps.length) { clearInterval(t); return; }
            var need = false;
            maps.forEach(function(el) {
                if (!window.__deckgl_instances[el.id]) need = true;
            });
            if (!need) { clearInterval(t); return; }
            document.dispatchEvent(new Event('shiny:connected'));
            // Nudge server to re-send map updates now that widgets are ready
            if (typeof Shiny !== 'undefined' && Shiny.setInputValue) {
                Shiny.setInputValue('deckgl_ready', Date.now(), {priority: 'event'});
            }
            clearInterval(t);
        }, 300);
    })();
    """),
    # End-of-body scripts — must run after Shiny renders the DOM.
    # Consolidated initialization: nav expand tab, popovers, spatial pill, skip link
    ui.tags.script("""
    (function() {
        // ── Engine mode toggle — must be defined before initOnceElements ──
        window.setEngineMode = function(mode) {
            // Three engines, one button each; the C# button exists only where that engine is
            // installed. A mode with no button (a saved 'csharp' on a server without the
            // engine, or anything unknown) falls back to Python.
            var buttons = {
                java: document.getElementById('engineBtnJava'),
                python: document.getElementById('engineBtnPython'),
                csharp: document.getElementById('engineBtnCsharp')
            };
            if (!buttons[mode]) {
                mode = 'python';
            }
            localStorage.setItem('osmose-engine', mode);
            Object.keys(buttons).forEach(function(name) {
                if (buttons[name]) {
                    buttons[name].classList.toggle('active', name === mode);
                }
            });
            if (typeof Shiny !== 'undefined' && Shiny.setInputValue) {
                Shiny.setInputValue('engine_mode', mode);
            }
            document.querySelectorAll('.osm-engine-gated').forEach(function(el) {
                var off = mode !== 'python';
                el.classList.toggle('osm-disabled', off);
                osmNavDisabled(el.closest('.nav-link'), off, 'Requires the Python engine');
            });
        };

        // A disabled nav pill must be unreachable for keyboard and assistive tech too, not
        // just faded with pointer-events: none (docs/ui_improvement_analysis_2026-12-01.md H3).
        function osmNavDisabled(link, disabled, reason) {
            if (!link) return;
            link.classList.toggle('disabled', disabled);  // Bootstrap's tab keyboard nav skips it
            if (disabled) {
                link.setAttribute('aria-disabled', 'true');
                link.setAttribute('tabindex', '-1');
                link.setAttribute('title', reason);
            } else {
                link.removeAttribute('aria-disabled');
                link.removeAttribute('tabindex');
                link.removeAttribute('title');
            }
        }

        // ── Consolidated one-shot DOM setup ──────────────────────
        function initOnceElements() {
            // 1. Create nav expand tab (if not already created)
            var row = document.querySelector('body > .row');
            if (row && row.children.length >= 2 && !document.getElementById('nav-expand-tab')) {
                var tab = document.createElement('button');
                tab.id = 'nav-expand-tab';
                tab.className = 'osm-expand-tab';
                tab.textContent = 'Menu';
                tab.setAttribute('aria-label', 'Expand navigation');
                tab.setAttribute('aria-expanded', 'false');
                tab.onclick = function() { toggleNav(); };
                row.insertBefore(tab, row.children[1]);
                // Saved choice wins; with none, start collapsed on phone widths so the page
                // content gets the screen (UI analysis L2).
                var saved = localStorage.getItem('osmose-nav-collapsed');
                if (saved === '1' || (saved === null && window.innerWidth < 768)) {
                    toggleNav(true);
                }
            }

            // 2. Disable spatial results pill initially
            var pill = document.querySelector('.nav-link[data-value="spatial_results"]');
            if (pill) {
                pill.classList.add('osm-disabled');
                osmNavDisabled(pill, true, 'Run a simulation first');
            }

            // 3. Set id/role on main tab-content for skip link
            var mainNav = document.getElementById('main_nav');
            if (mainNav) {
                var tabContent = mainNav.closest('.row');
                if (tabContent) tabContent = tabContent.querySelector('.tab-content');
                if (tabContent) {
                    tabContent.id = 'main-content';
                    tabContent.setAttribute('role', 'main');
                    tabContent.setAttribute('tabindex', '-1');
                }
            }

            // 4. Restore engine mode from localStorage
            if (document.getElementById('engineBtnJava')) {
                var savedEngine = localStorage.getItem('osmose-engine') || 'python';
                setEngineMode(savedEngine);
            }
        }

        // Try immediately, then retry via requestAnimationFrame
        if (document.readyState === 'complete' || document.readyState === 'interactive') {
            initOnceElements();
            // Retry once more in case DOM isn't fully rendered
            requestAnimationFrame(function() { initOnceElements(); });
        } else {
            document.addEventListener('DOMContentLoaded', function() {
                initOnceElements();
                requestAnimationFrame(function() { initOnceElements(); });
            });
        }

        // ── Popover init via MutationObserver ────────────────────
        function initNewPopovers(root) {
            if (typeof bootstrap === 'undefined' || !bootstrap.Popover) return;
            var els = (root || document).querySelectorAll('[data-bs-toggle="popover"]:not([data-osm-init])');
            els.forEach(function(el) {
                new bootstrap.Popover(el);
                el.setAttribute('data-osm-init', '1');
            });
        }
        // Initial scan
        initNewPopovers();
        // Watch for dynamically added popovers
        var observer = new MutationObserver(function(mutations) {
            var needScan = false;
            for (var i = 0; i < mutations.length; i++) {
                if (mutations[i].addedNodes.length) { needScan = true; break; }
            }
            if (needScan) initNewPopovers();
        });
        observer.observe(document.body, { childList: true, subtree: true });

        // ── Spatial pill toggle (server-driven) ──────────────────
        var _pillRegistered = false;
        document.addEventListener('shiny:connected', function() {
            if (_pillRegistered) return;
            _pillRegistered = true;
            Shiny.addCustomMessageHandler('toggle-spatial-pill', function(msg) {
                var pill = document.querySelector('.nav-link[data-value="spatial_results"]');
                if (pill) {
                    var off = msg.action === 'add';
                    pill.classList.toggle('osm-disabled', off);
                    osmNavDisabled(pill, off, 'Run a simulation first');
                }
            });
        });

        // ── Dismiss a static Bootstrap modal (server-driven) ─────
        // For modals rendered as static markup and opened client-side by data-bs-toggle,
        // ui.remove_modal() is a no-op (it only removes ui.modal_show() modals). The
        // feedback modal's success path sends 'hide-modal' instead.
        // Named on window so tests/test_e2e_feedback_modal.py can call it mid-fade-in.
        window.osmHideModal = function(msg) {
                // Registration is safe without bootstrap, the body is not: the bundle can
                // load AFTER shiny:connected (see the changelog modal's poll below).
                if (typeof bootstrap === 'undefined') return;
                var el = document.getElementById(msg.id);
                if (!el) return;
                // getOrCreateInstance, not getInstance: this modal may never have been
                // instantiated from JS, and getInstance returns null in that case.
                var modal = bootstrap.Modal.getOrCreateInstance(el);
                // Bootstrap drops hide() while the show transition (fade-in) is still running,
                // so a reply that arrives within it would leave the modal open (an e2e flake,
                // 2026-11-25/26). Hide once the modal is fully shown instead. Only while SHOWING
                // (_isShown is set when show starts): during a hide, 'shown' would not fire
                // until the next open, which this listener would then close.
                if (modal._isTransitioning && modal._isShown) {
                    el.addEventListener('shown.bs.modal', function() { modal.hide(); }, {once: true});
                } else {
                    modal.hide();
                }
        };
        var _hideModalRegistered = false;
        document.addEventListener('shiny:connected', function() {
            if (_hideModalRegistered) return;
            _hideModalRegistered = true;
            Shiny.addCustomMessageHandler('hide-modal', window.osmHideModal);
        });

        // ── Lock the config tabs while a run is busy (server-driven) ───
        // inert blocks clicks AND keyboard focus (pointer-events alone would let a user tab
        // into a field and type); the class and data-lock-reason drive the CSS banner.
        var _editLockRegistered = false;
        document.addEventListener('shiny:connected', function() {
            if (_editLockRegistered) return;
            _editLockRegistered = true;
            Shiny.addCustomMessageHandler('osm-edit-lock', function(msg) {
                (msg.panels || []).forEach(function(value) {
                    var pane = document.querySelector('.tab-pane[data-value="' + value + '"]');
                    if (!pane) return;
                    pane.inert = !!msg.locked;
                    pane.classList.toggle('osm-edit-locked', !!msg.locked);
                    if (msg.locked) {
                        pane.setAttribute('data-lock-reason', msg.reason || 'Busy');
                    } else {
                        pane.removeAttribute('data-lock-reason');
                    }
                });
            });
        });

        // ── Pause caustic animation when tab is hidden ───────────
        document.addEventListener('visibilitychange', function() {
            if (document.hidden) {
                document.documentElement.classList.add('paused');
            } else {
                document.documentElement.classList.remove('paused');
            }
        });

        // ── Keyboard shortcuts ───────────────────────────────────
        document.addEventListener('keydown', function(e) {
            // Ctrl/Cmd+S → save scenario
            if ((e.ctrlKey || e.metaKey) && e.key === 's') {
                e.preventDefault();
                if (typeof Shiny !== 'undefined' && Shiny.setInputValue) {
                    Shiny.setInputValue('shortcut_save', Date.now(), {priority: 'event'});
                }
                return;
            }
            // ? → open help modal (only when not typing in an input)
            if (e.key === '?' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                var tag = e.target.tagName;
                if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' ||
                    e.target.contentEditable === 'true') return;
                var helpModal = document.getElementById('helpModal');
                if (helpModal && typeof bootstrap !== 'undefined') {
                    var modal = bootstrap.Modal.getOrCreateInstance(helpModal);
                    modal.show();
                }
            }
        });
    })();
    """),
    ui.tags.script(f"window.OSMOSE_VERSION = {json.dumps(__version__)};"),
    ui.tags.script("""
    (function() {
        var KEY = "osmose_seen_changelog_version";
        function showIfNew() {
            // Bootstrap's bundle may load after shiny:connected — poll until ready
            // (mirrors the deck.gl fallback pattern elsewhere in this file).
            if (typeof bootstrap === 'undefined') { setTimeout(showIfNew, 150); return; }
            var el = document.getElementById('changelogModal');
            if (!el) return;
            var seen = null;
            try { seen = localStorage.getItem(KEY); } catch (e) {}
            if (seen !== window.OSMOSE_VERSION) {
                bootstrap.Modal.getOrCreateInstance(el).show();
            }
            el.addEventListener('hidden.bs.modal', function() {
                try { localStorage.setItem(KEY, window.OSMOSE_VERSION); } catch (e) {}
            });
        }
        document.addEventListener('shiny:connected', showIfNew);
    })();
    """),
    theme=THEME,
)


# Tabs whose inputs write the config. They are locked while state.busy is set (see
# _lock_editing_while_busy). Run stays live (Cancel), and so do Results, Scenarios and the rest.
_EDIT_PANELS = (
    "start",  # its Load button replaces the whole config (the model picker moved here from grid)
    "grid",
    "setup",
    "forcing",
    "fishing",
    "movement",
    "genetics",
    "economic",
    "advanced",
)


def server(input, output, session):
    _ensure_cleanup_registered()
    # A dropped websocket (Wi-Fi blip, laptop sleep) reconnects to the same session instead of
    # greying the page out, so a long run's progress survives it (UI analysis L6).
    session.allow_reconnect(True)
    state = AppState()
    state.reset_to_defaults()

    @reactive.effect
    @reactive.event(input.engine_mode)
    def _sync_engine_mode():
        mode = input.engine_mode()
        if accepts_engine_mode(mode):
            state.engine_mode.set(mode)

    @render.ui
    def config_header():
        name = state.config_name.get()
        if not name:
            return ui.div()
        cfg = state.config.get()
        try:
            n_species = int(float(cfg.get("simulation.nspecies", "0")))
        except (ValueError, TypeError):
            n_species = 0
        n_params = len(cfg)
        is_dirty = state.dirty.get()
        return ui.div(
            ui.tags.span(name, class_="osm-config-name"),
            ui.tags.span(
                f" {n_species} species \u2022 {n_params} params",
                class_="osm-config-stats",
            ),
            ui.tags.span(
                " modified" if is_dirty else "",
                class_="osm-config-dirty",
            ),
            class_="osm-config-info",
        )

    @render.ui
    def loading_overlay():
        msg = state.busy.get()
        if msg is None:
            return ui.div()
        # During a run the pill carries Cancel, so a run can be stopped from any page (M4). The
        # Run page handles it with the same code as its own Cancel button.
        cancel = (
            ui.input_action_button(
                "busy_cancel", "Cancel", class_="btn-sm btn-outline-danger osm-busy-cancel"
            )
            if state.run_active.get()
            else None
        )
        return ui.div(
            ui.div(class_="osm-spinner osm-spinner-sm"),
            ui.span(msg),
            cancel,
            class_="osm-busy-pill",
        )

    @reactive.effect
    async def _lock_editing_while_busy():
        """Lock the config-editing tabs while a run (or a load, a copy, ...) is in progress.

        Every sync drops its writes while ``state.busy`` is set, so an edit made then was lost
        silently: the input showed the new value and the config kept the old one. The tabs are
        made ``inert`` (no clicks, no keyboard focus) with a banner giving the reason.
        """
        msg = state.busy.get()
        await session.send_custom_message(
            "osm-edit-lock",
            {"locked": msg is not None, "reason": msg or "", "panels": list(_EDIT_PANELS)},
        )

    setup_server(input, output, session, state)
    grid_server(input, output, session, state)
    forcing_server(input, output, session, state)
    fishing_server(input, output, session, state)
    movement_server(input, output, session, state)
    run_server(input, output, session, state)
    results_server(input, output, session, state)
    fisheries_server(input, output, session, state)
    spatial_results_server(input, output, session, state)
    calibration_server(input, output, session, state)
    sensitivity_explorer_server(input, output, session, state)
    scenarios_server(input, output, session, state)
    advanced_server(input, output, session, state)
    map_viewer_server(input, output, session, state)
    map_builder_server(input, output, session, state)
    genetics_server(input, output, session, state)
    economic_server(input, output, session, state)
    diagnostics_server(input, output, session, state)
    feedback_server(input, output, session, state)


app = App(app_ui, server, static_assets=_STATIC_ASSETS)


# Both feedback routes answer an unauthenticated caller, so neither may disclose why it
# failed -- Task 5 measured a mutation that let exception text through and found the TOKEN in
# the response. The detail goes to the server log instead: a 500 that logs nothing is a total,
# SILENT failure (the whole review page, every card) with no way to find out what broke.
_log = setup_logging("osmose.app")


async def _feedback_endpoint(request):
    try:
        if not check_feedback_token(request.headers.get("x-feedback-token")):
            return JSONResponse({"error": "forbidden"}, status_code=403)
        return JSONResponse(read_feedback())
    except Exception:
        _log.exception("feedback API failed; returning 500 with no detail to the caller")
        return JSONResponse({"error": "internal"}, status_code=500)


async def _feedback_review(request):
    try:
        if not check_feedback_token(request.headers.get("x-feedback-token")):
            return PlainTextResponse("forbidden", status_code=403)
        # no-store: a token-gated page of user-submitted content must not be retained by a
        # browser or a shared proxy, which would serve it to callers that never presented
        # the token. Only the 200 carries it — a cached "forbidden" leaks nothing.
        return HTMLResponse(
            render_review_html(read_feedback(), _REPO_URL),
            headers={"Cache-Control": "no-store"},
        )
    except Exception:
        # The response stays bare; the traceback goes to the log. Without this the page is
        # lost in full and nothing anywhere records why -- silent, not loud.
        _log.exception("feedback review page failed; returning 500 with no detail to the caller")
        return PlainTextResponse("internal", status_code=500)


# Mount the read-only feedback API BEFORE Shiny's catch-all Mount("/") — add_route would
# append AFTER it and the route would 404. See the feedback-system spec.
app.starlette_app.routes.insert(0, Route("/api/feedback", _feedback_endpoint, methods=["GET"]))
# Same reason for the maintainer review page: it must precede the catch-all Mount("/").
app.starlette_app.routes.insert(0, Route("/feedback/review", _feedback_review, methods=["GET"]))
