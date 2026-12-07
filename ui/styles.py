"""Reusable style constants for the OSMOSE UI."""

# Text colors: theme tokens (www/osmose.css), never hex, so light mode keeps its contrast.
COLOR_MUTED = "color: var(--osm-text-muted);"
COLOR_SUCCESS = "color: var(--osm-status-ok);"
COLOR_DANGER = "color: var(--osm-status-error);"
COLOR_WARNING = "color: var(--osm-status-warn);"

# Console terminal
STYLE_CONSOLE = (
    "background: var(--osm-console-bg); color: var(--osm-console-text);"
    " height: 500px; overflow-y: auto; "
    "padding: 16px; border-radius: 10px; "
    "font-family: 'JetBrains Mono', 'Cascadia Code', monospace; "
    "font-size: 13px; white-space: pre-wrap; "
    "border: 1px solid var(--osm-console-border);"
)

# Monospace key display
STYLE_MONO_KEY = "font-family: 'JetBrains Mono', 'Cascadia Code', monospace; font-size: 12px;"

# Empty state placeholder
STYLE_EMPTY = "padding: 20px; text-align: center; color: var(--osm-text-muted);"

# Scrollable table container
STYLE_SCROLL_TABLE = "max-height: 600px; overflow-y: auto;"

# Inline hint text (like "Select parameters to optimize:")
STYLE_HINT_BLOCK = "padding: 0 20px; color: var(--osm-text-muted); font-size: 13px;"
