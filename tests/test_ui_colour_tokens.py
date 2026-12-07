"""Inline UI styles use the theme tokens in www/osmose.css (UI analysis M1).

Two ways an inline colour escaped the theme until 2026-12-06:
- a literal colour (hex, or ``rgb()``/``rgba()``/``hsl()``/``hsla()``) in a style string,
  which light mode cannot override;
- a ``var(--osm-…)`` naming a token that osmose.css never defines, so its fallback hex is used
  in BOTH themes. The species table's ``--osm-bg-section`` and ``--osm-border-dim`` were that.

Known exception, out of this guard's sight: ``spinner_color="#e8a838"`` in app.py is a keyword
argument to ``ui.busy_indicators.options``, not a style string. It is the dark accent in both
themes.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSS = ROOT / "www" / "osmose.css"
_TOKEN_USE = re.compile(r"var\(\s*(--osm-[a-z0-9-]+)")
_TOKEN_DEF = re.compile(r"(--osm-[a-z0-9-]+)\s*:")
# A CSS declaration (``property: value``) whose value carries a literal colour.
_COLOUR_DECL = re.compile(
    r"\b[a-z-]+\s*:\s*[^;:]*?(#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\([^)]*\))"
)
_FALLBACK = re.compile(r"var\(\s*--osm-[a-z0-9-]+\s*,\s*$")


def _ui_sources() -> list[Path]:
    return sorted([*ROOT.glob("ui/**/*.py"), ROOT / "app.py"])


def _defined_tokens() -> set[str]:
    return set(_TOKEN_DEF.findall(CSS.read_text()))


def _string_constants(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text())
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def bare_colour_declarations(text: str) -> list[str]:
    """Literal colours in CSS declarations of ``text`` that are not a ``var()`` fallback."""
    found = []
    for m in _COLOUR_DECL.finditer(text):
        if not _FALLBACK.search(text[: m.start(1)]):
            found.append(m.group(1))
    return found


def test_every_token_the_ui_uses_is_defined():
    defined = _defined_tokens()
    used: dict[str, set[str]] = {}
    for path in [*_ui_sources(), CSS, *ROOT.glob("www/*.js")]:
        for token in _TOKEN_USE.findall(path.read_text()):
            used.setdefault(token, set()).add(str(path.relative_to(ROOT)))
    missing = {t: sorted(p) for t, p in used.items() if t not in defined}
    assert not missing, f"tokens used but never defined in osmose.css: {missing}"


def test_no_literal_colour_in_inline_styles():
    offenders = [
        f"{path.relative_to(ROOT)}:{line}: {colours}"
        for path in _ui_sources()
        for line, text in _string_constants(path)
        if (colours := bare_colour_declarations(text))
    ]
    assert not offenders, "inline style with a literal colour; use a token:\n" + "\n".join(
        offenders
    )


def test_the_colour_detector_sees_what_it_must():
    assert bare_colour_declarations("color: #d4a017;") == ["#d4a017"]
    assert bare_colour_declarations("background: #0a1018; color: #38c9b1;") == [
        "#0a1018",
        "#38c9b1",
    ]
    assert bare_colour_declarations("border-bottom: 1px solid #2d3d50;") == ["#2d3d50"]
    # a fallback after a token is fine; so are non-CSS strings (issue numbers, chart colours)
    assert bare_colour_declarations("background: var(--osm-bg-card, #162232);") == []
    assert bare_colour_declarations("see #283 for the generation mark") == []
    assert bare_colour_declarations("#d62728") == []
    # functional colours too, with the same fallback rule
    assert bare_colour_declarations("border: 1px solid rgba(255, 255, 255, 0.06);") == [
        "rgba(255, 255, 255, 0.06)"
    ]
    assert bare_colour_declarations("color: rgb(10,20,30)") == ["rgb(10,20,30)"]
    assert bare_colour_declarations("background: hsl(200, 50%, 10%);") == ["hsl(200, 50%, 10%)"]
    assert bare_colour_declarations("box-shadow: 0 0 4px var(--osm-x, rgba(0,0,0,.2));") == []
    assert bare_colour_declarations("fig.add_trace(color='rgba(0,0,0,0.2)')") == []


def test_the_fixed_dark_band_keeps_its_contrast():
    """The band tokens are dark in both themes; their text must clear WCAG AA on the band."""
    css = CSS.read_text()

    def value(token: str) -> str:
        m = re.search(rf"{token}\s*:\s*(#[0-9a-fA-F]{{6}})", css)
        assert m, token
        return m.group(1)

    def lum(h: str) -> float:
        c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    def ratio(a: str, b: str) -> float:
        la, lb = lum(value(a)), lum(value(b))
        return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)

    assert ratio("--osm-band-text", "--osm-band-bg") >= 4.5
    assert ratio("--osm-band-muted", "--osm-band-bg") >= 4.5
    assert ratio("--osm-console-text", "--osm-console-bg") >= 4.5
    # not overridden for light: the light block must not redefine them
    light = css[css.index('[data-theme="light"] {') :]
    light = light[: light.index("}")]
    fixed_dark = (
        "--osm-band-bg",
        "--osm-band-text",
        "--osm-band-muted",
        "--osm-border-dim",
        "--osm-console-bg",
        "--osm-console-text",
        "--osm-console-border",
    )
    for token in fixed_dark:
        assert token in _defined_tokens(), token
        assert token not in light, f"{token} is fixed-dark by design"
