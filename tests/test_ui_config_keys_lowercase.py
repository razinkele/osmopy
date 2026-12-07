"""Config keys the UI spells out must be lowercase.

``OsmoseConfigReader`` lowercases every key, so a lookup in the config-file spelling
(``movement.initialAge.map0``) never matches a config read from disk, and nothing warns. The
Grid legend and the Map viewer showed no movement-map ages for that reason until 2026-12-07
(the engine had the same trap with the larval ``byDt`` keys, #297). This scans every string in
``ui/`` and ``app.py`` that looks like a config key.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_KEY = re.compile(
    r"^(movement|species|simulation|fisheries|predation|mortality|population|output|grid|ltl|"
    r"osmose|reproduction|stochastic|plankton|resource|bioen|genetics|economy|oxygen|"
    r"temperature|mpa|carbon|economic|growth|module|stock|validation)\.[A-Za-z0-9_.{}]*$"
)


def camelcase_keys(source: str) -> list[tuple[int, str]]:
    """(line, text) for each string or f-string in ``source`` shaped like a config key with
    an uppercase letter. An f-string's placeholders count as ``{}``."""
    found = []
    tree = ast.parse(source)
    # an f-string's literal parts are Constants too; judge the whole f-string once instead
    parts = {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values}
    for node in ast.walk(tree):
        if id(node) in parts:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        elif isinstance(node, ast.JoinedStr):
            text = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
        else:
            continue
        if _KEY.match(text) and text != text.lower():
            found.append((node.lineno, text))
    return found


def test_ui_config_keys_are_lowercase():
    offenders = [
        f"{path.relative_to(ROOT)}:{line}: {text!r}"
        for path in [*sorted((ROOT / "ui").rglob("*.py")), ROOT / "app.py"]
        for line, text in camelcase_keys(path.read_text())
    ]
    assert not offenders, "config keys are lowercased on read; spell these lowercase:\n" + (
        "\n".join(offenders)
    )


def test_the_scan_sees_what_it_must():
    src = (
        'cfg.get(f"movement.initialAge.map{idx}")\n'
        'PREFIXES = ("movement.lastAge.",)\n'
        'cfg.get("movement.initialage.map0")\n'  # lowercase: fine
        'label = "Movement Animation"\n'  # not a key
        'ui.input_select("grid_overlay", "Overlay data")\n'
    )
    assert camelcase_keys(src) == [
        (1, "movement.initialAge.map{}"),
        (2, "movement.lastAge."),
    ]
