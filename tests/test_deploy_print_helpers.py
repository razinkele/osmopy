"""deploy.sh's ``info``, ``warn`` and ``error`` print their message as it is.

A message can carry text deploy.sh did not write: the served symlink's old target (which DEPLOY.md
asks the operator to paste back into ``read -r``), a ref, a path, a file name found on disk. Printed
with ``echo -e``, a backslash sequence in it was interpreted (``\\t`` became a tab, ``\\n`` a line
break, ``\\c`` cut the rest), so the printed text was not the real one.

These tests run the script's own colour variables and helpers, cut out of deploy.sh, because
``tests/_deploy_harness.py`` replaces the helpers with stubs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy.sh"
RED = "\x1b[0;31m"
GREEN = "\x1b[0;32m"
YELLOW = "\x1b[1;33m"
NC = "\x1b[0m"
# A target with every sequence echo -e would change, and a % that a format string would read.
TARGET = r"/srv/old\tdir\nnext\\x\cend%s"

# helper, its colour, its marker, the stream it writes to
HELPERS = [
    ("info", GREEN, "[+]", "stdout"),
    ("warn", YELLOW, "[!]", "stdout"),
    ("error", RED, "[✗]", "stderr"),
]


def _helpers() -> str:
    """deploy.sh's colour variables and print helpers, as the script defines them."""
    text = DEPLOY.read_text(encoding="utf-8")
    start = text.index("RED='")
    end = text.index("\n", text.index("error() {"))
    return text[start:end]


def _call(helper: str, message: str) -> subprocess.CompletedProcess:
    # The message is an argument, not script text, so bash quoting does not touch it.
    return subprocess.run(
        ["bash", "-c", _helpers() + f'\n{helper} "$1"\n', "_", message],
        capture_output=True,
        encoding="utf-8",
        timeout=30,
    )


@pytest.mark.parametrize(("helper", "colour", "marker", "stream"), HELPERS)
def test_helper_prints_backslash_sequences_as_they_are(helper, colour, marker, stream):
    message = f"Symlink points to {TARGET}; repointing to the prod clone..."
    done = _call(helper, message)
    assert done.returncode == 0, done.stderr
    other = "stderr" if stream == "stdout" else "stdout"
    assert getattr(done, stream) == f"{colour}{marker}{NC} {message}\n"
    assert getattr(done, other) == ""


@pytest.mark.parametrize(("helper", "colour", "marker", "stream"), HELPERS)
def test_helper_still_colours_its_marker(helper, colour, marker, stream):
    done = _call(helper, "x")
    assert done.returncode == 0, done.stderr
    out = getattr(done, stream)
    assert out.startswith(f"{colour}{marker}{NC} "), repr(out)
    assert "\\033" not in out
