"""deploy.sh's ``warn`` prints its message as it is.

A warning can carry text deploy.sh did not write: the served symlink's old target, which DEPLOY.md
asks the operator to paste back into ``read -r``. Printed with ``echo -e``, a backslash sequence in
it was interpreted (``\\t`` became a tab, ``\\n`` a line break, ``\\c`` cut the rest), so the
printed target was not the real one.

These tests run the script's own colour variables and helpers, cut out of deploy.sh, because
``tests/_deploy_harness.py`` replaces the helpers with stubs.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[1] / "deploy.sh"
YELLOW = "\x1b[1;33m"
NC = "\x1b[0m"
# A target with every sequence echo -e would change, and a % that a format string would read.
TARGET = r"/srv/old\tdir\nnext\\x\cend%s"


def _helpers() -> str:
    """deploy.sh's colour variables and print helpers, as the script defines them."""
    text = DEPLOY.read_text()
    start = text.index("RED='")
    end = text.index("\n", text.index("error() {"))
    return text[start:end]


def _warn(message: str) -> subprocess.CompletedProcess:
    # The message is an argument, not script text, so bash quoting does not touch it.
    return subprocess.run(
        ["bash", "-c", _helpers() + '\nwarn "$1"\n', "_", message],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_warn_prints_backslash_sequences_as_they_are():
    message = f"Symlink points to {TARGET}; repointing to the prod clone..."
    done = _warn(message)
    assert done.returncode == 0, done.stderr
    assert done.stdout == f"{YELLOW}[!]{NC} {message}\n"


def test_warn_still_colours_its_marker():
    done = _warn("x")
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith(f"{YELLOW}[!]{NC} "), repr(done.stdout)
    assert "\\033" not in done.stdout
