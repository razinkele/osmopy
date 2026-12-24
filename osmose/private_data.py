"""Where the private (Baltic / Curonian Lagoon) data live, and whether they are present.

The Baltic models' inputs are kept in a private repository mounted as a git submodule at
``data/private`` (see docs/private-data.md); ``data/baltic`` and its siblings are symlinks into
it. A public clone has no submodule, so those paths dangle: the app hides the Baltic models and
the test suite skips the modules listed in ``tests/_private_data_modules.txt``.
"""

from __future__ import annotations

from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"

#: Top-level data directories that come from the private repository.
PRIVATE_DIRS = ("baltic", "baltic_2026_11", "baltic_spatial", "baltic_lagoons",
                "baltic_lagoons_fine_maps", "baltic_ev", "baltic-fine", "baltic_rv")  # fmt: skip


def baltic_data_available() -> bool:
    """True when the Baltic master config is readable (the private data are checked out)."""
    return (DATA_ROOT / "baltic" / "baltic_all-parameters.csv").is_file()
