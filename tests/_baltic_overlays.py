"""Baltic feature overlays for engine tests (formerly the `baltic_a2` / `baltic_depensation` demos).

The two demos were removed on 2026-11-29: on the production Baltic config both lost a cod stock
(`docs/baltic_cod_west_flounder_2026-11-29.md`, demo variants). Their overlay files live on here
because the C# end-to-end and capability tests use them to exercise two engine features the demos
were the only shipped users of: depletable plankton (`baltic_a2`) and the depensation gate
(`baltic_depensation`). These tests check engine mechanics and cross-engine agreement, not ecology.
"""

from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OVERLAYS = REPO / "tests" / "fixtures" / "baltic_overlays"
NAMES = ("baltic_a2", "baltic_depensation")


def baltic_overlay(name: str, out_dir: Path) -> dict:
    """Copy data/baltic, then the overlay files on top; same return shape as ``osmose_demo``."""
    if name not in NAMES:
        raise ValueError(f"unknown Baltic overlay {name!r}; have {NAMES}")
    config_dir = Path(out_dir) / "config"
    output = Path(out_dir) / "output"
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO / "data" / "baltic", config_dir, dirs_exist_ok=True)
    shutil.copytree(OVERLAYS / name, config_dir, dirs_exist_ok=True)
    return {"config_file": config_dir / f"{name}_all-parameters.csv", "output_dir": output}


def demo_or_overlay(name: str, out_dir: Path) -> dict:
    """``osmose_demo`` for shipped demos, :func:`baltic_overlay` for the two test overlays."""
    if name.startswith("baltic"):
        import pytest

        from osmose.private_data import baltic_data_available

        if not baltic_data_available():
            pytest.skip("needs the private Baltic data (docs/private-data.md)")
    if name in NAMES:
        return baltic_overlay(name, out_dir)
    from osmose.demo import osmose_demo

    return osmose_demo(name, out_dir)
