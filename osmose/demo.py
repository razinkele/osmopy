"""Demo scenario generation and config version migration."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from osmose.config.aliases import RENAMES_440
from osmose.logging import setup_logging

_log = setup_logging("osmose.demo")


# Migration chain: each entry is (introduced_in_version, {old_prefix: new_prefix})
# Renames are applied sequentially for configs older than each step version.
_MIGRATION_CHAIN: list[tuple[str, dict[str, str]]] = [
    (
        "3.2",
        {
            "population.initialization.biomass": "population.seeding.biomass",
            "population.initialization.abundance": "population.seeding.abundance",
        },
    ),
    (
        "3.3.3",
        {
            "grid.ncolumn": "grid.nlon",
            "grid.nline": "grid.nlat",
        },
    ),
    (
        "4.2.3",
        {
            "simulation.nplankton": "simulation.nresource",
            "plankton.name": "resource.name",
            "plankton.tl": "resource.tl",
            "plankton.size.min": "resource.size.min",
            "plankton.size.max": "resource.size.max",
            "plankton.accessibility2fish": "resource.accessibility2fish",
            "plankton.conversion2tons": "resource.conversion2tons",
            "plankton.file": "resource.file",
        },
    ),
    (
        "4.2.5",
        {
            "mortality.natural.rate": "mortality.additional.rate",
            "mortality.natural.larva.rate": "mortality.additional.larva.rate",
        },
    ),
    # No-op sentinel: marks the v4.3.0 version boundary without renaming any keys.
    (
        "4.3.0",
        {
            "simulation.restart.enabled": "simulation.restart.enabled",
        },
    ),
    ("4.4.0", RENAMES_440),
]


def _version_tuple(v: str) -> tuple[int, ...]:
    """Parse version string to tuple for comparison."""
    if not v:
        return (0,)
    try:
        return tuple(int(x) for x in v.split("."))
    except (ValueError, AttributeError):
        _log.warning("Could not parse version %r; applying all migrations", v)
        return (0,)


def _data_root() -> Path:
    """Root of the bundled demo data.

    Overridable via ``OSMOSE_DATA_DIR`` — required for non-editable installs
    (wheel / Docker) where ``data/`` is NOT a sibling of the installed ``osmose``
    package, so the default ``Path(__file__).parent.parent / "data"`` misses it.
    """
    env = os.environ.get("OSMOSE_DATA_DIR")
    return Path(env) if env else Path(__file__).parent.parent / "data"


def _bundled_data_dir(subdir: str) -> Path | None:
    """Return the bundled data subdir if present, else warn and return None.

    A missing data bundle previously fell through silently to a 5-line stub config
    (non-runnable) — surface it loudly so the cause is obvious.
    """
    d = _data_root() / subdir
    if d.exists():
        return d
    _log.warning(
        "Bundled demo data not found at %s — writing a minimal (non-runnable) stub config. "
        "Demos need the data bundle: use an editable install or set OSMOSE_DATA_DIR.",
        d,
    )
    return None


#: Configs kept as test fixtures but not offered as models: their NetCDF masks store sea as 0
#: (land -99) while the engines count only mask > 0 as sea, so they load with NO sea cells and no
#: cell process (predation, starvation, fishing, adult mortality) ever runs (review 2026-11-07,
#: S2). Fixing the masks only exposes transposed accessibility matrices and collapse after
#: seeding, so they are hidden from the picker instead (2026-11-30). ``osmose_demo`` still
#: generates them, and OSMOSE_TEST_DEMOS=1 lists them (the browser tests use ``minimal``).
TEST_ONLY_DEMOS: tuple[str, ...] = ("eec", "minimal")

#: Models listed to be LOOKED AT (grid, maps, parameters), not run: their data folder is served
#: without the forcing files. The run gate refuses a config whose plankton or background files
#: are not found (``forcing_block_reason`` in ``ui/pages/run_helpers.py``), on the Run page and at
#: every start on the Calibration page, however the config was loaded: a scenario saved from such
#: a model and loaded again has no folder, and the validation then skips its file references.
#: While the folder is known, the validation reports those files as not found as well.
#: ``tests/test_demo_configs_validate.py`` requires both of each: the gate's refusal, and
#: missing-file errors and no other error from the validation.
MAPS_ONLY_DEMOS: tuple[str, ...] = ("baltic_lagoons_fine",)


def list_demos() -> list[str]:
    """List available demo scenarios, the reference example (``eec_full``) first. The Baltic
    models need the private data (osmose/private_data.py) and are left out without it; the
    ``TEST_ONLY_DEMOS`` are listed only with ``OSMOSE_TEST_DEMOS=1``."""
    from osmose import private_data

    names = [
        "eec_full",
        "baltic_2026_11",
        "baltic_spatial",
        "baltic_lagoons",
        "baltic_lagoons_fine",
        "baltic",
        "bay_of_biscay",
        "eec",
        "minimal",
        "benguela",
    ]
    if os.environ.get("OSMOSE_TEST_DEMOS") != "1":
        names = [n for n in names if n not in TEST_ONLY_DEMOS]
    if private_data.baltic_data_available():
        return names
    return [n for n in names if not n.startswith("baltic")]


# Per-model metadata for the UI model picker (title shown in the dropdown; the rest in the
# info modal). Keys MUST match list_demos(). The "engine" field is display text only; the actual
# Java/Python gating runs through osmose.runner.java_engine_block_reason (background-species
# staging support, depletable plankton, benguela forcing, ...).
DEMO_INFO: dict[str, dict[str, str]] = {
    "bay_of_biscay": {
        "title": "Bay of Biscay",
        "region": "NE Atlantic (Bay of Biscay)",
        "species": "8 focal species",
        "resources": "6 LTL/plankton groups",
        "engine": "Java + Python",
        "summary": "A synthetic 8-species demo (anchovy, sardine, hake, …) for short runs and "
        "engine smoke tests; runs on both engines. Not self-sustaining: no fish ever reaches "
        "maturity, so the community dies out once its initial seeding ends (all gone by year "
        "40). Use the full Eastern English Channel for anything longer.",
    },
    "eec": {
        "title": "Eastern English Channel",
        "region": "English Channel (reduced)",
        "species": "6 focal species",
        "resources": "no LTL resources",
        "engine": "Java + Python",
        "summary": "A reduced Eastern English Channel configuration; quick to run.",
    },
    "eec_full": {
        "title": "Eastern English Channel (full) — reference",
        "region": "English Channel",
        "species": "14 focal species",
        "resources": "10 LTL groups (a background group is defined but switched off)",
        "engine": "Java 4.4.1 + Python",
        "summary": "The reference example: the full 14-species EEC, imported from the GhassenH/OSMOSE_EEC "
        "research configuration, and the cross-engine parity benchmark. Over its 70-year run 12 of the 14 "
        "species settle at stable levels; cod and whiting decline steadily toward zero. Runs on "
        "the Python engine and the Java 4.4.1 jar.",
    },
    "baltic": {
        "title": "Baltic Sea",
        "region": "Central/Eastern Baltic",
        "species": "8 focal species",
        "resources": "6 LTL + 2 background groups",
        "engine": "Java 4.4.1 + Python",
        "summary": "Cod, herring, sprat, flounder, perch, pike-perch, smelt, stickleback; uses "
        "background species + LTL forcing. Runs on the Python engine, and on the Java 4.4.1 jar "
        "(background staging).",
    },
    "baltic_2026_11": {
        "title": "Baltic Sea — November 2026 (ICES-calibrated)",
        "region": "Baltic Sea, ICES SD 22–32",
        "species": "9 focal species (cod as western + eastern stocks)",
        "resources": "6 LTL + 2 background groups (grey seal, cormorant)",
        "engine": "Python + C#",
        "summary": "A frozen snapshot of the Baltic model calibrated against ICES 2020–2024 "
        "assessments in November 2026: fleet rates fitted to ICES catch, western cod at ICES F, "
        "flounder lightly fished as ICES has it. All five ICES-assessed stocks persist inside "
        "their biomass envelopes (5/5). The default 50-year run is a 1974–2024 hindcast. The "
        "info button gives the full description, the ICES comparison and the caveats.",
    },
    "baltic_spatial": {
        "title": "Baltic Sea — spatial mixed fleets (HELCOM effort)",
        "region": "Baltic Sea, ICES SD 22–32",
        "species": "9 focal species (cod as western + eastern stocks)",
        "resources": "6 LTL + 2 background groups (grey seal, cormorant)",
        "engine": "Python + C#",
        "summary": "The November 2026 Baltic model with real fleet geography and mixed catches: "
        "three gear fleets (pelagic trawl, demersal trawl, coastal nets) fishing where HELCOM/ICES "
        "VMS effort shows they fish, by quarter, each landing the species its gear catches "
        "together. Compare with the November 2026 model, which fishes every species with its own "
        "fleet over its whole range. The info button gives the full description.",
    },
    "baltic_lagoons": {
        "title": "Baltic Sea with the Curonian Lagoon (experimental)",
        "region": "Baltic Sea, ICES SD 22–32, with the Curonian Lagoon",
        "species": "12 focal species (the 9 Baltic ones + lagoon pikeperch, lagoon perch, bream)",
        "resources": "6 LTL + 3 background groups (grey seal, cormorant, lagoon forage fish)",
        "engine": "Python",
        "summary": "Experimental: the spatial mixed-fleet Baltic model with the Curonian Lagoon "
        "added as one grid cell, three lagoon fish stocks whose older fish move to the coast in "
        "summer, and young smelt held in the lagoon in spring. The lagoon stocks are not yet "
        "fitted, so use it to look at the lagoon's maps and movements, not its numbers. A 71-year "
        "run (1954–2024) on the Python engine. The info button gives the details.",
    },
    "baltic_lagoons_fine": {
        "title": "Southern Baltic coast with its lagoons, 1.8 km grid (maps only)",
        "region": "Southern Baltic, 53.5–56.1 N, 13.6–21.6 E, with the Szczecin, Vistula and Curonian lagoons",
        "species": "15 focal species (the lagoon model's)",
        "resources": "6 LTL + 3 background groups",
        "engine": "Python",
        "summary": "Maps only: a desk build for looking at the grid and the maps, the lagoon model "
        "copied onto a 1.8 km grid of the southern coast. It has not been validated by any run and "
        "cannot be run here: its plankton and predator files are not part of this copy, so the "
        "Run page and the Calibration page refuse to start it.",
    },
    "minimal": {
        "title": "Minimal",
        "region": "Toy configuration",
        "species": "2 focal species",
        "resources": "no LTL resources",
        "engine": "Java + Python",
        "summary": "A 2-species toy configuration for quick tests and smoke runs.",
    },
    "benguela": {
        "title": "Southern Benguela",
        "region": "SE Atlantic upwelling (Benguela)",
        "species": "10 focal species",
        "resources": "4 ROMS plankton groups",
        "engine": "Python",
        "summary": "Southern Benguela upwelling ecosystem (anchovy, sardine, redeye, hakes, "
        "snoek, …) forced by ROMS plankton; unfished. Python engine (or the optional C# engine); "
        "not Java. Uncalibrated example; "
        "the mesopelagic group declines over the 15-yr demo horizon.",
    },
}


def demo_info(name: str) -> dict[str, str] | None:
    """Return the metadata dict for a demo model, or None if unknown."""
    return DEMO_INFO.get(name)


#: Models whose bundled data directory carries a detailed description (``MODEL_INFO.md``).
DEMO_DATA_DIR: dict[str, str] = {
    "bay_of_biscay": "examples",
    "eec": "eec",
    "eec_full": "eec_full",
    "baltic": "baltic",
    "minimal": "minimal",
    "benguela": "benguela",
    "baltic_2026_11": "baltic_2026_11",
    "baltic_spatial": "baltic_spatial",
    "baltic_lagoons": "baltic_lagoons",
    "baltic_lagoons_fine": "baltic_lagoons_fine_maps",
}


def demo_details(name: str) -> str | None:
    """The model's detailed description (Markdown) from its data bundle, or None."""
    sub = DEMO_DATA_DIR.get(name)
    if sub is None:
        return None
    path = _data_root() / sub / "MODEL_INFO.md"
    return path.read_text(encoding="utf-8") if path.exists() else None


def osmose_demo(scenario: str, output_dir: Path) -> dict:
    """Generate a demo OSMOSE configuration.

    Args:
        scenario: Demo name (e.g., "bay_of_biscay", "eec", "minimal").
        output_dir: Directory to write demo files.

    Returns:
        Dict with keys: config_file, output_dir.
    """
    output_dir = Path(output_dir)

    generators = {
        "baltic": _generate_baltic,
        "baltic_2026_11": _generate_baltic_2026_11,
        "baltic_spatial": _generate_baltic_spatial,
        "baltic_lagoons": _generate_baltic_lagoons,
        "baltic_lagoons_fine": lambda out: _generate_baltic(out, subdir="baltic_lagoons_fine_maps"),
        "bay_of_biscay": _generate_bay_of_biscay,
        "eec": _generate_eec,
        "eec_full": _generate_eec_full,
        "minimal": _generate_minimal,
        "benguela": _generate_benguela,
    }
    gen = generators.get(scenario)
    if gen is None:
        raise ValueError(f"Unknown scenario: {scenario}. Available: {list_demos()}")
    return gen(output_dir)


def _generate_baltic(output_dir: Path, subdir: str = "baltic") -> dict:
    """Generate Baltic Sea multi-species demo configuration (``subdir``: the data bundle)."""
    data_dir = _bundled_data_dir(subdir)
    config_dir = output_dir / "config"
    sim_output = output_dir / "output"
    sim_output.mkdir(parents=True, exist_ok=True)

    if data_dir is not None:
        shutil.copytree(data_dir, config_dir, dirs_exist_ok=True)
    else:
        config_dir.mkdir(parents=True, exist_ok=True)
        master = config_dir / "baltic_all-parameters.csv"
        master.write_text(
            "simulation.time.ndtperyear ; 24\n"
            # Baltic is dynamically stable only over a ~15-yr horizon; past ~yr30 the config
            # collapses to herring+sprat on BOTH engines (calibration limit, not an engine bug).
            "simulation.time.nyear ; 15\n"
            "simulation.nspecies ; 8\n"
            "simulation.nresource ; 6\n"
            "simulation.ncpu ; 1\n"
        )

    config_file = config_dir / "baltic_all-parameters.csv"
    return {"config_file": config_file, "output_dir": sim_output}


def _generate_baltic_spatial(output_dir: Path) -> dict:
    """The Baltic with HELCOM fleet geography and mixed gear fleets (data/baltic_spatial)."""
    return _generate_baltic(output_dir, subdir="baltic_spatial")


def _generate_baltic_lagoons(output_dir: Path) -> dict:
    """The spatial Baltic with the Curonian Lagoon, experimental (data/baltic_lagoons)."""
    return _generate_baltic(output_dir, subdir="baltic_lagoons")


def _generate_baltic_2026_11(output_dir: Path) -> dict:
    """The frozen November 2026 ICES-calibrated Baltic model (data/baltic_2026_11)."""
    return _generate_baltic(output_dir, subdir="baltic_2026_11")


def _generate_bay_of_biscay(output_dir: Path) -> dict:
    """Generate Bay of Biscay 8-species demo."""
    # Copy from bundled examples if available
    examples_dir = _bundled_data_dir("examples")
    config_dir = output_dir / "config"
    sim_output = output_dir / "output"
    sim_output.mkdir(parents=True, exist_ok=True)

    if examples_dir is not None:
        shutil.copytree(examples_dir, config_dir, dirs_exist_ok=True)
    else:
        # Generate minimal config
        config_dir.mkdir(parents=True, exist_ok=True)
        master = config_dir / "osm_all-parameters.csv"
        master.write_text(
            "simulation.time.ndtperyear ; 24\n"
            "simulation.time.nyear ; 50\n"
            "simulation.nspecies ; 8\n"
            "simulation.nschool ; 20\n"
            "simulation.ncpu ; 1\n"
        )

    config_file = config_dir / "osm_all-parameters.csv"
    return {"config_file": config_file, "output_dir": sim_output}


def _generate_eec(output_dir: Path) -> dict:
    """Generate Eastern English Channel 6-species demo."""
    data_dir = _bundled_data_dir("eec")
    config_dir = output_dir / "config"
    sim_output = output_dir / "output"
    sim_output.mkdir(parents=True, exist_ok=True)

    if data_dir is not None:
        shutil.copytree(data_dir, config_dir, dirs_exist_ok=True)
    else:
        config_dir.mkdir(parents=True, exist_ok=True)
        master = config_dir / "osm_all-parameters.csv"
        master.write_text(
            "simulation.time.ndtperyear ; 24\n"
            "simulation.time.nyear ; 30\n"
            "simulation.nspecies ; 6\n"
            "simulation.nschool ; 20\n"
            "simulation.ncpu ; 1\n"
        )

    config_file = config_dir / "osm_all-parameters.csv"
    return {"config_file": config_file, "output_dir": sim_output}


def _generate_eec_full(output_dir: Path) -> dict:
    """Generate full EEC 14-species + 10 LTL research configuration.

    Based on GhassenH/OSMOSE_EEC — a calibrated Eastern English Channel model
    with 14 focal species, 10 plankton/benthos resource groups, 42 movement maps,
    and NetCDF LTL forcing.
    """
    data_dir = _bundled_data_dir("eec_full")
    config_dir = output_dir / "config"
    sim_output = output_dir / "output"
    sim_output.mkdir(parents=True, exist_ok=True)

    if data_dir is not None:
        shutil.copytree(data_dir, config_dir, dirs_exist_ok=True)
    else:
        config_dir.mkdir(parents=True, exist_ok=True)
        master = config_dir / "eec_all-parameters.csv"
        master.write_text(
            "simulation.time.ndtperyear ; 24\n"
            "simulation.time.nyear ; 70\n"
            "simulation.nspecies ; 14\n"
            "simulation.nresource ; 10\n"
            "simulation.ncpu ; 1\n"
        )

    config_file = config_dir / "eec_all-parameters.csv"
    return {"config_file": config_file, "output_dir": sim_output}


def _generate_minimal(output_dir: Path) -> dict:
    """Generate minimal 2-species demo for testing and tutorials."""
    data_dir = _bundled_data_dir("minimal")
    config_dir = output_dir / "config"
    sim_output = output_dir / "output"
    sim_output.mkdir(parents=True, exist_ok=True)

    if data_dir is not None:
        shutil.copytree(data_dir, config_dir, dirs_exist_ok=True)
    else:
        config_dir.mkdir(parents=True, exist_ok=True)
        master = config_dir / "osm_all-parameters.csv"
        master.write_text(
            "simulation.time.ndtperyear ; 12\n"
            "simulation.time.nyear ; 10\n"
            "simulation.nspecies ; 2\n"
            "simulation.nschool ; 10\n"
            "simulation.ncpu ; 1\n"
        )

    config_file = config_dir / "osm_all-parameters.csv"
    return {"config_file": config_file, "output_dir": sim_output}


def _generate_benguela(output_dir: Path) -> dict:
    """Generate the Southern Benguela demo (Python-engine, unfished)."""
    data_dir = _bundled_data_dir("benguela")
    config_dir = output_dir / "config"
    sim_output = output_dir / "output"
    sim_output.mkdir(parents=True, exist_ok=True)
    if data_dir is not None:
        shutil.copytree(data_dir, config_dir, dirs_exist_ok=True)
    else:
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "benguela_all-parameters.csv").write_text(
            "simulation.time.ndtperyear ; 24\n"
            "simulation.nspecies ; 10\n"
            "simulation.nresource ; 4\n"
            "simulation.ncpu ; 1\n"
        )
    return {"config_file": config_dir / "benguela_all-parameters.csv", "output_dir": sim_output}


def migrate_config(
    config: dict[str, str],
    target_version: str = "4.3.3",
) -> dict[str, str]:
    """Migrate config parameter names to a target OSMOSE version.

    Applies key renames sequentially from the config's current version
    through to target_version, following the Java engine's Releases.java chain.

    Note: migration chain currently covers up to v4.3.0; versions above have
    no key renames.
    """
    current = config.get("osmose.version", "")
    if current == target_version:
        return dict(config)

    current_tuple = _version_tuple(current)
    target_tuple = _version_tuple(target_version)

    result = dict(config)

    for step_version, renames in _MIGRATION_CHAIN:
        step_tuple = _version_tuple(step_version)
        if current and current_tuple >= step_tuple:
            continue
        if step_tuple > target_tuple:
            break
        for old_prefix, new_prefix in renames.items():
            if old_prefix == new_prefix:
                continue
            keys_to_rename = [
                k for k in result if k == old_prefix or k.startswith(old_prefix + ".")
            ]
            for key in keys_to_rename:
                new_key = new_prefix + key[len(old_prefix) :]
                if new_key in result and new_key != key:
                    # Java updateKey: target already defined -> keep it, drop the old key.
                    result.pop(key)
                else:
                    result[new_key] = result.pop(key)

    result["osmose.version"] = target_version
    return result
