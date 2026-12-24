"""Stateless helpers of the Run page: overrides, run-config checks, data-file copying."""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from osmose.engine_capabilities import (
    describe_engine,
    is_java,
)
from osmose.java_staging import (  # noqa: F401  (re-exported: existing importers use ui.pages.run)
    _inject_random_movement_ncell,
    stage_config_for_java,
    write_temp_config,
)
from osmose.logging import setup_logging
from osmose.runner import java_engine_block_reason

_log = setup_logging("osmose.run")


def _species_choices(config: dict[str, str]) -> dict[str, str]:
    """Live-movement species dropdown choices from a flat config dict (focal species)."""
    choices = {"__all__": "All species"}
    try:
        n = int(float(config.get("simulation.nspecies", 0) or 0))
    except (ValueError, TypeError):
        n = 0
    for i in range(n):
        name = config.get(f"species.name.sp{i}")
        if name:
            choices[name] = name
    return choices


def parse_overrides(text: str) -> dict[str, str]:
    """Parse a text area of key=value lines into a dict."""
    result = {}
    for line in text.strip().splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        result[key.strip()] = value.strip()
    return result


def effective_run_config(config: dict[str, str], overrides_text: str) -> dict[str, str]:
    """The config an in-process run uses: the loaded one with the run panel's overrides applied.

    One function for the gate and for the run, so the gate cannot check a different config from
    the one that runs.

    Override keys are lowercased, as the config reader lowercases every key it reads: the
    Python and C# engines look keys up in that form, so an override typed the way config files
    spell them (``species.lInf.sp0``) would otherwise sit beside the loaded key under another
    spelling and change nothing. The Java engine is case-sensitive and takes its overrides as
    typed; it does not come through here."""
    effective = dict(config or {})
    effective.update(
        {key.lower(): value for key, value in parse_overrides(overrides_text or "").items()}
    )
    return effective


RESTART_MODES = {
    "off": "Don't use it",
    "resume": "Resume: continue after the file's step",
    "init": "Initial population: start at step 0",
}


def restart_run_keys(mode: str, upload: list[dict] | None, work_dir: Path) -> dict[str, str]:
    """The config keys that make an in-process run start from an uploaded restart file.

    ``resume`` is Java's ``simulation.restart.file`` (the run continues after the file's
    ``step``), ``init`` its ``population.initialization.file`` (the same file read as the
    population at step 0). The other key is blanked: Java and both engines give the restart
    file precedence, so a ``simulation.restart.file`` left in the loaded config would silently
    win over an upload meant as the initial population. The upload is copied into the run's
    own directory, so the path the engine reads is absolute and outside the config tree."""
    if mode not in ("resume", "init") or not upload:
        return {}
    dst = Path(work_dir) / "restart_input.nc"
    shutil.copyfile(upload[0]["datapath"], dst)
    resume, init = "simulation.restart.file", "population.initialization.file"
    chosen, other = (resume, init) if mode == "resume" else (init, resume)
    return {chosen: str(dst), other: ""}


def csharp_block_reason(config: dict[str, str], overrides_text: str) -> str | None:
    """Why the C# engine cannot run ``config`` WITH the run panel's overrides applied, or None.

    The overrides are part of what runs: one of them can turn on a feature the engine does not
    implement, and checking the loaded config alone would let that run start and then fail."""
    cap = describe_engine("csharp", effective_run_config(config, overrides_text))
    if cap.can_run:
        return None
    return cap.block_reason or "The C# engine cannot run this configuration."


def start_year_block_reason(config: dict[str, str], overrides_text: str) -> str | None:
    """Why a run would write no output at all because of ``output.start.year``, or None.

    Every engine (Java too) collects and writes outputs only from that year on, so a run that
    ends at or before it finishes without a single record. The UI refuses to start it and says
    so (owner decision, 2026-11-25); the engines themselves only warn."""
    eff = effective_run_config(config, overrides_text)
    try:
        start = int(float(eff.get("output.start.year", "0") or 0))
        years = int(float(eff.get("simulation.time.nyear", "0") or 0))
    except ValueError:
        return None
    if start > 0 and years <= start:
        return (
            f"This run would write no output: output.start.year is {start}, and outputs are "
            f"recorded only from that year on, but the run lasts {years} years. Run more than "
            f"{start} years, or lower output.start.year (e.g. add the override "
            f"'output.start.year=0')."
        )
    return None


_ENGINE_BLOCKED = "--- RUN BLOCKED (engine not supported) ---"


@dataclass(frozen=True)
class RunBlock:
    """A run the Run page refuses to start: the console heading, the status line, the reason."""

    heading: str
    status: str
    reason: str


def forcing_files(config: dict[str, str]) -> list[tuple[str, str]]:
    """The biomass forcing files the Python engine opens for this config, as (key, file name).

    The engine's own rules, repeated here because it has no function that lists them (the C#
    engine is built from the same state; Java has rules of its own, one file per resource and a
    name read as a pattern, so for a Java run this list is the stricter one in places):

    - plankton: none unless ``simulation.nresource`` is above 0; then ONE file.
      ``ltl.netcdf.file`` in the legacy ``ltl.*`` form, else the first that a resource species
      names, in species order (``ResourceState`` in ``osmose/engine/resources.py``). A file
      that a later resource names is never opened. The legacy form alone has a fallback: a
      resource with ``ltl.biomass.total`` runs on that when the file is not loaded, so the
      file is not listed when each of the ``simulation.nresource`` resources has one.
    - background species: one file each, unless ``species.biomass.total`` gives the species a
      uniform biomass (``BackgroundState`` in ``osmose/engine/background.py``).

    A key is read as the engine reads it: any value that is not empty is the name."""

    def named(key: str) -> str:
        return str(config.get(key, "") or "").strip()

    def resource_count() -> int:
        try:
            return int(str(config.get("simulation.nresource", "0")).strip())
        except ValueError:
            return 0  # the engine stops on such a value by itself

    def species_of(kind: str) -> list[int]:
        found = []
        for key, value in config.items():
            match = re.fullmatch(r"species\.type\.sp(\d+)", key)
            if match and str(value).strip().lower() == kind:
                found.append(int(match.group(1)))
        return sorted(found)

    files: list[tuple[str, str]] = []
    if resource_count() > 0:
        if any(key.startswith("ltl.name.rsc") for key in config):
            covered = all(named(f"ltl.biomass.total.rsc{i}") for i in range(resource_count()))
            plankton = [] if covered else ["ltl.netcdf.file"]
        else:
            plankton = [
                key
                for i in species_of("resource")
                for key in (f"species.file.sp{i}", f"species.biomass.file.sp{i}")
            ]
        first = next((key for key in plankton if named(key)), None)
        if first:
            files.append((first, named(first)))
    for i in species_of("background"):
        key = f"species.file.sp{i}"
        if f"species.biomass.total.sp{i}" not in config and named(key):
            files.append((key, named(key)))
    return files


def forcing_block_reason(config: dict[str, str], source_dir: Path | None = None) -> str | None:
    """Why this config cannot have its biomass forcing, or None.

    A plankton or background file that the config names (``forcing_files``) and that is not
    found where the engine looks for it: the folder the run uses, then by name in the working
    directory and the data folders (``resolve_data_path``). The folder is the page's own
    (``source_dir``) when it knows one, else the one the config carries, as in ``handle_run``.

    Judged from the config and the files, not from where the config came from. A scenario
    stores only the config, so after loading one the page knows no folder and the validation
    skips every file reference (``summarize_config_validation``); and a model that is served
    without its forcing files to be looked at, not run (``osmose.demo.MAPS_ONLY_DEMOS``), must
    not start by that way either."""
    from osmose.engine.path_resolution import resolve_data_path

    config_dir = str(source_dir) if source_dir else config.get("_osmose.config.dir", "")
    missing = [
        f"{key} = {name}"
        for key, name in forcing_files(config)
        if resolve_data_path(name, config_dir=config_dir) is None
    ]
    if not missing:
        return None
    return (
        "A run needs the plankton and background biomass files that the configuration names, "
        f"and {'this one was' if len(missing) == 1 else 'these were'} not found: "
        f"{'; '.join(missing)}. A model listed as maps only is served without them and cannot "
        "be run here."
    )


def run_block(
    config: dict[str, str],
    engine_mode: str,
    overrides_text: str,
    jar_path: str | Path,
    *,
    source_dir: Path | None = None,
) -> RunBlock | None:
    """Why the Run page must not start this run, or None.

    Checked in order: a run that would write no output (every engine); a run whose plankton or
    background biomass files are not found (every engine; ``source_dir`` is the folder the page
    runs from, if it knows one); a config the selected Java jar cannot run (background species
    crash it at year 0); a config the C# engine refuses or cannot run here. ``overrides_text``
    is the in-process engines' override box, which the start-year, forcing and C# checks apply
    before judging (Java's overrides are applied by its own staging)."""
    reason = start_year_block_reason(config, overrides_text)
    if reason:
        return RunBlock(
            "--- RUN BLOCKED (no output would be written) ---",
            "Run blocked: output.start.year is beyond the run",
            reason,
        )
    reason = forcing_block_reason(effective_run_config(config, overrides_text), source_dir)
    if reason:
        return RunBlock(
            "--- RUN BLOCKED (forcing files not found) ---",
            "Run blocked: forcing files not found",
            reason,
        )
    if is_java(engine_mode):
        from osmose.config.aliases import target_version_for_jar

        reason = java_engine_block_reason(config, target_version_for_jar(Path(jar_path)))
        if reason:
            return RunBlock(
                _ENGINE_BLOCKED, "Java engine not supported for this configuration", reason
            )
    elif engine_mode == "csharp":
        reason = csharp_block_reason(config, overrides_text)
        if reason:
            return RunBlock(
                _ENGINE_BLOCKED, "C# engine not supported for this configuration", reason
            )
    return None


def validation_log(errors: list[str], warnings: list[str]) -> tuple[list[str], str | None]:
    """The run console's lines after config validation, and the status line when it blocks.

    Errors block the run (status "Validation failed: N error(s)") and list the warnings after
    them; warnings alone let it continue; with neither, the console starts empty."""
    if errors:
        lines = ["--- VALIDATION ERRORS (run blocked) ---", *errors]
        if warnings:
            lines += ["--- WARNINGS ---", *warnings]
        return lines, f"Validation failed: {len(errors)} error(s)"
    if warnings:
        return ["--- WARNINGS (continuing anyway) ---", *warnings], None
    return [], None


def copy_data_files(config: dict[str, str], source_dir: Path, dest_dir: Path) -> list[str]:
    """Copy ancillary data files referenced in config from source_dir to dest_dir.

    Returns list of file paths that were missing or failed to copy.
    """
    skipped: list[str] = []
    source_resolved = source_dir.resolve()
    dest_resolved = dest_dir.resolve()
    for key, value in config.items():
        if key.startswith("osmose.configuration."):
            continue
        if "/" not in value and not value.endswith(
            (".csv", ".nc", ".txt", ".dat", ".json", ".properties")
        ):
            continue
        src = (source_dir / value).resolve()
        if not src.is_relative_to(source_resolved):
            _log.warning("Skipping path traversal in config key %s: %s", key, value)
            skipped.append(value)
            continue
        if not src.exists():
            _log.warning("Referenced data file not found: %s (key: %s)", src, key)
            skipped.append(value)
            continue
        dst = (dest_dir / value).resolve()
        if not dst.is_relative_to(dest_resolved):
            _log.warning("Skipping path traversal in dest for key %s: %s", key, value)
            skipped.append(value)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            if src.is_file():
                shutil.copy2(src, dst)
        except OSError as exc:
            _log.error("Failed to copy %s -> %s: %s", src, dst, exc)
            skipped.append(value)
    return skipped
