"""Resource species (LTL) for the OSMOSE Python engine.

Resources are plankton/detritus that serve as prey. Their biomass comes
from external forcing (NetCDF or uniform) and regenerates each timestep.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from osmose.engine.grid import Grid
from osmose.engine.path_resolution import resolve_data_path
from osmose.engine.physical_data import PhysicalData
from osmose.engine.processes.oxygen_function import f_o2_hill


def logistic_regrow(
    biomass: NDArray[np.float64],
    k: NDArray[np.float64],
    rate: float,
    floor: float,
) -> NDArray[np.float64]:
    """Per-cell logistic regrowth of a depletable resource toward carrying capacity K.

    B = min(K, max(B_carried, floor*K));  B_new = min(K, B + rate*B*(1 - B/K));  K<=0 -> 0.
    The floor seeds recovery so a fully-grazed cell (B_carried=0) is not a permanent dead
    zone; the min(.,K) caps at carrying capacity; K<=0 cells (land / off-season) stay empty.

    The step starts from K at most (#337). A resource is carried ABOVE its capacity whenever
    the capacity fell since the last step, and the logistic step from above K has no lower
    bound: once rate*(B/K - 1) exceeded 1 the result was negative, which the predation kernels
    read as "no resource in this cell". Starting from K gives exactly K, so the result is
    always within [0, K]; at or below K nothing changes, bit for bit.
    ``StepPreparation.Regrow`` in the C# engine is this function and must change with it.
    """
    k = np.asarray(k, dtype=np.float64)
    b = np.minimum(np.maximum(np.asarray(biomass, dtype=np.float64), floor * k), k)
    with np.errstate(divide="ignore", invalid="ignore"):
        grown = b + rate * b * (1.0 - b / k)
    grown = np.minimum(grown, k)
    return np.where(k > 0.0, grown, 0.0)


@dataclass
class ResourceSpeciesInfo:
    """Metadata for one resource species."""

    name: str
    size_min: float  # cm
    size_max: float  # cm
    trophic_level: float
    accessibility: float  # fraction available per timestep [0, 0.99]
    multiplier: float = 1.0  # biomass scaling multiplier
    offset: float = 0.0  # biomass offset (for uniform distribution)
    accessibility_ts: NDArray[np.float64] | None = None  # time-varying accessibility
    regrowth_rate: float = 1.0  # per-step logistic regrowth rate (used only when depletable)
    # The NetCDF variable holding the forcing (species.biomass.varname.sp#, OSMOSE 4.4.1's
    # ResourceForcing); empty means the variable is named after the resource.
    var_name: str = ""

    @property
    def forcing_var(self) -> str:
        return self.var_name or self.name

    def __post_init__(self) -> None:
        if self.size_min >= self.size_max:
            raise ValueError(f"size_min ({self.size_min}) must be < size_max ({self.size_max})")
        if not (0.0 <= self.accessibility <= 0.99):
            raise ValueError(f"accessibility must be in [0, 0.99], got {self.accessibility}")
        if self.trophic_level <= 0:
            raise ValueError(f"trophic_level must be > 0, got {self.trophic_level}")


def depletable_enabled(config: dict[str, str]) -> bool:
    """Whether LTL resources are depletable (``ltl.depletable.enabled``). The one predicate the
    engine and the C# engine's capability check share (``osmose/engine_cs/capabilities.py``)."""
    return str(config.get("ltl.depletable.enabled", "false")).lower() == "true"


def oxygen_benthos_enabled(config: dict[str, str]) -> bool:
    """Whether the bottom-oxygen -> benthos carrying-capacity coupling is switched on
    (``ltl.oxygen.benthos.enabled``). It also needs a loaded oxygen forcing to act."""
    return str(config.get("ltl.oxygen.benthos.enabled", "false")).lower() == "true"


class ResourceState:
    """Container for LTL resource biomass per grid cell.

    Loads biomass from NetCDF forcing or distributes a uniform total.
    Biomass resets from forcing each timestep (resources regenerate).
    """

    def __init__(
        self,
        config: dict[str, str],
        grid: Grid,
        oxygen: PhysicalData | None = None,
    ) -> None:
        self.config = config
        self.grid = grid
        self.n_resources = int(config.get("simulation.nresource", "0"))
        self.depletable = depletable_enabled(config)
        self.depletable_floor = float(config.get("ltl.depletable.floor", "0.05"))
        self._regrowth_default = float(config.get("ltl.regrowth.rate.default", "1.0"))
        self.species: list[ResourceSpeciesInfo] = []
        # Per-cell biomass: shape (n_resources, n_cells) where n_cells = ny * nx
        self.biomass: NDArray[np.float64] = np.zeros(
            (max(1, self.n_resources), grid.ny * grid.nx), dtype=np.float64
        )
        self._forcing_data: xr.Dataset | None = None
        self._n_forcing_steps: int = 0
        # Time mapping of the forcing file (_set_time_mapping): one year unless the declared
        # steps per year say the file holds several.
        self._declared_nsteps_year: int | None = None
        self._records_per_year: int = 0
        self._multi_year: bool = False
        self._forcing_var_names: list[str] = []
        self._varname_keys: list[str] = []
        self._uniform_biomass: NDArray[np.float64] = np.zeros(
            max(1, self.n_resources), dtype=np.float64
        )

        # O2 -> benthos K coupling (spec Phase 2a, C2a). Double-gated: the config flag AND a
        # loaded `oxygen` forcing must both be present, and only the resource NAMED by
        # `ltl.oxygen.benthos.rsc` is affected (name, not sp-index, so reindexing can't
        # silently retarget it). `oxygen` is None by default so every pre-existing caller/test
        # is unaffected.
        self._oxygen = oxygen
        self._oxygen_enabled = oxygen_benthos_enabled(config)
        self._oxygen_c50 = float(config.get("ltl.oxygen.benthos.c50", "60.0"))
        self._oxygen_n = float(config.get("ltl.oxygen.benthos.n", "3.0"))
        self._oxygen_rsc_name = config.get("ltl.oxygen.benthos.rsc", "Benthos")
        self.oxygen_factor_last: NDArray[np.float64] | None = None

        if self.n_resources > 0:
            self._load_config()
            self._check_log_share()

    def _check_log_share(self) -> None:
        """The log form of a predator's share (simulation.resources.computePercent.legacy =
        false) takes log(size_min). With size_min <= 0 the share is 0 for every predator, and
        Java never feeds on the resource, silently. Refused here instead."""
        from osmose.engine.processes.resource_percent import log_form_requested

        if not log_form_requested(self.config):
            return
        bad = [rs.name for rs in self.species if not rs.size_min > 0]
        if bad:
            raise ValueError(
                "simulation.resources.computepercent.legacy = false takes the share of a resource "
                f"in log size, which needs a smallest size above 0; not so for: {', '.join(bad)}"
            )

    def _load_config(self) -> None:
        """Parse resource species metadata and load forcing data."""
        cfg = self.config

        # Try the legacy ltl.*.rsc{i} pattern first
        has_ltl_keys = any(k.startswith("ltl.name.rsc") for k in cfg)

        if has_ltl_keys:
            self._load_config_ltl()
        else:
            # Fallback: species.type.sp{N} = resource pattern (EEC-style)
            self._load_config_species_type()

    def _load_config_ltl(self) -> None:
        """Load resource config from legacy ltl.*.rsc{i} keys."""
        cfg = self.config

        for i in range(self.n_resources):
            name = cfg.get(f"ltl.name.rsc{i}", f"Resource{i}")
            raw_access = float(cfg.get(f"ltl.accessibility2fish.rsc{i}", "0.01"))
            self.species.append(
                ResourceSpeciesInfo(
                    name=name,
                    size_min=float(cfg.get(f"ltl.size.min.rsc{i}", "0.001")),
                    size_max=float(cfg.get(f"ltl.size.max.rsc{i}", "0.01")),
                    trophic_level=float(cfg.get(f"ltl.tl.rsc{i}", "1.0")),
                    accessibility=min(raw_access, 0.99),  # Cap at 0.99
                    regrowth_rate=float(
                        cfg.get(f"ltl.regrowth.rate.rsc{i}", str(self._regrowth_default))
                    ),
                )
            )
            self._forcing_var_names.append(name)

        # Load NetCDF forcing (the declared steps per year decide whether it holds several years)
        self._declared_nsteps_year = self._declared_steps_per_year([])
        self._load_netcdf(cfg.get("ltl.netcdf.file", ""))

        # Check for uniform biomass fallback
        for i in range(self.n_resources):
            total = cfg.get(f"ltl.biomass.total.rsc{i}", "")
            if total:
                n_ocean = self.grid.n_ocean_cells
                self._uniform_biomass[i] = float(total) / max(1, n_ocean)

    def _load_config_species_type(self) -> None:
        """Load resource config from species.type.sp{N} = resource keys (EEC-style)."""
        cfg = self.config

        # Discover resource species file indices
        resource_indices: list[int] = []
        for key, val in cfg.items():
            if key.startswith("species.type.sp") and val.strip().lower() == "resource":
                fi = int(key.rsplit("sp", 1)[1])
                resource_indices.append(fi)
        resource_indices.sort()

        if not resource_indices:
            return

        # Override n_resources if discovery found more/fewer
        self.n_resources = len(resource_indices)
        self.biomass = np.zeros((self.n_resources, self.grid.ny * self.grid.nx), dtype=np.float64)
        self._uniform_biomass = np.zeros(self.n_resources, dtype=np.float64)

        nc_file = ""
        for i, fi in enumerate(resource_indices):
            name = cfg.get(f"species.name.sp{fi}", f"Resource{i}")
            raw_access = float(cfg.get(f"species.accessibility2fish.sp{fi}", "0.01"))
            # Cap accessibility at 0.99 (Fix 1.6)
            capped_access = min(raw_access, 0.99)
            multiplier = float(cfg.get(f"species.multiplier.sp{fi}", "1.0"))
            offset = float(cfg.get(f"species.offset.sp{fi}", "0.0"))

            # Time-varying accessibility (Fix 1.5)
            access_ts: NDArray[np.float64] | None = None
            access_file = cfg.get(f"species.accessibility2fish.file.sp{fi}", "")
            if access_file:
                access_path = self._resolve_data_file(access_file)
                if access_path is not None:
                    import pandas as _pd

                    df = _pd.read_csv(access_path, sep=";")
                    # Cap all values at 0.99
                    access_ts = np.minimum(df.iloc[:, -1].values.astype(np.float64), 0.99)

            self.species.append(
                ResourceSpeciesInfo(
                    name=name,
                    size_min=float(cfg.get(f"species.size.min.sp{fi}", "0.001")),
                    size_max=float(cfg.get(f"species.size.max.sp{fi}", "0.01")),
                    trophic_level=float(cfg.get(f"species.trophic.level.sp{fi}", "1.0")),
                    accessibility=capped_access,
                    multiplier=multiplier,
                    offset=offset,
                    accessibility_ts=access_ts,
                    regrowth_rate=float(
                        cfg.get(f"species.regrowth.rate.sp{fi}", str(self._regrowth_default))
                    ),
                    var_name=cfg.get(f"species.biomass.varname.sp{fi}", ""),
                )
            )
            self._forcing_var_names.append(self.species[-1].forcing_var)
            self._varname_keys.append(f"species.biomass.varname.sp{fi}")

            # Per-species NetCDF file (EEC: all point to the same file)
            # 4.4.1 renamed the key to species.biomass.file.spN (ResourceForcing.java); accept both.
            if not nc_file:
                nc_file = cfg.get(f"species.file.sp{fi}", "") or cfg.get(
                    f"species.biomass.file.sp{fi}", ""
                )

        # Temporal resolution from config: the global key, else the resources' own keys when they
        # agree (the 4.4 form, species.biomass.nsteps.year.spN). It decides whether a longer file
        # holds several years (_set_time_mapping); the file's frame count is set on loading.
        self._n_forcing_steps = int(
            cfg.get("species.biomass.nsteps.year", str(self._n_forcing_steps))
        )
        self._declared_nsteps_year = self._declared_steps_per_year(resource_indices)

        # Load NetCDF forcing
        self._load_netcdf(nc_file)
        # A variable named by species.biomass.varname must be in the file: Java fails on it
        # too, and silently falling back to a uniform biomass would hide the typo.
        if self._forcing_data is not None:
            for rs, key in zip(self.species, self._varname_keys, strict=True):
                if rs.var_name and rs.var_name not in self._forcing_data:
                    raise ValueError(
                        f"{key} = {rs.var_name!r} is not a variable of the forcing file "
                        f"(variables: {', '.join(map(str, self._forcing_data.data_vars))})"
                    )

    def _declared_steps_per_year(self, resource_indices: list[int]) -> int | None:
        """The declared ``species.biomass.nsteps.year``: the global key, else the resources' own
        ``.spN`` keys (``resource_indices``) when they agree; ``None`` when nothing usable is
        declared, and the file is then one year at its own resolution, as before. Both loaders
        (``ltl.*`` and ``species.type``) resolve it, so they read a longer file alike."""
        cfg = self.config
        declared = cfg.get("species.biomass.nsteps.year", "").strip()
        if not declared:
            own = {
                cfg[f"species.biomass.nsteps.year.sp{fi}"].strip()
                for fi in resource_indices
                if cfg.get(f"species.biomass.nsteps.year.sp{fi}", "").strip()
            }
            if len(own) == 1:
                declared = own.pop()
            elif len(own) > 1:
                warnings.warn(
                    "the resources declare different species.biomass.nsteps.year.spN "
                    f"({', '.join(sorted(own))}) for one forcing file: each file is read as one "
                    "year at its own resolution.",
                    UserWarning,
                    stacklevel=4,
                )
        if not declared:
            return None
        value = int(declared)
        if value <= 0:
            warnings.warn(
                f"species.biomass.nsteps.year = {declared} is not a positive number of steps: it "
                "is not used, and the resource forcing is read as one year at its own resolution.",
                UserWarning,
                stacklevel=4,
            )
            return None
        return value

    def _resolve_data_file(self, file_key: str) -> Path | None:
        """Resolve a data file path against multiple search directories."""
        config_dir = self.config.get("_osmose.config.dir", "")
        return resolve_data_path(file_key, config_dir=config_dir)

    def _load_netcdf(self, nc_file: str) -> None:
        """Load a NetCDF forcing file, trying multiple search paths."""
        if not nc_file:
            return
        from osmose.engine._netcdf import open_dataset_safe

        config_dir = self.config.get("_osmose.config.dir", "")
        path = resolve_data_path(nc_file, config_dir=config_dir)
        if path is not None:
            self._forcing_data = open_dataset_safe(path)
            first_var = next(iter(self._forcing_data.data_vars))
            self._n_forcing_steps = self._forcing_data[first_var].shape[0]
            self._set_time_mapping(path)

    def _set_time_mapping(self, path: object) -> None:
        """Whether the loaded file holds one year or several.

        The declared ``species.biomass.nsteps.year`` decides, as Java's ``ForcingFile`` lets it: a
        file of k x declared frames (k >= 2, declared dividing ndtperyear) is k years, read by year.
        A file of the declared count, or any file when nothing is declared, is one year at the
        file's own resolution, as before. A count that disagrees otherwise is read as before and
        warns that the declared value is not used. A multi-year file shorter than the run starts
        again from its first year (as Java does) and warns once.
        """
        n_dt = int(self.config.get("simulation.time.ndtperyear", "24"))
        n, declared = self._n_forcing_steps, self._declared_nsteps_year
        self._records_per_year = n
        self._multi_year = False
        if declared is None or n == declared:
            return
        if n > declared and n % declared == 0 and n_dt % declared == 0:
            self._records_per_year = declared
            self._multi_year = True
            k = n // declared
            n_year = int(self.config.get("simulation.time.nyear", "0") or 0)
            if 1 < k < n_year:
                warnings.warn(
                    f"Resource forcing {path} holds {k} years of frames for a {n_year}-year run: "
                    f"from year {k + 1} on it is read again from its first year (as Java does).",
                    UserWarning,
                    stacklevel=4,
                )
            return
        if n > declared and n % declared == 0:  # whole years, but at a step ndt cannot follow
            why = (
                f"{n} frames are {n // declared} years of {declared} steps, but {declared} does "
                f"not divide simulation.time.ndtperyear={n_dt}"
            )
        else:
            why = f"{n} frames (neither {declared} nor a multiple of it)"
        warnings.warn(
            f"species.biomass.nsteps.year = {declared}, but the resource forcing {path} has "
            f"{why}: it is read as one year of {n} steps, as before, and the declared value is "
            "not used.",
            UserWarning,
            stacklevel=4,
        )

    def forcing_index(self, step: int) -> int:
        """The forcing frame read at simulation ``step`` (also used by the C# bundle builder).

        Several years (``_set_time_mapping``): Java's rule, ``(step / (ndt / nsteps.year)) %
        frames``. One year: the frame of the step within the year at the file's resolution.
        """
        n_dt = int(self.config.get("simulation.time.ndtperyear", "24"))
        n = self._n_forcing_steps
        if self._multi_year:
            return (step // (n_dt // self._records_per_year)) % n
        return min(int((step % n_dt) * n / n_dt), n - 1)

    def update(self, step: int) -> None:
        """Set resource biomass for the given simulation timestep toward its carrying capacity K.

        Non-depletable (default): biomass is reset to K = forcing x multiplier x accessibility
        each timestep, so grazing effects are temporary. Depletable (``self.depletable``): the
        carried-over (grazed) biomass is regrown toward K via :func:`logistic_regrow` instead of
        reset, so grazing persists across timesteps (a cross-timestep self-limiting feedback).

        O2->benthos K coupling (Phase 2a): when enabled and an `oxygen` forcing was supplied at
        construction, the named resource's K row is scaled by ``f_o2_hill`` each step, BEFORE
        the depletable/reset branch (so the depletable regrowth target already reflects hypoxia).
        """
        if self.n_resources == 0:
            return

        grid = self.grid

        for i in range(self.n_resources):
            rsc = self.species[i]

            # Determine current accessibility: time-varying or constant
            if rsc.accessibility_ts is not None and len(rsc.accessibility_ts) > 0:
                ts_idx = step % len(rsc.accessibility_ts)
                access = float(rsc.accessibility_ts[ts_idx])
            else:
                access = rsc.accessibility

            # Carrying capacity K for this resource (the value the reset would assign)
            k_row = np.zeros(grid.ny * grid.nx, dtype=np.float64)
            if self._forcing_data is not None and rsc.forcing_var in self._forcing_data:
                # Map simulation timestep to forcing frame (one year, or several: forcing_index)
                forcing_idx = self.forcing_index(step)

                # Get spatial data for this timestep
                data = self._forcing_data[rsc.forcing_var].isel(time=forcing_idx).values
                # data shape might be (lat_forcing, lon_forcing) which may differ from grid

                # Regrid to model grid using nearest-neighbor
                biomass_2d = self._regrid_to_model(data)

                # Apply multiplier and accessibility coefficient, then flatten
                cell_biomass = biomass_2d.flatten() * rsc.multiplier * access
                k_row[: len(cell_biomass)] = cell_biomass[: grid.ny * grid.nx]

            elif self._uniform_biomass[i] > 0:
                # Uniform distribution: multiplier * (per_cell + offset) * accessibility
                k_row[:] = rsc.multiplier * (self._uniform_biomass[i] + rsc.offset) * access

            if (
                self._oxygen_enabled
                and self._oxygen is not None
                and rsc.name == self._oxygen_rsc_name
            ):
                o2_row = self._oxygen_row(step)
                factor_row = f_o2_hill(o2_row, self._oxygen_c50, self._oxygen_n)
                k_row = k_row * factor_row
                self.oxygen_factor_last = factor_row

            if self.depletable:
                # Regrow the carried-over (grazed) biomass toward K rather than resetting,
                # yielding a cross-timestep self-limiting feedback.
                self.biomass[i, :] = logistic_regrow(
                    self.biomass[i, :], k_row, rsc.regrowth_rate, self.depletable_floor
                )
            else:
                self.biomass[i, :] = k_row

    def _oxygen_row(self, step: int) -> NDArray[np.float64]:
        """Flatten this step's oxygen field to the model grid's `y*nx + x` cell order."""
        grid = self.grid
        o2 = self._oxygen
        assert o2 is not None
        if o2.is_constant:
            return np.full(grid.ny * grid.nx, o2.get_scalar(), dtype=np.float64)
        frame = o2.get_grid(step)
        if frame.shape != (grid.ny, grid.nx):
            frame = self._regrid_to_model(frame)
        return frame.astype(np.float64).flatten()

    def _regrid_to_model(self, data: NDArray) -> NDArray:
        """Regrid forcing data to model grid via nearest-neighbor index mapping."""
        target = (self.grid.ny, self.grid.nx)
        if data.shape == target:
            return data.astype(np.float64)

        # Simple nearest-neighbor via numpy index arrays
        fy = data.shape[0] / target[0]
        fx = data.shape[1] / target[1]
        rows = (np.arange(target[0]) * fy).astype(int)
        cols = (np.arange(target[1]) * fx).astype(int)
        rows = np.clip(rows, 0, data.shape[0] - 1)
        cols = np.clip(cols, 0, data.shape[1] - 1)
        return data[np.ix_(rows, cols)].astype(np.float64)

    def get_cell_biomass(self, resource_idx: int, cell_y: int, cell_x: int) -> float:
        """Get biomass for a specific resource at a specific cell."""
        if resource_idx >= self.n_resources:
            return 0.0
        cell_id = cell_y * self.grid.nx + cell_x
        if cell_id >= self.biomass.shape[1]:
            return 0.0
        return float(self.biomass[resource_idx, cell_id])

    def close(self) -> None:
        """Close any open NetCDF datasets."""
        if self._forcing_data is not None:
            self._forcing_data.close()
            self._forcing_data = None
