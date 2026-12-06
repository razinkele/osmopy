#!/usr/bin/env python3
"""Copernicus Marine MCP Server for OSMOSE Baltic forcing data.

Provides tools to browse, download, and convert Copernicus Marine Service
(CMEMS) data into OSMOSE-compatible NetCDF forcing files for the Baltic Sea.

Key CMEMS datasets used:
  - cmems_mod_bal_phy_my_P1M-m  (temperature, salinity — multiyear monthly)
  - cmems_mod_bal_bgc_my_P1M-m  (chlorophyll, NPP, O2, nutrients — multiyear monthly)
  - cmems_mod_bal_phy_anfc_P1M-m  (physics analysis/forecast monthly)
  - cmems_mod_bal_bgc_anfc_P1M-m  (biogeochemistry analysis/forecast monthly)
"""

from __future__ import annotations

import calendar
import os
import re
from pathlib import Path
from typing import Annotated
from urllib.parse import quote, quote_plus

import copernicusmarine as cm
import numpy as np
import xarray as xr
from dotenv import load_dotenv
from fastmcp import FastMCP

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Load .env from the project root (osmose-python/) so the MCP server can be
# started without the parent shell having the vars exported.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

CMEMS_USER: str | None = os.environ.get("CMEMS_USERNAME")
CMEMS_PASS: str | None = os.environ.get("CMEMS_PASSWORD")


def _require_creds() -> tuple[str, str]:
    """Return non-null (username, password) or raise with operator guidance."""
    if not CMEMS_USER or not CMEMS_PASS:
        raise RuntimeError(
            "CMEMS_USERNAME and CMEMS_PASSWORD environment variables must be set. "
            "See mcp_servers/copernicus/README.md."
        )
    return CMEMS_USER, CMEMS_PASS


# Baltic Sea bounding box (matches OSMOSE grid: 10-30E, 54-66N)
BALTIC_BBOX = {
    "minimum_longitude": 9.5,
    "maximum_longitude": 30.5,
    "minimum_latitude": 53.5,
    "maximum_latitude": 66.5,
}

# Known Baltic datasets
DATASETS = {
    "phy_monthly_reanalysis": {
        "dataset_id": "cmems_mod_bal_phy_my_P1M-m",
        "product_id": "BALTICSEA_MULTIYEAR_PHY_003_011",
        "variables": {
            "thetao": "Sea water temperature (degC)",
            "so": "Sea water salinity (PSU)",
            "bottomT": "Bottom temperature (degC)",
            "mlotst": "Mixed layer thickness (m)",
            "uo": "Eastward current velocity (m/s)",
            "vo": "Northward current velocity (m/s)",
        },
        "description": "Baltic Sea Physics Multiyear Reanalysis — monthly means",
    },
    "bgc_monthly_reanalysis": {
        "dataset_id": "cmems_mod_bal_bgc_my_P1M-m",
        "product_id": "BALTICSEA_MULTIYEAR_BGC_003_012",
        "variables": {
            "chl": "Chlorophyll-a concentration (mg/m3)",
            "nppv": "Net primary production (mgC/m3/day)",
            "o2": "Dissolved oxygen (mmol/m3)",
            "no3": "Nitrate concentration (mmol/m3)",
            "po4": "Phosphate concentration (mmol/m3)",
            "nh4": "Ammonium concentration (mmol/m3)",
            "ph": "Sea water pH",
            "zsd": "Secchi depth (m)",
        },
        "description": "Baltic Sea Biogeochemistry Multiyear Reanalysis — monthly means",
    },
    "phy_monthly_forecast": {
        "dataset_id": "cmems_mod_bal_phy_anfc_P1M-m",
        "product_id": "BALTICSEA_ANALYSISFORECAST_PHY_003_006",
        "variables": {
            "thetao": "Sea water temperature (degC)",
            "so": "Sea water salinity (PSU)",
            "bottomT": "Bottom temperature (degC)",
            "mlotst": "Mixed layer thickness (m)",
            "uo": "Eastward current velocity (m/s)",
            "vo": "Northward current velocity (m/s)",
        },
        "description": "Baltic Sea Physics Analysis/Forecast — monthly means",
    },
    "bgc_monthly_forecast": {
        "dataset_id": "cmems_mod_bal_bgc_anfc_P1M-m",
        "product_id": "BALTICSEA_ANALYSISFORECAST_BGC_003_007",
        "variables": {
            "chl": "Chlorophyll-a concentration (mg/m3)",
            "phyc": "Phytoplankton carbon biomass (mmolC/m3) — DIRECT biomass, preferred for LTL",
            "zooc": "Zooplankton carbon biomass (mmolC/m3) — DIRECT biomass, preferred for LTL",
            "nppv": "Net primary production (mgC/m3/day)",
            "o2": "Dissolved oxygen (mmol/m3)",
            "o2b": "Bottom dissolved oxygen (mmol/m3)",
            "h2s": "Hydrogen sulfide concentration (mmol/m3) — anoxia indicator",
            "no3": "Nitrate concentration (mmol/m3)",
            "po4": "Phosphate concentration (mmol/m3)",
            "si": "Silicate concentration (mmol/m3) — diatom indicator",
            "nh4": "Ammonium concentration (mmol/m3)",
            "pH": "Sea water pH",
            "dissic": "Dissolved inorganic carbon (mmol/m3)",
            "kd": "Light attenuation coefficient (1/m)",
        },
        "description": (
            "Baltic Sea Biogeochemistry Analysis/Forecast — monthly means. "
            "PREFERRED for OSMOSE LTL: has phyc (phytoplankton C) and zooc (zooplankton C) "
            "as direct biomass variables, plus silicate for diatom identification."
        ),
    },
    "bgc_daily_forecast": {
        "dataset_id": "cmems_mod_bal_bgc_anfc_P1D-m",
        "product_id": "BALTICSEA_ANALYSISFORECAST_BGC_003_007",
        "variables": {
            "chl": "Chlorophyll-a concentration (mg/m3)",
            "phyc": "Phytoplankton carbon biomass (mmolC/m3)",
            "zooc": "Zooplankton carbon biomass (mmolC/m3)",
            "nppv": "Net primary production (mgC/m3/day)",
            "o2": "Dissolved oxygen (mmol/m3)",
            "o2b": "Bottom dissolved oxygen (mmol/m3)",
            "h2s": "Hydrogen sulfide (mmol/m3)",
            "no3": "Nitrate (mmol/m3)",
            "po4": "Phosphate (mmol/m3)",
            "si": "Silicate (mmol/m3)",
            "nh4": "Ammonium (mmol/m3)",
            "pH": "Sea water pH",
            "dissic": "Dissolved inorganic carbon (mmol/m3)",
            "kd": "Light attenuation (1/m)",
        },
        "description": "Baltic Sea BGC Analysis/Forecast — daily means. Higher temporal resolution.",
    },
}

def _baltic_grid():
    from osmose.maps.builder import GridSpec

    return GridSpec(nlon=50, nlat=40, upleft_lat=66, upleft_lon=10, lowright_lat=54, lowright_lon=30)


DEFAULT_DEPTH_MIN = 0.0
DEFAULT_DEPTH_MAX = 200.0

# Default output directory
DEFAULT_OUTPUT_DIR = str(
    Path(__file__).resolve().parents[2] / "data" / "cmems_cache" / "cmems_downloads"
)

# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------
mcp = FastMCP(
    "Copernicus Marine Baltic",
    instructions=(
        "Access Copernicus Marine Service data for Baltic Sea ecosystem modeling. "
        "Download monthly temperature, salinity, and biogeochemistry fields, "
        "and convert them to OSMOSE-compatible NetCDF forcing files."
    ),
)


_DATE_RE = re.compile(r"(\d{4})-(\d{2})(?:-(\d{2}))?")


def _month_bounds(s: str, end: bool) -> str:
    """Turn ``YYYY-MM`` (or ``YYYY-MM-DD``) into a CMEMS datetime string.

    ``2020-01`` -> ``2020-01-01T00:00:00`` (start) / ``2020-01-31T23:59:59`` (end).
    Anything else raises ValueError (also keeps path separators out of filenames).
    """
    m = _DATE_RE.fullmatch(s.strip()) if isinstance(s, str) else None
    if not m:
        raise ValueError(f"Invalid date {s!r}: expected YYYY-MM or YYYY-MM-DD")
    year, month = int(m.group(1)), int(m.group(2))
    if not 1 <= month <= 12:
        raise ValueError(f"Invalid month in date {s!r}")
    last = calendar.monthrange(year, month)[1]
    day = int(m.group(3)) if m.group(3) else (last if end else 1)
    if not 1 <= day <= last:
        raise ValueError(f"Invalid day in date {s!r}")
    return f"{year:04d}-{month:02d}-{day:02d}T{'23:59:59' if end else '00:00:00'}"


def _safe_dir(output_dir: str | None) -> Path:
    """Return ``output_dir`` (relative to ``DEFAULT_OUTPUT_DIR``) resolved and confined to it.

    Absolute paths, ``..`` and symlink escapes raise ValueError.
    """
    root = Path(DEFAULT_OUTPUT_DIR).resolve()
    directory = (root / output_dir).resolve() if output_dir else root
    if directory != root and root not in directory.parents:
        raise ValueError(f"output_dir {output_dir!r} escapes {root}")
    return directory


def _safe_output(output_dir: str | None, name: str) -> Path:
    """Return ``<output_dir>/<name>`` confined to ``DEFAULT_OUTPUT_DIR``.

    ``name`` must be a bare filename (a symlinked file pointing outside is rejected).
    """
    directory = _safe_dir(output_dir)
    target = (directory / name).resolve()
    if target.parent != directory:
        raise ValueError(f"Invalid output filename {name!r}")
    return target


def _scrub(msg: object, *secrets: str | None) -> str:
    """Replace every non-empty secret (and its URL-encoded forms) in ``msg`` with ``***``.

    Longest first, so a secret that contains another (user ``bob``, password ``bobsecret``)
    is not left half-redacted.
    """
    variants: set[str] = set()
    for sec in secrets:
        if sec:
            variants.update({sec, quote(sec), quote(sec, safe=""), quote_plus(sec)})
    text = str(msg)
    for v in sorted(variants, key=len, reverse=True):
        text = text.replace(v, "***")
    return text


# ---------------------------------------------------------------------------
# Tool 1: List available datasets
# ---------------------------------------------------------------------------
@mcp.tool()
def list_datasets() -> str:
    """List available Copernicus Marine Baltic Sea datasets and their variables.

    Returns a structured summary of physics and biogeochemistry datasets
    with all downloadable variables.
    """
    lines = ["# Available Baltic Sea CMEMS Datasets\n"]
    for key, info in DATASETS.items():
        lines.append(f"## {key}")
        lines.append(f"**Dataset ID:** `{info['dataset_id']}`")
        lines.append(f"**Product:** `{info['product_id']}`")
        lines.append(f"**Description:** {info['description']}")
        lines.append("**Variables:**")
        for var, desc in info["variables"].items():
            lines.append(f"  - `{var}`: {desc}")
        lines.append("")
    lines.append("## Bounding box (Baltic OSMOSE grid)")
    lines.append(f"  Lon: {BALTIC_BBOX['minimum_longitude']}–{BALTIC_BBOX['maximum_longitude']}E")
    lines.append(f"  Lat: {BALTIC_BBOX['minimum_latitude']}–{BALTIC_BBOX['maximum_latitude']}N")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 2: Download a field
# ---------------------------------------------------------------------------
@mcp.tool()
def download_field(
    dataset: Annotated[str, "Dataset key: phy_monthly_reanalysis, bgc_monthly_reanalysis, phy_monthly_forecast, bgc_monthly_forecast"],
    variables: Annotated[list[str], "Variable short names to download, e.g. ['thetao', 'so']"],
    start_date: Annotated[str, "Start date YYYY-MM-DD or YYYY-MM"],
    end_date: Annotated[str, "End date YYYY-MM-DD or YYYY-MM"],
    depth_min: Annotated[float, "Minimum depth in meters (0 = surface)"] = DEFAULT_DEPTH_MIN,
    depth_max: Annotated[float, "Maximum depth in meters (Baltic max ≈ 459 m; use 500 for full column)"] = DEFAULT_DEPTH_MAX,
    output_dir: Annotated[str | None, "Subdirectory under the default output root (must stay inside it)"] = None,
    overwrite: Annotated[bool, "Overwrite an existing file of the same name"] = False,
) -> str:
    """Download Copernicus Marine data for the Baltic Sea OSMOSE domain.

    Downloads selected variables from the specified dataset, subsetted to the
    Baltic OSMOSE grid bounding box and requested time/depth range.
    Returns the path to the downloaded NetCDF file.
    """
    if dataset not in DATASETS:
        return f"Error: Unknown dataset '{dataset}'. Use list_datasets() to see options."

    ds_info = DATASETS[dataset]
    invalid = [v for v in variables if v not in ds_info["variables"]]
    if invalid:
        available = ", ".join(ds_info["variables"].keys())
        return f"Error: Unknown variables {invalid}. Available: {available}"

    if not variables:
        raise ValueError("variables must not be empty")
    start_dt = _month_bounds(start_date, end=False)
    end_dt = _month_bounds(end_date, end=True)
    start_date, end_date = start_date.strip(), end_date.strip()
    user, password = _require_creds()

    # Legacy name (scripts/ glob and parse it); depth suffix only for non-default ranges.
    var_str = "_".join(variables)
    filename = f"baltic_{dataset}_{var_str}_{start_date}_{end_date}"
    if (depth_min, depth_max) != (DEFAULT_DEPTH_MIN, DEFAULT_DEPTH_MAX):
        filename += f"_d{depth_min:g}-{depth_max:g}"
    filename += ".nc"
    fpath = _safe_output(output_dir, filename)
    fpath.parent.mkdir(parents=True, exist_ok=True)
    out_path = fpath.parent

    try:
        cm.subset(
            dataset_id=ds_info["dataset_id"],
            variables=variables,
            start_datetime=start_dt,
            end_datetime=end_dt,
            minimum_longitude=BALTIC_BBOX["minimum_longitude"],
            maximum_longitude=BALTIC_BBOX["maximum_longitude"],
            minimum_latitude=BALTIC_BBOX["minimum_latitude"],
            maximum_latitude=BALTIC_BBOX["maximum_latitude"],
            minimum_depth=depth_min,
            maximum_depth=depth_max,
            output_directory=str(out_path),
            output_filename=filename,
            overwrite=overwrite,
            username=user,
            password=password,
            disable_progress_bar=False,
        )

        if fpath.exists():
            ds = xr.open_dataset(fpath)
            summary = []
            summary.append(f"Downloaded: {fpath}")
            summary.append(f"Variables: {list(ds.data_vars)}")
            summary.append(f"Time steps: {len(ds.time) if 'time' in ds.dims else 'N/A'}")
            summary.append(f"Lat range: {float(ds.latitude.min()):.2f} - {float(ds.latitude.max()):.2f}")
            summary.append(f"Lon range: {float(ds.longitude.min()):.2f} - {float(ds.longitude.max()):.2f}")
            if "depth" in ds.dims:
                summary.append(f"Depth range: {float(ds.depth.min()):.1f} - {float(ds.depth.max()):.1f} m")
            for var in ds.data_vars:
                d = ds[var]
                summary.append(f"  {var}: shape={d.shape}, range=[{float(d.min()):.4f}, {float(d.max()):.4f}]")
            ds.close()
            return "\n".join(summary)
        else:
            return f"Download completed but file not found at {fpath}. Check output_directory."

    except Exception as e:
        return f"Download failed: {_scrub(e, password, user)}"


# ---------------------------------------------------------------------------
# Tool 3: Generate OSMOSE LTL forcing NetCDF
# ---------------------------------------------------------------------------
@mcp.tool()
def generate_osmose_ltl(
    source_bgc_file: Annotated[str, "Path to downloaded BGC NetCDF file"],
    output_file: Annotated[str, "Output file path relative to the default output root (must stay inside it)"] = "",
    year: Annotated[int, "Year to extract (0 = use all available)"] = 0,
    depth_integrate_m: Annotated[float, "Depth range to integrate over (meters)"] = 50.0,
    chl_to_biomass_factor: Annotated[float, "C:Chl ratio for fallback mode"] = 50.0,
) -> str:
    """Convert CMEMS biogeochemistry data into OSMOSE 6-group LTL forcing (Baltic grid)."""
    from osmose.forcing import LtlParams, bgc_to_ltl, load_ocean_mask, write_ltl

    if output_file:
        out_rel = Path(output_file)
        out_target = _safe_output(str(out_rel.parent) if str(out_rel.parent) != "." else None,
                                  out_rel.name)
    else:
        out_target = _safe_output(None, "baltic_ltl_biomass_cmems.nc")
    out_target.parent.mkdir(parents=True, exist_ok=True)
    src = Path(source_bgc_file)
    if not src.exists():
        return f"Error: Source file not found: {source_bgc_file}"
    grid = _baltic_grid()
    grid_nc = Path(__file__).resolve().parents[2] / "data" / "baltic" / "baltic_grid.nc"
    mask = load_ocean_mask(grid_nc)
    ds = xr.open_dataset(src)
    try:
        result = bgc_to_ltl(
            ds, grid, year=year, depth_integrate_m=depth_integrate_m,
            params=LtlParams(chl_to_biomass_factor=chl_to_biomass_factor), ocean_mask=mask,
        )
    except ValueError as exc:
        ds.close()
        return f"Error: {exc}"
    result.attrs["source"] = str(source_bgc_file)
    # overwrite=True preserves the MCP's pre-existing always-regenerate behavior.
    try:
        path = write_ltl(result, str(out_target), overwrite=True)
        lines = [f"Generated OSMOSE LTL forcing: {path}", f"Mode: {result.attrs['mode']}",
                 f"Grid: {grid.nlat} x {grid.nlon}, 24 biweekly steps"]
        for g in result.data_vars:
            lines.append(f"  {g}: total={float(result[g].sum(skipna=True)):.0f} t, "
                         f"max/cell={float(result[g].max(skipna=True)):.1f} t")
    finally:
        ds.close()
        result.close()
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool 4: Generate OSMOSE temperature/salinity forcing
# ---------------------------------------------------------------------------
@mcp.tool()
def generate_osmose_physics(
    source_phy_file: Annotated[str, "Path to downloaded PHY NetCDF file (with thetao, so)"],
    output_dir: Annotated[str, "Output subdirectory under the default output root (must stay inside it)"] = "",
    year: Annotated[int, "Year to extract (0 = use all available)"] = 0,
    depth_surface_m: Annotated[float, "Depth for surface fields (meters)"] = 10.0,
) -> str:
    """Convert downloaded CMEMS physics into OSMOSE temperature/salinity forcing (Baltic grid)."""
    from osmose.forcing import phy_to_physics, write_physics

    out_dir = _safe_dir(output_dir or None)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(source_phy_file)
    if not src.exists():
        return f"Error: Source file not found: {source_phy_file}"
    grid = _baltic_grid()
    ds = xr.open_dataset(src)
    try:
        dsets = phy_to_physics(ds, grid, year=year, depth_surface_m=depth_surface_m)
    finally:
        ds.close()
    if not dsets:
        return "Error: no physics variables (thetao/so) found in source"
    paths = write_physics(dsets, str(out_dir), overwrite=True)  # name -> Path
    results = []
    for name, fds in dsets.items():
        arr = fds[name].values
        units = fds.attrs.get("units", "")
        results.append(
            f"  {name}: {paths[name]} (range {np.nanmin(arr):.2f} - {np.nanmax(arr):.2f} {units})"
        )
    return "Generated OSMOSE physics forcing:\n" + "\n".join(results)


# ---------------------------------------------------------------------------
# Tool 5: Quick status check
# ---------------------------------------------------------------------------
@mcp.tool()
def check_credentials() -> str:
    """Test Copernicus Marine Service login credentials."""
    user, password = _require_creds()
    try:
        result = cm.login(
            username=user,
            password=password,
            check_credentials_valid=True,
        )
        if result:
            return "Login successful. Credentials are valid."
        else:
            return (
                "Login returned False — credentials may be invalid. "
                "Check username/password or visit https://data.marine.copernicus.eu "
                "to verify your account."
            )
    except Exception as e:
        return f"Login failed: {_scrub(e, user, password)}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    mcp.run()
