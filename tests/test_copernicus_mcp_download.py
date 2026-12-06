"""download_field: YYYY-MM dates, confined outputs, depth in filename, no credential rewrite.

All tests monkeypatch ``cm.subset`` / ``cm.login``: no network, no real credentials.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SERVER_PATH = Path(__file__).resolve().parent.parent / "mcp_servers" / "copernicus" / "server.py"


@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("copernicusmarine")
    pytest.importorskip("fastmcp")
    dotenv = pytest.importorskip("dotenv")
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **kw: False)
    monkeypatch.setenv("CMEMS_USERNAME", "test-user")
    monkeypatch.setenv("CMEMS_PASSWORD", "test-pass")
    spec = importlib.util.spec_from_file_location("_copernicus_server_dl_test", SERVER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.DEFAULT_OUTPUT_DIR = str(tmp_path / "root")
    return mod


def _call(server, **kw):
    fn = server.download_field
    fn = getattr(fn, "fn", fn)
    args = {
        "dataset": "phy_monthly_reanalysis",
        "variables": ["thetao", "so"],
        "start_date": "2020-01",
        "end_date": "2020-03",
    }
    args.update(kw)
    return fn(**args)


def test_month_bounds(server):
    assert server._month_bounds("2020-01", end=False) == "2020-01-01T00:00:00"
    assert server._month_bounds("2020-01", end=True) == "2020-01-31T23:59:59"
    assert server._month_bounds("2024-02", end=True) == "2024-02-29T23:59:59"
    assert server._month_bounds("2020-05-07", end=False) == "2020-05-07T00:00:00"
    assert server._month_bounds("2020-05-07", end=True) == "2020-05-07T23:59:59"
    with pytest.raises(ValueError):
        server._month_bounds("../../x", end=False)
    with pytest.raises(ValueError):
        server._month_bounds("2020-13", end=False)


def test_filename_includes_depth(server, monkeypatch):
    """Non-default depth range appends _d<min>-<max> to the legacy name."""
    seen = {}
    monkeypatch.setattr(server.cm, "subset", lambda **kw: seen.update(kw))
    _call(server, depth_min=0.0, depth_max=50.0)
    assert seen["output_filename"] == (
        "baltic_phy_monthly_reanalysis_thetao_so_2020-01_2020-03_d0-50.nc"
    )
    assert seen["start_datetime"] == "2020-01-01T00:00:00"
    assert seen["end_datetime"] == "2020-03-31T23:59:59"
    assert seen["overwrite"] is False
    assert seen["username"] == "test-user" and seen["password"] == "test-pass"


def test_default_depth_keeps_legacy_filename(server, monkeypatch):
    """Default depths -> exact legacy name that scripts/ glob and parse."""
    import fnmatch
    import re

    seen = {}
    monkeypatch.setattr(server.cm, "subset", lambda **kw: seen.update(kw))
    _call(server, variables=["thetao"], start_date="1993-01", end_date="1993-12")
    name = seen["output_filename"]
    assert name == "baltic_phy_monthly_reanalysis_thetao_1993-01_1993-12.nc"
    assert fnmatch.fnmatch(name, "baltic_phy_monthly_reanalysis_thetao_*.nc")
    # build_baltic_thermal_sr_series.py: stem.split("_")[-2].split("-")[0] -> year
    parts = Path(name).stem.split("_")
    assert int(parts[-2].split("-")[0]) == 1993
    assert re.fullmatch(r"\d{4}-\d{2}", parts[-2])


def test_overwrite_passthrough(server, monkeypatch):
    seen = {}
    monkeypatch.setattr(server.cm, "subset", lambda **kw: seen.update(kw))
    _call(server, overwrite=True)
    assert seen["overwrite"] is True


def test_output_escape_rejected(server, monkeypatch):
    monkeypatch.setattr(server.cm, "subset", lambda **kw: pytest.fail("must not download"))
    with pytest.raises(ValueError):
        _call(server, start_date="../../x")
    with pytest.raises(ValueError):
        _call(server, output_dir="../../etc")
    with pytest.raises(ValueError):
        _call(server, output_dir="/etc")


def test_output_dir_inside_root_allowed(server):
    p = server._safe_output("sub", "a.nc")
    assert p == Path(server.DEFAULT_OUTPUT_DIR).resolve() / "sub" / "a.nc"
    assert server._safe_output(None, "a.nc").parent == Path(server.DEFAULT_OUTPUT_DIR).resolve()
    with pytest.raises(ValueError):
        server._safe_output(None, "../a.nc")


def test_empty_variables_rejected(server, monkeypatch):
    monkeypatch.setattr(server.cm, "subset", lambda **kw: pytest.fail("must not download"))
    with pytest.raises(ValueError):
        _call(server, variables=[])


def test_no_login_force_overwrite(server, monkeypatch):
    def boom(*a, **kw):
        raise AssertionError("cm.login must not be called by download_field")

    monkeypatch.setattr(server.cm, "login", boom)
    monkeypatch.setattr(server.cm, "subset", lambda **kw: None)
    _call(server)


def test_credentials_scrubbed_from_error(server, monkeypatch):
    def fail(**kw):
        raise RuntimeError(f"bad login {kw['password']}")

    monkeypatch.setattr(server.cm, "subset", fail)
    out = _call(server)
    assert "test-pass" not in out
    assert out.startswith("Download failed")


def test_subset_accepts_credential_kwargs():
    import inspect

    cm = pytest.importorskip("copernicusmarine")
    params = inspect.signature(cm.subset).parameters
    for name in ("username", "password", "overwrite"):
        assert name in params


def _tool(server, name):
    fn = getattr(server, name)
    return getattr(fn, "fn", fn)


def test_symlink_escape_rejected(server, tmp_path):
    root = Path(server.DEFAULT_OUTPUT_DIR)
    root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError):
        server._safe_output("link", "a.nc")
    with pytest.raises(ValueError):
        server._safe_output(None, "link/a.nc")
    (root / "evil.nc").symlink_to(outside / "target.nc")
    with pytest.raises(ValueError):
        server._safe_output(None, "evil.nc")


def test_generate_ltl_output_confined(server, tmp_path):
    fn = _tool(server, "generate_osmose_ltl")
    for bad in (str(tmp_path / "x.nc"), "../x.nc", "sub/../../x.nc"):
        with pytest.raises(ValueError):
            fn(source_bgc_file="/nonexistent.nc", output_file=bad)


def test_generate_physics_output_confined(server, tmp_path):
    fn = _tool(server, "generate_osmose_physics")
    for bad in (str(tmp_path), "../out", "/etc"):
        with pytest.raises(ValueError):
            fn(source_phy_file="/nonexistent.nc", output_dir=bad)


def test_generate_physics_symlink_dir_rejected(server, tmp_path):
    root = Path(server.DEFAULT_OUTPUT_DIR)
    root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "link").symlink_to(outside, target_is_directory=True)
    fn = _tool(server, "generate_osmose_physics")
    with pytest.raises(ValueError):
        fn(source_phy_file="/nonexistent.nc", output_dir="link")


def test_check_credentials_scrubbed(server, monkeypatch):
    def fail(**kw):
        raise RuntimeError(f"denied for {kw['username']} / {kw['password']}")

    monkeypatch.setattr(server.cm, "login", fail)
    out = _tool(server, "check_credentials")()
    assert "test-pass" not in out and "test-user" not in out
    assert out.startswith("Login failed")


def test_filename_uses_stripped_dates(server, monkeypatch):
    seen = {}
    monkeypatch.setattr(server.cm, "subset", lambda **kw: seen.update(kw))
    _call(server, start_date="2020-01\n", end_date=" 2020-03 ")
    assert "\n" not in seen["output_filename"] and " " not in seen["output_filename"]
    assert seen["output_filename"].endswith("_2020-01_2020-03.nc")
    with pytest.raises(ValueError):
        server._month_bounds("2020-\n01", end=False)


def test_scrub_longest_secret_first(server):
    out = server._scrub("denied bob / bobsecret", "bob", "bobsecret")
    assert "secret" not in out and "bob" not in out


def test_scrub_url_encoded_forms(server):
    from urllib.parse import quote, quote_plus

    pw = "p@ss w/rd&x"
    for enc in (quote(pw, safe=""), quote_plus(pw), quote(pw)):
        out = server._scrub(f"GET /login?password={enc} failed", "user", pw)
        assert enc not in out
    assert "p%40ss" not in server._scrub("x p%40ss%20w%2Frd%26x", pw)
