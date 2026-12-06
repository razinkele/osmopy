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
    seen = {}

    def fake_subset(**kw):
        seen.update(kw)

    monkeypatch.setattr(server.cm, "subset", fake_subset)
    _call(server, depth_min=0.0, depth_max=50.0)
    assert seen["output_filename"] == (
        "phy_monthly_reanalysis_thetao-so_2020-01_2020-03_d0-50.nc"
    )
    assert seen["start_datetime"] == "2020-01-01T00:00:00"
    assert seen["end_datetime"] == "2020-03-31T23:59:59"
    assert seen["overwrite"] is False
    assert seen["username"] == "test-user" and seen["password"] == "test-pass"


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
