import os
from pathlib import Path

import pytest

from osmose.history import RUN_HISTORY_DIR, RunHistory, RunRecord, default_run_history


def test_save_and_list_records(tmp_path):
    history = RunHistory(tmp_path)
    record = RunRecord(
        config_snapshot={"simulation.nspecies": "3"},
        duration_sec=120.5,
        output_dir=str(tmp_path / "output"),
        summary={"total_biomass": 1000.0},
    )
    history.save(record)
    records = history.list_runs()
    assert len(records) == 1
    assert records[0].duration_sec == 120.5
    assert records[0].summary["total_biomass"] == 1000.0


def test_list_sorted_newest_first(tmp_path):
    import time

    history = RunHistory(tmp_path)
    r1 = RunRecord(config_snapshot={"a": "1"}, duration_sec=10, output_dir="", summary={})
    history.save(r1)
    time.sleep(0.01)
    r2 = RunRecord(config_snapshot={"a": "2"}, duration_sec=20, output_dir="", summary={})
    history.save(r2)
    records = history.list_runs()
    assert len(records) == 2
    assert records[0].duration_sec == 20  # newest first


def test_load_run(tmp_path):
    history = RunHistory(tmp_path)
    record = RunRecord(
        config_snapshot={"x": "1"},
        duration_sec=5,
        output_dir="",
        summary={"y": 2},
    )
    history.save(record)
    records = history.list_runs()
    loaded = history.load_run(records[0].timestamp)
    assert loaded.config_snapshot == {"x": "1"}


def test_compare_runs(tmp_path):
    history = RunHistory(tmp_path)
    r1 = RunRecord(config_snapshot={"a": "1", "b": "2"}, duration_sec=10, output_dir="", summary={})
    r2 = RunRecord(
        config_snapshot={"a": "1", "b": "3", "c": "4"}, duration_sec=20, output_dir="", summary={}
    )
    history.save(r1)
    history.save(r2)
    records = history.list_runs()
    diffs = history.compare_runs(records[0].timestamp, records[1].timestamp)
    assert len(diffs) > 0


def test_compare_runs_multi_two_runs(tmp_path):
    history = RunHistory(tmp_path)
    r1 = RunRecord(config_snapshot={"a": "1", "b": "2"}, duration_sec=10, output_dir="", summary={})
    r2 = RunRecord(
        config_snapshot={"a": "1", "b": "3", "c": "4"}, duration_sec=20, output_dir="", summary={}
    )
    history.save(r1)
    history.save(r2)
    records = history.list_runs()
    timestamps = [r.timestamp for r in records]
    diffs = history.compare_runs_multi(timestamps)
    # 'a' is the same, 'b' and 'c' differ
    diff_keys = {d["key"] for d in diffs}
    assert "b" in diff_keys
    assert "c" in diff_keys
    assert "a" not in diff_keys


def test_compare_runs_multi_three_runs(tmp_path):
    import time as time_mod

    history = RunHistory(tmp_path)
    r1 = RunRecord(config_snapshot={"a": "1", "b": "2"}, duration_sec=10, output_dir="", summary={})
    history.save(r1)
    time_mod.sleep(0.01)
    r2 = RunRecord(config_snapshot={"a": "1", "b": "3"}, duration_sec=20, output_dir="", summary={})
    history.save(r2)
    time_mod.sleep(0.01)
    r3 = RunRecord(
        config_snapshot={"a": "1", "b": "2", "d": "5"}, duration_sec=30, output_dir="", summary={}
    )
    history.save(r3)
    records = history.list_runs()
    timestamps = [r.timestamp for r in records]
    diffs = history.compare_runs_multi(timestamps)
    diff_keys = {d["key"] for d in diffs}
    assert "b" in diff_keys  # differs across runs
    assert "d" in diff_keys  # only in r3
    assert "a" not in diff_keys  # same in all


def test_compare_runs_multi_values_list(tmp_path):
    import time as time_mod

    history = RunHistory(tmp_path)
    r1 = RunRecord(config_snapshot={"x": "1"}, duration_sec=10, output_dir="", summary={})
    history.save(r1)
    time_mod.sleep(0.01)
    r2 = RunRecord(config_snapshot={"x": "2"}, duration_sec=20, output_dir="", summary={})
    history.save(r2)
    records = history.list_runs()
    timestamps = [r.timestamp for r in records]
    diffs = history.compare_runs_multi(timestamps)
    assert len(diffs) == 1
    assert diffs[0]["key"] == "x"
    assert len(diffs[0]["values"]) == 2
    # Verify values are actually different
    assert set(diffs[0]["values"]) == {"1", "2"}


def test_compare_runs_multi_empty(tmp_path):
    history = RunHistory(tmp_path)
    diffs = history.compare_runs_multi([])
    assert diffs == []


def test_compare_runs_multi_single_run(tmp_path):
    history = RunHistory(tmp_path)
    r1 = RunRecord(config_snapshot={"a": "1"}, duration_sec=10, output_dir="", summary={})
    history.save(r1)
    records = history.list_runs()
    diffs = history.compare_runs_multi([records[0].timestamp])
    assert diffs == []  # Nothing to compare


def test_load_run_rejects_path_traversal(tmp_path):
    from osmose.history import RunHistory

    history = RunHistory(tmp_path / "history")
    with pytest.raises(ValueError, match="[Uu]nsafe"):
        history.load_run("../../etc/passwd")


def test_run_history_dir_is_canonical():
    from pathlib import Path

    assert isinstance(RUN_HISTORY_DIR, Path)
    assert RUN_HISTORY_DIR.is_absolute()
    assert RUN_HISTORY_DIR.parts[-2:] == ("data", "history")
    assert RUN_HISTORY_DIR == Path(__file__).resolve().parent.parent / "data" / "history"


def test_default_run_history_uses_canonical_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("OSMOSE_RUN_HISTORY_DIR", raising=False)
    monkeypatch.setattr("osmose.history.RUN_HISTORY_DIR", tmp_path)
    h = default_run_history()
    assert h.history_dir == tmp_path


def test_the_environment_overrides_the_canonical_dir(monkeypatch, tmp_path):
    monkeypatch.setattr("osmose.history.RUN_HISTORY_DIR", tmp_path / "canonical")
    monkeypatch.setenv("OSMOSE_RUN_HISTORY_DIR", str(tmp_path / "override"))
    assert default_run_history().history_dir == tmp_path / "override"
    monkeypatch.setenv("OSMOSE_RUN_HISTORY_DIR", "")  # empty means unset
    assert default_run_history().history_dir == tmp_path / "canonical"


def test_the_suite_keeps_runs_out_of_the_checkout():
    """conftest points the run history at a temporary directory, so neither these tests nor the
    app the browser tests start (it inherits the environment) write to data/history."""
    override = os.environ.get("OSMOSE_RUN_HISTORY_DIR")
    assert override, "tests/conftest.py must set OSMOSE_RUN_HISTORY_DIR"
    assert default_run_history().history_dir == Path(override)
    assert Path(override).resolve() != RUN_HISTORY_DIR.resolve()
    assert RUN_HISTORY_DIR.resolve() not in Path(override).resolve().parents


def test_writer_reader_roundtrip_same_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("OSMOSE_RUN_HISTORY_DIR", raising=False)
    monkeypatch.setattr("osmose.history.RUN_HISTORY_DIR", tmp_path)
    rec = RunRecord(timestamp="2026-06-03T12:00:00", output_dir="/x/output", summary={})
    default_run_history().save(rec)
    found = default_run_history().list_runs()
    assert [r.timestamp for r in found] == ["2026-06-03T12:00:00"]
    assert default_run_history().load_run("2026-06-03T12:00:00").output_dir == "/x/output"


def test_run_and_results_use_default_run_history():
    import pathlib

    repo = pathlib.Path(__file__).resolve().parent.parent
    run_src = (repo / "ui" / "pages" / "run.py").read_text()
    res_src = (repo / "ui" / "pages" / "results.py").read_text()
    assert "default_run_history" in run_src
    assert "default_run_history" in res_src
    # the old mismatched paths must be gone
    assert 'RunHistory(Path("data/history"))' not in run_src
    assert ".osmose_history" not in res_src
