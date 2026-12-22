"""The Baltic/Curonian data live in a private repository (docs/private-data.md). Without it the
app and the suite must degrade cleanly: Baltic demos drop out, dependent tests skip."""

from pathlib import Path


def test_availability_follows_the_master_file(tmp_path, monkeypatch):
    from osmose import private_data

    monkeypatch.setattr(private_data, "DATA_ROOT", tmp_path)
    assert not private_data.baltic_data_available()
    (tmp_path / "baltic").mkdir()
    (tmp_path / "baltic" / "baltic_all-parameters.csv").write_text("simulation.nspecies;1\n")
    assert private_data.baltic_data_available()


def test_list_demos_hides_baltic_models_without_the_data(monkeypatch):
    from osmose import demo, private_data

    monkeypatch.setattr(private_data, "baltic_data_available", lambda: False)
    names = demo.list_demos()
    assert names and not any(n.startswith("baltic") for n in names)
    assert names[0] == "eec_full"


def test_list_demos_shows_baltic_models_with_the_data(monkeypatch):
    from osmose import demo, private_data

    monkeypatch.setattr(private_data, "baltic_data_available", lambda: True)
    assert {"baltic", "baltic_2026_11", "baltic_spatial", "baltic_lagoons"} <= set(
        demo.list_demos()
    )


def test_dependent_module_list_names_real_test_files():
    names = Path(__file__).with_name("_private_data_modules.txt").read_text().split()
    missing = [n for n in names if not Path(__file__).with_name(n).exists()]
    assert names and not missing, missing


def test_warm_cache_falls_back_without_the_data(monkeypatch):
    from osmose import private_data
    from osmose.engine import warm_cache

    monkeypatch.setattr(private_data, "baltic_data_available", lambda: False)
    assert "baltic" not in str(warm_cache.warm_config_path())
