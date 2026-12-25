"""deploy.sh and the private data submodule (docs/private-data.md): a key that cannot read the
private repository stops the deploy before anything is changed; a failed submodule fetch checks
the previous ref back out, with its C# build. Run on ``tests/_deploy_harness.py``."""

from tests._deploy_harness import PREVIOUS, run


def test_unreadable_private_repo_stops_before_anything_is_removed(tmp_path):
    d = run(tmp_path, fail="key", flag="1")
    assert d.done.returncode == 1 and "REACHED_RESTART" not in d.done.stdout
    assert "Cannot read the private data repository" in d.done.stderr
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"  # the C# build is in place
    assert d.calls(" checkout ") == []  # the checkout was not changed
    assert d.pip_installs() == []  # nor the shared env


def test_failed_submodule_fetch_restores_the_previous_ref(tmp_path):
    d = run(tmp_path, fail="submodule", flag="1")
    assert d.done.returncode == 1 and "REACHED_RESTART" not in d.done.stdout
    checkouts = [d.log[i] for i in d.calls(" checkout ")]
    assert checkouts[-1].endswith(PREVIOUS)  # back on the previous ref
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"  # with the build it had


def test_successful_fetch_continues(tmp_path):
    d = run(tmp_path, flag="1")
    assert d.done.returncode == 0 and "REACHED_RESTART" in d.done.stdout, d.done.stderr
    assert d.calls("submodule update --init --force --quiet data/private")
