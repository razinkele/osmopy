"""deploy.sh's general fetch of the prod clone must not recurse into data/private.

Measured on the v1.29.0 deploy (2026-11-30): once the submodule is populated (by the v1.28.0
deploy), a plain ``git fetch`` of the superproject also fetches the submodule whenever the new
commits move its pointer, using shiny's DEFAULT ssh identity. That identity cannot read the private
repository (only the deploy key can), so the fetch failed and the deploy stopped. The private data
are fetched separately, with the deploy key, by the keyed ``submodule update`` further down.

Real git, not a mock: the recursion is git's own behaviour, which a mocked ``as_shiny git`` cannot
show (tests/test_deploy_private_data.py mocks git).
"""

import re
import subprocess
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent.parent / "deploy.sh"


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", "protocol.file.allow=always", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=60,
        env={
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
            "HOME": str(cwd),
            "PATH": "/usr/bin:/bin",
            "GIT_CONFIG_NOSYSTEM": "1",
        },
    )


def _deploy_fetch_args() -> list[str]:
    """The arguments of deploy.sh's general prod-clone fetch, after ``git -C "$PROD_SRC"``."""
    lines = [
        ln.strip()
        for ln in DEPLOY.read_text().splitlines()
        if re.match(r'\s*as_shiny git -C "\$PROD_SRC" fetch\b', ln)
    ]
    assert len(lines) == 1, lines
    return lines[0].split('"$PROD_SRC"', 1)[1].split()


def _prod_clone_after_a_pointer_move(tmp_path: Path) -> Path:
    """A prod-like clone with data/private populated, whose origin then gains a commit that moves
    the submodule pointer, while the submodule's own URL has become unreadable."""
    sub = tmp_path / "private"
    sub.mkdir()
    assert _git(sub, "init", "-q", "-b", "main").returncode == 0
    (sub / "f").write_text("1")
    _git(sub, "add", "f")
    _git(sub, "commit", "-q", "-m", "1")

    origin = tmp_path / "origin"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "master")
    assert _git(origin, "submodule", "add", "-q", str(sub), "data/private").returncode == 0
    _git(origin, "commit", "-q", "-m", "add submodule")

    clone = tmp_path / "clone"
    assert (
        _git(tmp_path, "clone", "-q", "--recurse-submodules", str(origin), "clone").returncode == 0
    )

    (sub / "f").write_text("2")
    _git(sub, "commit", "-q", "-am", "2")
    _git(origin / "data" / "private", "pull", "-q", "origin", "main")
    _git(origin, "commit", "-q", "-am", "move the submodule pointer")

    # The private repository is now unreadable to the default identity (as on prod).
    sub.rename(tmp_path / "private_gone")
    return clone


def test_plain_fetch_recurses_and_fails(tmp_path):
    """The failure mode itself, so the test below cannot pass for a reason other than the flag."""
    clone = _prod_clone_after_a_pointer_move(tmp_path)
    done = _git(clone, "fetch", "--quiet", "--prune", "origin")
    assert done.returncode != 0
    assert "submodule" in done.stderr.lower()


def test_deploy_fetch_does_not_recurse_into_the_submodule(tmp_path):
    clone = _prod_clone_after_a_pointer_move(tmp_path)
    args = _deploy_fetch_args()
    done = _git(clone, *args)
    assert done.returncode == 0, f"deploy.sh fetch {args} failed: {done.stderr}"
    assert "--no-recurse-submodules" in args
