"""deploy.sh and the private data submodule (docs/private-data.md): a key that cannot read the
private repository stops the deploy before anything is removed; a failed submodule fetch checks
the previous ref back out."""

import shlex
import subprocess
from pathlib import Path

from tests.test_deploy_csharp_removal import _blocks


def _run(tmp_path: Path, *, fail: str) -> tuple[subprocess.CompletedProcess, str, Path]:
    clone = tmp_path / "clone"
    bin_dir = clone / "osmose" / "engine_cs" / "bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "Osmose.Engine.dll").write_text("build")
    removal, _, _ = _blocks()
    log = tmp_path / "git.log"
    script = f"""set -euo pipefail
PROD_SRC={shlex.quote(str(clone))}
DEPLOY_CSHARP=1
DEPLOY_REF=v9.9.9
SHINY_HOME=/home/shiny
info() {{ echo "INFO $*"; }}
warn() {{ echo "WARN $*"; }}
error() {{ echo "ERROR $*" >&2; }}
as_shiny() {{
    if [[ "$1" != "git" ]]; then "$@"; return; fi
    echo "$*" >> {shlex.quote(str(log))}
    case " $* " in
        *" config --blob "*) echo git@github.com:o/private.git ;;
        *" ls-remote "*) [[ "{fail}" != "ls-remote" ]] ;;
        *" submodule update "*) [[ "{fail}" != "submodule" ]] ;;
        *" rev-parse HEAD "*) echo 0123456789abcdef ;;
        *" rev-parse --short HEAD "*) echo abc1234 ;;
    esac
}}
{removal}
echo "AFTER"
"""
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)
    return done, log.read_text() if log.exists() else "", bin_dir


def test_unreadable_private_repo_stops_before_anything_is_removed(tmp_path):
    done, log, bin_dir = _run(tmp_path, fail="ls-remote")
    assert done.returncode == 1 and "AFTER" not in done.stdout
    assert "Cannot read the private data repository" in done.stderr
    assert bin_dir.exists()  # the C# build was not removed
    assert " checkout " not in log  # the checkout was not changed


def test_failed_submodule_fetch_restores_the_previous_ref(tmp_path):
    done, log, _ = _run(tmp_path, fail="submodule")
    assert done.returncode == 1 and "AFTER" not in done.stdout
    checkouts = [ln for ln in log.splitlines() if " checkout " in ln]
    assert checkouts[-1].endswith("0123456789abcdef")  # back on the previous ref


def test_successful_fetch_continues(tmp_path):
    done, log, _ = _run(tmp_path, fail="none")
    assert done.returncode == 0 and "AFTER" in done.stdout, done.stderr
    assert "submodule update --init --force --quiet data/private" in log
