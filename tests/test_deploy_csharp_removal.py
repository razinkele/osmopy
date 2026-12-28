"""A deploy that deletes the C# engine without rebuilding it says so, and releases carry the flag.

Every deploy deletes the build a previous deploy made (a stale assembly would otherwise load
against new Python code), and only ``OSMOSE_DEPLOY_CSHARP=1`` rebuilds it. Production has had the
engine since 2026-11-21, so a deploy without the flag takes it away. Until this test's change that
showed only as ``C# engine: not built`` in the summary, the same line a server that never had the
engine prints.

deploy.sh runs from its checks up to the restart (``tests/_deploy_harness.py``), then the default
result line of Step 6 and the summary to the end of the script.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests._deploy_harness import DEPLOY, run

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / ".claude" / "skills" / "release" / "SKILL.md"

BUILT = "built from abc1234, self-tested, activated, offered by the app"


def _tail() -> tuple[str, str]:
    """Step 6's default result line, and the summary to the end of the script.

    Cut at lines the change does not touch, not at the conditions under test: a changed condition
    must fail an assertion below, not the cutting.
    """
    text = DEPLOY.read_text()
    step6 = text[text.index("# --- Step 6 (opt-in): the C# engine ---") :].splitlines(keepends=True)
    first = next(i for i, ln in enumerate(step6) if not ln.startswith("#"))
    opening = next(
        i for i, ln in enumerate(step6) if ln.startswith('if [[ "$DEPLOY_CSHARP" == "1" ]]; then')
    )
    assert first < opening
    default = "".join(step6[first:opening])
    summary = text[text.index("# --- Summary ---") :]
    return default, summary


def _deploy(tmp_path: Path, *, build: str | None, flag: str, fail: str = ""):
    """deploy.sh to the restart, then the tail. ``build`` is "dir", "link" (to a directory outside
    the clone), "dangling" (a link to nothing) or None; with the flag on, the line Step 6 writes on
    success stands in for Step 6 itself."""
    default, summary = _tail()
    step6 = f'CSHARP_RESULT="{BUILT}"' if flag == "1" else ":"
    tail = f'echo "AFTER_REMOVAL"\n{default}\n{step6}\n{summary}'
    d = run(tmp_path, fail=fail, flag=flag, build=build, tail=tail)
    return d.done, d.build_is_there(), tmp_path / "elsewhere", d


def _warnings(out: str) -> list[str]:
    return [ln for ln in out.splitlines() if ln.startswith("WARN ")]


@pytest.mark.parametrize("build", ["dir", "link", "dangling"])
def test_a_plain_deploy_that_deletes_the_engine_says_so_three_times(tmp_path, build):
    done, still_there, elsewhere, _ = _deploy(tmp_path, build=build, flag="0")
    assert done.returncode == 0, done.stderr
    assert not still_there
    out = done.stdout
    # Where it happens, in the summary, and as the last lines on the screen.
    before, _, after = out.partition("AFTER_REMOVAL")
    assert any("WITHOUT the C# engine" in w for w in _warnings(before)), before
    assert "  C# engine:   REMOVED" in after
    last = _warnings(after)
    assert last and out.rstrip().endswith(last[-1])
    dev = tmp_path / "dev"
    restore = f"sudo OSMOSE_DEPLOY_REF=v9.9.9 OSMOSE_DEPLOY_CSHARP=1 bash {dev}/deploy.sh"
    assert restore in last[-1]
    if build == "link":
        # Only the link went: mv and rm did not follow it out of the clone.
        assert (elsewhere / "keep.txt").read_text() == "not part of the clone"


def test_a_deploy_that_rebuilds_the_engine_does_not_warn(tmp_path):
    done, still_there, _, _ = _deploy(tmp_path, build="dir", flag="1")
    assert done.returncode == 0, done.stderr
    assert not still_there  # the old build goes either way; Step 6 makes the new one
    assert _warnings(done.stdout) == []
    assert "REMOVED" not in done.stdout
    assert f"  C# engine:   {BUILT}" in done.stdout


def test_a_server_that_never_had_the_engine_is_not_warned(tmp_path):
    done, still_there, _, _ = _deploy(tmp_path, build=None, flag="0")
    assert done.returncode == 0, done.stderr
    assert not still_there
    assert _warnings(done.stdout) == []
    assert "  C# engine:   not built (OSMOSE_DEPLOY_CSHARP=1 builds it)" in done.stdout


def test_a_removal_that_fails_stops_the_deploy_before_any_claim(tmp_path):
    # The old build then still matches the old ref: the deploy must stop, not go on to the
    # checkout, and must not say the build was removed. (It is moved aside, not deleted, until
    # the restart: tests/test_deploy_failure_changes_nothing.py.)
    done, still_there, _, d = _deploy(tmp_path, build="dir", flag="0", fail="mv_bin")
    assert done.returncode != 0
    assert still_there
    assert "AFTER_REMOVAL" not in done.stdout
    assert _warnings(done.stdout) == []
    assert d.calls(" checkout ") == []


def test_the_release_procedure_deploys_with_the_flag():
    """Production has the engine, so the release skill's deploy command must rebuild it."""
    commands = [
        ln.strip()
        for ln in SKILL.read_text().splitlines()
        if "bash /home/razinka/osmopy/deploy.sh" in ln and "OSMOSE_DEPLOY_REF=v{version}" in ln
    ]
    assert len(commands) == 1, commands
    assert "OSMOSE_DEPLOY_CSHARP=1" in commands[0].split("bash ")[0]
    # The name the skill sets is the one deploy.sh reads.
    assert 'DEPLOY_CSHARP="${OSMOSE_DEPLOY_CSHARP:-0}"' in DEPLOY.read_text()


@pytest.mark.parametrize("flag", ["0", "1"])
def test_an_unknown_ref_stops_the_deploy_before_the_engine_is_deleted(tmp_path, flag):
    """A deploy run before its tag is pushed (2026: v1.5.0, v1.7.0, v1.8.0, v1.63.3) stops at the
    ref check. The build must still be there then: the old process goes on running, and
    offering it."""
    done, still_there, _, d = _deploy(tmp_path, build="dir", flag=flag, fail="ref")
    assert done.returncode != 0
    assert still_there, "the build was deleted for a ref that does not exist"
    assert "AFTER_REMOVAL" not in done.stdout
    assert "v9.9.9" in done.stderr and "pushed" in done.stderr
    assert d.calls(" checkout ") == []
