"""A deploy that fails before the restart leaves the running service with what it had.

Two rules, each checked on the files deploy.sh leaves behind (``tests/_deploy_harness.py``):

1. Every stop that does not need the new code comes before the first change. A deploy that stops
   at the clone, the ref, the private data key or the served path has not installed into the
   shared env, copied a JAR, moved the C# build or checked anything out. CodeRabbit on #527: Step 0
   used to run first, so a deploy of a tag not yet pushed (2026-12-25 12:22, v1.63.3) could raise
   shiny_deckgl in the env AQUABC and CENOP share, and then stop.
2. From the first change the running service can see until the restart, any failure puts back the
   previous ref, its private data and its C# build. Until this change a failed submodule fetch
   checked the previous ref back out without the build it had deleted, so the old process went on
   offering an engine whose files were gone.
"""

from __future__ import annotations

import pytest

from tests._deploy_harness import NEW_REF, PREVIOUS, run

CHECK_STOPS = {
    "fetch": "",
    "ref": "pushed",
    "key": "Cannot read the private data repository",
    "root_owned": "Root-owned files",
    "link_is_dir": "exists and is not a symlink",
}


@pytest.mark.parametrize("fail", list(CHECK_STOPS))
@pytest.mark.parametrize("flag", ["0", "1"])
def test_a_deploy_that_stops_at_a_check_has_changed_nothing(tmp_path, fail, flag):
    d = run(tmp_path, fail=fail, flag=flag)
    assert d.done.returncode != 0
    assert CHECK_STOPS[fail] in d.done.stderr
    assert d.pip_installs() == [], "the shared env was changed before the deploy stopped"
    assert d.jar() == "old jar", "a JAR was replaced before the deploy stopped"
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"
    assert not d.aside.exists()
    assert d.head == PREVIOUS and d.calls(" checkout ") == []
    assert "REACHED_RESTART" not in d.done.stdout


@pytest.mark.parametrize("fail", ["checkout", "submodule", "enable"])
@pytest.mark.parametrize("flag", ["0", "1"])
def test_a_failure_after_the_first_change_puts_the_previous_state_back(tmp_path, fail, flag):
    d = run(tmp_path, fail=fail, flag=flag)
    assert d.done.returncode != 0
    assert "REACHED_RESTART" not in d.done.stdout
    assert d.calls("systemctl restart") == [] and d.calls("systemctl start") == []
    assert d.head == PREVIOUS
    assert (d.build / "Osmose.Engine.dll").read_text() == "build", "the C# build was not put back"
    assert not d.aside.exists()
    assert "previous ref" in d.done.stderr and "INCOMPLETE" not in d.done.stderr
    if fail != "checkout":
        # The private data go back with the ref: the old process reads them.
        last_checkout = d.calls(f" checkout --quiet --force --detach {PREVIOUS}")[-1]
        assert any(i > last_checkout for i in d.calls(" submodule update "))


@pytest.mark.parametrize(("signal", "code"), [("TERM", 143), ("INT", 130), ("HUP", 129)])
@pytest.mark.parametrize("where", ["fetch", "pip"])
def test_an_interrupt_before_the_switch_stops_the_deploy(tmp_path, where, signal, code):
    """as_shiny runs the fetch and Step 0's pip in their own session, so the signal does not reach
    them. With no INT trap, bash then ignored Ctrl-C (the command did not die of it) and the deploy
    went on to the switch and the restart. Now it stops once that command has returned, with the
    code its trap sets: a shell killed outright would show as a negative returncode here."""
    d = run(tmp_path, fail=f"{signal}_during_{where}")
    assert d.done.returncode == code
    assert "REACHED_RESTART" not in d.done.stdout
    assert d.calls(" checkout ") == []
    assert d.head == PREVIOUS
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"
    assert d.jar() == "old jar"
    if where == "fetch":
        assert d.pip_installs() == []


def test_an_interrupt_at_any_call_leaves_the_previous_state_or_a_restart(tmp_path):
    """Ctrl-C as each logged call returns in turn, from the first check to the call after the
    restart request. Every stop must leave either the previous state (ref, data, C# build, and an
    exit that says it stopped) or a restart already asked for, never the old process on the new
    files with nothing to put them back. Three review rounds each found one more such position by
    hand (CodeRabbit on #530); this walks all of them."""
    clean = run(tmp_path / "clean")
    assert clean.done.returncode == 0, clean.done.stderr
    assert clean.restart_asked()
    bad = []
    for k in range(1, len(clean.log) + 1):
        d = run(tmp_path / f"at{k}", signal_at=k)
        if d.restart_asked():
            ok = d.head == NEW_REF and not d.aside.exists()
        else:
            ok = (
                d.done.returncode == 130
                and d.head == PREVIOUS
                and (d.build / "Osmose.Engine.dll").is_file()
                and (d.build / "Osmose.Engine.dll").read_text() == "build"
                and not d.aside.exists()
            )
        if not ok:
            bad.append(
                f"call {k} ({clean.log[k - 1].split(' /')[0]}): rc {d.done.returncode}, head {d.head}"
            )
    assert bad == []


def test_an_interrupt_as_the_restart_is_asked_for_is_ignored(tmp_path):
    """From just before the undo is disarmed until the set-aside build is deleted, an interrupt is
    ignored: it can neither stop the deploy between the disarm and the request nor kill systemctl
    before it has asked."""
    d = run(tmp_path, fail="INT_at_restart_request")
    assert d.done.returncode == 0 and "REACHED_RESTART" in d.done.stdout
    assert d.restart_asked()
    assert d.head == NEW_REF
    assert not d.aside.exists()


def test_a_failed_restart_request_is_reported_not_undone(tmp_path):
    """Once the restart has been asked for, an undo would serve the previous ref's files to a
    process systemd is already restarting."""
    d = run(tmp_path, fail="restart_fails")
    assert d.done.returncode == 1
    assert d.restart_asked()  # asked for, and failed
    assert d.head == NEW_REF
    assert "putting the previous state back" not in d.done.stderr  # the undo's first line
    # The request alone does not say which ref the service runs, so the deploy says so, and keeps the
    # previous ref's C# build for whoever makes the service and the checkout agree again.
    assert "whether the service runs it is unknown" in d.done.stderr
    assert (d.aside / "Osmose.Engine.dll").read_text() == "build"
    assert "bin.previous" in d.done.stderr


@pytest.mark.parametrize("signal", ["TERM", "INT", "HUP"])
def test_an_interrupted_switch_puts_the_previous_state_back(tmp_path, signal):
    """Ctrl-C (INT), a dropped ssh session (HUP) or a kill (TERM) in the switch, between two
    commands: the signal's trap exits at once, and the EXIT trap runs the undo."""
    d = run(tmp_path, fail=f"{signal}_at_checkout")
    assert d.done.returncode != 0
    assert "REACHED_RESTART" not in d.done.stdout
    assert d.head == PREVIOUS
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"
    assert "previous ref" in d.done.stderr and "INCOMPLETE" not in d.done.stderr


@pytest.mark.parametrize("signal", ["TERM", "INT", "HUP"])
def test_a_signal_while_a_git_command_runs_waits_for_it(tmp_path, signal):
    """as_shiny runs git in its own session (setsid), so the signal does not reach it. Unless the
    script traps the signal, bash ran the undo at once, while that git command was still
    running: the undo checked the previous ref out, and the checkout still running then put the
    new ref back over it (CodeRabbit on #530)."""
    d = run(tmp_path, fail=f"{signal}_during_checkout")
    assert d.done.returncode != 0
    assert d.head == PREVIOUS, "the undo ran before the running checkout had finished"
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"
    assert "previous ref" in d.done.stderr and "INCOMPLETE" not in d.done.stderr


def test_a_signal_right_after_the_build_is_moved_aside_puts_it_back(tmp_path):
    d = run(tmp_path, fail="TERM_after_mv")
    assert d.done.returncode != 0
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"
    assert not d.aside.exists()
    assert d.head == PREVIOUS and d.calls(" checkout ") == []


@pytest.mark.parametrize("fail", ["submodule checkout_back", "submodule no_head"])
def test_an_undo_that_cannot_put_the_ref_back_says_so(tmp_path, fail):
    d = run(tmp_path, fail=fail)
    assert d.done.returncode != 0
    assert "INCOMPLETE" in d.done.stderr
    assert "Checked the previous ref" not in d.done.stderr
    # The previous build goes back only with its ref: beside the new code it is the stale
    # assembly the move exists to prevent (CodeRabbit on #530). It waits in bin.previous.
    assert not d.build_is_there()
    assert (d.aside / "Osmose.Engine.dll").read_text() == "build"
    assert "bin.previous" in d.done.stderr
    if "checkout_back" in fail:
        # The private data must not be moved while the clone is still on the new ref.
        back = d.calls(f" checkout --quiet --force --detach {PREVIOUS}")[-1]
        assert not any(i > back for i in d.calls(" submodule update "))


def test_an_undo_that_cannot_clear_bin_leaves_the_build_aside(tmp_path):
    """mv onto an existing bin/ would put the build inside it, so the move back runs only once
    the rm worked (CodeRabbit on #530)."""
    d = run(tmp_path, fail="submodule rm_bin_back")
    assert d.done.returncode != 0
    assert d.head == PREVIOUS
    assert "INCOMPLETE" in d.done.stderr
    assert (d.aside / "Osmose.Engine.dll").read_text() == "build"
    assert not (d.build / "bin.previous").exists()


def test_a_leftover_from_an_interrupted_deploy_is_cleared_and_never_restored(tmp_path):
    d = run(tmp_path, fail="submodule", leftover_aside=True)
    assert d.done.returncode != 0
    assert (d.build / "Osmose.Engine.dll").read_text() == "build"
    assert not d.aside.exists()


@pytest.mark.parametrize("flag", ["0", "1"])
def test_a_deploy_that_reaches_the_restart(tmp_path, flag):
    d = run(tmp_path, flag=flag)
    assert d.done.returncode == 0, d.done.stderr
    assert "REACHED_RESTART" in d.done.stdout
    assert d.head == NEW_REF
    assert d.jar() == "new jar"
    assert not d.build_is_there() and not d.aside.exists()  # Step 6 builds the new one
    assert d.link.resolve() == d.clone.resolve()
    # Every check ran before the first install into the shared env.
    first_install = d.log.index(d.pip_installs()[0])
    for check in (" fetch ", " rev-parse --verify --quiet ", " ls-remote "):
        assert d.calls(check) and max(d.calls(check)) < first_install, check
