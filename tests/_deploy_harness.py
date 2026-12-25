"""Run deploy.sh from its checks through the restart request, as one piece, and record what it
changed.

deploy.sh needs root, systemd, the network and the production paths, so the commands that need
them are shell functions here: ``as_shiny`` logs every call and fakes git, pip and the env's
python; ``systemctl`` logs; ``find`` answers the root-owned check. Everything else runs for real
in a temporary directory: the C# build, the JARs, the served symlink and the unit file are real
files, so a test reads what the script left behind, not what it said.

The script's own variable block runs first and only the paths are overridden afterwards, so a
reordering that reads a variable before the line that sets it fails here under ``set -u``, as it
would on the server.
"""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[1] / "deploy.sh"
NEW_REF = "v9.9.9"
PREVIOUS = "0123456789abcdef"
AS_SHINY = 'as_shiny() { (cd / && setsid -w runuser -u shiny -- env HOME="$SHINY_HOME" "$@"); }\n'
# The slice ends after Step 4 has asked for the restart and deleted the set-aside build, before
# it waits for the service: the undo is disarmed only just before that request.
END = "# Wait for it to be ready\n"

# FAIL lists what goes wrong, space-separated: fetch, ref, key, root_owned, link_is_dir (checks);
# mv_bin, checkout, submodule, enable (after the first change); TERM_at_checkout, INT_at_checkout,
# HUP_at_checkout (that signal, right after the checkout); TERM_during_checkout, INT_during_checkout,
# HUP_during_checkout (that signal while the checkout still runs as its own process in its own
# session, as as_shiny's setsid does); TERM_during_fetch, INT_during_fetch, HUP_during_fetch and the
# same _during_pip (that signal while the fetch, or a Step 0 install, runs that way);
# INT_at_restart_request (Ctrl-C just as Step 4 asks systemctl for the restart); restart_fails
# (that request fails);
# TERM_after_mv (right after the C# build is moved aside);
# rm_bin_back (the undo cannot clear osmose/engine_cs/bin before moving the build back);
# checkout_back, no_head (the undo cannot check the previous ref out, or never learnt it). Empty
# for none. SIGNAL_AT=k sends INT when the k-th logged call (as_shiny or systemctl) returns.
STUBS = r"""
info() { echo "INFO $*"; }
warn() { echo "WARN $*"; }
error() { echo "ERROR $*" >&2; }
fails() { [[ " $FAIL " == *" $1 "* ]]; }
# signal_during SIG [VALUE FILE]: SIG arrives while a command runs in its own session, as as_shiny
# runs every command. A handshake orders it, not timing: the command starts, then SIG is sent, then
# the command may end, writing VALUE to FILE as it does. The hold after SIG lets a script that does
# not wait for the command (no trap) run ahead of it, as it would on the server. Bounded: a lost
# step fails the test rather than hanging it.
signal_during() {
    local ready="$LOG.ready.$RANDOM" sent="$LOG.sent.$RANDOM"
    (
        for _ in $(seq 250); do [[ -e "$ready" ]] && break; sleep 0.02; done
        kill -"$1" $$
        touch "$sent"
    ) &
    setsid -w bash -c '
        touch "$1"
        for _ in $(seq 250); do [[ -e "$2" ]] && break; sleep 0.02; done
        sleep 0.5
        if [[ -n "$3" ]]; then echo "$3" > "$4"; fi' _ "$ready" "$sent" "${2:-}" "${3:-}"
}
maybe_signal() {
    if [[ -n "$SIGNAL_AT" && "$(wc -l < "$LOG")" == "$SIGNAL_AT" ]]; then kill -INT $$; fi
}
as_shiny() {
    echo "$*" >> "$LOG"
    local status=0
    shiny_call "$@" || status=$?
    maybe_signal
    return "$status"
}
shiny_call() {
    local sig
    case "$1" in
        git) shift; fake_git "$@" ;;
        "$SHINY_PYTHON"|"$SHINY_PIP")
            for sig in TERM INT HUP; do
                if fails "${sig}_during_pip" && [[ " $* " == *" install "* ]]; then signal_during "$sig"; fi
            done
            return 0 ;;
        rm)
            local last
            for last in "$@"; do :; done
            if fails rm_bin_back && [[ "$last" == */osmose/engine_cs/bin ]]; then return 1; fi
            "$@" ;;
        mv)
            if fails mv_bin && [[ "$2" == */osmose/engine_cs/bin ]]; then return 1; fi
            "$@" || return $?
            if fails TERM_after_mv && [[ "$2" == */osmose/engine_cs/bin ]]; then kill -TERM $$; fi ;;
        *) "$@" ;;
    esac
}
fake_git() {
    case " $* " in
        *" fetch "*)
            local sig
            for sig in TERM INT HUP; do
                if fails "${sig}_during_fetch"; then signal_during "$sig"; fi
            done
            ! fails fetch ;;
        *" rev-parse --verify --quiet "*) ! fails ref ;;
        *" cat-file -e "*) return 0 ;;
        *" config --blob "*) echo git@github.com:o/private.git ;;
        *" ls-remote "*) ! fails key ;;
        *" rev-parse --short HEAD "*) echo abc1234 ;;
        *" rev-parse HEAD "*) if fails no_head; then return 128; fi; cat "$HEAD_FILE" ;;
        *" checkout "*)
            local target sig
            for target in "$@"; do :; done
            if fails checkout && [[ "$target" == "$NEW_REF" ]]; then return 1; fi
            if fails checkout_back && [[ "$target" != "$NEW_REF" ]]; then return 1; fi
            for sig in TERM INT HUP; do
                if fails "${sig}_during_checkout" && [[ "$target" == "$NEW_REF" ]]; then
                    signal_during "$sig" "$target" "$HEAD_FILE"
                    return 0
                fi
            done
            echo "$target" > "$HEAD_FILE"
            for sig in TERM INT HUP; do
                if fails "${sig}_at_checkout" && [[ "$target" == "$NEW_REF" ]]; then kill -"$sig" $$; fi
            done ;;
        *" submodule update "*)
            if fails submodule && [[ "$(cat "$HEAD_FILE")" == "$NEW_REF" ]]; then return 1; fi ;;
    esac
}
find() {
    if [[ " $* " == *" -user root "* ]]; then
        if fails root_owned; then echo "$PROD_SRC/.git/index"; fi
        return 0
    fi
    command find "$@"
}
systemctl() {
    if fails INT_at_restart_request && [[ "$1" == restart || "$1" == start ]]; then kill -INT $$; fi
    echo "systemctl $*" >> "$LOG"
    if fails enable && [[ "$1" == enable ]]; then return 1; fi
    if fails restart_fails && [[ "$1" == restart || "$1" == start ]]; then return 1; fi
    maybe_signal
    return 0
}
"""


@dataclass
class Deploy:
    done: subprocess.CompletedProcess
    log: list[str]
    head: str
    clone: Path
    link: Path

    @property
    def build(self) -> Path:
        return self.clone / "osmose" / "engine_cs" / "bin"

    @property
    def aside(self) -> Path:
        return self.clone / "osmose" / "engine_cs" / "bin.previous"

    def build_is_there(self) -> bool:
        return self.build.exists() or self.build.is_symlink()

    def jar(self) -> str:
        return (self.clone / "osmose-java" / "osmose.jar").read_text()

    def calls(self, needle: str) -> list[int]:
        """Positions, in the call log, of the calls that contain ``needle``."""
        return [i for i, line in enumerate(self.log) if needle in line]

    def restart_asked(self) -> bool:
        return bool(self.calls("systemctl restart ") or self.calls("systemctl start "))

    def pip_installs(self) -> list[str]:
        return [ln for ln in self.log if ln.split(" ")[0].endswith("/pip") and " install " in ln]


def parts() -> tuple[str, str]:
    """deploy.sh's variable block, and its text from after ``as_shiny`` to just after the restart
    request (``END``)."""
    text = DEPLOY.read_text()
    variables = text[text.index('APP_NAME="osmose"') : text.index("# --- Restart mode ---")]
    start = text.index(AS_SHINY) + len(AS_SHINY)
    return variables, text[start : text.index(END, start)]


def run(
    tmp_path: Path,
    *,
    fail: str = "",
    flag: str = "0",
    build: str | None = "dir",
    leftover_aside: bool = False,
    tail: str = "",
    signal_at: int | None = None,
) -> Deploy:
    """Run deploy.sh through the restart request (then ``tail``, if given) on a fake server in
    ``tmp_path``.

    ``build`` is the C# build a previous deploy left: "dir", "link" (to a directory outside the
    clone), "dangling" (a link to nothing) or None.
    """
    srv = tmp_path / "srv"
    clone = srv / "osmose-src"
    (clone / ".git").mkdir(parents=True)
    engine = clone / "osmose" / "engine_cs"
    engine.mkdir(parents=True)
    if build == "dir":
        (engine / "bin").mkdir()
        (engine / "bin" / "Osmose.Engine.dll").write_text("build")
    elif build == "link":
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "keep.txt").write_text("not part of the clone")
        (engine / "bin").symlink_to(elsewhere)
    elif build == "dangling":
        (engine / "bin").symlink_to(tmp_path / "nowhere")
    if leftover_aside:
        (engine / "bin.previous").mkdir()
        (engine / "bin.previous" / "Osmose.Engine.dll").write_text("stale")
    (clone / "osmose-java").mkdir()
    (clone / "osmose-java" / "osmose.jar").write_text("old jar")
    dev = tmp_path / "dev"
    (dev / "osmose-java").mkdir(parents=True)
    (dev / "osmose-java" / "osmose.jar").write_text("new jar")
    link = srv / "osmose"
    if "link_is_dir" in fail.split():
        link.mkdir()
    else:
        link.symlink_to(clone)
    head = tmp_path / "HEAD"
    head.write_text(PREVIOUS + "\n")
    log = tmp_path / "calls.log"

    variables, body = parts()
    q = shlex.quote
    script = f"""set -euo pipefail
LOG={q(str(log))}
HEAD_FILE={q(str(head))}
FAIL={q(fail)}
SIGNAL_AT={q("" if signal_at is None else str(signal_at))}
NEW_REF={q(NEW_REF)}
{variables}
SOURCE_DIR={q(str(dev))}
SHINY_ROOT={q(str(srv))}
LINK_PATH={q(str(link))}
PROD_SRC={q(str(clone))}
SERVICE_FILE={q(str(tmp_path / "osmose-shiny.service"))}
SHINY_HOME={q(str(tmp_path / "home-shiny"))}
{STUBS}
{body}
echo "REACHED_RESTART"
{tail}
"""
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "GIT_CONFIG_GLOBAL": str(tmp_path / "root-gitconfig"),
        "GIT_CONFIG_NOSYSTEM": "1",
        "OSMOSE_DEPLOY_REF": NEW_REF,
        "OSMOSE_DEPLOY_CSHARP": flag,
    }
    done = subprocess.run(
        ["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env
    )
    calls = log.read_text().splitlines() if log.exists() else []
    return Deploy(done, calls, head.read_text().strip(), clone, link)
