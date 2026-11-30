"""Every GitHub Actions step is either a `uses` step or a `run` step, and only `uses` takes `with`.

GitHub rejects a workflow file containing a malformed step, and a rejected file runs NONE of its
jobs. Nothing fails loudly: the run shows "a workflow file issue" and no tests. On 2026-11-30 the
private-data fetch step was inserted between `actions/checkout` and that step's `with: ref:` in
visual.yml, so the `with` hung off a `run` step and the visual-regression workflow silently stopped
running from 91bdb8e7 until it was caught.
"""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = sorted(
    (Path(__file__).resolve().parent.parent / ".github" / "workflows").glob("*.y*ml")
)


def _bad_steps(doc: dict) -> list[str]:
    bad = []
    for job_name, job in (doc.get("jobs") or {}).items():
        for i, step in enumerate(job.get("steps") or []):
            kinds = ("uses" in step) + ("run" in step)
            if kinds != 1 or ("run" in step and "with" in step):
                bad.append(f"{job_name} step {i} ({step.get('name', '?')}): keys {sorted(step)}")
    return bad


def test_there_are_workflows():
    assert WORKFLOWS


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_step_is_well_formed(path):
    assert _bad_steps(yaml.safe_load(path.read_text())) == []


def test_the_check_catches_a_with_on_a_run_step():
    broken = {"jobs": {"j": {"steps": [{"name": "x", "run": "echo", "with": {"ref": "main"}}]}}}
    assert _bad_steps(broken)
