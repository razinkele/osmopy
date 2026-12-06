"""Browser tests close the startup changelog modal through a retrying helper, never one click.

Bootstrap ignores a dismiss while a modal is still fading in, and Playwright's ``to_be_visible``
is satisfied during that fade. One close click can therefore be swallowed, leaving the modal
(and its backdrop) up for the rest of the test. The retrying helpers are
``tests/_e2e_support.dismiss_changelog_modal`` and ``tests/_e2e_feedback_env.dismiss_modal``.
``test_e2e_docs.py`` still clicked once and failed that way on the v1.55.0 release PR
(2026-12-06).
"""

from __future__ import annotations

from pathlib import Path

TESTS = Path(__file__).resolve().parent


def test_no_browser_test_closes_the_changelog_modal_with_a_single_click():
    offenders = [
        path.name
        for path in sorted(TESTS.glob("test_e2e_*.py"))
        if "#changelogModal [data-bs-dismiss" in path.read_text(encoding="utf-8")
    ]
    assert offenders == [], f"use dismiss_changelog_modal (tests/_e2e_support.py): {offenders}"


def test_the_helper_retries_the_close_click():
    source = (TESTS / "_e2e_support.py").read_text(encoding="utf-8")
    body = source[source.index("def dismiss_changelog_modal") :]
    assert "for _ in range(" in body and "close.click(" in body
