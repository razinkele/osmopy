"""Inline out-of-range messages for schema-generated inputs (UI analysis M5).

``render_field`` registers each bounded numeric input here as it renders it. One shiny-validate
``InputValidator`` per browser session then shows "Must be between …" under any input whose
value leaves the field's schema range, as the user types.

A rule is attached only once its input exists on the client: shiny-validate reads every rule's
input on each pass, and reading an input the browser has not sent yet raises a SilentException,
which it would report as "An unexpected error occurred".
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from shiny import reactive
from shiny.session import get_current_session, session_context

from osmose.schema.base import OsmoseField, ParamType

if TYPE_CHECKING:
    from collections.abc import Callable

    from shiny.session import Session

_ATTR = "_osm_bounds_validation"


def _fmt(v: float) -> str:
    return f"{v:g}"


def bounds_rule(field: OsmoseField) -> Callable[[Any], str | None] | None:
    """The check for ``field``'s schema range, or None when the field has no numeric bounds."""
    if field.param_type not in (ParamType.FLOAT, ParamType.INT):
        return None
    lo, hi = field.min_val, field.max_val
    if lo is None and hi is None:
        return None
    unit = f" {field.unit}" if field.unit else ""
    if lo is not None and hi is not None:
        msg = f"Must be between {_fmt(lo)} and {_fmt(hi)}{unit}."
    elif lo is not None:
        msg = f"Must be at least {_fmt(lo)}{unit}."
    else:
        msg = f"Must be at most {_fmt(hi)}{unit}."  # type: ignore[arg-type]

    def rule(value: Any) -> str | None:
        if value is None or value == "":
            return None  # an emptied box is not out of range; the sync keeps the old value
        try:
            x = float(value)
        except (TypeError, ValueError):
            return None  # text inputs (multi-value, unrepresentable) are reported elsewhere
        if (lo is not None and x < lo) or (hi is not None and x > hi):
            return msg
        return None

    return rule


class _SessionBounds:
    def __init__(self, root: Session) -> None:
        from shiny_validate import InputValidator  # imported lazily: only a live session needs it

        self._iv = InputValidator()
        self._pending: reactive.Value[dict[tuple[int, str], tuple[Session, Callable]]] = (
            reactive.Value({})
        )
        self._attached: set[tuple[int, str]] = set()

        @reactive.effect
        def _attach() -> None:
            pending = self._pending()
            done = []
            for key, (sess, rule) in pending.items():
                if key[1] in sess.input:  # depends on the input, so this reruns when it arrives
                    with reactive.isolate():
                        _add_rule(self._iv, sess, key[1], rule)
                    done.append(key)
            if done:
                with reactive.isolate():
                    rest = {k: v for k, v in self._pending().items() if k not in done}
                self._attached.update(done)
                self._pending.set(rest)

        self._iv.enable()

    def register(self, session: Session, input_id: str, rule: Callable) -> None:
        key = (id(session), input_id)
        if key in self._attached:
            return
        with reactive.isolate():
            pending = dict(self._pending())
        if key not in pending:
            pending[key] = (session, rule)
            self._pending.set(pending)


def _add_rule(iv: Any, session: Session, input_id: str, rule: Callable) -> None:
    # add_rule records the CURRENT session, which decides the input's namespace.
    with session_context(session):
        iv.add_rule(input_id, rule)


def register_bounds(field: OsmoseField, input_id: str) -> None:
    """Validate ``input_id`` against ``field``'s range in the current session (no-op outside one)."""
    rule = bounds_rule(field)
    if rule is None:
        return
    session = get_current_session()
    if session is None:
        return
    root = session.root_scope()
    state = getattr(root, _ATTR, None)
    if state is None:
        with session_context(root):
            state = _SessionBounds(root)
        setattr(root, _ATTR, state)
    state.register(session, input_id, rule)
