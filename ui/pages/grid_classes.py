"""How a map's values are sorted into colour classes, and what the legend calls each class.

For the Domain map's data overlay: ``grid_map_layers.overlay_layer`` colours the cells by class
and lists the classes in the legend, so that a colour on the map always has a row naming the
values it stands for. Nothing here raises on a value it cannot place (the map effect does not
catch errors): a NaN gets no class, and the cell holding it is not drawn.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np
from shiny_deckgl import color_range  # type: ignore[import-untyped]

from ui.pages.spatial_colors import ALPHA, N_BINS, VIRIDIS

# The Domain page's words for the whole map's classes (``value_classes`` over every time step):
# they share out the map's distinct values, not its cells, and not those of one time step.
WHOLE_MAP_BUTTON = "Even share of values, whole map"
WHOLE_MAP_NOTE = (
    "Even share of values: over all its time steps, the map's different values are shared out "
    "evenly among the colours, so one time step may use only a few of them. A value that many "
    "cells hold counts once, so one colour can cover far more cells than another. To see how "
    "the values change inside one area, zoom to it and press the first button."
)
# While the map has not got the whole map's classes asked for: true while the update is on its
# way, and after one that failed (the page then shows a warning and the map keeps its classes).
WHOLE_MAP_PENDING_NOTE = (
    "The whole map's classes are asked for, and the map has not got them yet. If this note "
    "stays, press the button again."
)


def class_controls_state(
    corners: tuple[float, float, float, float] | None,
    view_in_use: bool | None,
    whole_map_pending: bool,
) -> tuple[str, bool]:
    """The note under the Domain map's class buttons, and whether the whole-map button is off.

    Both describe the classes the map GOT, not the ones last asked for: an update that fails
    leaves the browser with the map it had, and a note or a disabled button that followed the
    press would describe a map the reader does not see. ``corners`` is the view asked for (west,
    south, east, north; None: the whole map), ``view_in_use`` whether the map got that view's
    classes (None: not yet), ``whole_map_pending`` whether the whole map's classes were asked for
    since the map last got them.
    """
    if corners is None:
        if whole_map_pending:
            return WHOLE_MAP_PENDING_NOTE, False
        return WHOLE_MAP_NOTE, True
    west, south, east, north = corners
    where = f"{south:.2f} to {north:.2f} N, {west:.2f} to {east:.2f} E"
    if view_in_use is None:
        return f"Working out the classes of the cells from {where}.", False
    if view_in_use:
        return (
            "Equal steps between the lowest and the highest value of the cells from "
            f"{where}: a change of colour is the same change of value everywhere."
        ), False
    return (
        f"The view taken ({where}) holds no cell of this overlay, or one value only, so the "
        "colours are still the whole map's."
    ), False


class ValueClass(NamedTuple):
    """One colour class: the values it holds, its colour and its legend label.

    ``lo == hi`` is the class of that single value; otherwise the class holds ``lo <= v < hi``.
    """

    lo: float
    hi: float
    color: list[int]  # RGBA
    label: str


def _ramp(k: int) -> list[list[int]]:
    """``k`` colours along the viridis ramp; a single class takes the ramp's middle colour."""
    if k == 1:
        return [[*color_range(3, VIRIDIS)[1][:3], ALPHA]]
    return [[*c[:3], ALPHA] for c in color_range(k, VIRIDIS)]


def _texts(numbers: Any) -> list[str]:
    """The numbers as short text: four digits as in the tooltip, more where two would read alike."""
    for digits in range(4, 17):
        texts = [f"{float(x):.{digits}g}" for x in numbers]
        if len(set(texts)) == len(texts):
            return texts
    return [repr(float(x)) for x in numbers]


def value_classes(reference: Any) -> list[ValueClass]:
    """The colour classes of a map, from the values it can show (NaN is ignored).

    * Up to ``N_BINS`` distinct values (movement and distribution maps, a constant field): one
      class per value.
    * More: classes that share out the DISTINCT values evenly, bounded by values of the map. On
      a field with no repeated value these are quantile bins. Counting each value once is what
      keeps a value held by most cells (a background level) from tying the bin edges together,
      which draws the whole map in one colour.

    The end classes of a binned map are open (``< a`` and ``≥ b``), so they hold any value
    outside the reference too. No two classes share a label.
    """
    values = np.asarray(reference, dtype=float).ravel()
    distinct = np.unique(values[~np.isnan(values)])
    if distinct.size == 0:
        return []
    if distinct.size <= N_BINS:
        colors, texts = _ramp(distinct.size), _texts(distinct)
        return [ValueClass(float(v), float(v), colors[i], texts[i]) for i, v in enumerate(distinct)]
    finite = distinct[np.isfinite(distinct)]
    k = min(N_BINS, finite.size)
    inner = [float(edge) for edge in finite[(np.arange(1, k) * finite.size) // k]]
    texts = _texts(inner)
    labels = [
        f"< {texts[0]}",
        *(f"{a} \u2013 {b}" for a, b in pairwise(texts)),
        f"\u2265 {texts[-1]}",
    ]
    bounds = [-math.inf, *inner, math.inf]
    colors = _ramp(k)
    return [
        ValueClass(bounds[i], bounds[i + 1], colors[i], label) for i, label in enumerate(labels)
    ]


def step_classes(reference: Any) -> list[ValueClass]:
    """``N_BINS`` colour classes of equal width, from the lowest to the highest value given.

    For the cells in view: a change of colour is then the same change of value everywhere, so
    a gradient shows as bands. (``value_classes`` shares out the values evenly instead, which
    puts most of the colours where most of the cells are, and one colour on a short stretch
    that runs through many values.)

    The end classes are open, so they hold any value outside the reference too. NaN and
    infinite values are ignored. Empty when there are no two different values to step between.
    """
    values = np.asarray(reference, dtype=float).ravel()
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return []
    lo, hi = float(finite.min()), float(finite.max())
    inner = [lo + (hi - lo) * i / N_BINS for i in range(1, N_BINS)]
    texts = _texts(inner) if lo < hi else []
    # Two values a rounding apart give edges that do not rise: no classes to make of them
    if not all(a < b for a, b in pairwise([lo, *inner, hi])) or len(set(texts)) < len(texts):
        return []
    labels = [
        f"< {texts[0]}",
        *(f"{a} \u2013 {b}" for a, b in pairwise(texts)),
        f"\u2265 {texts[-1]}",
    ]
    bounds = [-math.inf, *inner, math.inf]
    colors = _ramp(N_BINS)
    return [
        ValueClass(bounds[i], bounds[i + 1], colors[i], label) for i, label in enumerate(labels)
    ]


def classify(values: Any, classes: Sequence[ValueClass]) -> np.ndarray:
    """The index of each value's class, and -1 for a value that none of the classes holds."""
    vals = np.asarray(values, dtype=float).ravel()
    idx = np.full(vals.shape, -1, dtype=int)
    known = ~np.isnan(vals)
    if not classes or not known.any():
        return idx
    if classes[0].lo == classes[0].hi:  # one class per value
        levels = np.array([c.lo for c in classes])
        at = np.clip(np.searchsorted(levels, vals[known]), 0, len(classes) - 1)
        idx[known] = np.where(levels[at] == vals[known], at, -1)
    else:
        starts = np.array([c.lo for c in classes[1:]])
        idx[known] = np.searchsorted(starts, vals[known], side="right")
    return idx


def classed(
    values: Any, classes: Sequence[ValueClass] | None = None
) -> tuple[np.ndarray, Sequence[ValueClass]]:
    """Each value's class index (-1 for NaN) and the classes used.

    The classes given are used when they hold every value (a NetCDF variable's classes, made
    from its time steps, hold any one step). Otherwise, and when none is given, the classes are
    made from the values themselves, so that no cell is drawn in a colour the legend gives to
    other values.
    """
    vals = np.asarray(values, dtype=float).ravel()
    if classes:
        idx = classify(vals, classes)
        if not ((idx < 0) & ~np.isnan(vals)).any():
            return idx, classes
    own = value_classes(vals)
    return classify(vals, own), own
