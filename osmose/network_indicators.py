"""Ecological network analysis (ENA) indicators of the trophic flow network.

Whole-food-web indicators from information theory (Ulanowicz 2004), computed from the
predator-prey flows an OSMOSE run records, after Ito et al. (2023), "Detection of fishing pressure
using ecological network indicators derived from ecosystem models", Ecological Indicators 147,
110011, https://doi.org/10.1016/j.ecolind.2023.110011. Their equations follow the enaR package
(Borrett & Lau 2014); this module computes them in Python, no R needed.

**Flows.** ``T_ij`` (prey ``i`` -> predator ``j``) is the biomass predator ``j`` ate of ``i``, read
directly from the ``predatorPressure`` output (per-step mean tonnes over each recording window;
focal, background and resource prey; focal and background predators). Ito et al. had to
reconstruct eaten biomass from mortality rates as ``N (1 - exp(-M))``; do NOT do that with this
engine's outputs: a mortality-rate row is a SUM of per-step rates over the window, so
``1 - exp(-annual sum)`` is not the fraction eaten (CLAUDE.md, "Mortality-rate outputs are SUMS").

**Boundary flows.** The engine does not resolve respiration, egestion or the import of primary
production, so each compartment is balanced the way Ito et al. balanced OSMOSE (donor method):
where a compartment passes on more than it receives (always the forced resources, which receive
nothing) the difference is an IMPORT; where it receives more than it passes on, the difference is
one combined EXPORT (respiration + fishing + other mortality + growth, as in their Table 1; Fath
et al. 2007 merge respiration and export the same way). Every compartment is then at steady state.

**Limits** (as in the paper): no detritus compartment, so no cycling indicators (Finn cycling
index) and no Lindeman spine; the indicators describe the network the model resolves, and their
absolute values depend on how the food web is aggregated (Abarca-Arenas & Ulanowicz 2002) — compare
runs of one configuration, not configurations with each other. ``predatorPressure`` is biomass, so
egg and young-of-year predation, which removes little weight, barely registers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from osmose.trophic_network import _ENGINE_META_COLS, _split_species

#: Indicator names, in the order of Ito et al.'s Table 2.
INDICATORS = ("TSTp", "AMI", "H", "OH", "DC", "A_DC", "R_DC", "APL", "C")

#: Display label and one-line meaning per indicator (Results page, reports).
INDICATOR_INFO: dict[str, tuple[str, str]] = {
    "TSTp": ("Total system throughput", "all energy moved through the food web (flow units)"),
    "AMI": ("Average mutual information", "how organised the flows are (bits)"),
    "H": ("Flow diversity", "how many and how even the flows are (bits)"),
    "OH": ("Overhead", "unorganised, parallel part of the capacity (flow units x bits)"),
    "DC": ("Development capacity", "upper limit of organisation, TSTp x H (flow units x bits)"),
    "A_DC": ("Relative ascendency (A/DC)", "share of the capacity that is organised"),
    "R_DC": ("Relative redundancy (R/DC)", "share in parallel internal paths: resilience"),
    "APL": ("Average path length", "steps an imported unit takes before leaving"),
    "C": ("Connectance", "realised share of possible links"),
}


@dataclass(frozen=True)
class FlowNetwork:
    """A balanced flow network: internal flows plus one import and one export per compartment.

    ``flows[i, j]`` is the flow from compartment ``i`` to ``j`` (prey to predator), in the unit of
    the source (tonnes per time step for ``predatorPressure``).
    """

    names: tuple[str, ...]
    flows: NDArray[np.float64]
    imports: NDArray[np.float64]
    exports: NDArray[np.float64]


@dataclass(frozen=True)
class NetworkIndicators:
    """The ENA indicators of one flow network (Ito et al. 2023, Table 2).

    TSTp: total system throughput, sum of every flow incl. imports and exports.
    AMI: average mutual information (bits), how constrained / organised the flows are.
    H: flow diversity (bits), Shannon diversity of all flows.
    OH: overhead, ``DC - A``: the unorganised (parallel, redundant) part of the capacity.
    DC: development capacity, ``TSTp * H``.
    A_DC: relative ascendency ``A / DC`` with ``A = TSTp * AMI``.
    R_DC: relative redundancy, internal overhead over ``DC``.
    APL: average path length, total throughflow over total import.
    C: connectance, internal links over compartments squared.
    """

    TSTp: float
    AMI: float
    H: float
    OH: float
    DC: float
    A_DC: float
    R_DC: float
    APL: float
    C: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def balance_network(names, flows) -> FlowNetwork:
    """Add the donor-method imports and exports that put every compartment at steady state."""
    f = np.asarray(flows, dtype=np.float64)
    if f.ndim != 2 or f.shape[0] != f.shape[1] or f.shape[0] != len(names):
        raise ValueError(f"flows must be square with one row per name, got {f.shape}")
    if (f < 0).any() or not np.isfinite(f).all():
        raise ValueError("flows must be finite and non-negative")
    net_out = f.sum(axis=1) - f.sum(axis=0)  # passes on minus receives
    return FlowNetwork(
        names=tuple(names),
        flows=f,
        imports=np.clip(net_out, 0.0, None),
        exports=np.clip(-net_out, 0.0, None),
    )


def _xlog2(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """log2 where positive, 0 elsewhere (the 0 log 0 = 0 convention)."""
    out = np.zeros_like(x)
    pos = x > 0
    out[pos] = np.log2(x[pos])
    return out


def compute_indicators(network: FlowNetwork) -> NetworkIndicators:
    """ENA indicators of a balanced network (enaR's information-theory and flow indices).

    The full matrix has a source row (imports), the compartments, and one sink column (combined
    exports). Raises ValueError on a network with no flow at all.
    """
    n = len(network.names)
    full = np.zeros((n + 2, n + 2))
    full[0, 1 : n + 1] = network.imports
    full[1 : n + 1, 1 : n + 1] = network.flows
    full[1 : n + 1, n + 1] = network.exports
    tst = float(full.sum())
    if tst <= 0:
        raise ValueError("the network carries no flow")
    t_out = full.sum(axis=1, keepdims=True)  # T_i.
    t_in = full.sum(axis=0, keepdims=True)  # T_.j
    pos = full > 0
    denom = np.where(pos, t_out * t_in, 1.0)

    ami = float((full / tst * _xlog2(np.where(pos, full * tst / denom, 0.0))).sum())
    h = float(-(full / tst * _xlog2(full / tst)).sum())
    dc = tst * h
    asc = tst * ami
    # Overhead term per flow: -T_ij log2(T_ij^2 / (T_i. T_.j)); internal = compartment-to-compartment.
    oh_terms = -full * _xlog2(np.where(pos, full**2 / denom, 0.0))
    internal_oh = float(oh_terms[1 : n + 1, 1 : n + 1].sum())

    throughflow = float(network.flows.sum() + network.imports.sum())  # sum of compartment inflows
    boundary = float(network.imports.sum())
    links = int((network.flows > 0).sum())
    return NetworkIndicators(
        TSTp=tst,
        AMI=ami,
        H=h,
        OH=dc - asc,
        DC=dc,
        A_DC=asc / dc if dc > 0 else float("nan"),
        R_DC=internal_oh / dc if dc > 0 else float("nan"),
        APL=throughflow / boundary if boundary > 0 else float("nan"),
        C=links / n**2 if n else float("nan"),
    )


def flow_matrix(pressure: pd.DataFrame) -> tuple[list[str], NDArray[np.float64]]:
    """Mean prey -> predator flow matrix over the rows of a ``predatorPressure`` frame.

    ``pressure`` is the long layout (``Time``, ``Prey``, one column per predator); pass it already
    cut to the window you want. Java's size-stage columns (``cod in [0,10[``) are summed to the
    species, so both engines' outputs work. A prey that is also a predator is one compartment
    (its cannibalism is a self-loop). Compartments: predators first, then prey-only groups.
    """
    if pressure.empty:
        raise ValueError("empty predatorPressure frame")
    times = pressure["Time"].to_numpy()
    n_times = len(np.unique(times))
    # The results reader appends label columns (``species`` = "all"): predators are the rest.
    pred_cols = [str(c) for c in pressure.columns if c not in _ENGINE_META_COLS]
    preds = [_split_species(c) for c in pred_cols]
    preys = [_split_species(str(p)) for p in pressure["Prey"].to_numpy()]
    values = pressure[pred_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    values = np.nan_to_num(values, nan=0.0)

    names = list(dict.fromkeys(preds))
    names += [p for p in dict.fromkeys(preys) if p not in names]
    idx = {n: i for i, n in enumerate(names)}
    flows = np.zeros((len(names), len(names)))
    pred_idx = np.array([idx[p] for p in preds], dtype=np.intp)
    for r, prey in enumerate(preys):
        np.add.at(flows[idx[prey]], pred_idx, values[r])
    flows /= n_times
    return names, flows


def network_indicators(
    pressure: pd.DataFrame, last_years: float | None = None
) -> NetworkIndicators:
    """ENA indicators of the mean flow network of a ``predatorPressure`` frame.

    ``last_years`` keeps only rows in the final ``last_years`` of model time (Ito et al. averaged
    the last 20 years of a 120-year run); ``None`` uses every row.
    """
    df = pressure
    if last_years is not None:
        t = df["Time"].to_numpy(dtype=np.float64)
        df = df.loc[t > t.max() - last_years]
    names, flows = flow_matrix(df)
    return compute_indicators(balance_network(names, flows))


def network_indicators_timeseries(pressure: pd.DataFrame) -> pd.DataFrame:
    """One row of indicators per recorded time (columns ``Time`` + ``INDICATORS``).

    A time whose network carries no flow (nothing eaten) gives NaN indicators.
    """
    rows: list[dict[str, float]] = []
    times = pressure["Time"].to_numpy(dtype=np.float64)
    for t in np.unique(times):
        try:
            vals: dict[str, float] = network_indicators(pressure.loc[times == t]).as_dict()
        except ValueError:
            vals = {k: float("nan") for k in INDICATORS}
        rows.append({"Time": float(t), **vals})
    return pd.DataFrame(rows, columns=["Time", *INDICATORS])


def results_network_indicators(results, last_years: float | None = None) -> NetworkIndicators:
    """ENA indicators of an ``OsmoseResults`` run (needs ``output.diet.pressure.enabled``)."""
    pressure = results.predator_pressure()
    if pressure is None or pressure.empty:
        raise ValueError(
            "no predatorPressure output: enable output.diet.pressure.enabled for this run"
        )
    return network_indicators(pressure, last_years=last_years)
