"""Rolling-contact bearings.

* Basic life ``L10 = (C/P)^a`` million revolutions (``a = 3`` ball,
  ``10/3`` roller).
* Weibull reliability: catalog rating needed for a desired life and
  reliability, and the reliability achieved by a given bearing.
* Equivalent radial load for deep-groove ball bearings (``X``, ``Y``, ``e``
  vs ``Fa/C0``) and for paired tapered roller bearings (induced thrust).
* Variable loading (equivalent load over a duty cycle) and the reliability
  of a set of bearings.
* Selection from a catalog list, with SKF 62-series deep-groove ball bearing
  ratings built in.

SI units: N, m, rev, rad/s; lives in revolutions unless stated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np

from .units import kN, mm

__all__ = [
    "Weibull", "WEIBULL_GENERIC", "WEIBULL_TIMKEN", "LOAD_APPLICATION_FACTOR",
    "life_exponent", "l10_life", "life_hours", "rated_load_required", "reliability",
    "ball_equivalent_load", "BALL_XY_TABLE", "tapered_roller_equivalent_loads",
    "variable_load_equivalent", "system_reliability", "Bearing", "DEEP_GROOVE_02",
    "select_bearing",
]

BearingType = Literal["ball", "roller"]


@dataclass(frozen=True)
class Weibull:
    """Three-parameter Weibull life distribution in units of the rating life.

    ``x0`` guaranteed value, ``theta`` characteristic value, ``b`` shape;
    ``L10_rating`` is the rating life in revolutions that the catalog load
    ``C10`` corresponds to.
    """

    x0: float
    theta: float
    b: float
    L10_rating: float = 1e6


#: Typical manufacturer distribution for ball and cylindrical roller bearings.
WEIBULL_GENERIC = Weibull(x0=0.02, theta=4.459, b=1.483, L10_rating=1e6)
#: Tapered roller bearings rated at 90 million revolutions.
WEIBULL_TIMKEN = Weibull(x0=0.0, theta=4.48, b=1.5, L10_rating=90e6)

#: Typical load application factors ``af``.
LOAD_APPLICATION_FACTOR = {
    "precision_gearing": (1.0, 1.1),
    "commercial_gearing": (1.1, 1.3),
    "poor_bearing_seals": (1.2, 1.0),
    "machinery_no_impact": (1.0, 1.2),
    "machinery_light_impact": (1.2, 1.5),
    "machinery_moderate_impact": (1.5, 3.0),
}


def life_exponent(kind: BearingType) -> float:
    return 3.0 if kind == "ball" else 10.0 / 3.0


def l10_life(C: float, P: float, kind: BearingType = "ball") -> float:
    """Basic rating life in revolutions ``(C/P)^a 10^6``."""
    return (C / P) ** life_exponent(kind) * 1e6


def life_hours(L_rev: float, rpm: float) -> float:
    """Convert a life in revolutions to hours at ``rpm``."""
    return L_rev / (60.0 * rpm)


def rated_load_required(FD: float, LD: float, RD: float = 0.9, *,
                        kind: BearingType = "ball", af: float = 1.0,
                        dist: Weibull = WEIBULL_GENERIC, exact: bool = True) -> float:
    """Catalog rating ``C10`` needed to carry design load ``FD`` for ``LD``
    revolutions with reliability ``RD`` [N].

    ``C10 = af FD [xD / (x0 + (theta - x0) (ln 1/RD)^(1/b))]^(1/a)``; with
    ``exact=False`` the common approximation ``ln(1/R) ~ 1 - R`` is used.
    """
    a = life_exponent(kind)
    xD = LD / dist.L10_rating
    g = math.log(1 / RD) if exact else (1 - RD)
    return af * FD * (xD / (dist.x0 + (dist.theta - dist.x0) * g ** (1 / dist.b))) ** (1 / a)


def reliability(C10: float, FD: float, LD: float, *, kind: BearingType = "ball",
                af: float = 1.0, dist: Weibull = WEIBULL_GENERIC) -> float:
    """Reliability of a bearing with rating ``C10`` under ``FD`` for ``LD`` revolutions."""
    a = life_exponent(kind)
    xD = LD / dist.L10_rating
    arg = (xD * (af * FD / C10) ** a - dist.x0) / (dist.theta - dist.x0)
    if arg <= 0:
        return 1.0
    return math.exp(-arg**dist.b)


#: Deep-groove ball bearing factors: ``(Fa/C0, e, Y2)``; ``X2 = 0.56``.
BALL_XY_TABLE = [
    (0.014, 0.19, 2.30), (0.021, 0.21, 2.15), (0.028, 0.22, 1.99), (0.042, 0.24, 1.85),
    (0.056, 0.26, 1.71), (0.070, 0.27, 1.63), (0.084, 0.28, 1.55), (0.110, 0.30, 1.45),
    (0.170, 0.34, 1.31), (0.280, 0.38, 1.15), (0.420, 0.42, 1.04), (0.560, 0.44, 1.00),
]


def ball_equivalent_load(Fr: float, Fa: float, C0: float, *, V: float = 1.0
                         ) -> Tuple[float, float, float, float]:
    """Equivalent radial load of a deep-groove ball bearing.

    ``V = 1`` for inner-ring rotation, 1.2 for outer-ring rotation.

    Returns ``(Fe, X, Y, e)``; ``Fe = X V Fr + Y Fa`` (never less than ``V Fr``).
    """
    r = Fa / C0
    xs = [t[0] for t in BALL_XY_TABLE]
    rr = min(max(r, xs[0]), xs[-1])
    e = float(np.interp(rr, xs, [t[1] for t in BALL_XY_TABLE]))
    Y2 = float(np.interp(rr, xs, [t[2] for t in BALL_XY_TABLE]))
    if Fr == 0 or Fa / (V * Fr) > e:
        X, Y = 0.56, Y2
    else:
        X, Y = 1.0, 0.0
    Fe = max(X * V * Fr + Y * Fa, V * Fr)
    return Fe, X, Y, e


def tapered_roller_equivalent_loads(FrA: float, FrB: float, Fae: float, *,
                                    KA: float = 1.5, KB: float = 1.5
                                    ) -> Tuple[float, float]:
    """Equivalent loads ``(FeA, FeB)`` of two opposed tapered roller bearings.

    ``Fae`` is the external thrust, positive when directed so that bearing
    A carries it. Induced thrusts are ``0.47 Fr / K``.
    """
    FiA, FiB = 0.47 * FrA / KA, 0.47 * FrB / KB
    if FiA <= FiB + Fae:
        FeA = max(0.4 * FrA + KA * (FiB + Fae), FrA)
        FeB = FrB
    else:
        FeB = max(0.4 * FrB + KB * (FiA - Fae), FrB)
        FeA = FrA
    return FeA, FeB


def variable_load_equivalent(loads: Sequence[float], fractions: Sequence[float], *,
                             kind: BearingType = "ball",
                             factors: Optional[Sequence[float]] = None) -> float:
    """Equivalent constant load for a duty cycle.

    ``fractions`` are the fractions of **revolutions** spent at each load;
    ``factors`` optional application factors per step.
    ``Fe = (sum f_i (a_fi F_i)^a)^(1/a)``.
    """
    a = life_exponent(kind)
    fac = [1.0] * len(loads) if factors is None else factors
    tot = sum(fractions)
    s = sum(f / tot * (k * F) ** a for F, f, k in zip(loads, fractions, fac, strict=True))
    return s ** (1 / a)


def system_reliability(reliabilities: Sequence[float]) -> float:
    """Reliability of bearings in series (all must survive): the product."""
    return float(np.prod(reliabilities))


@dataclass(frozen=True)
class Bearing:
    designation: str
    bore: float
    OD: float
    width: float
    C10: float
    C0: float
    kind: BearingType = "ball"


def _dg(name, bore, od, w, c10, c0):
    return Bearing(name, bore * mm, od * mm, w * mm, c10 * kN, c0 * kN)


#: SKF 62-series (02 dimension series) single-row deep-groove ball bearings,
#: basic dynamic (C) and static (C0) load ratings from the SKF catalogue
#: (SKF Explorer). Ratings for 6201, 6205, 6208, 6210, 6214 and 6220 were
#: checked against current SKF product data. Other manufacturers' ratings
#: differ; use your supplier's catalogue for final selection.
DEEP_GROOVE_02: List[Bearing] = [
    _dg("6200", 10, 30, 9, 5.40, 2.36), _dg("6201", 12, 32, 10, 7.28, 3.10),
    _dg("6202", 15, 35, 11, 8.06, 3.75), _dg("6203", 17, 40, 12, 9.95, 4.75),
    _dg("6204", 20, 47, 14, 13.5, 6.55), _dg("6205", 25, 52, 15, 14.8, 7.80),
    _dg("6206", 30, 62, 16, 20.3, 11.2), _dg("6207", 35, 72, 17, 27.0, 15.3),
    _dg("6208", 40, 80, 18, 32.5, 19.0), _dg("6209", 45, 85, 19, 35.1, 21.6),
    _dg("6210", 50, 90, 20, 37.1, 23.2), _dg("6211", 55, 100, 21, 46.2, 29.0),
    _dg("6212", 60, 110, 22, 55.3, 36.0), _dg("6213", 65, 120, 23, 58.5, 40.5),
    _dg("6214", 70, 125, 24, 63.7, 45.0), _dg("6215", 75, 130, 25, 68.9, 49.0),
    _dg("6216", 80, 140, 26, 72.8, 55.0), _dg("6217", 85, 150, 28, 87.1, 64.0),
    _dg("6218", 90, 160, 30, 101.0, 73.5), _dg("6219", 95, 170, 32, 114.0, 81.5),
    _dg("6220", 100, 180, 34, 127.0, 93.0),
]


def select_bearing(Fr: float, LD: float, RD: float = 0.9, *, Fa: float = 0.0,
                   af: float = 1.0, min_bore: float = 0.0,
                   catalog: Sequence[Bearing] = DEEP_GROOVE_02, V: float = 1.0,
                   dist: Weibull = WEIBULL_GENERIC) -> Optional[Tuple[Bearing, float, float]]:
    """Smallest catalog bearing meeting the life and reliability.

    Iterates the ``X, Y`` factors (which depend on ``C0``) for combined loads.

    Returns ``(bearing, required_C10, achieved_reliability)`` or ``None``.
    """
    for b in sorted(catalog, key=lambda x: (x.C10, x.bore)):
        if b.bore < min_bore:
            continue
        Fe = Fr if Fa == 0 else ball_equivalent_load(Fr, Fa, b.C0, V=V)[0]
        C_req = rated_load_required(Fe, LD, RD, kind=b.kind, af=af, dist=dist)
        if b.C10 >= C_req:
            return b, C_req, reliability(b.C10, Fe, LD, kind=b.kind, af=af, dist=dist)
    return None
