"""Fatigue analysis.

Stress-life (S-N)
    endurance limit estimates, Marin modifying factors, fatigue strength
    fraction, S-N curve and life, Basquin's law.
Mean-stress criteria
    Goodman, Soderberg, Gerber, ASME-elliptic, Morrow, Smith-Watson-Topper,
    Langer first-cycle yield.
Variable amplitude
    ASTM E1049 rainflow counting and Palmgren-Miner damage.
Strain-life (e-N)
    Coffin-Manson-Basquin with Morrow and SWT mean-stress corrections,
    Ramberg-Osgood cyclic stress-strain and Neuber's rule.

Stresses in Pa, lengths in m, temperatures as stated per function.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from .units import MPa, accepts_quantities, ksi, mm

__all__ = [
    # endurance & Marin
    "endurance_limit_estimate", "surface_factor", "size_factor", "load_factor",
    "temperature_factor", "reliability_factor", "MarinFactors", "marin_endurance_limit",
    # S-N
    "fatigue_strength_fraction", "SNCurve", "sn_curve", "basquin_life",
    # mean stress
    "fatigue_safety_factor", "langer_yield_factor", "equivalent_reversed_stress",
    "alternating_mean", "MEAN_STRESS_CRITERIA",
    # variable amplitude
    "reversals", "rainflow", "miner_damage",
    # strain-life
    "StrainLife", "ramberg_osgood_strain", "neuber_notch",
]

Surface = Literal["ground", "machined", "cold_drawn", "hot_rolled", "as_forged"]
Loading = Literal["bending", "axial", "torsion"]

# Surface factor ka = a * Sut[MPa]^b
_SURFACE = {
    "ground": (1.58, -0.085),
    "machined": (4.51, -0.265),
    "cold_drawn": (4.51, -0.265),
    "hot_rolled": (57.7, -0.718),
    "as_forged": (272.0, -0.995),
}

# Reliability factor ke for normal-distributed endurance strength, 8 % CoV
_RELIABILITY = {
    0.50: 1.000, 0.90: 0.897, 0.95: 0.868, 0.99: 0.814, 0.999: 0.753,
    0.9999: 0.702, 0.99999: 0.659, 0.999999: 0.620,
}


# ---------------------------------------------------------------------------
# Endurance limit and Marin factors
# ---------------------------------------------------------------------------
@accepts_quantities
def endurance_limit_estimate(Sut: float, family: Literal["steel", "cast_iron"] = "steel"
                             ) -> float:
    """Rotating-beam specimen endurance limit ``Se'``.

    Steel: ``0.5 Sut`` for ``Sut <= 1400 MPa``, else 700 MPa.
    Cast iron: ``0.4 Sut`` (rough estimate).
    """
    if family == "steel":
        return 0.5 * Sut if Sut <= 1400 * MPa else 700 * MPa
    if family == "cast_iron":
        return 0.4 * Sut
    raise ValueError("family must be 'steel' or 'cast_iron'")


@accepts_quantities
def surface_factor(Sut: float, finish: Surface) -> float:
    """Marin surface factor ``ka = a Sut^b`` (``Sut`` in MPa inside the fit)."""
    try:
        a, b = _SURFACE[finish]
    except KeyError:
        raise ValueError(f"finish must be one of {list(_SURFACE)}") from None
    return min(1.0, a * (Sut / MPa) ** b)


def _de_rect(h: float, b: float) -> float:
    return 0.808 * math.sqrt(h * b)


@accepts_quantities
def size_factor(d: Optional[float] = None, loading: Loading = "bending", *,
                rotating: bool = True, rect: Optional[Tuple[float, float]] = None) -> float:
    """Marin size factor ``kb``.

    Parameters
    ----------
    d : diameter of a round section [m]
    loading : axial loading gives ``kb = 1``
    rotating : for a non-rotating round section the equivalent diameter
        ``de = 0.370 d`` is used
    rect : ``(h, b)`` of a non-rotating rectangular section in bending;
        ``de = 0.808 sqrt(h b)``
    """
    if loading == "axial":
        return 1.0
    if rect is not None:
        de = _de_rect(*rect)
    elif d is None:
        raise ValueError("give d or rect")
    else:
        de = d if rotating else 0.370 * d
    dm = de / mm
    if dm < 2.79:
        return 1.0
    if dm <= 51:
        return 1.24 * dm ** -0.107
    if dm <= 254:
        return 1.51 * dm ** -0.157
    return 0.6  # conservative floor beyond the fit range


def load_factor(loading: Loading) -> float:
    """Marin load factor ``kc``: bending 1, axial 0.85, torsion 0.59.

    Use torsion's 0.59 only when torsion acts alone; for combined loading use
    ``kc = 1`` with a von Mises equivalent stress.
    """
    return {"bending": 1.0, "axial": 0.85, "torsion": 0.59}[loading]


def temperature_factor(T_celsius: float) -> float:
    """Marin temperature factor ``kd`` (polynomial fit, 20 to 540 deg C)."""
    TF = T_celsius * 9.0 / 5.0 + 32.0
    if TF < 70:
        return 1.0
    if TF > 1000:
        raise ValueError("fit valid up to about 540 deg C")
    return (0.975 + 0.432e-3 * TF - 0.115e-5 * TF**2 + 0.104e-8 * TF**3
            - 0.595e-12 * TF**4)


def reliability_factor(reliability: float) -> float:
    """Marin reliability factor ``ke = 1 - 0.08 z_a``.

    Uses the tabulated values when ``reliability`` matches one; otherwise
    computes ``z_a`` from the normal distribution.
    """
    for r, k in _RELIABILITY.items():
        if abs(r - reliability) < 1e-12:
            return k
    if not 0 < reliability < 1:
        raise ValueError("reliability must be between 0 and 1")
    from scipy.stats import norm

    za = norm.ppf(reliability)
    return 1.0 - 0.08 * za


@dataclass
class MarinFactors:
    """Container for the Marin factors ``ka..kf``."""

    ka: float = 1.0
    kb: float = 1.0
    kc: float = 1.0
    kd: float = 1.0
    ke: float = 1.0
    kf: float = 1.0

    @property
    def product(self) -> float:
        return self.ka * self.kb * self.kc * self.kd * self.ke * self.kf


@accepts_quantities
def marin_endurance_limit(Sut: float, *, finish: Surface = "machined",
                          d: Optional[float] = None, loading: Loading = "bending",
                          rotating: bool = True, T_celsius: float = 20.0,
                          reliability: float = 0.5, kf_misc: float = 1.0,
                          Se_prime: Optional[float] = None,
                          return_factors: bool = False):
    """Fully corrected endurance limit ``Se = ka kb kc kd ke kf Se'``.

    Returns ``Se`` [Pa], or ``(Se, MarinFactors)`` if ``return_factors``.
    """
    Sep = endurance_limit_estimate(Sut) if Se_prime is None else Se_prime
    f = MarinFactors(
        ka=surface_factor(Sut, finish),
        kb=size_factor(d, loading, rotating=rotating) if d is not None else 1.0,
        kc=load_factor(loading),
        kd=temperature_factor(T_celsius),
        ke=reliability_factor(reliability),
        kf=kf_misc,
    )
    Se = f.product * Sep
    return (Se, f) if return_factors else Se


# ---------------------------------------------------------------------------
# S-N curve
# ---------------------------------------------------------------------------
@accepts_quantities
def fatigue_strength_fraction(Sut: float) -> float:
    """Fraction ``f`` of ``Sut`` reached at 10^3 cycles.

    Quadratic fit in ``Sut`` [kpsi] for 70 to 200 kpsi (480 to 1380 MPa);
    0.9 is used below that range, and the 200 kpsi value above it.
    """
    S = Sut / ksi
    if S < 70:
        return 0.9
    S = min(S, 200.0)
    return 1.06 - 2.8e-3 * S + 6.9e-6 * S**2


@dataclass(frozen=True)
class SNCurve:
    """Stress-life curve ``Sf = a N^b`` between ``N1`` and ``Ne``.

    Below ``N1`` the curve is a straight log-log line from ``Sut`` at N = 1.
    Above ``Ne`` the endurance limit ``Se`` applies (infinite life), unless
    ``endurance_limit=False`` in which case the Basquin line continues.
    """

    Sut: float
    Se: float
    f: float
    N1: float = 1e3
    Ne: float = 1e6
    endurance_limit: bool = True

    @property
    def b(self) -> float:
        return -math.log10(self.f * self.Sut / self.Se) / math.log10(self.Ne / self.N1)

    @property
    def a(self) -> float:
        return self.f * self.Sut / self.N1**self.b

    def strength(self, N: float) -> float:
        """Fatigue strength at ``N`` cycles [Pa]."""
        if N < 1:
            raise ValueError("N must be >= 1")
        if N <= self.N1:
            # log-log line from (1, Sut) to (N1, f Sut)
            return self.Sut * N ** (math.log10(self.f) / math.log10(self.N1))
        if N >= self.Ne and self.endurance_limit:
            return self.Se
        return self.a * N**self.b

    def life(self, sigma_rev: float) -> float:
        """Cycles to failure for a fully reversed stress amplitude. ``inf`` at or below ``Se``."""
        if sigma_rev <= self.Se and self.endurance_limit:
            return math.inf
        if sigma_rev >= self.Sut:
            return 1.0
        if sigma_rev >= self.f * self.Sut:
            return (sigma_rev / self.Sut) ** (math.log10(self.N1) / math.log10(self.f))
        return (sigma_rev / self.a) ** (1.0 / self.b)


@accepts_quantities
def sn_curve(Sut: float, Se: float, f: Optional[float] = None, *, N1: float = 1e3,
             Ne: float = 1e6, endurance_limit: bool = True) -> SNCurve:
    """Build an :class:`SNCurve`; ``f`` defaults to :func:`fatigue_strength_fraction`."""
    if f is None:
        f = fatigue_strength_fraction(Sut)
    return SNCurve(Sut=Sut, Se=Se, f=f, N1=N1, Ne=Ne, endurance_limit=endurance_limit)


@accepts_quantities
def basquin_life(sigma_a: float, sigma_f: float, b: float) -> float:
    """Cycles to failure from Basquin: ``sigma_a = sigma_f' (2N)^b``."""
    return 0.5 * (sigma_a / sigma_f) ** (1.0 / b)


# ---------------------------------------------------------------------------
# Mean stress
# ---------------------------------------------------------------------------
MEAN_STRESS_CRITERIA = ("goodman", "soderberg", "gerber", "asme_elliptic", "morrow", "swt")

Criterion = Literal["goodman", "soderberg", "gerber", "asme_elliptic", "morrow", "swt"]


def alternating_mean(s_max: float, s_min: float) -> Tuple[float, float]:
    """``(sigma_a, sigma_m)`` from max and min stress."""
    return (s_max - s_min) / 2, (s_max + s_min) / 2


@accepts_quantities
def fatigue_safety_factor(sigma_a: float, sigma_m: float, Se: float, *,
                          Sut: Optional[float] = None, Sy: Optional[float] = None,
                          sigma_f: Optional[float] = None,
                          criterion: Criterion = "goodman") -> float:
    """Fatigue factor of safety for a load line through the origin.

    Parameters
    ----------
    sigma_a, sigma_m : alternating and mean (von Mises equivalent) stress
    Se : fully corrected endurance limit (or fatigue strength at the life)
    Sut, Sy : required by Goodman/Gerber and Soderberg/ASME-elliptic
    sigma_f : true fracture strength (Morrow)
    criterion : one of :data:`MEAN_STRESS_CRITERIA`

    Notes
    -----
    For a compressive mean stress (``sigma_m < 0``) the alternating stress
    alone governs fatigue: ``n = Se / sigma_a``. Check first-cycle yield
    separately with :func:`langer_yield_factor`.
    """
    sa, sm = abs(sigma_a), sigma_m
    if sa == 0 and sm == 0:
        return math.inf
    if sm <= 0 and criterion != "swt":
        return math.inf if sa == 0 else Se / sa

    def need(x, name):
        if x is None:
            raise ValueError(f"criterion '{criterion}' needs {name}")
        return x

    if criterion == "goodman":
        Sut = need(Sut, "Sut")
        return 1.0 / (sa / Se + sm / Sut)
    if criterion == "soderberg":
        Sy = need(Sy, "Sy")
        return 1.0 / (sa / Se + sm / Sy)
    if criterion == "morrow":
        sigma_f = need(sigma_f, "sigma_f")
        return 1.0 / (sa / Se + sm / sigma_f)
    if criterion == "gerber":
        Sut = need(Sut, "Sut")
        if sa == 0:
            return Sut / sm
        return 0.5 * (Sut / sm) ** 2 * (sa / Se) * (
            -1 + math.sqrt(1 + (2 * sm * Se / (Sut * sa)) ** 2))
    if criterion == "asme_elliptic":
        Sy = need(Sy, "Sy")
        return 1.0 / math.sqrt((sa / Se) ** 2 + (sm / Sy) ** 2)
    if criterion == "swt":
        smax = sa + sm
        if smax <= 0:
            return math.inf
        return Se / math.sqrt(smax * sa)
    raise ValueError(f"criterion must be one of {MEAN_STRESS_CRITERIA}")


@accepts_quantities
def langer_yield_factor(sigma_a: float, sigma_m: float, Sy: float) -> float:
    """First-cycle yield check ``n_y = Sy / (|sigma_a| + |sigma_m|)``."""
    return Sy / (abs(sigma_a) + abs(sigma_m))


@accepts_quantities
def equivalent_reversed_stress(sigma_a: float, sigma_m: float, *,
                               Sut: Optional[float] = None, sigma_f: Optional[float] = None,
                               criterion: Literal["goodman", "gerber", "morrow", "swt"] = "goodman"
                               ) -> float:
    """Fully reversed stress amplitude equivalent to ``(sigma_a, sigma_m)``.

    Use with :meth:`SNCurve.life` for finite-life estimates.
    """
    if criterion in ("goodman", "gerber"):
        if Sut is None:
            raise ValueError(f"criterion '{criterion}' needs Sut")
        if criterion == "goodman":
            return sigma_a / (1 - sigma_m / Sut)
        return sigma_a / (1 - (sigma_m / Sut) ** 2)
    if criterion == "morrow":
        if sigma_f is None:
            raise ValueError("criterion 'morrow' needs sigma_f")
        return sigma_a / (1 - sigma_m / sigma_f)
    if criterion == "swt":
        smax = sigma_a + sigma_m
        return math.sqrt(max(smax, 0.0) * sigma_a)
    raise ValueError("unknown criterion")


# ---------------------------------------------------------------------------
# Rainflow counting (ASTM E1049-85) and Miner's rule
# ---------------------------------------------------------------------------
def reversals(series: Iterable[float]) -> List[float]:
    """Turning points of a load history (first and last points included)."""
    x = [float(v) for v in series]
    if len(x) < 2:
        return x
    out = [x[0]]
    direction = 0.0
    for prev, cur in zip(x[:-1], x[1:], strict=True):
        d = cur - prev
        if d == 0:
            continue
        if direction != 0 and math.copysign(1, d) != math.copysign(1, direction):
            out.append(prev)
        direction = d
    out.append(x[-1])
    # collapse duplicates produced by plateaus
    cleaned = [out[0]]
    for v in out[1:]:
        if v != cleaned[-1]:
            cleaned.append(v)
    return cleaned


def rainflow(series: Iterable[float]) -> List[Tuple[float, float, float]]:
    """Rainflow cycle counting per ASTM E1049-85 (3-point method).

    Returns
    -------
    list of ``(range, mean, count)`` where ``count`` is 1.0 (full cycle) or
    0.5 (half cycle). Amplitude is ``range/2``.
    """
    cycles: List[Tuple[float, float, float]] = []
    stack: List[float] = []
    for point in reversals(series):
        stack.append(point)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                cycles.append((Y, (stack[0] + stack[1]) / 2, 0.5))
                stack.pop(0)
            else:
                cycles.append((Y, (stack[-3] + stack[-2]) / 2, 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    for a, b in zip(stack[:-1], stack[1:], strict=True):
        cycles.append((abs(b - a), (a + b) / 2, 0.5))
    return cycles


def miner_damage(counts: Sequence[float], lives: Sequence[float]) -> float:
    """Palmgren-Miner damage ``D = sum(n_i / N_i)``. Failure predicted at ``D >= 1``."""
    D = 0.0
    for n, N in zip(counts, lives, strict=True):
        if N <= 0:
            raise ValueError("lives must be positive")
        if math.isinf(N):
            continue
        D += n / N
    return D


# ---------------------------------------------------------------------------
# Strain-life
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StrainLife:
    """Coffin-Manson-Basquin strain-life model.

    ``eps_a = sigma_f/E (2N)^b + eps_f (2N)^c``
    """

    E: float
    sigma_f: float
    b: float
    eps_f: float
    c: float
    K_prime: Optional[float] = None
    n_prime: Optional[float] = None

    def strain_amplitude(self, N: float, sigma_m: float = 0.0) -> float:
        """Total strain amplitude at life ``N`` (Morrow elastic mean-stress correction)."""
        rev = 2 * N
        return (self.sigma_f - sigma_m) / self.E * rev**self.b + self.eps_f * rev**self.c

    def transition_life(self) -> float:
        """Life where elastic and plastic strain amplitudes are equal."""
        return 0.5 * (self.eps_f * self.E / self.sigma_f) ** (1 / (self.b - self.c))

    def _solve(self, func) -> float:
        lo, hi = math.log10(0.5), 12.0
        g = lambda logN: func(10**logN)  # noqa: E731
        if g(hi) > 0:
            return math.inf
        if g(lo) < 0:
            return 0.5
        return 10 ** brentq(g, lo, hi, xtol=1e-10)

    def life(self, eps_a: float, sigma_m: float = 0.0) -> float:
        """Cycles to failure for strain amplitude ``eps_a`` (Morrow mean correction)."""
        return self._solve(lambda N: self.strain_amplitude(N, sigma_m) - eps_a)

    def life_swt(self, sigma_max: float, eps_a: float) -> float:
        """Cycles to failure from the Smith-Watson-Topper parameter ``sigma_max * eps_a``."""
        P = sigma_max * eps_a
        if P <= 0:
            return math.inf

        def f(N):
            rev = 2 * N
            return (self.sigma_f**2 / self.E * rev ** (2 * self.b)
                    + self.sigma_f * self.eps_f * rev ** (self.b + self.c) - P)

        return self._solve(f)


@accepts_quantities
def ramberg_osgood_strain(sigma: float, E: float, K: float, n: float) -> float:
    """Total strain ``sigma/E + (sigma/K)^(1/n)`` (sign preserved)."""
    s = abs(sigma)
    return math.copysign(s / E + (s / K) ** (1 / n), sigma)


@accepts_quantities
def neuber_notch(S_nominal: float, Kt: float, E: float, K: float, n: float
                 ) -> Tuple[float, float]:
    """Local notch stress and strain from Neuber's rule with a Ramberg-Osgood curve.

    Solves ``sigma * eps = (Kt S)^2 / E``. Returns ``(sigma, eps)``. Use
    amplitudes with the cyclic constants ``K'``, ``n'``.
    """
    target = (Kt * S_nominal) ** 2 / E
    if target == 0:
        return 0.0, 0.0
    f = lambda s: s * ramberg_osgood_strain(s, E, K, n) - target  # noqa: E731
    hi = Kt * abs(S_nominal)
    sigma = brentq(f, 1e-9, hi * 1.0000001 + 1.0)
    return sigma, ramberg_osgood_strain(sigma, E, K, n)


# NumPy-friendly helpers --------------------------------------------------------
def damage_from_history(history: Iterable[float], curve: SNCurve, *,
                        Sut: Optional[float] = None,
                        criterion: Literal["none", "goodman", "gerber", "swt"] = "goodman"
                        ) -> float:
    """Miner damage of a stress history using rainflow counting and an S-N curve.

    Each rainflow cycle is converted to an equivalent fully reversed amplitude
    with the chosen mean-stress ``criterion`` (``Sut`` defaults to the curve's).
    """
    Sut = curve.Sut if Sut is None else Sut
    counts, lives = [], []
    for rng, mean, cnt in rainflow(history):
        sa = rng / 2
        if sa == 0:
            continue
        if criterion == "none" or mean <= 0 and criterion != "swt":
            srev = sa
        else:
            srev = equivalent_reversed_stress(sa, mean, Sut=Sut, criterion=criterion)
        counts.append(cnt)
        lives.append(curve.life(srev))
    return miner_damage(counts, lives)


__all__.append("damage_from_history")
_ = np  # numpy reserved for vectorised extensions
