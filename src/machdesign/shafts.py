"""Shaft design.

* :class:`Shaft` — a stepped shaft on two bearings, loaded by point forces in
  two planes, point moments and torques. Gives reactions, shear, bending
  moment, torque, slope and deflection along the shaft (numerical integration
  of ``M / (E I(x))``, so steps in diameter are handled exactly).
* Critical speeds: Rayleigh and Dunkerley for lumped masses, and the first
  critical speed of a uniform simply supported shaft.
* Fatigue of rotating shafts with the distortion-energy combination of
  bending and torsion: DE-Goodman, DE-Gerber, DE-ASME-elliptic and
  DE-Soderberg factors of safety, the matching minimum diameters, and the
  first-cycle yield check.

SI units throughout. Coordinates: ``x`` along the shaft, loads in the
``y`` and ``z`` planes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Literal, Optional, Sequence, Tuple

import numpy as np

from .fatigue import Surface
from .materials import Material
from .units import accepts_quantities

__all__ = [
    "Shaft", "PointLoad", "rayleigh_critical_speed", "dunkerley_critical_speed",
    "uniform_shaft_critical_speed", "fatigue_safety_factor", "design_diameter",
    "yield_safety_factor", "von_mises_amplitudes", "CRITERIA",
]

G_ACC = 9.80665
CRITERIA = ("goodman", "gerber", "asme_elliptic", "soderberg")
Criterion = Literal["goodman", "gerber", "asme_elliptic", "soderberg"]


# ---------------------------------------------------------------------------
# Beam model of a stepped shaft
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PointLoad:
    x: float
    Fy: float = 0.0
    Fz: float = 0.0
    My: float = 0.0  # concentrated moment in the x-y plane (bends about z)
    Mz: float = 0.0  # concentrated moment in the x-z plane (bends about y)


@dataclass
class Shaft:
    """A stepped round shaft simply supported on two bearings.

    Parameters
    ----------
    segments : sequence of ``(length, outer_diameter)`` or
        ``(length, outer_diameter, inner_diameter)`` from ``x = 0``
    supports : the two bearing positions ``(xA, xB)``; either may be
        inboard or at the ends (overhangs allowed)
    E : Young's modulus [Pa]

    Add loads with :meth:`add_force`, :meth:`add_moment`, :meth:`add_torque`,
    then call :meth:`solve` (done automatically by the query methods).
    """

    segments: Sequence[Tuple[float, ...]]
    supports: Tuple[float, float]
    E: float = 207e9
    loads: List[PointLoad] = field(default_factory=list)
    torques: List[Tuple[float, float]] = field(default_factory=list)
    n_points: int = 4001

    def __post_init__(self) -> None:
        self.length = float(sum(s[0] for s in self.segments))
        xa, xb = self.supports
        if not (0 <= xa <= self.length and 0 <= xb <= self.length) or xa == xb:
            raise ValueError("supports must be two distinct points on the shaft")
        self._solved = False

    # -- geometry ----------------------------------------------------------
    def diameter(self, x: float) -> Tuple[float, float]:
        """``(outer, inner)`` diameter at ``x`` (right-hand segment at a step)."""
        pos = 0.0
        for seg in self.segments:
            L, D = seg[0], seg[1]
            di = seg[2] if len(seg) > 2 else 0.0
            if x < pos + L or math.isclose(x, self.length):
                return D, di
            pos += L
        last = self.segments[-1]
        return last[1], (last[2] if len(last) > 2 else 0.0)

    def I(self, x: float) -> float:
        D, d = self.diameter(x)
        return math.pi * (D**4 - d**4) / 64

    @property
    def steps(self) -> List[float]:
        """x positions of diameter changes."""
        out, pos = [], 0.0
        for seg in self.segments[:-1]:
            pos += seg[0]
            out.append(pos)
        return out

    def mass(self, rho: float) -> float:
        return sum(rho * math.pi * (s[1] ** 2 - (s[2] if len(s) > 2 else 0) ** 2) / 4 * s[0]
                   for s in self.segments)

    # -- loads -------------------------------------------------------------
    def add_force(self, x: float, Fy: float = 0.0, Fz: float = 0.0) -> "Shaft":
        """Point force at ``x`` with components in y and z [N]."""
        self.loads.append(PointLoad(x, Fy=Fy, Fz=Fz))
        self._solved = False
        return self

    def add_moment(self, x: float, My: float = 0.0, Mz: float = 0.0) -> "Shaft":
        """Concentrated bending moment at ``x`` in the x-y (``My``) and x-z (``Mz``) planes,
        e.g. from the axial thrust of a helical gear acting at its pitch radius."""
        self.loads.append(PointLoad(x, My=My, Mz=Mz))
        self._solved = False
        return self

    def add_torque(self, x: float, T: float) -> "Shaft":
        """External torque applied at ``x`` [N m]. Torques should sum to zero."""
        self.torques.append((x, T))
        return self

    # -- solution ----------------------------------------------------------
    def _plane(self, comp: str, mcomp: str) -> Tuple[float, float]:
        xa, xb = self.supports
        L = xb - xa
        sumF = sum(getattr(p, comp) for p in self.loads)
        sumM = sum(getattr(p, comp) * (p.x - xa) + getattr(p, mcomp) for p in self.loads)
        RB = -sumM / L
        RA = -sumF - RB
        return RA, RB

    def solve(self) -> "Shaft":
        xa, xb = self.supports
        key = [0.0, self.length, xa, xb] + [p.x for p in self.loads] + self.steps
        x = np.union1d(np.linspace(0.0, self.length, self.n_points), np.array(key))
        self.x = x
        self.RAy, self.RBy = self._plane("Fy", "My")
        self.RAz, self.RBz = self._plane("Fz", "Mz")
        self.Vy = self._shear(x, "Fy", self.RAy, self.RBy)
        self.Vz = self._shear(x, "Fz", self.RAz, self.RBz)
        self.My_ = self._moment(x, "Fy", "My", self.RAy, self.RBy)
        self.Mz_ = self._moment(x, "Fz", "Mz", self.RAz, self.RBz)
        EI = np.array([self.E * self.I(xi) for xi in x])
        self.slope_y, self.defl_y = self._integrate(x, self.My_ / EI)
        self.slope_z, self.defl_z = self._integrate(x, self.Mz_ / EI)
        self._solved = True
        return self

    def _forces(self, comp, RA, RB):
        xa, xb = self.supports
        return [(p.x, getattr(p, comp)) for p in self.loads] + [(xa, RA), (xb, RB)]

    def _shear(self, x, comp, RA, RB):
        V = np.zeros_like(x)
        for xi, F in self._forces(comp, RA, RB):
            V += np.where(x > xi, F, 0.0)
        return V

    def _moment(self, x, comp, mcomp, RA, RB):
        M = np.zeros_like(x)
        for xi, F in self._forces(comp, RA, RB):
            M += np.where(x > xi, F * (x - xi), 0.0)
        for p in self.loads:
            m = getattr(p, mcomp)
            if m:
                M += np.where(x > p.x, m, 0.0)
        return M

    def _integrate(self, x, curv):
        dx = np.diff(x)
        th0 = np.concatenate([[0.0], np.cumsum(0.5 * (curv[1:] + curv[:-1]) * dx)])
        y0 = np.concatenate([[0.0], np.cumsum(0.5 * (th0[1:] + th0[:-1]) * dx)])
        xa, xb = self.supports
        ya, yb = np.interp(xa, x, y0), np.interp(xb, x, y0)
        C1 = -(yb - ya) / (xb - xa)
        C2 = -ya - C1 * xa
        return th0 + C1, y0 + C1 * x + C2

    def _ensure(self):
        if not self._solved:
            self.solve()

    # -- queries -----------------------------------------------------------
    @property
    def reactions(self) -> dict:
        """Bearing reactions ``{'A': (Ry, Rz, R), 'B': (Ry, Rz, R)}`` [N]."""
        self._ensure()
        return {"A": (self.RAy, self.RAz, math.hypot(self.RAy, self.RAz)),
                "B": (self.RBy, self.RBz, math.hypot(self.RBy, self.RBz))}

    def moment(self, x: float) -> Tuple[float, float, float]:
        """Bending moments ``(M_xy, M_xz, resultant)`` at ``x`` [N m].

        The value just to the right of ``x`` is returned at a load point; use
        a small offset to probe either side.
        """
        self._ensure()
        my = float(self._moment(np.array([x + 1e-12]), "Fy", "My", self.RAy, self.RBy)[0])
        mz = float(self._moment(np.array([x + 1e-12]), "Fz", "Mz", self.RAz, self.RBz)[0])
        return my, mz, math.hypot(my, mz)

    def torque(self, x: float) -> float:
        """Internal torque at ``x`` (sum of applied torques to the left) [N m]."""
        return sum(T for xi, T in self.torques if xi <= x)

    def deflection(self, x: float) -> Tuple[float, float, float]:
        """Deflection ``(y, z, total)`` at ``x`` [m]."""
        self._ensure()
        y = float(np.interp(x, self.x, self.defl_y))
        z = float(np.interp(x, self.x, self.defl_z))
        return y, z, math.hypot(y, z)

    def slope(self, x: float) -> Tuple[float, float, float]:
        """Slope ``(dy/dx, dz/dx, total)`` at ``x`` [rad]."""
        self._ensure()
        a = float(np.interp(x, self.x, self.slope_y))
        b = float(np.interp(x, self.x, self.slope_z))
        return a, b, math.hypot(a, b)

    def max_moment(self) -> Tuple[float, float]:
        """``(x, M)`` of the largest resultant bending moment."""
        self._ensure()
        M = np.hypot(self.My_, self.Mz_)
        i = int(np.argmax(M))
        return float(self.x[i]), float(M[i])

    def max_deflection(self) -> Tuple[float, float]:
        """``(x, delta)`` of the largest total deflection."""
        self._ensure()
        d = np.hypot(self.defl_y, self.defl_z)
        i = int(np.argmax(d))
        return float(self.x[i]), float(d[i])

    def plot(self, unit_len: float = 1e-3, unit_M: float = 1.0):
        """Moment, slope and deflection diagrams (matplotlib)."""
        import matplotlib.pyplot as plt

        self._ensure()
        fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
        xs = self.x / unit_len
        ax[0].plot(xs, self.My_ / unit_M, label="M xy")
        ax[0].plot(xs, self.Mz_ / unit_M, label="M xz")
        ax[0].plot(xs, np.hypot(self.My_, self.Mz_) / unit_M, "k", lw=2, label="resultant")
        ax[0].set_ylabel("Moment")
        ax[1].plot(xs, self.slope_y, label="xy")
        ax[1].plot(xs, self.slope_z, label="xz")
        ax[1].set_ylabel("Slope [rad]")
        ax[2].plot(xs, self.defl_y / unit_len, label="xy")
        ax[2].plot(xs, self.defl_z / unit_len, label="xz")
        ax[2].set_ylabel("Deflection")
        ax[2].set_xlabel("x")
        for a in ax:
            a.legend()
            a.grid(alpha=0.3)
        return fig


# ---------------------------------------------------------------------------
# Critical speeds
# ---------------------------------------------------------------------------
def rayleigh_critical_speed(shaft: Shaft, masses: Sequence[Tuple[float, float]],
                            *, include_shaft_mass: Optional[float] = None,
                            n_lumps: int = 20) -> float:
    """First critical speed by Rayleigh's method [rad/s].

    Parameters
    ----------
    shaft : geometry and supports (its existing loads are ignored)
    masses : ``(x, mass)`` of attached gears, pulleys, etc. [m, kg]
    include_shaft_mass : density [kg/m^3] to lump the shaft's own mass
    """
    lumps = list(masses)
    if include_shaft_mass is not None:
        edges = np.linspace(0.0, shaft.length, n_lumps + 1)
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            xm = (a + b) / 2
            D, d = shaft.diameter(xm)
            lumps.append((xm, include_shaft_mass * math.pi * (D**2 - d**2) / 4 * (b - a)))
    s = Shaft(shaft.segments, shaft.supports, E=shaft.E, n_points=shaft.n_points)
    for x, m in lumps:
        s.add_force(x, Fy=-m * G_ACC)
    s.solve()
    ys = [abs(s.deflection(x)[0]) for x, _ in lumps]
    num = sum(m * G_ACC * y for (_, m), y in zip(lumps, ys, strict=True))
    den = sum(m * y**2 for (_, m), y in zip(lumps, ys, strict=True))
    return math.sqrt(num / den)


def dunkerley_critical_speed(shaft: Shaft, masses: Sequence[Tuple[float, float]]) -> float:
    """First critical speed by Dunkerley's (lower-bound) method [rad/s]."""
    inv = 0.0
    for x, m in masses:
        s = Shaft(shaft.segments, shaft.supports, E=shaft.E, n_points=shaft.n_points)
        s.add_force(x, Fy=-1.0)
        delta = abs(s.solve().deflection(x)[0])  # influence coefficient [m/N]
        inv += m * delta
    return 1.0 / math.sqrt(inv)


@accepts_quantities
def uniform_shaft_critical_speed(L: float, d: float, E: float, rho: float,
                                 d_inner: float = 0.0) -> float:
    """First critical speed of a uniform simply supported shaft [rad/s]:
    ``(pi/L)^2 sqrt(E I / (rho A))``."""
    I = math.pi * (d**4 - d_inner**4) / 64
    A = math.pi * (d**2 - d_inner**2) / 4
    return (math.pi / L) ** 2 * math.sqrt(E * I / (rho * A))


# ---------------------------------------------------------------------------
# Fatigue of rotating shafts (distortion energy)
# ---------------------------------------------------------------------------
def _AB(Ma, Mm, Ta, Tm, Kf, Kfs, Kfm=None, Kfsm=None):
    Kfm = Kf if Kfm is None else Kfm
    Kfsm = Kfs if Kfsm is None else Kfsm
    A = math.sqrt(4 * (Kf * Ma) ** 2 + 3 * (Kfs * Ta) ** 2)
    B = math.sqrt(4 * (Kfm * Mm) ** 2 + 3 * (Kfsm * Tm) ** 2)
    return A, B


@accepts_quantities
def von_mises_amplitudes(d: float, Ma: float = 0.0, Mm: float = 0.0, Ta: float = 0.0,
                         Tm: float = 0.0, Kf: float = 1.0, Kfs: float = 1.0
                         ) -> Tuple[float, float]:
    """Alternating and mean von Mises stresses at a solid round section [Pa]."""
    A, B = _AB(Ma, Mm, Ta, Tm, Kf, Kfs)
    k = 16 / (math.pi * d**3)
    return k * A, k * B


@accepts_quantities
def fatigue_safety_factor(d: float, *, Se: float, Sut: Optional[float] = None,
                          Sy: Optional[float] = None, Ma: float = 0.0, Mm: float = 0.0,
                          Ta: float = 0.0, Tm: float = 0.0, Kf: float = 1.0, Kfs: float = 1.0,
                          criterion: Criterion = "goodman") -> float:
    """Fatigue factor of safety of a solid round shaft section.

    ``Ma, Mm`` alternating and mean bending moments; ``Ta, Tm`` alternating
    and mean torques [N m]. ``Kf, Kfs`` fatigue stress concentration factors
    in bending and torsion. ``Se`` is the fully corrected endurance limit.
    """
    A, B = _AB(Ma, Mm, Ta, Tm, Kf, Kfs)
    c = 16 / (math.pi * d**3)
    if criterion == "goodman":
        return 1.0 / (c * (A / Se + B / Sut))
    if criterion == "soderberg":
        return 1.0 / (c * (A / Se + B / Sy))
    if criterion == "asme_elliptic":
        return 1.0 / (c * math.sqrt((A / Se) ** 2 + (B / Sy) ** 2))
    if criterion == "gerber":
        if A == 0:
            return Sut / (c * B)
        return 1.0 / (8 * A / (math.pi * d**3 * Se)
                      * (1 + math.sqrt(1 + (2 * B * Se / (A * Sut)) ** 2)))
    raise ValueError(f"criterion must be one of {CRITERIA}")


@accepts_quantities
def yield_safety_factor(d: float, Sy: float, *, Ma: float = 0.0, Mm: float = 0.0,
                        Ta: float = 0.0, Tm: float = 0.0, Kf: float = 1.0,
                        Kfs: float = 1.0) -> float:
    """First-cycle yield factor of safety using the maximum von Mises stress."""
    sig = 32 * Kf * (abs(Mm) + abs(Ma)) / (math.pi * d**3)
    tau = 16 * Kfs * (abs(Tm) + abs(Ta)) / (math.pi * d**3)
    return Sy / math.sqrt(sig**2 + 3 * tau**2)


@accepts_quantities
def design_diameter(n: float, *, Sut: float, Sy: Optional[float] = None,
                    Se: Optional[float] = None, Ma: float = 0.0, Mm: float = 0.0,
                    Ta: float = 0.0, Tm: float = 0.0, Kf: float = 1.0, Kfs: float = 1.0,
                    criterion: Criterion = "goodman", finish: "Surface" = "machined",
                    reliability: float = 0.5, T_celsius: float = 20.0,
                    material: Optional[Material] = None, tol: float = 1e-6,
                    max_iter: int = 50) -> float:
    """Minimum solid shaft diameter for fatigue factor of safety ``n`` [m].

    If ``Se`` is not given it is computed from ``Sut`` with the Marin factors,
    iterating because the size factor depends on the diameter.
    """
    from . import fatigue as fa

    if material is not None:
        Sut, Sy = material.Sut, material.Sy if Sy is None else Sy
    A, B = _AB(Ma, Mm, Ta, Tm, Kf, Kfs)

    def d_for(Se_):
        if criterion == "goodman":
            return (16 * n / math.pi * (A / Se_ + B / Sut)) ** (1 / 3)
        if criterion == "soderberg":
            return (16 * n / math.pi * (A / Se_ + B / Sy)) ** (1 / 3)
        if criterion == "asme_elliptic":
            return (16 * n / math.pi * math.sqrt((A / Se_) ** 2 + (B / Sy) ** 2)) ** (1 / 3)
        if criterion == "gerber":
            if A == 0:
                return (16 * n * B / (math.pi * Sut)) ** (1 / 3)
            return (8 * n * A / (math.pi * Se_)
                    * (1 + math.sqrt(1 + (2 * B * Se_ / (A * Sut)) ** 2))) ** (1 / 3)
        raise ValueError(f"criterion must be one of {CRITERIA}")

    if Se is not None:
        return d_for(Se)
    d = d_for(fa.marin_endurance_limit(Sut, finish=finish, reliability=reliability,
                                       T_celsius=T_celsius))
    for _ in range(max_iter):
        Se_ = fa.marin_endurance_limit(Sut, finish=finish, d=d, reliability=reliability,
                                       T_celsius=T_celsius)
        d_new = d_for(Se_)
        if abs(d_new - d) < tol * d:
            return d_new
        d = d_new
    return d
