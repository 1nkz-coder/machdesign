"""Welded joints.

* Butt and fillet weld stresses.
* :class:`WeldGroup` — any weld pattern built from straight line segments,
  treated as lines. Gives centroid, unit polar and area moments (``Ju``,
  ``Iu``), and the throat shear stresses from direct shear, torsion and bending.
* Electrode strengths, AISC-style allowable shear on the throat, and weld
  fatigue stress concentration factors.

SI units. A fillet weld of leg ``h`` has throat ``t = 0.707 h``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .units import MPa, accepts_quantities

__all__ = [
    "ELECTRODES", "electrode", "butt_weld_stress", "fillet_weld_stress",
    "allowable_shear", "WELD_KFS", "WeldGroup",
]

#: Minimum weld metal properties ``(Sut, Sy)`` [Pa] by AWS electrode class.
ELECTRODES: Dict[str, Tuple[float, float]] = {
    "E60xx": (427 * MPa, 345 * MPa),
    "E70xx": (482 * MPa, 393 * MPa),
    "E80xx": (551 * MPa, 462 * MPa),
    "E90xx": (620 * MPa, 531 * MPa),
    "E100xx": (689 * MPa, 600 * MPa),
    "E120xx": (827 * MPa, 737 * MPa),
}

#: Fatigue stress concentration factors for welds.
WELD_KFS = {
    "reinforced_butt": 1.2,
    "transverse_fillet_toe": 1.5,
    "parallel_fillet_end": 2.7,
    "t_butt_sharp_corners": 2.0,
}


def electrode(name: str) -> Tuple[float, float]:
    """``(Sut, Sy)`` of an electrode class such as ``"E70xx"``."""
    return ELECTRODES[name]


@accepts_quantities
def butt_weld_stress(F: float, h: float, length: float) -> float:
    """Normal (or shear) stress in a butt weld ``F / (h l)``; ``h`` is the
    throat (plate thickness without reinforcement)."""
    return F / (h * length)


@accepts_quantities
def fillet_weld_stress(F: float, h: float, length: float) -> float:
    """Nominal throat shear stress ``F / (0.707 h l)`` (used for both
    parallel and transverse fillets in conventional design)."""
    return F / (0.707 * h * length)


def allowable_shear(electrode_name: str = "E70xx", *, factor: float = 0.30) -> float:
    """AISC-style allowable shear stress on the weld throat ``0.30 Sut`` [Pa]."""
    return factor * ELECTRODES[electrode_name][0]


@dataclass
class WeldGroup:
    """A weld pattern made of straight line segments.

    Add welds with :meth:`add_line` using end-point coordinates (the plane of
    the welds is x-y). All welds share the leg size ``h``.
    """

    h: float
    lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = field(default_factory=list)

    def add_line(self, p1: Tuple[float, float], p2: Tuple[float, float]) -> "WeldGroup":
        self.lines.append(((float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1]))))
        return self

    @classmethod
    def rectangle(cls, h: float, b: float, d: float, *, sides: str = "all") -> "WeldGroup":
        """Rectangular pattern, width ``b`` (x) and depth ``d`` (y), lower-left
        corner at the origin. ``sides``: ``"all"``, ``"verticals"`` (two lines
        of length d) or ``"horizontals"`` (two lines of length b)."""
        g = cls(h)
        if sides in ("all", "verticals"):
            g.add_line((0, 0), (0, d)).add_line((b, 0), (b, d))
        if sides in ("all", "horizontals"):
            g.add_line((0, 0), (b, 0)).add_line((0, d), (b, d))
        return g

    @classmethod
    def circle(cls, h: float, r: float, n: int = 360) -> "WeldGroup":
        """Circular weld of radius ``r`` (approximated by ``n`` chords)."""
        g = cls(h)
        pts = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n))
               for i in range(n + 1)]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            g.add_line(a, b)
        return g

    # -- geometry (as lines) ---------------------------------------------------
    @property
    def length(self) -> float:
        return sum(math.dist(a, b) for a, b in self.lines)

    @property
    def throat_area(self) -> float:
        """``A = 0.707 h L`` [m^2]."""
        return 0.707 * self.h * self.length

    @property
    def centroid(self) -> Tuple[float, float]:
        L = self.length
        x = sum(math.dist(a, b) * (a[0] + b[0]) / 2 for a, b in self.lines) / L
        y = sum(math.dist(a, b) * (a[1] + b[1]) / 2 for a, b in self.lines) / L
        return x, y

    def _unit_moments(self) -> Tuple[float, float]:
        """Unit second moments ``(Iux, Iuy)`` about centroidal axes [m^3]."""
        xc, yc = self.centroid
        Ix = Iy = 0.0
        for a, b in self.lines:
            L = math.dist(a, b)
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            dx, dy = b[0] - a[0], b[1] - a[1]
            Ix += L * dy**2 / 12 + L * (my - yc) ** 2
            Iy += L * dx**2 / 12 + L * (mx - xc) ** 2
        return Ix, Iy

    @property
    def Iu(self) -> float:
        """Unit second moment about the centroidal x axis (bending about x) [m^3]."""
        return self._unit_moments()[0]

    @property
    def Iu_y(self) -> float:
        """Unit second moment about the centroidal y axis [m^3]."""
        return self._unit_moments()[1]

    @property
    def Ju(self) -> float:
        """Unit polar second moment about the centroid [m^3]."""
        ix, iy = self._unit_moments()
        return ix + iy

    @property
    def J(self) -> float:
        """Polar second moment of the throat area ``0.707 h Ju`` [m^4]."""
        return 0.707 * self.h * self.Ju

    @property
    def I(self) -> float:
        """Second moment of the throat area about x ``0.707 h Iu`` [m^4]."""
        return 0.707 * self.h * self.Iu

    def _points(self) -> List[Tuple[float, float]]:
        pts = []
        for a, b in self.lines:
            pts.extend([a, b])
        return pts

    # -- stresses ----------------------------------------------------------------
    def torsion(self, Fx: float, Fy: float, x_load: float, y_load: float,
                points: Optional[List[Tuple[float, float]]] = None
                ) -> Tuple[float, Tuple[float, float]]:
        """Maximum throat shear stress for an in-plane load ``(Fx, Fy)`` acting
        at ``(x_load, y_load)`` (direct shear plus torsion about the centroid).

        Returns ``(tau_max, point)``. Weld ends are checked by default.
        """
        xc, yc = self.centroid
        A, J = self.throat_area, self.J
        T = (x_load - xc) * Fy - (y_load - yc) * Fx
        best = (0.0, (xc, yc))
        for x, y in (points or self._points()):
            tx = Fx / A - T * (y - yc) / J
            ty = Fy / A + T * (x - xc) / J
            tau = math.hypot(tx, ty)
            if tau > best[0]:
                best = (tau, (x, y))
        return best

    def bending(self, V: float, M: float) -> float:
        """Throat shear stress for an out-of-plane load: shear ``V`` over the
        throat area combined with bending ``M`` about the centroidal x axis
        (``tau = sqrt((V/A)^2 + (M c / I)^2)``)."""
        _, yc = self.centroid
        c = max(abs(y - yc) for _, y in self._points())
        t1 = V / self.throat_area
        t2 = M * c / self.I
        return math.hypot(t1, t2)
