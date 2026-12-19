"""Cross-section properties for common shapes (SI units).

Each constructor returns a :class:`Section` with area, second moments of area,
polar moment, elastic section moduli and the extreme-fibre distance used in
``sigma = M*c/I``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .units import accepts_quantities

__all__ = [
    "Section", "circle", "hollow_circle", "rectangle", "hollow_rectangle",
    "i_beam", "thin_tube",
]


@dataclass(frozen=True)
class Section:
    """Geometric properties of a cross-section.

    Attributes
    ----------
    A : area [m^2]
    Ix, Iy : second moments of area about the centroidal x (horizontal) and
        y (vertical) axes [m^4]. Bending about x uses ``Ix``.
    J : polar moment (exact for circles; torsion constant for other shapes) [m^4]
    cx, cy : distance from the centroid to the extreme fibre for bending about
        x and y respectively [m]
    Q_max : first moment of area about x at the centroid (for ``tau = VQ/Ib``) [m^3]
    b_na : width at the neutral axis [m]
    Wt : torsional section modulus, ``tau_max = T / Wt`` [m^3]
    name : description
    """

    A: float
    Ix: float
    Iy: float
    J: float
    cx: float
    cy: float
    Q_max: float
    b_na: float
    Wt: float
    name: str = ""

    @property
    def Zx(self) -> float:
        """Elastic section modulus for bending about x [m^3]."""
        return self.Ix / self.cx

    @property
    def Zy(self) -> float:
        """Elastic section modulus for bending about y [m^3]."""
        return self.Iy / self.cy

    @property
    def rx(self) -> float:
        """Radius of gyration about x [m]."""
        return math.sqrt(self.Ix / self.A)

    @property
    def ry(self) -> float:
        """Radius of gyration about y [m]."""
        return math.sqrt(self.Iy / self.A)

    def max_transverse_shear_stress(self, V: float) -> float:
        """Maximum transverse shear stress ``V Q / (I b)`` at the neutral axis [Pa]."""
        return V * self.Q_max / (self.Ix * self.b_na)


@accepts_quantities
def circle(d: float) -> Section:
    """Solid circular section of diameter ``d``."""
    A = math.pi * d**2 / 4
    I = math.pi * d**4 / 64
    J = 2 * I
    return Section(A=A, Ix=I, Iy=I, J=J, cx=d / 2, cy=d / 2, Q_max=d**3 / 12, b_na=d,
                   Wt=J / (d / 2), name=f"circle d={d:g}")


@accepts_quantities
def hollow_circle(D: float, d: float) -> Section:
    """Hollow circular (tube) section, outer diameter ``D``, inner ``d``."""
    if not 0 <= d < D:
        raise ValueError("require 0 <= d < D")
    A = math.pi * (D**2 - d**2) / 4
    I = math.pi * (D**4 - d**4) / 64
    J = 2 * I
    Q = (D**3 - d**3) / 12
    return Section(A=A, Ix=I, Iy=I, J=J, cx=D / 2, cy=D / 2, Q_max=Q, b_na=D - d,
                   Wt=J / (D / 2), name=f"hollow circle D={D:g} d={d:g}")


def _rect_torsion(a: float, b: float) -> tuple[float, float]:
    """Torsion constant and modulus of a rectangle, a >= b (series solution)."""
    a, b = max(a, b), min(a, b)
    # Saint-Venant series for torsion constant
    s = 0.0
    for n in range(1, 200, 2):
        s += math.tanh(n * math.pi * a / (2 * b)) / n**5
    J = a * b**3 / 3 * (1 - 192 * b / (math.pi**5 * a) * s)
    # max shear stress: tau = T b / J * k, use series for k
    s2 = 0.0
    for n in range(1, 200, 2):
        s2 += 1.0 / (n**2 * math.cosh(n * math.pi * a / (2 * b)))
    k = 1 - 8 / math.pi**2 * s2
    Wt = J / (b * k)
    return J, Wt


@accepts_quantities
def rectangle(b: float, h: float) -> Section:
    """Solid rectangle, width ``b`` (along x) and height ``h`` (along y)."""
    A = b * h
    J, Wt = _rect_torsion(b, h)
    return Section(A=A, Ix=b * h**3 / 12, Iy=h * b**3 / 12, J=J, cx=h / 2, cy=b / 2,
                   Q_max=b * h**2 / 8, b_na=b, Wt=Wt, name=f"rectangle {b:g}x{h:g}")


@accepts_quantities
def hollow_rectangle(B: float, H: float, b: float, h: float) -> Section:
    """Rectangular tube: outer ``B x H``, inner ``b x h`` (centred).

    Torsion properties use the thin-walled (Bredt) approximation with the
    smaller wall thickness.
    """
    if not (b < B and h < H):
        raise ValueError("inner dimensions must be smaller than outer")
    A = B * H - b * h
    Ix = (B * H**3 - b * h**3) / 12
    Iy = (H * B**3 - h * b**3) / 12
    t_web, t_fl = (B - b) / 2, (H - h) / 2
    t = min(t_web, t_fl)
    Am = (B - t_web) * (H - t_fl)
    perim = 2 * ((B - t_web) + (H - t_fl))
    J = 4 * Am**2 * t / perim
    Wt = 2 * Am * t
    Q = B * H**2 / 8 - b * h**2 / 8
    return Section(A=A, Ix=Ix, Iy=Iy, J=J, cx=H / 2, cy=B / 2, Q_max=Q, b_na=B - b,
                   Wt=Wt, name=f"hollow rectangle {B:g}x{H:g} / {b:g}x{h:g}")


@accepts_quantities
def i_beam(bf: float, h: float, tf: float, tw: float) -> Section:
    """Doubly symmetric I-section: flange width ``bf``, overall depth ``h``,
    flange thickness ``tf``, web thickness ``tw``. Fillets are ignored."""
    hw = h - 2 * tf
    A = 2 * bf * tf + hw * tw
    Ix = (bf * h**3 - (bf - tw) * hw**3) / 12
    Iy = (2 * tf * bf**3 + hw * tw**3) / 12
    J = (2 * bf * tf**3 + (h - tf) * tw**3) / 3
    Wt = J / max(tf, tw)
    Q = bf * tf * (h - tf) / 2 + tw * (hw / 2) ** 2 / 2
    return Section(A=A, Ix=Ix, Iy=Iy, J=J, cx=h / 2, cy=bf / 2, Q_max=Q, b_na=tw,
                   Wt=Wt, name=f"I-beam bf={bf:g} h={h:g}")


@accepts_quantities
def thin_tube(dm: float, t: float, *, D: Optional[float] = None) -> Section:
    """Thin-walled round tube with mean diameter ``dm`` and wall ``t``."""
    D = dm + t if D is None else D
    return hollow_circle(D, D - 2 * t)
