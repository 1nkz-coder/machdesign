"""Mechanical springs.

* Spring wire materials: minimum tensile strength ``Sut = A / d^m``, moduli,
  allowable torsional stress fractions.
* :class:`CompressionSpring` — rate, stresses (Bergstrasser/Wahl), end types,
  lengths, solid-height check, buckling, surge frequency, mass, static and
  fatigue (Zimmerli data with Gerber, Goodman or Sines) factors of safety.
* :class:`ExtensionSpring` — body and hook stresses, initial-tension range.
* :class:`TorsionSpring` — bending stress, angular rate, diameter reduction.
* :class:`BellevilleSpring` — Almen-Laszlo load-deflection and stresses.

SI units (m, N, Pa); wire-strength fits are evaluated in mm and MPa
internally.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

from .units import GPa, MPa, mm

__all__ = [
    "SpringWire", "WIRES", "wire", "bergstrasser_factor", "wahl_factor",
    "CompressionSpring", "ExtensionSpring", "TorsionSpring", "BellevilleSpring",
    "ZIMMERLI",
]


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SpringWire:
    name: str
    A_MPa: float
    """Constant ``A`` in ``Sut = A / d^m`` with ``d`` in mm, Sut in MPa."""
    m: float
    d_range_mm: Tuple[float, float]
    E: float
    G: float
    static_fraction: float
    """Allowable torsional stress / Sut for static service, set not removed."""
    static_fraction_set_removed: float
    rho: float = 7850.0

    def Sut(self, d: float) -> float:
        """Minimum tensile strength for wire diameter ``d`` [Pa]."""
        dm = d / mm
        lo, hi = self.d_range_mm
        if not lo * 0.999 <= dm <= hi * 1.001:
            import warnings

            warnings.warn(f"d = {dm:.3g} mm outside the {self.name} fit range {lo}-{hi} mm",
                          stacklevel=2)
        return self.A_MPa / dm**self.m * MPa

    def Ssy(self, d: float, *, set_removed: bool = False) -> float:
        """Torsional yield (allowable) strength for static service [Pa]."""
        f = self.static_fraction_set_removed if set_removed else self.static_fraction
        return f * self.Sut(d)


#: Strength constants A, m (Shigley Table 10-4; music, oil-tempered and
#: hard-drawn constants confirmed in published solutions; the other wires give
#: strengths within the ASTM/manufacturer ranges) and moduli (Table 10-5).
WIRES: Dict[str, SpringWire] = {w.name: w for w in [
    SpringWire("music wire A228", 2211, 0.145, (0.10, 6.5), 203.4 * GPa, 81.7 * GPa,
               0.45, 0.65),
    SpringWire("oil-tempered A229", 1855, 0.187, (0.5, 12.7), 196.5 * GPa, 77.2 * GPa,
               0.50, 0.70),
    SpringWire("hard-drawn A227", 1783, 0.190, (0.7, 12.7), 197.2 * GPa, 79.3 * GPa,
               0.45, 0.65),
    SpringWire("chrome-vanadium A232", 2005, 0.168, (0.8, 11.1), 203.4 * GPa, 77.2 * GPa,
               0.50, 0.70),
    SpringWire("chrome-silicon A401", 1974, 0.108, (1.6, 9.5), 203.4 * GPa, 77.2 * GPa,
               0.50, 0.70),
    SpringWire("stainless 302 A313", 1867, 0.146, (0.3, 2.5), 193.0 * GPa, 69.0 * GPa,
               0.35, 0.60, rho=7920.0),
]}


def wire(name: str) -> SpringWire:
    """Look up a spring wire (partial, case-insensitive match allowed)."""
    if name in WIRES:
        return WIRES[name]
    hits = [w for k, w in WIRES.items() if name.lower() in k.lower()]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"unknown wire '{name}'; options: {list(WIRES)}")


#: Zimmerli fatigue data for spring steel wire < 10 mm, ``(Ssa, Ssm)`` [Pa].
ZIMMERLI = {"unpeened": (241 * MPa, 379 * MPa), "peened": (398 * MPa, 534 * MPa)}


def bergstrasser_factor(C: float) -> float:
    """Stress correction (curvature + direct shear) ``KB = (4C+2)/(4C-3)``."""
    return (4 * C + 2) / (4 * C - 3)


def wahl_factor(C: float) -> float:
    """Wahl factor ``KW = (4C-1)/(4C-4) + 0.615/C``."""
    return (4 * C - 1) / (4 * C - 4) + 0.615 / C


# ---------------------------------------------------------------------------
# Compression springs
# ---------------------------------------------------------------------------
EndType = Literal["plain", "plain_ground", "squared", "squared_ground"]

#: Buckling end-condition constants alpha.
BUCKLING_ALPHA = {
    "fixed_fixed": 0.5,       # both ends on flat parallel surfaces
    "fixed_pivoted": 0.707,
    "pivoted_pivoted": 1.0,
    "fixed_free": 2.0,
}


@dataclass(frozen=True)
class CompressionSpring:
    """Helical compression spring of round wire.

    Parameters
    ----------
    d : wire diameter [m]
    D : mean coil diameter [m]
    Na : active coils
    material : spring wire (gives E, G and Sut); or give ``G`` and ``Sut``
    ends : end type
    L0 : free length [m]; if omitted, computed from ``pitch``
    pitch : coil pitch [m] (used only if ``L0`` is not given)
    """

    d: float
    D: float
    Na: float
    material: Optional[SpringWire] = None
    ends: EndType = "squared_ground"
    L0: Optional[float] = None
    pitch: Optional[float] = None
    G: Optional[float] = None
    E: Optional[float] = None
    Sut_override: Optional[float] = None

    # -- geometry ------------------------------------------------------------
    @property
    def C(self) -> float:
        """Spring index ``D/d`` (preferred 4 to 12)."""
        return self.D / self.d

    @property
    def _G(self) -> float:
        if self.G is not None:
            return self.G
        if self.material is None:
            raise ValueError("give material or G")
        return self.material.G

    @property
    def _E(self) -> float:
        if self.E is not None:
            return self.E
        if self.material is None:
            raise ValueError("give material or E")
        return self.material.E

    @property
    def Sut(self) -> float:
        if self.Sut_override is not None:
            return self.Sut_override
        if self.material is None:
            raise ValueError("give material or Sut_override")
        return self.material.Sut(self.d)

    @property
    def Nt(self) -> float:
        """Total coils."""
        return {"plain": self.Na, "plain_ground": self.Na + 1,
                "squared": self.Na + 2, "squared_ground": self.Na + 2}[self.ends]

    @property
    def Ls(self) -> float:
        """Solid length [m]."""
        if self.ends in ("plain", "squared"):
            return self.d * (self.Nt + 1)
        return self.d * self.Nt

    @property
    def free_length(self) -> float:
        """Free length ``L0`` [m]."""
        if self.L0 is not None:
            return self.L0
        if self.pitch is None:
            raise ValueError("give L0 or pitch")
        p, Na, d = self.pitch, self.Na, self.d
        return {"plain": p * Na + d, "plain_ground": p * (Na + 1),
                "squared": p * Na + 3 * d, "squared_ground": p * Na + 2 * d}[self.ends]

    @property
    def coil_pitch(self) -> float:
        """Pitch from the free length [m]."""
        L0, Na, d = self.free_length, self.Na, self.d
        return {"plain": (L0 - d) / Na, "plain_ground": L0 / (Na + 1),
                "squared": (L0 - 3 * d) / Na, "squared_ground": (L0 - 2 * d) / Na}[self.ends]

    # -- stiffness and stress ------------------------------------------------
    @property
    def k(self) -> float:
        """Spring rate ``d^4 G / (8 D^3 Na)`` [N/m]."""
        return self.d**4 * self._G / (8 * self.D**3 * self.Na)

    def stress(self, F: float, *, factor: Literal["bergstrasser", "wahl"] = "bergstrasser"
               ) -> float:
        """Maximum shear stress ``K 8 F D / (pi d^3)`` [Pa]."""
        K = bergstrasser_factor(self.C) if factor == "bergstrasser" else wahl_factor(self.C)
        return K * 8 * F * self.D / (math.pi * self.d**3)

    @property
    def Fs(self) -> float:
        """Force to close the spring solid [N]."""
        return self.k * (self.free_length - self.Ls)

    def n_solid(self, *, set_removed: bool = False) -> float:
        """Static factor of safety when compressed solid ``Ssy / tau_s``."""
        if self.material is None:
            raise ValueError("needs a material")
        return self.material.Ssy(self.d, set_removed=set_removed) / self.stress(self.Fs)

    # -- stability and dynamics ----------------------------------------------
    def critical_length(self, end_condition: str = "fixed_fixed") -> float:
        """Free length above which the spring may buckle [m]."""
        a = BUCKLING_ALPHA[end_condition]
        E, G = self._E, self._G
        return math.pi * self.D / a * math.sqrt(2 * (E - G) / (2 * G + E))

    def is_stable(self, end_condition: str = "fixed_fixed") -> bool:
        return self.free_length < self.critical_length(end_condition)

    @property
    def mass(self) -> float:
        """Mass of the active coils [kg]."""
        rho = self.material.rho if self.material is not None else 7850.0
        return math.pi**2 * self.d**2 * self.D * self.Na * rho / 4

    @property
    def surge_frequency(self) -> float:
        """Fundamental surge frequency, both ends on flat plates [Hz]
        ``f = 0.5 sqrt(k / m)``. Halve it for one end fixed and one free."""
        return 0.5 * math.sqrt(self.k / self.mass)

    # -- fatigue -------------------------------------------------------------
    def fatigue_safety_factor(self, F_max: float, F_min: float, *,
                              criterion: Literal["gerber", "goodman", "sines"] = "gerber",
                              peened: bool = False) -> float:
        """Fatigue factor of safety with Zimmerli endurance data.

        Uses ``Ssu = 0.67 Sut``. Gerber and Goodman use the Zimmerli point to
        find the fully reversed endurance strength; Sines ignores mean stress.
        """
        Fa, Fm = (F_max - F_min) / 2, (F_max + F_min) / 2
        KB = bergstrasser_factor(self.C)
        ta = KB * 8 * Fa * self.D / (math.pi * self.d**3)
        tm = KB * 8 * Fm * self.D / (math.pi * self.d**3)
        Ssa, Ssm = ZIMMERLI["peened" if peened else "unpeened"]
        Ssu = 0.67 * self.Sut
        if criterion == "sines":
            return Ssa / ta
        if criterion == "goodman":
            Sse = Ssa / (1 - Ssm / Ssu)
            return 1.0 / (ta / Sse + tm / Ssu)
        if criterion == "gerber":
            Sse = Ssa / (1 - (Ssm / Ssu) ** 2)
            if tm == 0:
                return Sse / ta
            return 0.5 * (Ssu / tm) ** 2 * (ta / Sse) * (
                -1 + math.sqrt(1 + (2 * tm * Sse / (Ssu * ta)) ** 2))
        raise ValueError("criterion must be gerber, goodman or sines")


# ---------------------------------------------------------------------------
# Extension springs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ExtensionSpring:
    """Helical extension spring with machine (full-loop) hooks.

    ``r1`` is the mean radius of the hook bend (for bending at A) and ``r2``
    the mean radius of the transition bend (torsion at B); both default to
    ``D/2``.
    """

    d: float
    D: float
    Nb: float
    material: SpringWire
    Fi: float = 0.0
    r1: Optional[float] = None
    r2: Optional[float] = None

    @property
    def C(self) -> float:
        return self.D / self.d

    @property
    def Na(self) -> float:
        """Equivalent active coils ``Nb + G/E``."""
        return self.Nb + self.material.G / self.material.E

    @property
    def k(self) -> float:
        return self.d**4 * self.material.G / (8 * self.D**3 * self.Na)

    @property
    def free_length(self) -> float:
        """``L0 = 2 (D - d) + (Nb + 1) d`` [m]."""
        return 2 * (self.D - self.d) + (self.Nb + 1) * self.d

    def body_stress(self, F: float) -> float:
        return bergstrasser_factor(self.C) * 8 * F * self.D / (math.pi * self.d**3)

    @property
    def initial_stress(self) -> float:
        return self.body_stress(self.Fi)

    def preferred_initial_stress_range(self) -> Tuple[float, float]:
        """Preferred range of uncorrected initial-tension stress [Pa]."""
        C = self.C
        mid = 231 / math.exp(0.105 * C)
        dev = 6.9 * (4 - (C - 3) / 6.5)
        return (mid - dev) * MPa, (mid + dev) * MPa

    def hook_stresses(self, F: float) -> Tuple[float, float]:
        """``(sigma_A, tau_B)``: bending+axial stress at the hook bend and
        torsional stress at the transition bend [Pa]."""
        r1 = self.D / 2 if self.r1 is None else self.r1
        r2 = self.D / 2 if self.r2 is None else self.r2
        C1, C2 = 2 * r1 / self.d, 2 * r2 / self.d
        KA = (4 * C1**2 - C1 - 1) / (4 * C1 * (C1 - 1))
        KB = (4 * C2 - 1) / (4 * C2 - 4)
        sA = F * (KA * 16 * self.D / (math.pi * self.d**3) + 4 / (math.pi * self.d**2))
        tB = KB * 8 * F * self.D / (math.pi * self.d**3)
        return sA, tB

    def deflection(self, F: float) -> float:
        """Extension under force ``F`` (zero until ``F > Fi``) [m]."""
        return max(0.0, (F - self.Fi) / self.k)


# ---------------------------------------------------------------------------
# Torsion springs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TorsionSpring:
    """Helical torsion spring loaded by moment ``M`` (round wire).

    ``l1, l2`` are the straight end lengths (they add effective coils).
    """

    d: float
    D: float
    Nb: float
    material: SpringWire
    l1: float = 0.0
    l2: float = 0.0

    @property
    def C(self) -> float:
        return self.D / self.d

    @property
    def Na(self) -> float:
        return self.Nb + (self.l1 + self.l2) / (3 * math.pi * self.D)

    @property
    def Ki(self) -> float:
        """Inner-fibre stress correction ``(4C^2 - C - 1)/(4C(C - 1))``."""
        C = self.C
        return (4 * C**2 - C - 1) / (4 * C * (C - 1))

    def stress(self, M: float) -> float:
        """Maximum bending stress ``Ki 32 M / (pi d^3)`` [Pa]."""
        return self.Ki * 32 * M / (math.pi * self.d**3)

    @property
    def k_per_turn(self) -> float:
        """Moment per turn ``d^4 E / (10.8 D Na)`` [N m / turn] (includes friction allowance)."""
        return self.d**4 * self.material.E / (10.8 * self.D * self.Na)

    @property
    def k_per_rad(self) -> float:
        return self.k_per_turn / (2 * math.pi)

    def diameter_under_load(self, turns: float) -> float:
        """Mean coil diameter after winding up ``turns`` [m]."""
        return self.Nb * self.D / (self.Nb + turns)

    def yield_strength(self) -> float:
        """Bending yield estimate ``Sy = 0.78 Sut`` for carbon/low-alloy wire [Pa]."""
        return 0.78 * self.material.Sut(self.d)


# ---------------------------------------------------------------------------
# Belleville springs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BellevilleSpring:
    """Belleville (coned disk) spring, Almen-Laszlo equations.

    Parameters: outer and inner diameters ``Do, Di``, thickness ``t``, cone
    height ``h`` (free height minus thickness), ``E``, ``nu``.
    """

    Do: float
    Di: float
    t: float
    h: float
    E: float = 207e9
    nu: float = 0.3

    @property
    def Rd(self) -> float:
        return self.Do / self.Di

    @property
    def _K(self) -> Tuple[float, float, float]:
        Rd = self.Rd
        lnR = math.log(Rd)
        K1 = 6 / (math.pi * lnR) * (Rd - 1) ** 2 / Rd**2
        K2 = 6 / (math.pi * lnR) * ((Rd - 1) / lnR - 1)
        K3 = 3 * (Rd - 1) / (math.pi * lnR)
        return K1, K2, K3

    def force(self, delta: float) -> float:
        """Axial load at deflection ``delta`` [N]."""
        K1 = self._K[0]
        c = 4 * self.E * delta / ((1 - self.nu**2) * K1 * self.Do**2)
        return c * ((self.h - delta) * (self.h - delta / 2) * self.t + self.t**3)

    def flat_force(self) -> float:
        """Load to flatten the disk (``delta = h``) [N]."""
        return self.force(self.h)

    def stress_inner_top(self, delta: float) -> float:
        """Compressive stress at the inner upper edge (usually the largest) [Pa]."""
        K1, K2, K3 = self._K
        c = 4 * self.E * delta / ((1 - self.nu**2) * K1 * self.Do**2)
        return -c * (K2 * (self.h - delta / 2) + K3 * self.t)

    @property
    def h_over_t(self) -> float:
        """``h/t``: about 1.41 gives a nearly constant load near flat."""
        return self.h / self.t
