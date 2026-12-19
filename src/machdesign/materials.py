"""Engineering materials.

A :class:`Material` holds the properties used in machine design calculations.
A small built-in database of common alloys is provided; you can add your own
with :func:`register` or by constructing :class:`Material` directly.

.. warning::
   Built-in values are **typical or specification-minimum values** gathered
   from open handbook sources and are intended for preliminary design and
   education. Always use certified data (mill certificates, the governing
   specification or your organisation's allowables) for final design.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Optional

from .units import GPa, MPa

__all__ = ["Material", "get", "register", "names", "search"]


@dataclass(frozen=True)
class Material:
    """Mechanical properties of a material (SI units).

    Parameters
    ----------
    name : str
        Unique designation, e.g. ``"AISI 1045 CD"``.
    E : float
        Young's modulus [Pa].
    nu : float
        Poisson's ratio [-].
    Sut : float
        Ultimate tensile strength [Pa].
    Sy : float, optional
        Tensile yield strength (0.2 % offset) [Pa]. ``None`` for brittle
        materials without a defined yield.
    G : float, optional
        Shear modulus [Pa]. Computed from ``E/(2(1+nu))`` if omitted.
    rho : float, optional
        Density [kg/m^3].
    Suc : float, optional
        Ultimate compressive strength [Pa] (brittle materials). Defaults to
        ``Sut`` for ductile materials.
    elongation : float, optional
        Elongation at break as a fraction (0.15 = 15 %). Materials with
        elongation >= 0.05 are treated as ductile.
    HB : float, optional
        Brinell hardness.
    alpha : float, optional
        Coefficient of thermal expansion [1/K].
    KIc : float, optional
        Plane-strain fracture toughness [Pa*sqrt(m)].
    fatigue : dict, optional
        Strain-life parameters: ``sigma_f`` [Pa], ``b``, ``eps_f``, ``c``,
        and optionally ``K_prime`` [Pa], ``n_prime`` (cyclic stress-strain).
    category : str
        Family, e.g. ``"carbon steel"``, ``"aluminum"``.
    condition : str
        Processing condition, e.g. ``"cold drawn"``.
    source : str
        Where the numbers come from.
    """

    name: str
    E: float
    nu: float
    Sut: float
    Sy: Optional[float] = None
    G: Optional[float] = None
    rho: Optional[float] = None
    Suc: Optional[float] = None
    elongation: Optional[float] = None
    HB: Optional[float] = None
    alpha: Optional[float] = None
    KIc: Optional[float] = None
    fatigue: Dict[str, float] = field(default_factory=dict)
    category: str = ""
    condition: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        if self.G is None:
            object.__setattr__(self, "G", self.E / (2.0 * (1.0 + self.nu)))
        if self.Suc is None:
            object.__setattr__(self, "Suc", self.Sut)

    @property
    def is_ductile(self) -> bool:
        """True if elongation >= 5 % (or yield is defined and elongation unknown)."""
        if self.elongation is not None:
            return self.elongation >= 0.05
        return self.Sy is not None

    def with_(self, **changes) -> "Material":
        """Return a copy with some properties changed (e.g. measured values)."""
        return replace(self, **changes)

    def __str__(self) -> str:
        parts = [f"{self.name}: E={self.E / GPa:.0f} GPa, Sut={self.Sut / MPa:.0f} MPa"]
        if self.Sy is not None:
            parts.append(f"Sy={self.Sy / MPa:.0f} MPa")
        return ", ".join(parts)


_DB: Dict[str, Material] = {}


def _key(name: str) -> str:
    return " ".join(name.upper().replace("-", " ").split())


def register(material: Material, overwrite: bool = False) -> Material:
    """Add a material to the database."""
    k = _key(material.name)
    if k in _DB and not overwrite:
        raise KeyError(f"Material '{material.name}' already registered (use overwrite=True)")
    _DB[k] = material
    return material


def get(name: str) -> Material:
    """Look up a material by name (case- and hyphen-insensitive)."""
    try:
        return _DB[_key(name)]
    except KeyError:
        close = search(name.split()[-1]) if name.split() else []
        hint = f" Did you mean one of: {', '.join(m.name for m in close[:8])}?" if close else ""
        raise KeyError(f"Unknown material '{name}'.{hint}") from None


def names() -> list[str]:
    """All registered material names."""
    return sorted(m.name for m in _DB.values())


def search(text: str) -> list[Material]:
    """Materials whose name, category or condition contains ``text``."""
    t = text.upper()
    return [
        m for m in _DB.values()
        if t in m.name.upper() or t in m.category.upper() or t in m.condition.upper()
    ]


# ---------------------------------------------------------------------------
# Built-in data
# ---------------------------------------------------------------------------
# Elastic constants for families (typical values).
_STEEL: Dict[str, Any] = dict(E=207 * GPa, nu=0.292, G=79.3 * GPa, rho=7850.0, alpha=11.7e-6)
_STAINLESS: Dict[str, Any] = dict(E=190 * GPa, nu=0.305, G=73.1 * GPa, rho=8000.0, alpha=17.3e-6)
_ALUMINUM: Dict[str, Any] = dict(E=71.7 * GPa, nu=0.333, G=26.9 * GPa, rho=2770.0, alpha=23.6e-6)
_TITANIUM: Dict[str, Any] = dict(E=114 * GPa, nu=0.34, G=42.4 * GPa, rho=4430.0, alpha=8.6e-6)

_SRC_CS = ("ASTM minimum values, 18-32 mm bars (1986 SAE Handbook, as tabulated in "
           "Shigley's MED Table A-20)")
_SRC_HT = ("Mean values for heat-treated steels (SAE handbook data as tabulated in "
           "Shigley's MED Table A-21)")


def _steel(name, Sut, Sy, elong, HB, condition, cat="carbon steel", src=_SRC_CS, **kw):
    return Material(name=name, Sut=Sut * MPa, Sy=Sy * MPa, elongation=elong, HB=HB,
                    condition=condition, category=cat, source=src, **{**_STEEL, **kw})


_builtin: Iterable[Material] = [
    # Plain carbon steels: (Sut MPa, Sy MPa, elongation, HB)
    _steel("AISI 1006 HR", 300, 170, 0.30, 86, "hot rolled"),
    _steel("AISI 1006 CD", 330, 280, 0.20, 95, "cold drawn"),
    _steel("AISI 1010 HR", 320, 180, 0.28, 95, "hot rolled"),
    _steel("AISI 1010 CD", 370, 300, 0.20, 105, "cold drawn"),
    _steel("AISI 1015 HR", 340, 190, 0.28, 101, "hot rolled"),
    _steel("AISI 1015 CD", 390, 320, 0.18, 111, "cold drawn"),
    _steel("AISI 1018 HR", 400, 220, 0.25, 116, "hot rolled"),
    _steel("AISI 1018 CD", 440, 370, 0.15, 126, "cold drawn"),
    _steel("AISI 1020 HR", 380, 210, 0.25, 111, "hot rolled"),
    _steel("AISI 1020 CD", 470, 390, 0.15, 131, "cold drawn"),
    _steel("AISI 1030 HR", 470, 260, 0.20, 137, "hot rolled"),
    _steel("AISI 1030 CD", 520, 440, 0.12, 149, "cold drawn"),
    _steel("AISI 1035 HR", 500, 270, 0.18, 143, "hot rolled"),
    _steel("AISI 1035 CD", 550, 460, 0.12, 163, "cold drawn"),
    _steel("AISI 1040 HR", 520, 290, 0.18, 149, "hot rolled"),
    _steel("AISI 1040 CD", 590, 490, 0.12, 170, "cold drawn"),
    _steel("AISI 1045 HR", 570, 310, 0.16, 163, "hot rolled"),
    _steel("AISI 1045 CD", 630, 530, 0.12, 179, "cold drawn"),
    _steel("AISI 1050 HR", 620, 340, 0.15, 179, "hot rolled"),
    _steel("AISI 1050 CD", 690, 580, 0.10, 197, "cold drawn"),
    _steel("AISI 1060 HR", 680, 370, 0.12, 201, "hot rolled"),
    _steel("AISI 1080 HR", 770, 420, 0.10, 229, "hot rolled"),
    _steel("AISI 1095 HR", 830, 460, 0.10, 248, "hot rolled"),
    # Heat-treated carbon and alloy steels: SAE handbook / Shigley Table A-21
    # (Sut MPa, Sy MPa, elongation, HB); Q&T = quenched and tempered at the
    # stated temperature.
    _steel("AISI 1035 Q&T 425C", 758, 558, 0.18, 220, "Q&T 425 C", src=_SRC_HT),
    _steel("AISI 1035 Q&T 540C", 710, 496, 0.23, 201, "Q&T 540 C", src=_SRC_HT),
    _steel("AISI 1035 Q&T 650C", 627, 427, 0.27, 180, "Q&T 650 C", src=_SRC_HT),
    _steel("AISI 1040 Q&T 540C", 779, 593, 0.23, 235, "Q&T 540 C", src=_SRC_HT),
    _steel("AISI 1050 Q&T 315C", 1516, 1240, 0.10, 450, "Q&T 315 C", src=_SRC_HT),
    _steel("AISI 1050 Q&T 480C", 1068, 896, 0.18, 310, "Q&T 480 C", src=_SRC_HT),
    _steel("AISI 1050 Q&T 650C", 723, 551, 0.28, 210, "Q&T 650 C", src=_SRC_HT),
    _steel("AISI 4130 HR Annealed", 620, 413, 0.30, 183, "hot rolled, annealed",
           cat="alloy steel", src=_SRC_HT),
    _steel("AISI 4130 CD Annealed", 675, 599, 0.21, 201, "cold drawn, annealed",
           cat="alloy steel", src=_SRC_HT),
    _steel("AISI 4130 Q&T 540C", 1006, 916, 0.17, 293, "Q&T 540 C", cat="alloy steel",
           src=_SRC_HT),
    _steel("AISI 4140 HR Annealed", 620, 434, 0.27, 187, "hot rolled, annealed",
           cat="alloy steel", src=_SRC_HT),
    _steel("AISI 4140 CD Annealed", 703, 620, 0.18, 223, "cold drawn, annealed",
           cat="alloy steel", src=_SRC_HT),
    _steel("AISI 4140 Q&T 540C", 1054, 903, 0.16, 302, "Q&T 540 C", cat="alloy steel",
           src=_SRC_HT),
    _steel("AISI 4340 HR Annealed", 696, 475, 0.21, 207, "hot rolled, annealed",
           cat="alloy steel", src=_SRC_HT),
    _steel("AISI 4340 CD Annealed", 765, 682, 0.16, 223, "cold drawn, annealed",
           cat="alloy steel", src=_SRC_HT),
    _steel("AISI 4340 Q&T 315C", 1791, 1612, 0.12, 498, "Q&T 315 C", cat="alloy steel",
           src=_SRC_HT),
    _steel("AISI 4340 Q&T 540C", 1254, 1116, 0.15, 363, "Q&T 540 C", cat="alloy steel",
           src=_SRC_HT),
    _steel("AISI 4340 Annealed", 745, 470, 0.22, 217, "annealed", cat="alloy steel",
           src="Typical values for annealed 4340 (ASM / aerospace data)"),
    # Stainless steels
    Material("AISI 304 Annealed", Sut=515 * MPa, Sy=205 * MPa, elongation=0.40, HB=201,
             category="stainless steel", condition="annealed",
             source="ASTM A240 minimum values", **_STAINLESS),
    Material("AISI 316 Annealed", Sut=515 * MPa, Sy=205 * MPa, elongation=0.40, HB=217,
             category="stainless steel", condition="annealed",
             source="ASTM A240 minimum values", **_STAINLESS),
    Material("AISI 17-4PH H1150", Sut=930 * MPa, Sy=725 * MPa, elongation=0.16, HB=277,
             category="stainless steel", condition="H1150",
             source="Typical minimum values for 17-4PH, condition H1150",
             **{**_STAINLESS, "E": 197 * GPa, "G": 77.2 * GPa, "nu": 0.272, "rho": 7800.0,
                "alpha": 10.8e-6}),
    # Aluminum alloys
    Material("Al 6061-T6", Sut=310 * MPa, Sy=276 * MPa, elongation=0.12, HB=95,
             category="aluminum", condition="T6",
             source="Typical values (ASM / Aluminum Association)",
             **{**_ALUMINUM, "E": 68.9 * GPa, "G": 26.0 * GPa, "nu": 0.33, "rho": 2700.0}),
    Material("Al 2024-T3", Sut=483 * MPa, Sy=345 * MPa, elongation=0.18, HB=120,
             category="aluminum", condition="T3", source="Typical values (open handbook data)",
             **{**_ALUMINUM, "E": 73.1 * GPa, "G": 28.0 * GPa, "nu": 0.33, "rho": 2780.0}),
    Material("Al 7075-T6", Sut=572 * MPa, Sy=503 * MPa, elongation=0.11, HB=150,
             category="aluminum", condition="T6", source="Typical values (open handbook data)",
             **{**_ALUMINUM, "E": 71.7 * GPa, "G": 26.9 * GPa, "nu": 0.33, "rho": 2810.0}),
    # Titanium
    Material("Ti-6Al-4V Annealed", Sut=950 * MPa, Sy=880 * MPa, elongation=0.14, HB=334,
             category="titanium", condition="annealed",
             source="Typical values for Grade 5 (open handbook data)", **_TITANIUM),
    # Cast irons
    Material("Gray Cast Iron ASTM 20", E=78 * GPa, nu=0.211, Sut=152 * MPa, Suc=572 * MPa,
             elongation=0.0, HB=156, rho=7200.0, category="cast iron", condition="as cast",
             source="Typical values for ASTM A48 class 20"),
    Material("Gray Cast Iron ASTM 30", E=100 * GPa, nu=0.211, Sut=214 * MPa, Suc=752 * MPa,
             elongation=0.0, HB=201, rho=7200.0, category="cast iron", condition="as cast",
             source="Typical values for ASTM A48 class 30"),
    Material("Gray Cast Iron ASTM 40", E=117 * GPa, nu=0.211, Sut=293 * MPa,
             Suc=965 * MPa, elongation=0.0, HB=235, rho=7200.0, category="cast iron",
             condition="as cast", source="Typical values for ASTM A48 class 40"),
    Material("Ductile Iron 80-55-06", E=169 * GPa, nu=0.29, Sut=552 * MPa, Sy=379 * MPa,
             elongation=0.06, HB=225, rho=7100.0, category="cast iron", condition="as cast",
             source="ASTM A536 grade 80-55-06 minimum values"),
]

for _m in _builtin:
    register(_m)
