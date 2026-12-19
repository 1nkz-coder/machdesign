"""Unit handling.

Convention
----------
Every function in ``machdesign`` works in **coherent SI units** internally:
metres, newtons, pascals, kilograms, seconds, radians, kelvin (temperature
*differences*; absolute temperatures are documented per function).

You can work in two ways:

1. **Plain numbers with conversion constants** (no extra dependency)::

       from machdesign.units import MPa, mm, kN
       sigma = 120 * MPa          # 1.2e8 (Pa)
       d = 25 * mm                # 0.025 (m)
       print(sigma / MPa)         # back to MPa

2. **pint quantities** (``pip install machdesign[units]``). Any argument that
   is a pint ``Quantity`` is converted to SI base units automatically by the
   :func:`accepts_quantities` decorator used on public functions. Results are
   returned as plain SI floats.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# --- length -----------------------------------------------------------------
m = 1.0
mm = 1e-3
cm = 1e-2
um = 1e-6
inch = 0.0254
ft = 0.3048

# --- area / volume ---------------------------------------------------------
mm2 = mm**2
mm3 = mm**3
mm4 = mm**4
inch2 = inch**2
inch3 = inch**3
inch4 = inch**4

# --- force ------------------------------------------------------------------
N = 1.0
kN = 1e3
MN = 1e6
lbf = 4.4482216152605
kip = 1e3 * lbf

# --- moment / torque --------------------------------------------------------
N_m = 1.0
N_mm = 1e-3
kN_m = 1e3
lbf_in = lbf * inch
lbf_ft = lbf * ft
kip_in = kip * inch

# --- pressure / stress ------------------------------------------------------
Pa = 1.0
kPa = 1e3
MPa = 1e6
GPa = 1e9
bar = 1e5
psi = lbf / inch**2
ksi = 1e3 * psi
Mpsi = 1e6 * psi

# --- mass / density ---------------------------------------------------------
kg = 1.0
g = 1e-3
lbm = 0.45359237
kg_m3 = 1.0
g_cm3 = 1e3

# --- energy / power ---------------------------------------------------------
J = 1.0
kW = 1e3
W = 1.0
hp = 745.699872

# --- time / speed -----------------------------------------------------------
s = 1.0
minute = 60.0
hour = 3600.0
rpm = 2.0 * math.pi / 60.0  # rad/s per rev/min
rad_s = 1.0

# --- angle ------------------------------------------------------------------
rad = 1.0
deg = math.pi / 180.0

# --- fracture toughness -----------------------------------------------------
MPa_sqrt_m = 1e6
ksi_sqrt_in = ksi * math.sqrt(inch)


def celsius_to_kelvin(t_c: float) -> float:
    return t_c + 273.15


def kelvin_to_celsius(t_k: float) -> float:
    return t_k - 273.15


def celsius_to_fahrenheit(t_c: float) -> float:
    return t_c * 9.0 / 5.0 + 32.0


def fahrenheit_to_celsius(t_f: float) -> float:
    return (t_f - 32.0) * 5.0 / 9.0


def _is_quantity(x: Any) -> bool:
    return hasattr(x, "to_base_units") and hasattr(x, "magnitude")


def si(x: Any) -> Any:
    """Return ``x`` as an SI magnitude.

    pint quantities are converted to SI base units; anything else is returned
    unchanged (assumed already SI).
    """
    if _is_quantity(x):
        return x.to_base_units().magnitude
    return x


def accepts_quantities(func: F) -> F:
    """Decorator: convert any pint ``Quantity`` arguments to SI magnitudes."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        args = tuple(si(a) for a in args)
        kwargs = {k: si(v) for k, v in kwargs.items()}
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]
