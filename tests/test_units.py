import pytest

from machdesign import fatigue, stress
from machdesign.units import MPa, inch, ksi, mm, psi


def test_constants():
    assert ksi / MPa == pytest.approx(6.894757, rel=1e-6)
    assert inch / mm == pytest.approx(25.4)
    assert psi == pytest.approx(6894.757, rel=1e-6)


def test_pint_quantities_accepted():
    pint = pytest.importorskip("pint")
    u = pint.UnitRegistry()
    assert stress.von_mises_2d(100 * u.MPa, 0 * u.MPa, 0 * u.MPa) == pytest.approx(100e6)
    kb = fatigue.size_factor(32 * u.mm)
    assert kb == pytest.approx(0.856, abs=1e-3)
    ka = fatigue.surface_factor((520 * u.MPa).to("ksi"), "machined")
    assert ka == pytest.approx(0.860, abs=1e-3)
