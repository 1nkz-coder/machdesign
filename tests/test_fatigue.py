"""Fatigue tests, checked against standard textbook worked examples."""

import math

import pytest

from machdesign import fatigue as fa
from machdesign.units import MPa, ksi, mm


def test_endurance_limit_estimate():
    assert fa.endurance_limit_estimate(600 * MPa) == pytest.approx(300 * MPa)
    assert fa.endurance_limit_estimate(1600 * MPa) == pytest.approx(700 * MPa)


def test_sn_curve_1050HR_example():
    # 1050 HR steel, Sut = 90 kpsi, polished rotating-beam specimen, f = 0.86.
    Sut = 90 * ksi
    Se = fa.endurance_limit_estimate(Sut)
    assert Se / ksi == pytest.approx(45.0)
    curve = fa.sn_curve(Sut, Se, f=0.86)
    assert curve.a / ksi == pytest.approx(133.1, rel=2e-3)
    assert curve.b == pytest.approx(-0.0785, abs=2e-4)
    assert curve.strength(1e4) / ksi == pytest.approx(64.6, rel=3e-3)
    assert curve.life(55 * ksi) == pytest.approx(77_500, rel=0.02)


def test_fatigue_strength_fraction_fit():
    assert fa.fatigue_strength_fraction(90 * ksi) == pytest.approx(0.864, abs=1e-3)
    assert fa.fatigue_strength_fraction(50 * ksi) == 0.9


def test_sn_curve_continuity_and_inverse():
    curve = fa.sn_curve(700 * MPa, 300 * MPa)
    # continuous at N1 and Ne
    assert curve.strength(1e3) == pytest.approx(curve.f * curve.Sut)
    assert curve.strength(1e6) == pytest.approx(curve.Se)
    for N in (10.0, 500.0, 5e3, 2e5):
        assert curve.life(curve.strength(N)) == pytest.approx(N, rel=1e-9)
    assert math.isinf(curve.life(0.9 * curve.Se))


def test_surface_factor_machined_520MPa():
    assert fa.surface_factor(520 * MPa, "machined") == pytest.approx(0.860, abs=1e-3)


def test_size_factor_32mm():
    assert fa.size_factor(32 * mm) == pytest.approx(0.856, abs=1e-3)
    assert fa.size_factor(100 * mm) == pytest.approx(1.51 * 100 ** -0.157)
    assert fa.size_factor(32 * mm, "axial") == 1.0
    # non-rotating: de = 0.37 d
    assert fa.size_factor(100 * mm, rotating=False) == pytest.approx(1.24 * 37 ** -0.107)


def test_reliability_and_temperature_factors():
    assert fa.reliability_factor(0.99) == 0.814
    assert fa.reliability_factor(0.975) == pytest.approx(1 - 0.08 * 1.95996, abs=1e-4)
    assert fa.temperature_factor(20) == 1.0
    # polynomial vs tabulated ST/SRT ratios at 100..600 F
    table = {100: 1.008, 200: 1.020, 300: 1.024, 400: 1.018, 500: 0.995, 600: 0.963}
    for TF, ref in table.items():
        assert fa.temperature_factor((TF - 32) * 5 / 9) == pytest.approx(ref, abs=0.006)


def test_mean_stress_criteria():
    sa, sm, Se, Sut, Sy = 100 * MPa, 150 * MPa, 250 * MPa, 700 * MPa, 500 * MPa
    n_g = fa.fatigue_safety_factor(sa, sm, Se, Sut=Sut)
    assert 1 / n_g == pytest.approx(sa / Se + sm / Sut)
    n_s = fa.fatigue_safety_factor(sa, sm, Se, Sy=Sy, criterion="soderberg")
    assert n_s < n_g
    n_ger = fa.fatigue_safety_factor(sa, sm, Se, Sut=Sut, criterion="gerber")
    # Gerber point lies on the parabola
    assert (n_ger * sa / Se + (n_ger * sm / Sut) ** 2) == pytest.approx(1.0)
    assert n_ger > n_g
    n_e = fa.fatigue_safety_factor(sa, sm, Se, Sy=Sy, criterion="asme_elliptic")
    assert (n_e * sa / Se) ** 2 + (n_e * sm / Sy) ** 2 == pytest.approx(1.0)
    # fully reversed
    assert fa.fatigue_safety_factor(sa, 0.0, Se, Sut=Sut) == pytest.approx(2.5)
    # compressive mean
    assert fa.fatigue_safety_factor(sa, -200 * MPa, Se, Sut=Sut) == pytest.approx(2.5)
    assert fa.langer_yield_factor(sa, sm, Sy) == pytest.approx(2.0)


def test_equivalent_reversed_goodman():
    s = fa.equivalent_reversed_stress(100 * MPa, 350 * MPa, Sut=700 * MPa)
    assert s == pytest.approx(200 * MPa)


def test_rainflow_astm_e1049_example():
    # ASTM E1049-85 Fig. 6 example: -2, 1, -3, 5, -1, 3, -4, 4, -2
    series = [-2, 1, -3, 5, -1, 3, -4, 4, -2]
    cycles = fa.rainflow(series)
    tally = {}
    for rng, _mean, cnt in cycles:
        tally[rng] = tally.get(rng, 0) + cnt
    assert tally == {3: 0.5, 4: 1.5, 6: 0.5, 8: 1.0, 9: 0.5}


def test_reversals_handles_plateaus():
    assert fa.reversals([0, 1, 1, 2, 1, 1, 0, 3]) == [0, 2, 0, 3]


def test_miner():
    assert fa.miner_damage([1e4, 2e4], [1e5, 1e5]) == pytest.approx(0.3)
    assert fa.miner_damage([1e9], [math.inf]) == 0.0


def test_damage_from_history():
    curve = fa.sn_curve(700 * MPa, 300 * MPa)
    # constant amplitude 400 MPa fully reversed, 10 cycles
    hist = [0] + [400 * MPa, -400 * MPa] * 10 + [0]
    D = fa.damage_from_history(hist, curve, criterion="none")
    assert D == pytest.approx(10 / curve.life(400 * MPa), rel=0.1)


def test_strain_life_round_trip_and_transition():
    # SAE 1045-like constants
    m = fa.StrainLife(E=200e9, sigma_f=930e6, b=-0.095, eps_f=0.26, c=-0.47)
    for N in (1e2, 1e4, 1e6):
        assert m.life(m.strain_amplitude(N)) == pytest.approx(N, rel=1e-6)
    Nt = m.transition_life()
    rev = 2 * Nt
    assert m.sigma_f / m.E * rev**m.b == pytest.approx(m.eps_f * rev**m.c)
    # tensile mean shortens life
    assert m.life(0.004, sigma_m=100e6) < m.life(0.004)


def test_neuber_elastic_limit():
    # very stiff cyclic curve -> elastic: sigma = Kt S
    s, e = fa.neuber_notch(100e6, 2.0, 200e9, K=1e15, n=0.1)
    assert s == pytest.approx(200e6, rel=1e-6)
    assert e == pytest.approx(200e6 / 200e9, rel=1e-6)
