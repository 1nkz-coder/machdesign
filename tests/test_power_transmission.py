"""Tests for belts, chains, wire rope, clutches, brakes, flywheels and couplings."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from machdesign import belts, chains, couplings, flywheels
from machdesign import clutches_brakes as cb
from machdesign.units import hp, inch, mm


# ---------------------------------------------------------------- belts ------
def test_open_and_crossed_belt_geometry():
    g = belts.open_belt(0.2, 0.2, 1.0)
    assert g.theta_small == pytest.approx(math.pi)
    assert g.length == pytest.approx(2 * 1.0 + math.pi * 0.2)
    g = belts.open_belt(0.1, 0.3, 0.8)
    assert g.theta_small + g.theta_large == pytest.approx(2 * math.pi)
    c = belts.crossed_belt(0.1, 0.3, 0.8)
    assert c.theta_small > math.pi and c.length > g.length


def test_belt_tensions():
    t = belts.belt_tensions(1000.0, 0.3, math.pi)
    assert t["F1"] / t["F2"] == pytest.approx(math.exp(0.3 * math.pi))
    assert (t["F1"] + t["F2"]) / 2 == pytest.approx(1000.0)
    tc = belts.belt_tensions(1000.0, 0.3, math.pi, mass_per_length=0.5, V=20)
    assert tc["Fc"] == pytest.approx(200.0)
    assert (tc["F1"] - tc["Fc"]) / (tc["F2"] - tc["Fc"]) == pytest.approx(
        math.exp(0.3 * math.pi))
    r = belts.initial_tension_for_torque(50.0, 0.2, 0.3, math.pi)
    assert r["dF"] == pytest.approx(500.0)
    assert belts.developed_friction(r["F1"], r["F2"], math.pi) == pytest.approx(0.3)
    assert belts.belt_dip(2.0, 5.0, 500.0) == pytest.approx(4 * 5 / 4000)


def test_v_belt():
    Lp = belts.v_belt_pitch_length(0.15, 0.4, 0.6)
    assert belts.v_belt_center_distance(Lp, 0.15, 0.4) == pytest.approx(0.6, rel=1e-3)
    assert belts.v_belt_effective_friction(0.15) == pytest.approx(0.15 / math.sin(
        math.radians(18)))
    Np, hrs = belts.v_belt_life("B", 450.0, 100.0, 0.15, 0.4, Lp, 15.0)
    assert 1e8 <= Np <= 1e9
    assert hrs == pytest.approx(Np * Lp / 15.0 / 3600)
    # higher tension shortens life, and leaving the fit range warns
    with pytest.warns(UserWarning):
        assert belts.v_belt_life("B", 800.0, 150.0, 0.15, 0.4, Lp, 15.0)[0] < Np
    assert belts.v_belt_centrifugal_tension("B", 0.0) == 0.0


def test_timing_belt():
    t = belts.timing_belt(8 * mm, 20, 40, 0.3)
    assert t["d"] == pytest.approx(20 * 0.008 / math.pi)
    assert t["ratio"] == 2 and 0 < t["teeth_in_mesh"] < 20


# --------------------------------------------------------------- chains ------
def test_roller_chain_geometry():
    c = chains.RollerChain(40, 17, 34)
    assert c.pitch == pytest.approx(0.5 * inch)
    assert chains.ANSI_PITCH[35] == pytest.approx(0.375 * inch)
    assert chains.ANSI_PITCH[240] == pytest.approx(3 * inch)
    assert c.pitch_diameter(17) == pytest.approx(0.5 * inch / math.sin(math.pi / 17))
    L = c.length_pitches(0.5)
    assert c.center_distance(L) == pytest.approx(0.5, rel=1e-6)
    assert 0 < c.chordal_speed_variation() < 0.02
    assert c.speed(1000) == pytest.approx(17 * 0.0127 * 1000 / 60)


def test_chain_ratings_match_ansi_form():
    c = chains.RollerChain(40, 17, 34)
    r = c.power_ratings(1000)
    assert r["link_plate"] / hp == pytest.approx(5.48, abs=0.01)
    assert r["rated"] == r["link_plate"]
    c2 = chains.RollerChain(40, 17, 34, strands=2)
    assert c2.allowable_power(1000) == pytest.approx(1.7 * r["rated"])
    # at very high speed the roller-bushing limit governs
    assert c.power_ratings(6000)["rated"] == c.power_ratings(6000)["roller_bushing"]


def test_wire_rope():
    rope = chains.WIRE_ROPES["6x19"]
    d, D = 25 * mm, 0.8
    T = chains.wire_rope_tension(20e3, d, 30.0, rope, accel=1.0)
    w = rope.weight_coef * d**2
    assert T == pytest.approx((20e3 + w * 30) * (1 + 1 / 9.80665))
    sb = chains.wire_rope_bending_stress(d, D, rope)
    assert sb == pytest.approx(82.7e9 * 0.067 * d / D)
    out = chains.wire_rope_factors(20e3, d, D, 30.0, rope, Fu=400e3, accel=1.0)
    assert out["n_static"] == pytest.approx((400e3 - out["Fb"]) / out["Ft"])
    assert out["n_fatigue"] > 0


# ------------------------------------------------------ clutches, brakes -----
def test_disk_and_cone_clutch():
    w = cb.disk_clutch(0.3, 0.15, 0.3, pa=1e6)
    assert w["F"] == pytest.approx(math.pi * 1e6 * 0.15 * 0.15 / 2)
    assert w["T"] == pytest.approx(w["F"] * 0.3 * 0.45 / 4)
    p = cb.disk_clutch(0.3, 0.15, 0.3, F=w["F"], model="uniform_pressure")
    assert p["T"] > w["T"]  # uniform pressure is less conservative
    assert cb.disk_clutch(0.3, 0.15, 0.3, F=w["F"])["pa"] == pytest.approx(1e6)
    two = cb.disk_clutch(0.3, 0.15, 0.3, pa=1e6, surfaces=2)
    assert two["T"] == pytest.approx(2 * w["T"])
    cone = cb.cone_clutch(0.3, 0.15, 0.3, 12, pa=1e6)
    assert cone["T"] == pytest.approx(w["T"] / math.sin(math.radians(12)))


def _integrate_shoe(s, pa=1.0):
    t1, t2 = map(math.radians, (s.theta1_deg, s.theta2_deg))
    p = lambda t: pa * math.sin(t) / s.sin_theta_a  # noqa: E731
    MN = quad(lambda t: p(t) * s.b * s.r * s.a * math.sin(t), t1, t2)[0]
    Mf = quad(lambda t: s.f * p(t) * s.b * s.r * (s.r - s.a * math.cos(t)), t1, t2)[0]
    T = quad(lambda t: s.f * p(t) * s.b * s.r**2, t1, t2)[0]
    return MN, Mf, T


@pytest.mark.parametrize("th1,th2", [(0, 126), (10, 80), (20, 160)])
def test_long_shoe_against_integration(th1, th2):
    s = cb.LongShoe(r=0.15, a=0.12, b=0.04, c=0.22, theta1_deg=th1, theta2_deg=th2, f=0.32)
    m = s.moments_per_pa()
    MN, Mf, T = _integrate_shoe(s)
    assert m["MN"] == pytest.approx(MN, rel=1e-9)
    assert m["Mf"] == pytest.approx(Mf, rel=1e-9)
    assert s.torque_per_pa() == pytest.approx(T, rel=1e-9)
    res = s.analyze(pa=1e6)
    assert res["F"] == pytest.approx((MN - Mf) * 1e6 / 0.22)
    back = s.analyze(F=res["F"])
    assert back["pa"] == pytest.approx(1e6)
    assert s.analyze(pa=1e6, self_energizing=False)["F"] > res["F"]


def test_self_locking_shoe():
    s = cb.LongShoe(r=0.15, a=0.05, b=0.04, c=0.2, theta1_deg=0, theta2_deg=120, f=0.6)
    assert s.analyze(pa=1e6)["self_locking"]


def test_band_brake_and_energy():
    b = cb.band_brake(0.4, 0.25, math.radians(270), P1=5000.0, width=0.08)
    assert b["P1"] / b["P2"] == pytest.approx(math.exp(0.25 * math.radians(270)))
    assert b["pa"] == pytest.approx(2 * 5000 / (0.08 * 0.4))
    E = cb.engagement_energy(2.0, 3.0, 100.0, 0.0)
    assert E == pytest.approx(2 * 3 * 100**2 / (2 * 5))
    assert cb.slip_time(2.0, 3.0, 100.0, 0.0, 120.0) == pytest.approx(2 * 3 * 100 / (120 * 5))
    assert cb.temperature_rise(5000, 10, 500) == pytest.approx(1.0)


# -------------------------------------------------------------- flywheels ----
def test_energy_fluctuation_sinusoid():
    th = np.linspace(0, 2 * math.pi, 20001)
    T = 100 + 40 * np.sin(2 * th)
    r = flywheels.energy_fluctuation(th, T)
    assert r["T_mean"] == pytest.approx(100, abs=1e-6)
    assert r["dE"] == pytest.approx(40.0, rel=1e-6)
    I = flywheels.required_inertia(r["dE"], 100.0, 0.02)
    assert flywheels.speed_fluctuation(r["dE"], I, 100.0) == pytest.approx(0.02)


def test_rim_flywheel_and_stresses():
    I = 2.0
    rim = flywheels.rim_flywheel(I, 0.3, 0.06)
    assert flywheels.rim_inertia(7200, 0.3, rim["ri"], 0.06) == pytest.approx(I)
    assert flywheels.disk_inertia(10, 0.2) == pytest.approx(0.2)
    s = flywheels.flywheel_stresses(300.0, 0.3, rim["ri"])
    assert s["sigma_t_max"] > s["sigma_r_max"] >= 0


# -------------------------------------------------------------- couplings ----
def test_couplings():
    r = couplings.flange_coupling(1000, 6, 10 * mm, 0.12, 15 * mm, 250e6, 300e6)
    F = 2 * 1000 / (0.12 * 6)
    assert r["F_bolt"] == pytest.approx(F)
    assert r["n_shear"] == pytest.approx(250e6 / (F / (math.pi * 0.01**2 / 4)))
    beta = math.radians(25)
    u = couplings.universal_joint_fluctuation(beta)
    assert u["max"] == pytest.approx(1 / math.cos(beta), rel=1e-6)
    assert u["min"] == pytest.approx(math.cos(beta), rel=1e-6)
    assert u["max"] - u["min"] == pytest.approx(u["fluctuation"], rel=1e-6)
    assert couplings.friction_coupling_torque(6, 20e3, 0.2, 0.06) == pytest.approx(1440)
