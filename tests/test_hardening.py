"""Validation of the tooth-form J factor and the finite journal bearing solver."""

import math

import pytest

from machdesign import gears as gr
from machdesign import journal_bearings as jb
from machdesign import tooth_form as tf
from machdesign.units import mm


# --------------------------------------------------------------- tooth form --
@pytest.mark.parametrize("N", sorted(gr.LEWIS_Y))
def test_lewis_y_reproduced_from_generated_tooth(N):
    # Full-round hob tip (0.38 m): within 6 % of the classic table everywhere
    Y = tf.lewis_y_computed(N, tip_radius=0.38)
    assert Y == pytest.approx(gr.LEWIS_Y[N], rel=0.06)


def test_min_fillet_radius_matches_generated_curvature():
    t = tf.ToothForm(17, tip_radius=0.25)
    f = t.fillet_points()
    rmin = min(tf._circle_radius(f[i - 5], f[i], f[i + 5]) for i in range(5, len(f) - 5))
    assert rmin == pytest.approx(t.min_fillet_radius, rel=0.02)


def test_agma_j_against_chart_points():
    # 52-tooth gear meshing with a 17-tooth pinion: chart value 0.40
    assert tf.agma_j_factor(52, 17).J == pytest.approx(0.40, abs=0.01)
    # 17-tooth pinion with 52-tooth gear: chart about 0.30 (computed 0.33)
    assert tf.agma_j_factor(17, 52).J == pytest.approx(0.30, rel=0.12)


def test_agma_j_trends():
    js = [tf.agma_j_factor(N, 50).J for N in (18, 25, 35, 50, 85)]
    assert all(a < b for a, b in zip(js, js[1:], strict=False))
    # load at the tip is more severe than at the HPSTC
    assert tf.agma_j_factor(30, 30, load_at_tip=True).J < tf.agma_j_factor(30, 30).J
    # the larger member of a pair has the larger J
    assert tf.agma_j_factor(100, 25).J > tf.agma_j_factor(25, 100).J


def test_tooth_form_geometry_sanity():
    t = tf.ToothForm(30)
    assert t.root_radius < t.form_radius < t.R + 1
    assert not t.undercut and tf.ToothForm(12).undercut
    with pytest.raises(ValueError):
        tf.ToothForm(30, tip_radius=0.6)


def test_agma_rating_uses_computed_j():
    g = gr.SpurHelicalMesh(module=4 * mm, NP=17, NG=52, face=40 * mm)
    r = g.agma(power=10e3, rpm_pinion=1800, HB_pinion=240, HB_gear=200)
    assert r.factors["J_gear"] == pytest.approx(tf.agma_j_factor(52, 17).J)
    h = gr.SpurHelicalMesh(module=4 * mm, NP=17, NG=52, face=40 * mm, helix_deg=20)
    assert h.agma(power=10e3, rpm_pinion=1800, HB_pinion=240, HB_gear=200).S_F[0] > 0
    lacr = gr.SpurHelicalMesh(module=4 * mm, NP=17, NG=52, face=20 * mm, helix_deg=20)
    with pytest.raises(ValueError, match="LACR"):
        lacr.agma(power=10e3, rpm_pinion=1800, HB_pinion=240, HB_gear=200)


# ------------------------------------------------------- finite bearing -----
@pytest.mark.parametrize("row", list(jb.RB_TABLE_LD1[1:6]))
def test_reynolds_solver_matches_raimondi_boyd_ld1(row):
    eps, h0c, S, phi, fr, Q, Qs, Pr = row
    fb = jb.finite_bearing(eps, 1.0)
    assert fb.S == pytest.approx(S, rel=0.02)
    assert fb.friction_var == pytest.approx(fr, rel=0.02)
    assert fb.pressure_ratio == pytest.approx(Pr, rel=0.02)
    assert fb.attitude_deg == pytest.approx(phi, abs=4.0)
    assert fb.side_flow_ratio == pytest.approx(Qs, abs=0.03)
    assert fb.flow_var == pytest.approx(Q, rel=0.10)


def test_reynolds_short_bearing_limit_is_ocvirk():
    ld, e = 0.1, 0.5
    fb = jb.finite_bearing(e, ld, n_theta=180)
    LR = 2 * ld
    Woc = LR**3 / 4 * e / (1 - e**2) ** 2 * math.sqrt(math.pi**2 * (1 - e**2) + 16 * e**2)
    assert fb.W_bar == pytest.approx(Woc, rel=0.02)
    assert fb.attitude_deg == pytest.approx(
        math.degrees(math.atan2(math.pi * math.sqrt(1 - e**2), 4 * e)), abs=0.5)


def test_reynolds_grid_converged_and_inverse():
    a = jb.finite_bearing(0.6, 1.0)
    b = jb.finite_bearing(0.6, 1.0, n_theta=288, n_z=48)
    assert a.S == pytest.approx(b.S, rel=0.005)
    fb = jb.finite_bearing_at_S(0.2, 0.5)
    assert fb.S == pytest.approx(0.2, rel=1e-3)
    # shorter bearings run at higher eccentricity for the same S
    assert fb.eccentricity > jb.finite_bearing_at_S(0.2, 1.0).eccentricity
    assert 0 < fb.theta_pmax_deg < fb.theta_cav_deg <= 360


# ------------------------------------------------------ input validation -----
def test_clear_errors_for_missing_inputs():
    from machdesign import clutches_brakes as cb
    from machdesign import fatigue as fa

    with pytest.raises(ValueError, match="exactly one"):
        cb.disk_clutch(0.3, 0.15, 0.3)
    with pytest.raises(ValueError, match="exactly one"):
        cb.band_brake(0.4, 0.3, 3.0)
    with pytest.raises(ValueError, match="Sut"):
        fa.equivalent_reversed_stress(100e6, 50e6)
    with pytest.raises(ValueError, match="sigma_f"):
        fa.equivalent_reversed_stress(100e6, 50e6, criterion="morrow")
    with pytest.raises(ValueError):
        gr.planetary_speed(-0.5, n_first=1.0)
