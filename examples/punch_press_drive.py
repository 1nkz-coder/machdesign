"""Worked example: a punch-press drive.

A motor drives a punch press through a flat belt. Over each revolution the
press needs a large torque pulse for a quarter turn. Size the flywheel for a
speed fluctuation of 5 %, check its rim stresses, set the belt tension, and
size a band brake to stop the flywheel in 4 s.
"""

import math

import numpy as np

from machdesign import belts
from machdesign import clutches_brakes as cb
from machdesign import flywheels as fw
from machdesign.units import MPa, mm, rpm

# Load torque over one revolution: 1500 N m during punching (90 deg), 50 N m otherwise
theta = np.linspace(0, 2 * math.pi, 3601)
T_load = np.where((theta > math.pi / 2) & (theta < math.pi), 1500.0, 50.0)
omega = 180 * rpm

res = fw.energy_fluctuation(theta, T_load)  # motor supplies the mean torque
print(f"Mean torque {res['T_mean']:.0f} N m -> motor power {res['T_mean'] * omega / 1e3:.2f} kW")
print(f"Energy fluctuation {res['dE']:.0f} J")

Cs = 0.05
I = fw.required_inertia(res["dE"], omega, Cs)
rim = fw.rim_flywheel(I, ro=0.60, width=0.12, rho=7200)
print(f"Required inertia {I:.1f} kg m^2 -> cast-iron rim ri = {rim['ri'] / mm:.0f} mm, "
      f"mass {rim['mass']:.0f} kg")
s = fw.flywheel_stresses(omega * (1 + Cs / 2), 0.60, rim["ri"])
print(f"Max hoop stress {s['sigma_t_max'] / MPa:.2f} MPa, rim speed {s['rim_speed']:.1f} m/s")

# Flat belt: motor pulley 150 mm at 900 rpm, 750 mm pulley on the flywheel shaft
g = belts.open_belt(0.15, 0.75, 1.5)
T_motor = res["T_mean"] / 5  # 5:1 reduction
V = 900 * rpm * 0.075
t = belts.initial_tension_for_torque(T_motor, 0.15, f=0.35, phi=g.theta_small,
                                     mass_per_length=0.6, V=V, n_design=1.5)
print(f"\nBelt length {g.length:.3f} m, wrap {math.degrees(g.theta_small):.0f} deg, "
      f"Fi = {t['Fi']:.0f} N, F1 = {t['F1']:.0f} N, F2 = {t['F2']:.0f} N")

# Band brake on a 600 mm drum: stop the flywheel from speed in 4 s
T_brake = I * omega / 4.0
P2 = T_brake / (0.3 * (math.exp(0.3 * math.radians(240)) - 1))
b = cb.band_brake(0.6, 0.3, math.radians(240), P2=P2, width=0.06)
E = 0.5 * I * omega**2
print(f"Brake torque {b['T']:.0f} N m, P1 = {b['P1']:.0f} N, P2 = {b['P2']:.0f} N, "
      f"max lining pressure {b['pa'] / 1e3:.0f} kPa, energy {E / 1e3:.1f} kJ, "
      f"drum temperature rise {cb.temperature_rise(E, 40.0):.1f} K (40 kg drum)")
