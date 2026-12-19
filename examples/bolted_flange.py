"""Worked example: a cylinder-head bolted joint under fluctuating pressure.

Eight M12 class 8.8 bolts clamp a 20 mm steel cover to a 25 mm cast iron
flange. Gas pressure gives a total separating force varying from 0 to 60 kN.
"""

from machdesign import fasteners as fs
from machdesign.units import GPa, kN, mm

thread = fs.metric_thread(12)
grade = fs.bolt_grade("8.8")
layers = [(20 * mm, 207 * GPa), (25 * mm, 100 * GPa)]   # steel cover, cast-iron flange

joint = fs.BoltedJoint(thread, grade, grip=45 * mm, layers=layers, bolt_length=60 * mm,
                       n_bolts=8)
print(f"{thread.name}: At = {thread.At / mm**2:.1f} mm^2")
print(f"kb = {joint.kb / 1e6:.0f} MN/m, km = {joint.km / 1e6:.0f} MN/m, C = {joint.C:.3f}")
print(f"Preload Fi = {joint.Fi / kN:.1f} kN, torque = "
      f"{fs.tightening_torque(joint.Fi, thread.d):.0f} N m (K = 0.2)")

r = joint.analyze(60 * kN, 0.0)
print(f"Bolt load {r.Fb / kN:.1f} kN; n_proof = {r.n_proof:.2f}, n_load = {r.n_load:.2f}, "
      f"n_separation = {r.n_separation:.2f}, n_fatigue (Goodman) = {r.n_fatigue:.2f}")
for crit in ("gerber", "asme_elliptic"):
    nf = joint.analyze(60 * kN, 0.0, fatigue_criterion=crit).n_fatigue
    print(f"  n_fatigue ({crit}) = {nf:.2f}")
