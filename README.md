# machdesign

**Machine design calculations in Python** — stress analysis, static failure,
fatigue, fracture mechanics and machine elements: shafts, keys, bolted joints,
power screws, welds, springs, rolling and journal bearings, gears (spur,
helical, bevel, worm, trains), belts, chains, wire rope, clutches, brakes,
flywheels and couplings.

Created and maintained by **Brakohiapa Amoako Kofi** ([@1nkz-coder](https://github.com/1nkz-coder)).

[![CI](https://github.com/1nkz-coder/machdesign/actions/workflows/ci.yml/badge.svg)](https://github.com/1nkz-coder/machdesign/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
[![PyPI](https://img.shields.io/pypi/v/machdesign)](https://pypi.org/project/machdesign/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25402956.svg)](https://doi.org/10.5281/zenodo.25402956)

## Why

Machine design is still mostly done with handbooks, chart look-ups and
spreadsheets. `machdesign` turns those methods into tested, documented,
composable Python functions so that calculations are **reproducible,
reviewable and scriptable** — from a homework problem to an optimisation loop.

## Status

**v1.0.0**: all modules are implemented, tested and type-checked. Built-in
data tables were checked against published sources; the few that could not
be independently re-checked are listed in [`docs/validation.md`](docs/validation.md).

## Install

```bash
pip install machdesign            # core (numpy, scipy)
pip install "machdesign[units]"   # + pint unit support
pip install "machdesign[plot]"    # + matplotlib plotting
```

## Quick example: is this shaft shoulder safe in fatigue?

```python
from machdesign import materials, fatigue, concentration as kc
from machdesign.units import MPa, mm

steel = materials.get("AISI 1050 CD")

# Fully corrected endurance limit (machined, 30 mm rotating shaft, 99 % reliability)
Se = fatigue.marin_endurance_limit(steel.Sut, finish="machined", d=30 * mm,
                                   reliability=0.99)

# Fillet r = 3 mm, Kt = 1.65 from a chart -> Kf with Neuber notch sensitivity
q = kc.notch_sensitivity(3 * mm, steel.Sut)
Kf = kc.fatigue_kf(1.65, q)

sigma_a, sigma_m = Kf * 80 * MPa, Kf * 40 * MPa
n = fatigue.fatigue_safety_factor(sigma_a, sigma_m, Se, Sut=steel.Sut, criterion="goodman")
ny = fatigue.langer_yield_factor(sigma_a, sigma_m, steel.Sy)
print(f"Se = {Se/MPa:.0f} MPa, Kf = {Kf:.2f}, n_fatigue = {n:.2f}, n_yield = {ny:.2f}")
```

## Example: a gearbox shaft

```python
from machdesign import shafts, materials
from machdesign.units import mm, N

shaft = shafts.Shaft(segments=[(40*mm, 30*mm), (80*mm, 40*mm), (40*mm, 30*mm)],
                     supports=(20*mm, 140*mm))
shaft.add_force(60*mm, Fy=-2200*N, Fz=800*N)     # gear
shaft.add_force(110*mm, Fy=900*N)                # pulley
print(shaft.reactions)
print("max moment:", shaft.max_moment())
print("slope at bearing A [rad]:", shaft.slope(20*mm)[2])
```

## Units

Everything works in **SI** internally. Use the conversion constants
(`120 * MPa`, `25 * mm`, `30 * ksi`, `2 * inch`) or pass
[pint](https://pint.readthedocs.io) quantities directly; they are converted
automatically. Results are SI floats: divide by a constant to display them
(`sigma / MPa`).

## What's included

| Module | Contents |
|---|---|
| `units` | SI/US conversion constants, pint support |
| `materials` | Material model and database of carbon, alloy and stainless steels, aluminum, titanium, cast irons |
| `sections` | Circle, tube, rectangle (exact torsion), rectangular tube, I-section |
| `stress` | 3-D stress states, principal stresses, Mohr's circle, thin/thick cylinders, press/shrink fits, rotating disks, curved beams, Hertz contact (spheres and cylinders) with subsurface stresses |
| `failure` | Tresca, von Mises, ductile and brittle Coulomb–Mohr, modified Mohr, maximum normal stress |
| `concentration` | Neuber and Peterson notch sensitivity, Kf, **stepped-shaft and grooved-shaft Kt (Peterson chart fits) in tension, bending and torsion**, plate holes, shaft-design estimates, Kfm for notch yielding |
| `fatigue` | Endurance limit, all Marin factors, S–N curves and life, Goodman/Soderberg/Gerber/ASME-elliptic/Morrow/SWT, Langer yield, rainflow (ASTM E1049), Miner's rule, strain-life (Coffin–Manson, Morrow, SWT), Neuber's rule |
| `fracture` | Stress intensity, critical crack length/stress, Paris-law crack growth |
| `shafts` | Stepped-shaft beam solver (reactions, moment, slope, deflection in two planes), Rayleigh/Dunkerley critical speeds, DE-Goodman/Gerber/ASME-elliptic/Soderberg safety factors and minimum diameters, yield check |
| `keys` | Metric parallel key sizes, key shear and bearing, required length, shear pins |
| `fasteners` | ISO metric and UNC threads, ISO classes and SAE grades, bolt and member stiffness (frustum, Wileman), preload and torque, tension joints (yield, load, separation, fatigue), eccentric bolt groups, power screws |
| `welds` | Butt and fillet welds, general weld groups from line segments (Ju, Iu, torsion and bending), electrodes, allowables, fatigue factors |
| `bearings` | L10 life, Weibull reliability, catalog rating, ball-bearing X/Y factors, tapered-roller induced thrust, duty cycles, system reliability, selection from the built-in SKF 62-series catalogue or your own |
| `journal_bearings` | Petroff, Sommerfeld, Raimondi–Boyd (l/d = 1), Ocvirk short bearing, **numerical Reynolds-equation solver for any l/d** (with cavitation), temperature rise and film-temperature iteration |
| `gears` | Spur/helical geometry, interference, contact ratio, forces (spur, helical, bevel, worm), Lewis, AGMA 2001 bending and pitting for spur and helical gears (J computed automatically), **AGMA 2003 straight-bevel rating**, worm efficiency and AGMA rating, planetary speeds, compound-train tooth search |
| `tooth_form` | Rack-generated involute tooth with trochoidal fillet; Lewis form factor and AGMA 908 geometry factor J (spur and conventional helical) from the actual tooth shape |
| `belts` | Open/crossed flat-belt geometry, tensions with centrifugal effect, initial tension, developed friction, dip; V-belt length, centre distance, wedge friction, durability life; timing belts |
| `chains` | ANSI roller chains (geometry, chordal speed variation, length, centre distance, link-plate and roller-bushing ratings, multi-strand factors); wire rope (tension, bending, static and fatigue factors) |
| `clutches_brakes` | Disk and cone clutches (uniform wear/pressure), short- and long-shoe drum brakes with self-locking check and pin reactions, band brakes, energy, slip time, temperature rise |
| `flywheels` | Energy fluctuation from torque–angle data, required inertia, rim sizing, rotating-disk stresses |
| `couplings` | Rigid flange couplings, friction couplings, Hooke's joint speed fluctuation |
| `springs` | Spring wires, compression springs (rate, stress, lengths, buckling, surge, Zimmerli fatigue), extension springs (hooks, initial tension), torsion springs, Belleville springs |

## Roadmap

- J factor for low-axial-contact-ratio helical gears, bevel-gear J and I
  from geometry, spiral bevel rating
- FEA-based shoulder-fillet stress concentration factors
- Chart-based stress concentration factors (stepped shafts, grooves, holes)
- Probabilistic design and reliability
- Plotting helpers and design optimisation workflows

## Validation

Every function is tested against analytical results, independent numerical
solutions and standard textbook worked examples (`pytest`, 160+ tests, type
checked with mypy). See [`docs/validation.md`](docs/validation.md) for what
each module is checked against and which built-in data tables still need
confirming against their published sources. Contributions of further
validation cases are very welcome.

## Disclaimer

`machdesign` is an engineering aid. Built-in material data are typical or
specification-minimum values for preliminary design. You are responsible for
verifying results and using certified data and applicable codes for final
design.

## Citing

If you use `machdesign` in research or teaching, please cite it:

> Brakohiapa, A. K. (2026). *machdesign: machine design calculations in Python*
> (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25402956

See also [`CITATION.cff`](CITATION.cff) or the "Cite this repository" button on GitHub.

## License

MIT © 2026 Brakohiapa Amoako Kofi
