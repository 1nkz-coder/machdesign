# Validation

`machdesign` is tested at three levels:

1. **Analytical identities**: closed-form results the code must reproduce
   exactly (beam deflections, Lamé cylinders, Hertz equilibrium, Weibull
   round trips, power balance in worm gears).
2. **Independent numerical checks**: a second method computes the same
   quantity (numerical integration of brake-shoe pressure, a Reynolds-equation
   solver against bearing tables, a generated tooth form against the Lewis
   table).
3. **Published worked examples and tables** from standard machine design
   practice.

Run everything with `pytest`; the suite also runs on Windows, macOS and Linux
for Python 3.10–3.13 in CI, together with `ruff` and `mypy`.

## What each module is checked against

| Module | Checks |
|---|---|
| `stress` | Principal stresses vs transformation (zero shear), Lamé boundary conditions, press-fit closed form, solid rotating disk centre, curved-beam equilibrium (numerical integration), Hertz load equilibrium and surface stresses, 0.30 p_max subsurface shear at 0.786 b |
| `sections` | Exact torsion constant of a square (0.1406 a⁴, Wt 0.208 a³), transverse shear 4/3 and 3/2 factors |
| `failure` | Pure shear and uniaxial agreement of Tresca and von Mises; brittle Coulomb–Mohr and modified Mohr in each quadrant |
| `fatigue` | S–N worked example (1050 HR: a, b, Sf at 10⁴, life at 55 kpsi), Marin surface and size factors, temperature polynomial vs tabulated ratios, mean-stress loci (points lie on Goodman/Gerber/ASME curves), ASTM E1049 rainflow example, strain-life round trip and transition life |
| `concentration` | Neuber constant and Kf worked example (690 MPa, r = 3 mm → Kf = 1.55); stepped-shaft Kt fit vs chart (D/d = 38/32, r = 3 mm: 1.68 vs 1.65); fit trends and branch continuity; Kirsch and Inglis limits |
| `shafts` | Simply supported and overhung beam deflection/slope (10⁻⁶), stepped-shaft bounds, critical speed of a single mass exact by Rayleigh and Dunkerley, Rayleigh vs exact uniform shaft, design-diameter round trip for all criteria |
| `fasteners` | Thread stress and minor areas vs standard tables (M12, M20, ½-13), frustum stiffness vs closed form, Goodman load-line point, power-screw worked example (raising/lowering torque, efficiency, body and thread stresses) |
| `welds` | Unit polar and area moments vs closed forms (two lines, box, circle) |
| `springs` | Music-wire strength and spring rate worked example, Bergsträsser factor, buckling formula, Belleville K1 and near-constant load at h/t = 1.41 |
| `bearings` | Weibull rating ↔ reliability round trip, C10 = F at the rating life, ball X/Y interpolation, tapered-roller induced-thrust cases |
| `journal_bearings` | **Numerical Reynolds solver vs Raimondi–Boyd l/d = 1 table** (S, (r/c)f and P/p_max within 2 %, attitude within 4°, side-flow ratio within 0.03), **solver vs Ocvirk short bearing** (within 2 % at l/d = 0.1), grid convergence, film-temperature fixed point |
| `gears` | **Straight-bevel AGMA 2003 rating vs published worked example (allowable loads 552.6 lbf bending, 458.1 lbf wear: safety factors 1.00 ± 0.005; Kv, Ks, Km, CL, KL, KR each matched)**; interference limits (13, 16, 18 teeth; 16/101 gear limits), elastic coefficient, pitting geometry factor I, AGMA reliability table, Km example, linear/√ load scaling of AGMA stresses, helical force resultant, worm efficiency = power out / power in |
| `tooth_form` | **Lewis Y from the generated tooth vs the classic table: within 6 % for all 12–400 teeth**; spur AGMA J of a 52-tooth gear (with 17) 0.40 vs chart 0.40; **helical J (18/72 teeth, 30° helix) 0.465 and 0.514 vs chart 0.456 and 0.507**; AGMA 908 stress-correction constants; minimum fillet radius vs generated curvature |
| `clutches_brakes` | **Long-shoe brake moments and torque vs numerical integration (10⁻⁹)** for three shoe geometries, uniform wear/pressure relations, band-brake ratio |
| `belts`, `chains` | Belt length/wrap identities, capstan ratio with centrifugal tension, V-belt length ↔ centre distance, chain length ↔ centre distance, #40 chain link-plate rating 5.48 hp at 1000 rpm |
| `flywheels`, `couplings` | Exact energy fluctuation of a sinusoidal torque, rim-inertia round trip, Hooke's-joint extremes 1/cos β and cos β |

## Known differences

* **AGMA J for small undercut pinions.** For a 17-tooth pinion meshing with a
  52-tooth gear the computed J is 0.33; the value commonly read from the
  AGMA chart is 0.30. Gears with more teeth agree closely. Use chart values
  for small pinions in critical designs (pass `J_pinion=` explicitly).
* **Raimondi–Boyd flow variable.** The numerical solver's inflow
  Q/(rcNl) is 2–9 % higher than the table at high eccentricity, most likely a
  different station for defining inflow. Load, friction and pressure agree
  within 2 %.

## Built-in data: verification status

| Table | Source | Status |
|---|---|---|
| `materials` carbon steels | ASTM minimum values, 1986 SAE Handbook (Shigley Table A-20) | Rows 1010–1018 and 1035–1050 checked against a published copy |
| `materials` heat-treated / alloy steels | SAE handbook (Shigley Table A-21) | Checked against a published copy |
| `materials` 2024-T3, 6061-T6, Ti-6Al-4V, 4340 annealed, 304 | ASM / Aluminum Association / aerospace data | Checked against published data |
| `bearings.DEEP_GROOVE_02` | SKF catalogue, 62-series | 6201, 6205, 6208, 6210, 6214, 6220 checked against current SKF product data |
| `fasteners.BOLT_GRADES` strengths | ISO 898-1, SAE J429 | Checked against published copies |
| `fasteners.BOLT_GRADES` endurance `Se` | Shigley Table 8-17 | **Not independently re-checked** |
| `keys.METRIC_KEYS` | DIN 6885-1 | Checked against published DIN 6885 tables |
| `springs.WIRES` | Shigley Tables 10-4, 10-5 | Music, oil-tempered, hard-drawn constants confirmed; others consistent with ASTM ranges |
| `chains.WIRE_ROPES` | Shigley wire-rope table | 6x7 and 6x19 rows checked; **6x7 modulus corrected to 96.5 GPa** |
| `belts.V_BELT_SECTIONS` | Shigley Tables 17-16, 17-17 (Gates) | **Not independently re-checked**; the life function warns outside its range |
| `journal_bearings.RB_TABLE_LD1` | Raimondi–Boyd | Cross-validated by the built-in Reynolds solver (within 2 %) |
| `gears.LEWIS_Y` | Lewis form factor table | Cross-validated by the generated tooth form (within 6 %) |
