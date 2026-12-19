# Changelog

## 1.0.0 (2026-12-18)
- **Data verified against published sources**: steel properties (SAE
  handbook / ASTM minimum values), aluminium and titanium alloys, ISO 898-1 and
  SAE J429 bolt grades, DIN 6885 key sizes, spring-wire constants, wire-rope
  constants.
- **Corrections found by that check**: 6x7 wire-rope modulus 96.5 GPa
  (was 89.6), 6x37 rope weight coefficient; built-in bearing catalogue
  replaced with SKF 62-series ratings (the old illustrative values were up to
  ~12 % low, e.g. 6205: C = 14.8 kN, not 14.0 kN); alloy-steel rows replaced
  with SAE handbook values, including quenched-and-tempered conditions.
- **AGMA 908 stress-correction constants** corrected to
  H = 0.331 − 0.436φ, L = 0.324 − 0.492φ, M = 0.261 + 0.545φ (rounded).
- `concentration.kt_stepped_shaft`, `kt_grooved_shaft`: Peterson chart fits
  (Pilkey) for tension, bending and torsion.
- `tooth_form.agma_j_factor_helical`: AGMA 908 J for conventional helical
  gears; used automatically by `SpurHelicalMesh.agma()`.
- `gears.BevelPair.agma()`: ANSI/AGMA 2003 straight-bevel bending and pitting
  rating, validated against a published worked example.

## 0.5.0: hardening
- `tooth_form`: rack-generated involute tooth with trochoidal fillet; Lewis
  form factor and AGMA 908 bending geometry factor `J` computed from the tooth
  shape. `SpurHelicalMesh.agma()` computes `J` automatically for spur gears
  when it is not given.
- `journal_bearings`: numerical Reynolds-equation solver with cavitation for
  any length-to-diameter ratio (`finite_bearing`, `finite_bearing_at_S`),
  validated against the Raimondi–Boyd l/d = 1 table and the Ocvirk short
  bearing.
- `gears.agma_reliability_factor`: tabulated values at standard reliabilities.
- `belts.v_belt_life`: warns outside the 10⁸–10⁹ range of the constants.
- Clear `ValueError`s for missing inputs (clutches, band brakes, equivalent
  reversed stress, planetary speeds).
- Whole package type-checks with mypy; CI runs ruff and mypy.
- New `docs/validation.md`.

## 0.4.0
Belts, chains, wire rope, clutches and brakes, flywheels, couplings.

## 0.3.0
Rolling bearings, journal bearings, gears (spur, helical, bevel, worm, trains).

## 0.2.0
Shafts, keys, fasteners and power screws, welds, springs.

## 0.1.0
Foundation: units, materials, sections, stress, failure theories, stress
concentration, fatigue, fracture.
