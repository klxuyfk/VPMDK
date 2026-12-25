# INCAR Reference

## Supported Tags

VPMDK intentionally supports a focused subset of `INCAR` for main execution
settings. Other tags can still be consumed by supported auxiliary flows such as
CHGCAR grid selection or pseudo-SCF compatibility output, but tags outside the
documented supported/auxiliary sets are ignored with a warning.

The parser uses the first nonempty assignment for each tag. Start an
assignment at the beginning of a line or after a semicolon.

Supported tags:

- `ISIF`
- `IBRION`
- `NSW`
- `EDIFFG`
- `PSTRESS`
- `TEBEG`
- `TEEND`
- `POTIM`
- `NFREE`
- `SYMPREC`
- `MDALGO`
- `SMASS`
- `NBLOCK` for velocity scaling with `MDALGO=0` and `SMASS=-1`
- `ANDERSEN_PROB`
- `LANGEVIN_GAMMA`
- `CSVR_PERIOD`
- `NHC_NCHAINS`
- `NHC_PERIOD`
- `MAGMOM`
- `IMAGES`
- `ICHAIN`
- `IOPT`
- `LCLIMB`
- `LNEBCELL`
- `SPRING`

## Parsing Defaults

The parsed `IncarSettings` defaults are:

| Field | Default |
|-------|---------|
| `nsw` | `0` |
| `ibrion` | `-1` |
| `ediffg` | `-0.02` |
| `isif` | `2` except MD defaults to `0` before normalization |
| `stress_isif` | requested `ISIF` when valid, else normalized value |
| `pstress` | `None` |
| `tebeg` | `300.0` |
| `teend` | same as `TEBEG` |
| `potim` | `2.0` |
| `mdalgo` | `0` |
| `smass` | `None` |

### Number Formats

VPMDK strips a UTF-8 BOM, removes `#` and `!` comments, and joins backslash
continuations before parsing. A repeated tag uses its first value and warns
about later values that differ.

A numeric value that the INCAR reader would silently turn into a *different*
number is rejected with exit 1 rather than used:

- scientific notation for an integer tag (`NSW = 1e5` reads as `1`)
- a Fortran `D` exponent anywhere (`EDIFFG = -1.0D-03` reads as `-1.0`)
- a corrupted token whose leading digits still parse (`TEBEG = 5OO` — letter
  O — reads as `5`, `NSW = 0x10` reads as `0`)

Write those as plain digits or with an `E` exponent. The check reads the INCAR
text the same way the parser does, so it also covers VASP's compact styles:
several tags on one line separated by `;`, and values continued with a trailing
`\`.

## Tag Semantics

| Tag | Meaning | Default / Behavior |
|-----|---------|--------------------|
| `NSW` | Ionic or MD step count | `0` |
| `IBRION` | Run mode selector | `<0` single point, `0` MD, `1`–`3` relaxation, `5`/`6` finite-difference force constants, `7`/`8` force-constants compatibility output. Other non-negative values are input errors when `NSW>0`. If omitted with `NSW>1`, VPMDK runs a single point and warns. VASP defaults to `0` (MD) in that case. |
| `EDIFFG` | Relaxation stop criterion | `<0` force threshold, `>0` energy threshold |
| `ISIF` | Cell/stress mode | normalized to VPMDK-supported modes |
| `PSTRESS` | External scalar pressure in kBar | affects relaxation when the cell volume can change. See [pressure and energy output](#pressure-and-energy-output). |
| `TEBEG` | Initial MD temperature | `300.0` |
| `TEEND` | Final MD temperature | defaults to `TEBEG` |
| `POTIM` | MD time step in fs, or finite-difference displacement in Angstrom for `IBRION=5`/`6` | `2.0`, except `0.015` for `IBRION=5`/`6` when omitted. As a displacement it must be at least `1e-6` Angstrom: smaller values underflow the double-precision positions and would produce an all-zero or noise-dominated Hessian |
| `NFREE` | finite-difference displacement stencil for `IBRION=5`/`6` | omitted values use `2`; supported values are `1`, `2`, and `4` |
| `SYMPREC` | symmetry tolerance for `IBRION=6`/`8` atom-orbit reduction | `1e-5` |
| `MDALGO` | Fixed-cell MD integrator | Defaults to `0`. See [MDALGO and SMASS](#mdalgo-and-smass). Constrained MD supports `1`, `2` with `SMASS>=0`, `3`, and `5`. The ASE chain used by `4` requires unconstrained atoms. |
| `SMASS` | Nosé mass or special velocity mode | Defaults to `-3`. Only `MDALGO=0` and `2` use it. A positive value is a mass in amu. |
| `NBLOCK` | Velocity scaling interval in steps | Defaults to `1`. Used only with `MDALGO=0` and `SMASS=-1`. Integers below `1` are treated as `1` with a warning. Trajectory output keeps every step. |
| `ANDERSEN_PROB` | Andersen collision probability per atom per step | `MDALGO=1`. VPMDK defaults to `0.1` and warns. VASP defaults to `0`. Andersen leaves center-of-mass motion free with atomic constraints and fixes it otherwise. Selective dynamics that mix Cartesian components are unsupported with Andersen. |
| `LANGEVIN_GAMMA` | Langevin friction in 1/ps | `MDALGO=3`. VPMDK defaults to `1.0` per ps. Center-of-mass motion is free. |
| `CSVR_PERIOD` | Bussi relaxation time in fs | `MDALGO=5`. Defaults to `100 * POTIM` fs. Must be positive. |
| `NHC_NCHAINS` | Nosé–Hoover chain length | `MDALGO=4`. Defaults to `3` and accepts lengths from 1 to 100. |
| `NHC_PERIOD` | Nosé–Hoover chain damping time in MD steps | `MDALGO=4`. VPMDK uses `NHC_PERIOD * POTIM` as the ASE damping time, with a default of `100 * POTIM`. |
| `MAGMOM` | Initial magnetic moments | VASP-like parsing including `N*value` (repeat expansion is bounded at 1e6 values per tag, counting the product of nested `N*M*value` factors); **inert for results** — attached as ASE initial moments, but no supported backend reads initial moments (they only predict moments as outputs), so FM/AFM orderings produce identical energies; a warning discloses this |
| `IMAGES` | NEB image count hint | also triggers NEB-like mode detection |
| `ICHAIN` | VTST chain method selector | only `0`/unset NEB is implemented |
| `IOPT` | VTST optimizer selector | maps selected values to ASE optimizers |
| `LCLIMB` | NEB climbing-image flag | truthy values enable climbing-image ASE NEB; when omitted, VPMDK runs **plain NEB** and warns — VTST's documented default is `.TRUE.`, so write `LCLIMB = .TRUE.` for VTST's default behavior (a plain band underestimates the barrier) |
| `LNEBCELL` | VTST NEB cell-relaxation flag | recognized but not implemented; fixed-cell NEB is used |
| `SPRING` | NEB spring constant | negative VTST values are converted to positive ASE spring magnitudes |

NEB runs with numbered images and `NSW>0` reject `IBRION=5`–`8`. Use a
negative value for single points, `0` for independent image MD, or `1`–`3`
for band optimization.

For the `IBRION=5`/`6`/`7`/`8` force-constants compatibility path, see
[VASP Force-Constants Compatibility](../development/force-constants.md).
With `IBRION=6` and `ISIF>=3`, VPMDK warns and computes force constants
without calculating elastic constants.
`LPHON_DISPERSION` is unsupported and is ignored with a warning.

### Pressure and Energy Output

For a nonzero `PSTRESS`, the OUTCAR `external pressure` is the mean of the
diagonal stress in kBar minus the applied pressure. The `Pullay stress` field
reports the applied pressure. The OUTCAR `Total` and `in kB` rows and the
`vasprun.xml` stress tensor retain the calculated stress.

OUTCAR reports both the model energy as `free energy TOTEN` and the
enthalpy as `enthalpy is TOTEN`. The ionic `F=` and `E0=` on stdout and in
OSZICAR, and the corresponding `vasprun.xml` calculation energies, include the
pressure term `PSTRESS * V`. In fixed-cell MD, that term also contributes to
the extended energy `E=` and `ETOTAL`.

## ISIF Mapping

VPMDK preserves the higher-order VASP-style `ISIF` modes that it knows how to
map into ASE filters.

| Requested `ISIF` | Effective behavior |
|------------------|--------------------|
| `0`, `1`, `2` | fixed-cell ionic relaxation behavior (`2`) |
| `3` | ions + full cell |
| `4` | ions + shape, constant volume |
| `5` | cell shape only, constant volume, ions frozen |
| `6` | strain-only cell relaxation |
| `7` | isotropic cell change, ions frozen |
| `8` | ions + isotropic volume |
| unsupported | warning, then fallback to `2` behavior |

Stress output semantics are slightly different from relaxation behavior:

- `ISIF <= 0`: omit stress from compatibility outputs
- `ISIF = 1`: write trace-only pressure-like stress
- `ISIF >= 2`: write full stress tensor

## EDIFFG Semantics

`IncarSettings` exposes two derived views:

- `energy_tolerance`: `EDIFFG` when it is positive, else `None`
- `force_limit`: force threshold used by ASE relaxation

Rules:

- `EDIFFG > 0`: use the change in ionic energy between steps, and set
  `force_limit` negative to keep ASE from terminating on force first.
  With nonzero `PSTRESS` and a variable cell volume (`ISIF=3/6/7/8`), use
  the enthalpy `E + PSTRESS * V` reported in OSZICAR.
- `EDIFFG < 0`: use `abs(EDIFFG)` as the force threshold
- `EDIFFG = 0`: fallback force threshold `0.05`

## MDALGO and SMASS

| `MDALGO` | `SMASS` | Behavior |
|----------|---------|----------|
| Omitted or `0` | Omitted, `-3`, or other negative values except `-1` and `-2` | Velocity-Verlet NVE |
| Omitted or `0` | `0` or positive | Single-variable Nosé–Hoover NVT |
| Omitted or `0` | `-1` | Scale velocities on steps `1`, `1 + NBLOCK`, and so on, with velocity-Verlet between scaling steps |
| Omitted or `0` | `-2` | Constant-velocity motion with energies and forces recorded each step |
| `2` | Omitted or negative | Velocity-Verlet NVE |
| `2` | `0` or positive | Single-variable Nosé–Hoover NVT |
| `1`, `3`, `4`, `5` | Any | Andersen, Langevin, Nosé–Hoover chain, or CSVR, respectively. VPMDK warns if `SMASS` is supplied. |

For `SMASS=0`, the Nosé mass is
`Q = 2 Nf kB max(TEBEG, TEEND) (40 POTIM / 2π)²`, giving a period of
40 steps at the higher target temperature. Positive `SMASS` sets
`Q = SMASS × (1 amu) × |a1|²` using the first cell vector. A zero Nosé mass
selects NVE. The thermostat targets `Nf kB T / 2` kinetic energy. `Nf` is
`3N−3` without atomic constraints and the number of movable components with
constraints, with a fallback of `3N` when the count is zero.
VPMDK warns when a positive `SMASS` gives a period shorter than 10 MD steps.

The reported temperature is `2K / (kB × degrees of freedom)`, where `K` is
the kinetic energy. All INCAR modes selected by `MDALGO=0` or `2` use `Nf`,
including NVE, velocity scaling, and constant-velocity motion. Unsupported
`MDALGO` values that fall back to NVE also use `Nf`. `MDALGO=1`,
`3`, `4`, and `5` and the Python API use ASE's count of `3N` minus the
components removed by constraints. Unconstrained Andersen fixes the center
of mass but reports temperature over `3N`, giving about `(3N−3)/3N` of
`TEBEG` at equilibrium. The first reported temperature can differ from
`TEBEG` because it comes from the actual velocities after the first step.

For thermostat ramps and interval scaling, the target at step `i` is
`TEBEG + (TEEND - TEBEG) * i / NSW`. The single-variable Nosé mass stays
fixed during the ramp. NVE ignores `TEEND` and reports when it differs from
`TEBEG`. Unsupported `MDALGO` values warn and use NVE. OUTCAR and
`vasprun.xml` record the input values or the defaults `MDALGO=0` and
`SMASS=-3`.

## Thermostat Parameters

Recognized thermostat-only tags:

- `ANDERSEN_PROB`
- `LANGEVIN_GAMMA`
- `CSVR_PERIOD`
- `NHC_NCHAINS`
- `NHC_PERIOD`

Unparseable values are ignored with warnings rather than crashing the entire run,
and values that a thermostat merely treats as a limiting case are passed through
(`ANDERSEN_PROB` outside `[0, 1]` behaves as the nearest legal bound).

A value that makes the requested thermostat mathematically undefined is an input
error (exit 1) instead, because there is no coupling the run could fall back to:
`NHC_PERIOD <= 0` and `CSVR_PERIOD <= 0` are rejected before the run starts. Both
previously failed part-way through the calculation and were reported as retryable
calculation failures (exit 2).

## MAGMOM

`MAGMOM` is applied before execution when possible.

Accepted forms:

- scalar: `1.0`
- explicit list: `1.0 0.0 0.0`
- compressed list: `2*1.0 4*0.0`

Application rules:

- if the count matches the number of atoms, use it directly
- if the count matches species blocks in `POSCAR`, expand by species count
- otherwise print a warning and leave moments unset

## NEB Detection

VPMDK considers an `INCAR` NEB-like when any of the following is true:

- `IMAGES` parses to a positive integer
- `SPRING` is present
- `LCLIMB` is truthy (`T`, `TRUE`, `1`, `YES`, `Y`)

That detection only controls the CLI compatibility workflow; it does not create
NEB outputs unless numbered image directories are present.

With numbered image directories and `NSW > 0`, `IBRION=1`–`3`, and `ICHAIN=0` or
unset, VPMDK runs a spring-coupled ASE NEB optimization. It writes VASP-like
outputs in each image directory and parent aggregate `OUTCAR`, `OSZICAR`, and
`vasprun.xml` files from the final band. `NSW <= 0`/`IBRION < 0` still runs
independent image single points, and `IBRION == 0` still runs independent image
MD for compatibility. ASE NEB optimization requires at least three numbered
directories: initial, one moving image, and final.

## Pseudo-SCF Compatibility Tags

The following are not part of the main run physics, but can be echoed into
compatibility outputs when pseudo-SCF mode is enabled:

- `NELM`
- `NELMIN`
- `NELMDL`
- `EDIFF`

If pseudo-SCF output is disabled, VPMDK warns that they do not affect the run.

## CHGCAR Grid Tags

These `INCAR` tags are only relevant for charge-density grid construction:

- `PREC`
- `ENCUT`
- `NGX`
- `NGY`
- `NGZ`
- `NGXF`
- `NGYF`
- `NGZF`

If `WRITE_CHGCAR` is not enabled, the CLI warns that those tags are ignored for
the current run.

Grids are validated up front and capped at 100000 points per axis and 1e9
points in total. A combination that exceeds either bound — whether derived
from `ENCUT` and the cell or requested explicitly via `NGX*`/`NG*F` — is
rejected as an input error (exit 1) before the calculation starts, rather than
failing late (or, for extreme `ENCUT` values, never returning) during the
CHGCAR write.
