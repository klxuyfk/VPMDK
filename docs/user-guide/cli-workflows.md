# CLI Workflows

## CLI Contract

The CLI is a VASP-style compatibility layer built on top of the pure execution
API. By default it reads inputs from the current directory, constructs an ASE
calculator, runs one workflow, and writes VASP-like outputs to that directory.

Run VPMDK from the calculation directory.

```bash
vpmdk
```

To launch from elsewhere, specify the calculation directory with
`vpmdk --dir ./calc`.

## One-Shot and Resident Execution

Each one-shot calculation loads its own calculator.
`vpmdk run --dir DIR` submits a calculation directory to an existing resident
calculator. Server lifecycle, configuration inheritance, and queueing are
documented in [Server Mode](server-mode.md).

## Input Files

The CLI looks for:

- `POSCAR`
- `INCAR`
- `POTCAR`
- `KPOINTS`
- `BCAR`

Behavior:

- `POSCAR` is required except in NEB mode where numbered image directories may
  provide the structures.
- `INCAR` is optional; missing values fall back to internal defaults.
- `BCAR` is optional; the backend defaults to `CHGNET`.
- `POTCAR` is optional. It helps species labeling and also affects some
  VASP-compatibility output details such as the `TITEL` lines written into
  `OUTCAR`.
- `KPOINTS`, `WAVECAR`, and existing `CHGCAR` are ignored for the ML
  calculation. OUTCAR and `vasprun.xml` write a Gamma-only k-point table for
  compatibility.

## Parsing Rules

`BCAR` parsing:

- `key=value` format
- keys are normalized to uppercase
- `#` and `!` start comments
- `NNP` is accepted as a legacy alias for `MLP`

`INCAR` parsing:

- the reader removes a UTF-8 BOM and `#` and `!` comments and joins backslash
  continuations before passing the text to `pymatgen.io.vasp.Incar`
- the first value of a repeated tag is used, with warnings for differing values
- unsupported tags are ignored with warnings
- a small subset of NEB and pseudo-SCF tags are recognized specially
- several tags may share one line separated by `;`, and a value may be continued
  with a trailing `\`, exactly as the parser accepts them

`POSCAR` parsing:

- the file is read through `pymatgen.io.vasp.Poscar`, so `#` starts a comment on
  any line
- the sixth line decides the format: species names (VASP 5) or ion counts
  (VASP 4)
- a VASP-4 file has no species names of its own, so the elements come from the
  `POTCAR`; without one -- or with a `POTCAR` whose entry count does not match
  the ion groups -- the run is an input error rather than a guess
- selective-dynamics flags follow the lattice vectors during relaxation, MD,
  and NEB. During `IBRION=5`–`8` force-constant runs they refer to Cartesian
  components. `MDALGO=1` requires allowed directions that do not mix Cartesian
  components. For oblique motion use `MDALGO=0` or `2` with `SMASS=0`,
  `MDALGO=3`, or `MDALGO=5`. VPMDK minimizes energy using an orthogonal
  projection onto the allowed directions. VASP zeros the fixed lattice
  components of the force, so the relaxed free coordinates can differ slightly.

## Mode Selection

The CLI chooses one execution path:

1. Detect NEB-like input from `IMAGES`, `SPRING`, or truthy `LCLIMB`.
2. If numbered image directories exist, run NEB mode.
3. Otherwise require `POSCAR`.
4. Parse `INCAR` into settings.
5. Select one of:
   - spring-coupled ASE NEB if numbered image directories exist, `NSW > 0`,
     and `IBRION=1`–`3`
   - independent NEB image single points if `NSW <= 0` or `IBRION < 0`
   - independent NEB image MD if numbered image directories exist and
     `IBRION == 0`
   - force-constant output if `IBRION=5`, `6`, `7`, or `8`
   - otherwise, single point if `NSW <= 0` or `IBRION < 0`
   - molecular dynamics if `IBRION == 0`
   - relaxation otherwise

With `NSW > 0`, unsupported non-negative `IBRION` values are input errors in
both flat work directories and numbered-image layouts. NEB runs with numbered
images also reject `IBRION=5`–`8` when `NSW > 0`. For NEB, use a negative value for
single points, `0` for independent image MD, or `1`–`3` for band optimization.

At calculation start, VPMDK clears the previous `vasprun.xml` and writes the
starting structure to `CONTCAR`. Relaxation, MD, and NEB image optimization
refresh `CONTCAR` after each recorded step. Input errors before startup leave
previous outputs in place. The ionic force tables in OUTCAR and `vasprun.xml`
contain the unmodified model forces. The OUTCAR force summary also uses raw
forces for `IBRION=5`–`8`. In other runs it uses forces after applying ionic
constraints or the optimizer's projected forces for moving NEB images.

## Single-Point Runs

Single-point mode evaluates the structure once and writes:

- `CONTCAR`
- `OUTCAR`
- `OSZICAR`
- `vasprun.xml`

Stress output still depends on `ISIF` semantics:

- `ISIF <= 0`: no stress block
- `ISIF = 1`: trace-only pressure-style stress output
- `ISIF >= 2`: full stress tensor block

## Force Constants

`IBRION=5`, `IBRION=6`, `IBRION=7`, or `IBRION=8` writes a VASP-like `dynmat`
Hessian block into `vasprun.xml`. The values are generated from central finite
differences of MLP forces and mass-normalized in the format expected by
phonopy's VASP interface, so `phonopy --fc vasprun.xml` can create
`FORCE_CONSTANTS`.

Force constants from a primitive-cell calculation give valid frequencies only
at Γ. Use a supercell for phonon bands, densities of states, and thermal properties.

These modes also write frequencies and eigenvectors to `OUTCAR` from the
same symmetric, mass-normalized Hessian, restricted to the free Cartesian components. The
displacement table includes every atom and shows zero displacement for fixed
components. Fixing every atom leaves zero vibrational modes. Constraints that
are not expressed as Cartesian component masks, such as `FixedLine` or
`FixedPlane` attached through the Python API, leave those components free in
`OUTCAR`. For phonopy, the Hessian in `vasprun.xml` retains all `3N` Cartesian
components even when selective dynamics is present. Readers that require a
reduced Hessian for fixed atoms, such as ASE's `Vasp.get_vibrations()`, cannot
read it in that case.

For `IBRION=5` and `IBRION=6`, `POTIM` in `INCAR` controls the displacement in
Angstrom. `NFREE=1`, `NFREE=2`, and `NFREE=4` are supported; omitted `NFREE`
uses `2`. For `IBRION=7` and `IBRION=8`, `FORCE_CONSTANTS_DISPLACEMENT` in
`BCAR` controls the numerical displacement; if omitted, VPMDK uses `0.01`.

`IBRION=6` and `IBRION=8` reduce atom displacements using ASE/spglib symmetry
operations and reconstruct the remaining force-constant columns. `IBRION=7`
and `IBRION=8` also print a warning because VPMDK writes finite-difference
compatibility data rather than running electronic DFPT.

Implementation details, formulas, and compatibility limits are documented in
[VASP Force-Constants Compatibility](../development/force-constants.md).

## Relaxations

Relaxation records the initial structure and then up to `NSW` optimizer
moves. A run that exhausts its move budget can therefore write `NSW + 1`
ionic records.

Relaxation mode uses ASE `BFGS` with VASP-like `ISIF` semantics mapped onto
ASE filters.

- `ISIF=2`: ions only
- `ISIF=3`: ions + full cell
- `ISIF=4`: ions + shape at constant volume
- `ISIF=5`: cell-only shape at constant volume, ions frozen
- `ISIF=6`: cell only via `StrainFilter`; when `PSTRESS` is set, a frozen-ion
  `UnitCellFilter` is used instead because `StrainFilter` cannot apply an
  external pressure
- `ISIF=7`: isotropic cell changes, ions frozen
- `ISIF=8`: ions + isotropic volume changes

`EDIFFG` keeps VASP sign semantics:

- `EDIFFG < 0`: force convergence threshold `abs(EDIFFG)` in eV/Ang
- `EDIFFG > 0`: converge when the absolute change in ionic energy is at most
  `EDIFFG`. For variable-volume relaxation under pressure, the ionic energy
  is the enthalpy `E + PSTRESS * V` reported in OSZICAR.
- `EDIFFG = 0`: fallback force threshold `0.05`

Optional relaxation outputs:

- `WRITE_ENERGY_CSV=1` writes `energy.csv`
- `WRITE_PSEUDO_SCF=1` adds pseudo electronic-step blocks to compatibility files
  (the fabricated SCF ladder: `OSZICAR` `DAV:` lines, the `OUTCAR` iteration
  blocks, `NELM`/`NELMIN`/`EDIFF` metadata and SCF timings). The single
  `vasprun.xml` `scstep` entry carrying each ionic step's energy is written
  regardless, because ASE's and pymatgen's `vasprun.xml` readers require it.

## Molecular Dynamics

VPMDK MD is **fixed-cell** (NVE/NVT): the ions are integrated, the cell never
moves, and no barostat exists. A VASP NPT input (`IBRION=0` with `ISIF>=3`
and/or `PSTRESS`) therefore runs as a fixed-cell trajectory — `ISIF` and
`PSTRESS` affect only the stress/enthalpy output conventions, and VPMDK warns
when they are combined with MD. To equilibrate the cell, use a relaxation
(`IBRION=2`, `ISIF=3`) instead.

Omitting both `MDALGO` and `SMASS` selects velocity-Verlet NVE. To use the
single-variable Nosé–Hoover thermostat, set `SMASS=0` or a positive mass
with `MDALGO=0` or `2`. The single-variable thermostat supports fixed atoms
and Cartesian component constraints. `MDALGO=1`, `3`, and `5` select
Andersen, Langevin, and CSVR. `MDALGO=4` selects the ASE Nosé–Hoover
chain for unconstrained atoms. See the full
[MDALGO and SMASS table](../reference/incar-tags.md#mdalgo-and-smass).

- Thermostats follow the linear `TEBEG` to `TEEND` target with their own
  time constants. The single-variable Nosé mass stays fixed throughout the
  ramp.
- NVE uses `TEBEG` for initialization. For explicit velocity scaling during
  MD, use `MDALGO=0` and `SMASS=-1`. `NBLOCK` sets the scaling interval.
  Use `SMASS=-2` with `MDALGO=0` for constant-velocity motion.
- `NHC_PERIOD` and `NHC_NCHAINS` configure only `MDALGO=4`.

- a complete Cartesian velocity block in `POSCAR` supplies the initial velocities
  in Å/fs if at least one component is nonzero. To restart from a VPMDK
  `CONTCAR`, copy it to `POSCAR`.
  VPMDK keeps the supplied center-of-mass motion and ignores predictor-corrector
  data, so the integrator and thermostat start a new run
- runs outside molecular dynamics ignore POSCAR velocity blocks and omit them
  from `CONTCAR`
- VPMDK uses `TEBEG` to initialize velocities when the block is missing, incomplete,
  or invalid, or uses a `Direct` heading. Unlike VASP, VPMDK also uses `TEBEG`
  when all velocity components are zero so the ASE thermostat can start.
  VPMDK reports why it skipped a supplied block. For generated velocities it
  removes center-of-mass drift where internal thermal motion remains and
  preserves the sampled kinetic temperature if the remaining kinetic energy is
  nonzero
- `NHC_NCHAINS=0` is VASP's NVE switch-off mode; use `MDALGO=0` in VPMDK
  with `SMASS=-3` instead
- `XDATCAR` is cleared when MD output is initialized and written for advanced
  MD steps
- `WRITE_LAMMPS_TRAJ=1` writes a LAMMPS text trajectory

## NEB-Like Directory Layouts

When `INCAR` suggests NEB and directories such as `00`, `01`, `02`, ... exist,
VPMDK reads those directories as a VTST-style NEB band. For normal NEB
optimization (`NSW > 0`, `IBRION=1`–`3`, `ICHAIN=0` or unset), VPMDK constructs
an ASE `NEB` object, attaches one backend calculator per image, applies
spring-coupled band forces, and optimizes the moving images in one band-level
optimizer.

Supported NEB controls:

- `SPRING` sets the NEB spring magnitude; VASP/VTST negative values are accepted
  and converted to a positive ASE spring constant
- truthy `LCLIMB` enables climbing-image NEB; when the tag is omitted VPMDK
  runs plain NEB and warns (VTST's documented default is `.TRUE.`)
- `IOPT=1`, `3`, `5`, or `7` select ASE LBFGS, Quick-Min-like MDMin, BFGS, or
  FIRE respectively; other VTST optimizer values fall back to BFGS with a
  warning

Current limitations:

- only `ICHAIN=0` NEB is implemented; dimer/Lanczos TS modes are rejected
- `LNEBCELL` and NEB cell relaxation are not implemented; image cells stay fixed
- if `NSW <= 0` or `IBRION < 0`, VPMDK still runs independent image single
  points for compatibility; if `IBRION == 0`, it runs independent image MD
- ASE NEB optimization requires at least three numbered directories: initial,
  one moving image, and final
- one-shot NEB remains compatible with older ASE constructors that do not
  expose `allow_shared_calculator`; VPMDK omits that keyword in one-shot mode
- resident-server NEB reuses one calculator across images and therefore
  enables `allow_shared_calculator` when ASE exposes it; on older releases,
  per-image delegate identities forward serial evaluations to that same
  resident calculator

Additional NEB behavior:

- if `IMAGES` is present, VPMDK warns when the discovered image count does not
  match `IMAGES + 2`
- parent aggregate `OUTCAR`, `OSZICAR`, and `vasprun.xml` are synthesized from
  the final image results
- for an optimized band, the parent's `vasprun.xml` retains the requested
  `NSW` in `<incar>` and reports a value in `<parameters>` that lets pymatgen
  distinguish a converged band from one that exhausted the step budget
- a top-level `POSCAR` is optional in this mode
- adjacent image geometries must differ; duplicate adjacent POSCAR/CONTCAR files
  cannot define a NEB tangent and produce an explicit error

## Output Files

Core outputs:

- `CONTCAR`: final structure
- `OUTCAR`: VASP-like step log
- `OSZICAR`: ionic/MD energy summary
- `vasprun.xml`: simplified VASP-like XML

Mode-specific outputs:

- `XDATCAR`: MD only
- `lammps.lammpstrj`: MD when requested
- `energy.csv`: relaxation when requested
- `CHGCAR`: final structure only, when requested
- `AECCAR0`: frozen-core density on the final `CHGCAR` grid when `WRITE_AECCAR0=1`

VPMDK does not write `PCDAT`.

## Charge Density After the Run

If `WRITE_CHGCAR=1`, the CLI runs `predict_charge_density()` after the main
force-field workflow completes. The density is generated from the final atomic
structure, not from the initial `POSCAR`.

Charge-backend settings come from `BCAR`. Relative path handling depends on how
the value is provided:

- explicit `CHARGE_PYTHON`, `CHARGE_SOURCE_DIR`, and `CHARGE_MODEL` values from
  `BCAR` are used as written, so if you select another calculation directory
  with `--dir` they are interpreted relative to that run directory
- environment-variable fallbacks such as `VPMDK_CHARGE_PYTHON` are resolved
  relative to the caller's original working directory

This matters when you launch:

```bash
vpmdk --dir some/other/path
```

and expect `CHARGE_PYTHON=./env/bin/python` in `BCAR` to stay relative to the
shell you launched from. For that use case, prefer an absolute path or an
environment-variable fallback.

## MAGMOM and Species Handling

- `MAGMOM` is parsed in VASP style, including forms like `2*1.0 4*0.0`
- if the moments can be reconciled with atom count or species blocks, they are
  applied to the ASE atoms object before execution
- if `POTCAR` is present, species names from `POTCAR` can replace mismatched
  `POSCAR` labels after suffix normalization

## Warnings and Ignored Settings

You should expect warnings for:

- unsupported `INCAR` tags
- CHGCAR-grid-related `INCAR` tags when `WRITE_CHGCAR` is disabled
- pseudo-SCF-only tags (`NELM`, `NELMIN`, `NELMDL`, `EDIFF`) when pseudo-SCF
  output is disabled
- malformed optional numeric tags that are parsed through warning-tolerant
  helpers, such as `PSTRESS`, `TEBEG`, `TEEND`, `SMASS`, `ANDERSEN_PROB`,
  `LANGEVIN_GAMMA`, `CSVR_PERIOD`, `NHC_NCHAINS`, `NHC_PERIOD`, or `IMAGES`

Core execution-control tags such as `NSW`, `IBRION`, `EDIFFG`, `POTIM`,
`MDALGO`, and `ISIF` are not warning-tolerant in the same way; malformed values
there usually abort the run.

Unknown `BCAR` tags are ignored with a warning. A known tag on a line without
`=` is an input error.

## Backend-Specific Configuration

Model selection, environment requirements, and backend-specific `BCAR` examples
belong in the [Backend Reference](../reference/backends.md) and
[Backend Environment Notes](../development/backend-environments.md).
