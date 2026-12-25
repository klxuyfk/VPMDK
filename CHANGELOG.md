# Changelog

## 0.6.2 (2026-12-25)

This release fixes errors that may have affected results from earlier
calculations. The entries below identify the affected versions and explain
how to check earlier results.

### Molecular dynamics

- INCAR `SMASS` now follows VASP for fixed-cell MD, including the default
  `-3`. In VPMDK v0.2.0 through v0.6.1, with `MDALGO` omitted or zero,
  `SMASS=0` ran NVE (all `SP` and `SK` entries in OSZICAR were zero)
  and negative values selected Langevin dynamics. Positive `SMASS` was
  interpreted as a damping time in fs. An explicit `MDALGO=2` with omitted
  `SMASS` used a thermostat. NVE with a different `TEEND` rescaled velocities.
  Compare the original INCAR, MD algorithm, and the OSZICAR temperature and
  thermostat energies when reviewing those trajectories.
- Langevin no longer fixes the center of mass. In v0.2.0 through v0.6.1,
  the previous setting could overheat a light minority species in mixed-mass
  systems. Check kinetic temperatures per element in saved velocities.
- Andersen allows center-of-mass motion with fixed atoms. In v0.2.0 through
  v0.6.1, runs with fixed atoms could sample below `TEBEG`. Compare the
  kinetic temperature of the mobile atoms with the input target.

### Model checkpoints and phonons

- ORB now selects the architecture from a recognized checkpoint filename
  when `ORB_MODEL` is omitted. An unrecognized filename requires `ORB_MODEL`.
  An explicit `ORB_MODEL` that conflicts with a recognized filename produces a
  warning. In v0.2.0 through v0.6.1, an `-inf-` checkpoint in BCAR with no
  `ORB_MODEL` could run with the default `-20-` architecture and return
  different energies, forces, or stresses.
  A resident request that repeats the same `MODEL` can inherit its `ORB_MODEL`.
- The phonopy supercell example uses the `-inf-` ORB checkpoint. Its 120-neighbor
  limit within 6 Å avoids the 20-neighbor truncation that produced imaginary
  Si frequencies in the previous example. Check the checkpoint name and
  `ORB_MODEL` when reviewing results from the previous recipe.
- Local AlphaNet `.ckpt` files missing learned parameters are rejected.
  Fixed buffers such as the ZBL constants are initialized by the calculator.
  Since v0.3.0, training checkpoints with a top-level Lightning `state_dict`
  or partial weights could yield successful calculations with uninitialized
  parameters. Check the original checkpoint's keys and convert Lightning
  checkpoints with `alphanet.state_dict` before use.
- Resident servers record local `MODEL` file sizes and modification times
  before loading the model. Since v0.5.0, replacing weights at the same path
  could return results from the original weights even when a request explicitly
  named that path. After a change, an explicit `MODEL` request exits with code
  5. Requests that inherit the resident model warn and use the loaded weights.

### Eqnorm checkpoints

- Local Eqnorm checkpoints use a private temporary cache. VPMDK v0.3.0
  through v0.6.1 could overwrite a user's weights or leave the official
  cache pointing to local weights when parallel runs shared a home
  directory. Check `ls -la ~/.cache/eqnorm` for symlinks or files containing
  `.vpmdk-backup-`. Compare local checkpoints with their backups and
  download the official weights again if the cache was affected.

### Input parsing and constraints

- INCAR accepts a UTF-8 BOM, strips comments before parsing and uses the first
  nonempty assignment to each tag. Assignments must start a line or follow a
  semicolon. Through v0.6.1, duplicate values used the last
  assignment, and pymatgen 2025.x could misread `!` comments or lose the first
  tag after a BOM. Check the original INCAR and the echoed settings in old runs.
- BCAR reports known tags without `=` as input errors and warns about other
  malformed lines. Through v0.6.1 these lines could be ignored silently. Check
  the original BCAR and the backend actually selected. Output flags now accept
  VASP boolean spellings and reject unrecognized values.
- Unsupported non-negative `IBRION` values with `NSW>0` are input errors, also
  in NEB. With numbered NEB images, this also covers `IBRION=5`–`8`.
  Older releases through v0.6.1 could minimize structures for such inputs
  as `IBRION=40` or optimize a band in place of computing force constants.
  Check `IBRION` and the recorded optimization steps.
- Selective dynamics uses lattice directions during CLI and server relaxation,
  MD and NEB. From v0.2.0 through v0.6.1, partial flags on oblique cells could
  constrain different directions. Compare the fixed fractional components in
  POSCAR and CONTCAR. Andersen now rejects constraints that mix Cartesian
  components. Finite differences keep the Cartesian convention.

### Ionic outputs

- OUTCAR and `vasprun.xml` record raw model forces on fixed atoms and axes.
  From v0.2.2 through v0.6.1, constraints could zero these components outside
  force-constant runs. Compare the force rows against the selective-dynamics
  flags, which `vasprun.xml` now includes.
- `vasprun.xml` and the MD `XDATCAR` are cleared at calculation start, and
  CONTCAR is written.
  Relaxation, MD and NEB optimization update the restart structure each step.
  From v0.2.2 through v0.6.1, interrupted calculations could leave both files
  from an earlier run. Compare old artifacts with the current OUTCAR and
  check their modification times before restarting.
- Moving NEB images report optimizer forces in `FORCES: max atom, RMS`.
  From v0.4.1 through v0.6.1, the summary could exceed the threshold on a
  converged band. Check the final image summaries and optimizer's stop reason.
  `CHAIN-FORCE` and `CHAIN + TOTAL` now account for projection and springs.
  From v0.2.2 through v0.6.1, the chain table used the opposite sign and lacked
  springs. Check older force tables by comparing the chain and total vectors.
- Parent `vasprun.xml` for optimized NEB encodes the actual band convergence
  for pymatgen, keeping the requested `NSW` in `<incar>`. Earlier releases
  through v0.6.1 used the image count as the ionic step count. Check the
  optimizer's stop reason for older bands.
- OUTCAR marks a converged relaxation with VASP's accuracy line. Through
  v0.6.1, ASE's Vasp reader could report an otherwise converged run as
  unconverged. Check the last ionic step against the requested criterion.

### Python API and resident server

- `single_point()`, `relax()`, and `md()` return an `Atoms` snapshot with
  the shared calculator. From v0.4.0 through v0.6.1, retaining
  `result.atoms` across later runs could leave its structure out of sync
  with the stored energy and forces. Check whether later calls reused or
  moved the original input.
- `md()` now keeps supplied nonzero velocities by default. Scripts that
  split MD into multiple calls continue with the previous velocities. In
  v0.4.0 through v0.6.1, each call reinitialized them. Pass
  `initialize_velocities=True` to reproduce that behavior.
  Use `MDConfig.initialize_velocities` in place of the former
  `VaspMDConfig.use_initial_velocities` setting.
- A resident server drains accepted jobs and exits when it confirms that its
  socket was removed or replaced. In v0.5.0 through v0.6.1, a daemon could
  still hold its model after logout even though its socket was gone. Check
  the server's process and log if the default endpoint is missing.

### Charge density

- DeepCDP requires the checkpoint's density unit and SOAP sigma in BCAR, API
  arguments, or metadata. From v0.4.0 through v0.6.1, a missing sigma used
  0.5 and CHGCAR from a checkpoint trained in electrons per cubic bohr was
  too small by a factor of about 6.748. Check the training settings and the
  input used to generate older files. If the settings matched and the
  checkpoint used `e/bohr3`, multiply the density grid values by 6.748.
  The isosurface shape is preserved when its threshold is scaled by the same
  factor. VPMDK reports the SOAP configuration and model unit for DeepCDP
  and the integrated electron count for CHGCAR.
- ChargE3Net folds coordinates into the cell along periodic directions
  before inference. From v0.4.0 through v0.6.1, atoms outside the periodic
  cell could contribute incomplete density. Check the fractional coordinates
  of the structure used for the older prediction.

### Force-field backends

- Added AtomicFlow-F as `MLP=ATOMICFLOW` (alias `ATOMICFLOW-F`). It requires
  a local checkpoint and provides energies and forces for fully periodic or
  nonperiodic systems, plus stress for fully periodic systems.

## 0.6.1 (2026-12-08)

### Calculations and backends

- Added HyFF, Mena-LAM-6, Möbius, BAM-V2 (PyTorch), and ILMlip force-field
  integrations for CLI, resident-server, and Python API use. `MENA_LOT` selects
  Mena's level of theory and `BAM_V2_EDGE_CHUNK` sets the BAM-V2 edge chunk size.
  `MENA-LAM-6`, `Möbius` / `Mobius-OAM`, and `BAM-V2` / `BAM-V2-Athena-OAM`
  are accepted aliases. ILMlip code and weights use PolyForm-Noncommercial-1.0.0,
  and commercial use requires a separate upstream license.
- **MatGL default checkpoint.** VPMDK stops with an error on MatGL earlier
  than 4.1.0 when `MODEL` is omitted or set to the default model name. The
  checkpoint requires the three-body fix introduced in 4.1.0. If VPMDK
  cannot determine the MatGL version, it warns and continues.
- ORB starts with the factory's default weights when `MODEL` is omitted.

### VASP-compatible outputs

- OUTCAR energy fields match VASP's fixed widths, including the 18-character
  `TOTEN` field.

### Molecular dynamics

- VPMDK removes center-of-mass drift from generated MD velocities and
  preserves the sampled kinetic temperature when internal motion remains.
- CLI and resident MD use complete Cartesian POSCAR velocity blocks with at
  least one nonzero component. If a supplied block cannot be used, VPMDK
  reports the reason and initializes velocities from `TEBEG`. VPMDK also
  initializes from `TEBEG` for an all-zero block. VASP uses the supplied zeros
  in that case.
- Runs outside MD omit POSCAR velocities from CONTCAR.
- MD reuses periodic force-field results after atoms are wrapped.

### Force constants and vibrations

- OUTCAR includes frequencies and eigenvectors for the free Cartesian
  components in `IBRION=5`–`8` runs. The full Hessian in `vasprun.xml`
  remains available for phonopy.
- OUTCAR vibrational modes and the `vasprun.xml` `dynmat` block use the same
  symmetric Hessian. This changes the XML force-constant values when finite
  differences produce an asymmetric matrix.
- With `IBRION=6` and `ISIF>=3`, VPMDK warns that it computes force constants
  without calculating elastic constants.

### Charge density

- Added optional `WRITE_AECCAR0` output for constructing a frozen-core Bader
  reference on the predicted `CHGCAR` grid using a user-supplied PAW POTCAR.
  CHGCAR-only runs warn when an existing `AECCAR0` is left unchanged.
- CLI and resident-server runs omit selective dynamics flags and velocities
  from the `CHGCAR` and `AECCAR0` headers they write.

### Resident server

- Fixed daemon startup cancellation when the launcher receives `SIGTERM`
  (exit 143) or `SIGINT` (Ctrl-C, exit 130), and preserved multiline startup
  errors in the launcher diagnostic. If a daemon exits while a forked worker
  still holds the readiness pipe, the launcher reports
  `daemon exited before reporting readiness` without waiting for the startup
  timeout.

### Input handling

- VPMDK recognizes fractional-hydrogen labels such as `H.75` in POSCAR and
  POTCAR as hydrogen and retains their PAW dataset labels for matching.

### Distribution and documentation

- The README explains where VPMDK fits into a VASP-based workflow and links
  to a new FAQ. The PyPI **Documentation** link points to the documentation site.

## 0.6.0 (2026-11-29)

### VASP-compatible outputs

- With `PSTRESS` set, the OUTCAR `Total` and `in kB` rows and the
  `vasprun.xml` stress tensor report the calculated stress. The OUTCAR
  `external pressure` is the calculated pressure minus `PSTRESS`. Ionic
  `F=` and `E0=` on stdout and in OSZICAR include the pressure–volume term.
  Positive `EDIFFG` uses the change in that enthalpy for variable-volume
  relaxation.
  In fixed-cell MD the term also contributes to `E=` in both summaries and
  `ETOTAL` in OUTCAR.
  See the [INCAR reference](docs/reference/incar-tags.md#pressure-and-energy-output).
- **Migration for output readers.** The first line of the new VPMDK OUTCAR
  contains `(PSTRESS: VASP convention)`. When that marker is present, skip
  legacy VPMDK workarounds that add `PSTRESS` back to the stress diagonal or
  add `PSTRESS × V` to the ionic `F=` or `E0=` in OSZICAR. Apply those
  workarounds only to older VPMDK output that uses the previous convention.
  Use OUTCAR's `free energy TOTEN` when you need the model energy before
  the pressure–volume term.
- ASE and pymatgen can read VPMDK OUTCAR files, including the calculated
  species order and per-step cells. The CHGCAR writer uses coordinate fields
  compatible with Bader 1.05, and the diamond Si example has refreshed
  reference outputs.

### Calculations and backends

- ORB uses eager execution by default in both local runs and resident servers.
  With PyTorch 2.6.0 on CPU, Inductor can compile ORB-v3 incorrectly when Torch
  uses one thread. The compiled graph can be reused from the FX cache across
  thread counts. For VPMDK 0.5.1, set `ORB_COMPILE=false` in BCAR. For a resident
  server on 0.5.1, set it in the startup BCAR and restart the server.
- Nosé–Hoover chain temperature ramps work with ASE 3.30. Python API MD
  leaves existing OUTCAR files alone, and `ISIF=4/5` relaxations preserve
  the cell volume.
- Added ALIGNN-FF and MACE-SOYO force-field backends and validated
  BAM-MP-DeNS support. Improved DeepDFT probe performance and
  charge-model checkpoint loading.

### Distribution and documentation

- Updated the PyPI package description, project links, and README examples.
  The minimum supported dependencies are ASE 3.25.0 and pymatgen 2025.4.20.
