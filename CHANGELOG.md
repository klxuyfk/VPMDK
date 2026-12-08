# Changelog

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
