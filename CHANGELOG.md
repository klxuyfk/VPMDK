# Changelog

## Unreleased

- Match VASP's fixed-width OUTCAR energy fields, including the 18-character `TOTEN` field.
- Remove center-of-mass drift from generated MD velocities while preserving the sampled kinetic temperature when internal motion remains.
- Use complete Cartesian POSCAR velocity blocks with at least one nonzero component in CLI and resident MD. Report why a supplied block falls back to `TEBEG`.
- Ignore POSCAR velocities outside MD and omit them from CONTCAR.
- Write frequencies and eigenvectors for free Cartesian components in OUTCAR for `IBRION=5`–`8`, while retaining the full Hessian in `vasprun.xml` for phonopy.
- Use the same symmetric Hessian for the `vasprun.xml` `dynmat` block and OUTCAR vibrational modes.
- Reuse periodic force-field results after wrapping atoms during MD.
- Warn that `IBRION=6` with `ISIF>=3` computes force constants without calculating elastic constants.

- Added HyFF, Mena-LAM-6, Möbius, BAM-V2 (PyTorch), and ILMlip force-field
  integrations for CLI, resident-server, and Python API use. `MENA_LOT` selects
  Mena's level of theory and `BAM_V2_EDGE_CHUNK` sets the BAM-V2 edge chunk size.
  `MENA-LAM-6`, `Möbius` / `Mobius-OAM`, and `BAM-V2` / `BAM-V2-Athena-OAM`
  are accepted aliases. ILMlip code and weights use PolyForm-Noncommercial-1.0.0,
  and commercial use requires a separate upstream license.
- The default MatGL checkpoint requires MatGL 4.1.0 or later to evaluate its
  three-body interactions correctly. VPMDK stops with an error on older
  MatGL releases when this checkpoint is requested by its default name or
  `MODEL` is omitted. If VPMDK cannot determine the MatGL version, it warns and continues.
- Added optional `WRITE_AECCAR0` output for constructing a frozen-core Bader
  reference on the predicted CHGCAR grid using a user-supplied PAW POTCAR.
  CHGCAR-only runs warn if an existing AECCAR0 is left unchanged.
- CLI and resident-server runs omit selective dynamics flags and velocities
  from the `CHGCAR` and `AECCAR0` headers they write.
- Recognized fractional-hydrogen labels such as `H.75` in POSCAR and POTCAR
  as hydrogen while retaining their PAW dataset labels for matching.
- Fixed daemon startup cancellation when the launcher receives `SIGTERM`
  (exit 143) or `SIGINT` (Ctrl-C, exit 130), and preserved multiline startup
  errors in the launcher diagnostic. If a daemon exits while a forked worker
  still holds the readiness pipe, the launcher reports
  `daemon exited before reporting readiness` without waiting for the startup timeout.
- Fixed ORB startup with the factory's default weights when MODEL is omitted.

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
