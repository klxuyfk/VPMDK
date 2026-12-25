# FAQ

## Is VPMDK VASP? Do I need a VASP license or a POTCAR?

VPMDK includes no VASP code and does not run VASP, and a force-field
calculation with a species-labeled `POSCAR` needs no `POTCAR`.

The [frozen-core export](charge-density.md#frozen-core-reference-for-bader-analysis)
enabled by `WRITE_AECCAR0=1` with `WRITE_CHGCAR=1` reads PAW data from a
`POTCAR` you supply.
Obtaining and using VASP `POTCAR` files is subject to the applicable VASP
license. See the [VASP Portal](https://vasp.at/sign_in/portal/).
A VASP-4 `POSCAR` without species labels needs `POTCAR` to identify the
elements. See [input files and parsing rules](cli-workflows.md#input-files).
VASP is a trademark of VASP Software GmbH. VPMDK is an independent project with
no affiliation with VASP Software GmbH.

## Can I reuse my INCAR, POSCAR, and KPOINTS?

The CLI reads VASP-style `POSCAR` files and selected `INCAR` tags, and ignores
`KPOINTS` for the force-field calculation.

`IBRION` and `NSW` select the workflow, while tags such as `ISIF`, `EDIFFG`,
and `POTIM` govern the applicable modes. Auxiliary tags such as `ENCUT` for
charge-density grids and `NELM` for pseudo-SCF output apply only to those
optional outputs. The CLI warns when it ignores unsupported tags.

Handling of unsupported values depends on the tag. For example, an
unsupported numeric `ISIF` or `MDALGO` warns and falls back to `2` or `0`,
respectively. A malformed `NSW` or an unsupported `ICHAIN` in NEB mode
is an input error. See the [INCAR reference](../reference/incar-tags.md) and
[CLI parsing rules](cli-workflows.md#parsing-rules).

## What are the defaults without BCAR or MODEL?

A one-shot run with no `BCAR` uses CHGNet and its upstream default model,
and when you select a different backend, its own `MODEL` rules apply.

Some backends require `MODEL` explicitly. A resident-server request
with no `BCAR` inherits the loaded calculator. See the
[backend table](../reference/backends.md#force-field-backends) and
[server configuration rules](server-mode.md#configuration-authority).

## Can I use a GPU?

Yes, set `DEVICE=cuda` in `BCAR` for a backend and environment that support
CUDA.

The device selection when `DEVICE` is omitted depends on the backend. See
[Device Handling](../reference/backends.md#device-handling).

## Can I run calculations from Python without writing files?

Yes, the Python API takes an `ase.Atoms` object and returns calculation results
without writing VASP-style output files by default.

The CLI and resident server check element coverage where it is known.
Python API calls leave element validation to the calculator.
See the [Python API guide](python-api.md#side-effect-model) and
[capability metadata](../reference/backends.md#capability-metadata).

## Can ASE, pymatgen, phonopy, or VTST read the output?

Yes, for the reader and workflow combinations covered by the tests and
examples below.

- ASE and pymatgen read VPMDK's `OUTCAR`, `vasprun.xml`, and `CONTCAR` in
  the [reader round-trip tests](https://github.com/klxuyfk/VPMDK/blob/main/tests/test_consumer_roundtrip.py).
  The pymatgen `Vasprun` test disables parsing of POTCAR, DOS, and eigenvalues.
- phonopy reads `vasprun.xml` for
  [`FORCE_CONSTANTS` with `--fc`](https://github.com/klxuyfk/VPMDK/blob/main/examples/phonopy_vasp_finite_difference/README.md)
  and [`FORCE_SETS` with `-f`](https://github.com/klxuyfk/VPMDK/blob/main/examples/phonopy_displacement_force_sets/README.md).
- The [VTST NEB example](https://github.com/klxuyfk/VPMDK/tree/main/examples/neb_nequip_vtst)
  runs `nebresults.pl` on VPMDK's NEB outputs.

See [CLI output files](cli-workflows.md#output-files) for which files each
workflow writes.

## How do PSTRESS and ISIF work?

`PSTRESS` sets the external pressure in kBar for relaxations that can change
volume, and `ISIF` controls the relaxation degrees of freedom and stress output.

The ionic energy reported in `OSZICAR` and `vasprun.xml` includes the
`PSTRESS * V` term. `ISIF <= 0` omits stress output, `ISIF=1` writes only
trace-style stress, and supported `ISIF` values from `2` upward write the full
tensor when the calculator provides stress. See
[Pressure and Energy Output](../reference/incar-tags.md#pressure-and-energy-output),
[ISIF Mapping](../reference/incar-tags.md#isif-mapping), and the
[fixed-cell MD notes](cli-workflows.md#molecular-dynamics).

## Which NEB, phonon, and molecular dynamics modes are available?

VPMDK supports fixed-cell ASE NEB, finite-displacement force constants, and
fixed-cell NVE and NVT molecular dynamics.

- [NEB](cli-workflows.md#neb-like-directory-layouts) uses numbered image
  directories with `ICHAIN=0` or unset, and supports climbing images through
  `LCLIMB`. See the
  [VTST example](https://github.com/klxuyfk/VPMDK/tree/main/examples/neb_nequip_vtst).
- [Force constants](cli-workflows.md#force-constants) use finite differences
  with `IBRION=5` or `6`. The `7` and `8` modes also use finite differences
  and write compatible force-constant output. See the
  [primitive-cell example](https://github.com/klxuyfk/VPMDK/blob/main/examples/phonopy_vasp_finite_difference/README.md)
  for Γ-point frequencies and the
  [phonopy supercell example](https://github.com/klxuyfk/VPMDK/blob/main/examples/phonopy_supercell_dfpt_force_constants/README.md)
  for force constants used away from Γ.
- [Molecular dynamics](cli-workflows.md#molecular-dynamics) uses `IBRION=0`
  with `NSW > 0`. `MDALGO` selects velocity-Verlet, Andersen, Nose-Hoover
  chain, Langevin, or Bussi/CSVR. See the
  [MACE MD example](https://github.com/klxuyfk/VPMDK/tree/main/examples/md_mace).

## Can I restart MD from velocities in POSCAR?

Yes, a complete Cartesian velocity block in `POSCAR` supplies the initial
velocities for MD.

An all-zero velocity block is ignored and VPMDK initializes velocities from `TEBEG`.
The thermostat starts with fresh state. For velocity handling and
the `MDALGO` and `SMASS` settings, see
[Molecular Dynamics](cli-workflows.md#molecular-dynamics).

## Can I reuse one loaded model for many short calculations?

Yes, the resident server keeps one calculator loaded and reuses it across
calculation directories submitted to it.

The server runs on POSIX systems and processes jobs serially. See the
[server quick start](server-mode.md#quick-start).

## Can I use every backend commercially?

Commercial use depends on the license of each backend package and its model
weights.

VPMDK itself uses the [BSD 3-Clause License](https://github.com/klxuyfk/VPMDK/blob/main/LICENSE).
GRACE / TensorPotential publishes its code under an Academic Software Licence
for academic noncommercial use. ILMlip code and weights use
PolyForm-Noncommercial-1.0.0 and require a separate license from upstream for
commercial use. See [Backend and Model Licenses](../reference/backends.md#backend-and-model-licenses).

## How accurate are the results? Will they agree with DFT?

Accuracy depends on the chosen model, and agreement with DFT is not guaranteed.

Check key values against DFT. See
[what VPMDK validation covers](../development/validation.md#interpreting-validated).

## How should I cite VPMDK?

Cite the archived release of VPMDK that you ran and the papers for the
potentials you used.

See the [README citation instructions](https://github.com/klxuyfk/VPMDK#citation)
and [CITATION.cff](https://github.com/klxuyfk/VPMDK/blob/main/CITATION.cff).
